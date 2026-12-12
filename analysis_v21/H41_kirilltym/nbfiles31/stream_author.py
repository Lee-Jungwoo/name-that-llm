"""Run the larger author once, distributing whole passages across two devices."""

import argparse
import json
import os
from pathlib import Path

import numpy as np


# Keep every token in a passage on one GPU while streaming the weights to both.
def balanced_splits(lengths, devices):
    jobs = [[] for _ in devices]
    load = np.zeros(len(devices), np.int64)
    for j in np.argsort(-np.asarray(lengths), kind="stable"):
        d = int(load.argmin())
        load[d] += int(lengths[j])
        jobs[d].append(int(j))
    return [(device, rows) for device, rows in zip(devices, jobs) if rows]


def score(store, cfg, inputs, devices, dtype, group_limit=100_000, log=print):
    import torch
    import glm_reader as reader

    if not inputs or not devices:
        raise ValueError("Missing passages or devices")
    first, plen = inputs[0]
    if plen < 2:
        raise ValueError("A common prefix of at least two tokens is required")
    pre = first[:plen].tolist()
    sequences = []
    for values, p in inputs:
        if p != plen or values[:p].tolist() != pre or not 0 < len(values) - p <= 512:
            raise ValueError("The fixed training prefix or text length differs")
        if values.min() < 0 or values.max() >= cfg.vocab:
            raise ValueError("Out-of-range token")
        sequences.append(values[p - 1 :].tolist())
    sizes = [len(s) for s in sequences]
    splits = balanced_splits(sizes, devices)
    split_loads = [sum(sizes[j] for j in rows) for _, rows in splits]
    if max(split_loads) > group_limit:
        raise ValueError("Reduce the queue to fit one streaming pass")
    log(f"INT4 tokens by device including the last prefix token {split_loads}")
    parts = [(device, [sequences[j] for j in rows]) for device, rows in splits]
    with torch.no_grad():
        result = reader.run_groups(
            store, cfg, pre[:-1], parts, chunk=16, sub=4, log=log, stats_every=8, dtype=dtype
        )
    blocks = [None] * len(sequences)
    for (_, rows), packet in zip(splits, result, strict=True):
        for k, j in enumerate(rows):
            # Match the INT4 training features. Rank records top-1 or other.
            arr = np.stack(
                (packet["logp"][k], packet["ent"][k], packet["m2"][k], 1.0 - packet["top1"][k]),
                axis=1,
            )
            if arr.shape != (sizes[j] - 1, 4) or not np.isfinite(arr).all():
                raise ValueError("Invalid token statistics")
            blocks[j] = arr.astype(np.float32, copy=False)
    return blocks


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--roots", nargs="+", type=Path, required=True)
    args = parser.parse_args()
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    import torch
    import glm_reader as reader
    import segio

    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    if torch.cuda.device_count() < 2:
        raise RuntimeError("The streamed plan requires two GPUs")
    torch.set_num_threads(1)
    conf = next(d / "config.json" for d in args.roots if (d / "config.json").is_file())
    cfg = reader.GCfg(json.loads(conf.read_text()))
    if (cfg.L, cfg.H, cfg.E) != (78, 6144, 256):
        raise ValueError("Unexpected GLM-5.3 architecture")
    rows = segio.read_tokens(args.input)
    store = reader.Store(list(map(str, args.roots)), threads=32, piece_mb=8)
    try:
        arrays = score(
            store, cfg, rows, ["cuda:0", "cuda:1"], torch.float16, log=lambda s: print(s, flush=True)
        )
        print(f"Completed {len(arrays)} texts, {store.bytes / 1e9:.1f} GB read", flush=True)
    finally:
        store.close()
    offsets = np.concatenate(([0], np.cumsum([len(a) for a in arrays])))
    tmp = args.out.with_suffix(".tmp.npz")
    np.savez(
        tmp,
        scores=np.concatenate(arrays),
        offsets=offsets,
        tokens=np.concatenate([t[n:] for t, n in rows]),
    )
    os.replace(tmp, args.out)


if __name__ == "__main__":
    main()