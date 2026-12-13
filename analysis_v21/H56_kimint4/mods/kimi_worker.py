# ours v21-H56: from kirilltym V27 (Apache-2.0); every change is marked "ours v21-H56".
"""Run Kimi once, keeping only the positions that might affect this submission."""

import argparse
import json
import os
import time
from pathlib import Path

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import numpy as np
import pandas as pd

import kimi_plan as plan


def prepare_pass(frame, queue, tokenizer, prefix, devices, token_limit):
    """Keep whole answers. Each split gets at most half the two-card allowance."""
    from stream_author import balanced_splits

    rows, seqs = [], []
    # Leave room for the longest answer when partitioning near the boundary.
    remaining = token_limit - 513 * (len(devices) - 1)
    for i in queue:
        ids = tokenizer.encode(frame.text.iloc[i])[:512]
        if len(ids) <= 16:
            continue
        if len(ids) + 1 > remaining:
            break
        rows.append(i)
        seqs.append([prefix[-1]] + ids)
        remaining -= len(ids) + 1
    if not rows:
        raise ValueError("No complete Kimi passages fit")
    sizes = np.array([len(s) for s in seqs])
    splits = balanced_splits(sizes, devices)
    if max(sizes[part].sum() for _, part in splits) > token_limit // len(devices):
        raise ValueError("Reduce the Kimi pass size")
    return np.array(rows), seqs, splits


def exact_dequantizer(reader):
    """Try fused unpacking. Check the first result for each shape against PyTorch."""
    import torch

    if not hasattr(torch, "compile"):
        return None
    try:
        compiled = torch.compile(reader.dequant, dynamic=False)
    except Exception as exc:
        print("Kimi uses plain PyTorch unpacking", type(exc).__name__, flush=True)
        return None
    checked = set()

    def unpack(q, s, z, k, n, dtype):
        nonlocal compiled
        if compiled is None:
            return reader.dequant(q, s, z, k, n, dtype)
        key = (q.shape, k, n, dtype, q.device)
        try:
            w = compiled(q, s, z, k, n, dtype)
            if key not in checked:
                ref = reader.dequant(q, s, z, k, n, dtype)
                if not torch.equal(w, ref):
                    raise ValueError("Fused unpacking changed the expert weights")
                checked.add(key)
            return w
        except Exception as e:
            compiled = None
            print("Kimi uses plain PyTorch unpacking", type(e).__name__, flush=True)
            return reader.dequant(q, s, z, k, n, dtype)

    return unpack


def read_shards(roots, reader, cfg, prefix, seqs, splits, final):
    """Stream a checkpoint once for both cards. For probe-only calls stop at layer 69."""
    import torch

    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    store = reader.Store(roots, threads=32, piece_mb=8, many=True)
    try:
        groups = [(device, [seqs[j] for j in block]) for device, block in splits]
        unpack = (
            exact_dequantizer(reader) if all(str(d).startswith("cuda") for d, _ in groups) else None
        )
        with torch.inference_mode():
            values = reader.run_groups(
                store,
                cfg,
                prefix[:-1],
                groups,
                chunk=16,
                sub=4,
                log=lambda s: print(s, flush=True),
                stats_every=10,
                bank_host=True,
                gpu_banks=3,
                dq_fn=unpack,
                pool_layers=(plan.PROBE_LAYER,),
                layers=None if final else plan.PROBE_LAYER + 1,
                final=final,
            )
    finally:
        store.close()
    return values


def restore(values, n, seqs, splits, width, final):
    """Undo the load-balancing permutation before fusing any likelihoods."""
    states = np.zeros((n, width), np.float16)
    means = np.full((n, 2), np.nan)
    seen = np.zeros(n, bool)
    for group, (_, block) in zip(values, splits, strict=True):
        layer = group["pooled"][plan.PROBE_LAYER]
        if len(layer) != len(block) or (final and len(group["logp"]) != len(block)):
            raise ValueError("Missing GPU rows")
        for j, i in enumerate(block):
            if not 0 <= i < n or seen[i] or tuple(layer[j].shape) != (width,):
                raise ValueError("Duplicate or invalid Kimi state")
            seen[i] = True
            states[i] = layer[j].numpy()
            if final:
                lp = np.asarray(group["logp"][j])
                if len(lp) != len(seqs[i]) - 1:
                    raise ValueError("Kimi text length changed")
                means[i] = plan.reference_stats(np.round(lp.astype(float), 5))
    if not seen.all() or not np.isfinite(states).all():
        raise ValueError("Incomplete pooled states")
    return states, means


def compute(
    frame,
    ids,
    labels,
    scores,
    current,
    locked,
    ref,
    roots,
    data,
    weights,
    seconds,
    devices,
    runner=read_shards,
):
    import kimi_reader as reader

    spec = plan.contrast_spec(data)  # ours v21-H56
    if set(labels) != set(spec["labels"]) or len(labels) != 18:
        raise ValueError("Class order cannot be recovered")
    if (
        scores.shape != (len(frame), 18)
        or not np.isfinite(scores).all()
        or len(set(ids)) != len(frame)
        or frame.id.tolist() != ids
        or locked.dtype != bool
        or current.shape != locked.shape
        or current.shape != (len(ids),)
    ):
        raise ValueError("Invalid test inputs")
    cfg = reader.Cfg(json.loads((roots[0] / "config.json").read_text())["text_config"])
    if (cfg.L, cfg.H, cfg.E) != (93, 7168, 896):
        raise ValueError("Unexpected Kimi model configuration")
    tokenizer = reader.Tok(roots[0] / "tiktoken.model")
    prefix = tokenizer.prefix(data / plan.PREFIX)
    if len(prefix) != 37 or prefix[-1] != 163589:
        raise ValueError("Kimi prefix changed")

    queue, can_compare = plan.candidates(scores, labels, current, locked, ref)
    rows, seqs, splits = prepare_pass(frame, queue, tokenizer, prefix, devices, plan.KIMI_POSITIONS)
    compare = can_compare[rows]
    full = int(compare.sum()) >= 24 and seconds >= plan.FULL_SECONDS
    if not full:
        compare[:] = False
    mode = "probe and contrast" if full else "probe only"
    print(f"Kimi {mode}, {len(rows)} rows, {sum(map(len, seqs))} positions", flush=True)
    values = runner(roots, reader, cfg, prefix, seqs, splits, full)
    states, lp = restore(values, len(rows), seqs, splits, cfg.H, full)

    columns = [spec["labels"].index(label) for label in labels]
    probe = plan.probe_logits(states, weights)[:, columns]
    shift = np.zeros_like(probe)
    if full:
        d = plan.contrast_shift(lp[compare], ref[rows[compare]], spec)
        shift[compare] = d[:, columns]
    return dict(
        rows=rows,
        ids=np.asarray([ids[i] for i in rows], dtype=str),
        labels=np.asarray(labels, dtype=str),
        probe=probe,
        contrast=compare,
        shift=shift,
    )


def main():
    import torch

    parser = argparse.ArgumentParser()
    parser.add_argument("--test", required=True, type=Path)
    parser.add_argument("--request", required=True, type=Path)
    parser.add_argument("--reference", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--deadline", required=True, type=float)
    parser.add_argument("--root", type=Path, default=Path("/kaggle/input"))
    args = parser.parse_args()
    if torch.cuda.device_count() != 2:
        raise RuntimeError("The Kimi plan needs two T4s")
    roots, data, weights = plan.verify_inputs(args.root)
    frame = pd.read_csv(args.test, dtype={"id": str})
    frame["text"] = frame.text.fillna("").astype(str)
    ref = plan.load_reference(args.reference, frame)
    with np.load(args.request, allow_pickle=False) as payload:
        result = compute(
            frame,
            payload["ids"].tolist(),
            payload["labels"].tolist(),
            payload["scores"],
            payload["current"],
            payload["locked"],
            ref,
            roots,
            data,
            weights,
            args.deadline - time.monotonic(),
            ["cuda:0", "cuda:1"],
        )
    np.savez(args.output, **result)


if __name__ == "__main__":
    main()