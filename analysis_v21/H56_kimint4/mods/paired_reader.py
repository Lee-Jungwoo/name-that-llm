# ours v21-H56: from kirilltym V27 (Apache-2.0); every change is marked "ours v21-H56".
"""Aligned GLM-5.3 INT4 and GLM-5.3-Flash IQ3 features under one time budget.

The same prefix and answer IDs are handed to both readers. Only the second
reader may shorten the queue. Both score streams must agree on every retained ID.
"""

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from features import one
from v1_token_features import _paired_token_features, _single_extra
import segio

# These assets are from siddhantrajhans/name-that-llm-pipeline-code, version 1.
FEATURES = "pb_train_int4_d9.parquet"
PREFIX = "glm_prefix_ids.txt"
DIGESTS = {
    FEATURES: "472a3a7bcadb09ba1e8415bf079cbe863a6a6752511c3efbf8fc7e967549a933",
    PREFIX: "540e09876fc51cbb44c8a2812bb7f268b11eb5e00615b7ca48591b4c8ed67805",
}
TOKENIZER_SHA256 = "19e773648cb4e65de8660ea6365e10acca112d42a854923df93db4a6f333a82d"
MAX_TEXT_TOKENS = 512
# Stop the new stage early enough to leave room for the GPT class LM.
GPT_RESERVE = 960
FIT_RESERVE = 145
STREAM_PLAN = 1450
TOKEN_LIMIT = 184_000
PACKET_SIZE = 4
# ours v21-H56 (R43): reserve one Kimi pass only if V1 still covers at least 20 % of the test with it.
# Replaces the fixed gate left() >= 10,600 s, which never opens on our node (V1 starts near 6.5 h).
KIMI_RES = float(os.environ.get("NTL_KIMI_RES", "1860"))
KIMI_MIN_COVER = 0.20


def assets(root=Path("/kaggle/input")):
    data_name = "name-that-llm-pipeline-code"
    data = next(
        (
            d
            for d in (root / "datasets/siddhantrajhans" / data_name, root / data_name)
            if (d / FEATURES).is_file()
        ),
        None,
    )
    if data is None:
        raise FileNotFoundError("INT4 train features are unavailable")
    for file, expected in DIGESTS.items():
        if hashlib.sha256((data / file).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Unexpected version of {file}")
    name = "ntl-glm53-int4-store"
    base = next((r for r in (root / "models/rameshln" / name, root / name) if r.is_dir()), None)
    if base is None:
        raise FileNotFoundError("Missing GLM-5.3 INT4 weights")
    roots = []
    for i in range(1, 7):
        part = f"int4-g64-p{i}"
        locations = [
            d
            for d in base.glob(f"*/{part}/1")
            if d.is_dir() and d.parent.parent.name.lower() == "pytorch"
        ]
        if len(locations) != 1:
            raise ValueError(f"Expected one model root for {part}")
        roots.append(locations[0])
    shards = [p for r in roots for p in r.glob("*.safetensors")]
    layers = [int(p.stem[6:]) for p in shards if p.stem.startswith("layer_")]
    if sorted(layers) != list(range(78)) or sum(p.name == "top.safetensors" for p in shards) != 1:
        raise ValueError("Expected 78 decoder layers and one top file")
    tokenizer_path = next(d / "tokenizer.json" for d in roots if (d / "tokenizer.json").is_file())
    if hashlib.sha256(tokenizer_path.read_bytes()).hexdigest() != TOKENIZER_SHA256:
        raise ValueError("Tokenizer differs from the checked GLM-5.3 revision")
    return data, roots, tokenizer_path


def prepare(data, tokenizer_path, train_file, labels, spec):
    from tokenizers import Tokenizer
    from collections import Counter

    tk = Tokenizer.from_file(str(tokenizer_path))
    prefix = list(map(int, (data / PREFIX).read_text().split()))
    if (
        len(prefix) != 29
        or tk.encode(tk.decode(prefix, skip_special_tokens=False), add_special_tokens=False).ids
        != prefix
    ):
        raise ValueError("The training prefix did not round-trip")
    columns = spec["features_54"] + spec["features_61"]
    tr = pd.read_csv(train_file, dtype={"id": str})
    df = pd.read_parquet(data / FEATURES).set_index("id")
    if (
        len(set(columns)) != 115
        or len(tr) != 2699
        or not tr.id.is_unique
        or Counter(tr.id) != Counter(df.index)
    ):
        raise ValueError("Training rows or columns do not match")
    df = df.loc[tr.id]
    # API-level tokenization changes can silently shift the paired differences.
    enc = tk.encode_batch(tr.text.fillna("").astype(str).to_list(), add_special_tokens=False)
    count = np.asarray([min(len(v.ids), MAX_TEXT_TOKENS) for v in enc])
    for name in ["flash:n_tok", "glm53:n_tok"]:
        if not np.array_equal(count, df[name].to_numpy()):
            raise ValueError("Token counts differ from the training archive")
    if not (df["glm53:top5"] == 1).all():
        raise ValueError("INT4 training rank must be a top-1 indicator")
    X = df[columns].to_numpy(np.float64)
    y = tr.model.map({label: i for i, label in enumerate(labels)}).to_numpy(dtype=int)
    if not np.isfinite(X).all() or len(set(y)) != 18:
        raise ValueError("Invalid training data")
    return tk, prefix, X, y


def queue_size(lengths, plen, seconds, flash_fixed, flash_rate, limit=TOKEN_LIMIT):
    # Reserve one streaming pass, then budget Flash by its total token count.
    # The 25% margin allows for the smaller group of four sequences per decode.
    n = np.asarray(lengths, np.int64)
    if len(n) == 0 or np.any(n <= 0) or np.any(n > MAX_TEXT_TOKENS):
        return 0
    load = np.cumsum(n + 1)
    flash = 1.25 * (flash_fixed + flash_rate * np.cumsum(n + plen))
    return int(
        np.count_nonzero((load <= limit) & (STREAM_PLAN + FIT_RESERVE + flash <= seconds))
    )


def check_scores(path, inputs, ids, allow_shrink=False):
    with np.load(path, allow_pickle=False) as obj:
        vals = obj["scores"].astype(np.float64)
        offsets = obj["offsets"]
        tokens = obj["tokens"]
        actual = obj["ids"].astype(str).tolist() if "ids" in obj else None
    n = len(offsets) - 1
    if not 0 < n <= len(inputs) or (not allow_shrink and n != len(inputs)):
        raise ValueError("Unexpected score count")
    if (allow_shrink or actual is not None) and actual != ids[:n]:
        raise ValueError("Score rows did not retain queue order")
    if offsets.dtype.kind not in "iu" or offsets.ndim != 1 or offsets[0] != 0:
        raise ValueError("Invalid token offsets")
    groups = [a[p:] for a, p in inputs[:n]]
    if not np.array_equal(np.diff(offsets), [len(a) for a in groups]) or not np.array_equal(
        tokens, np.concatenate(groups)
    ):
        raise ValueError("Token IDs or lengths differ between the two passes")
    if vals.shape != (len(tokens), 4) or not np.isfinite(vals).all() or np.any(vals[:, 3] < 0):
        raise ValueError("Invalid per-token values")
    if not allow_shrink and not np.isin(vals[:, 3], [0.0, 1.0]).all():
        raise ValueError("INT4 requires the top-1 indicator")
    # Use the same five-decimal precision for the larger model as the released export.
    if not allow_shrink:
        vals[:, :3] = np.round(vals[:, :3], 5)
    return [vals[a:b] for a, b in zip(offsets, offsets[1:])]


def paired_matrix(flash, main, texts, spec):
    """Name columns explicitly so a reordering of training columns is harmless."""
    rows = []
    for sf, sg, text in zip(flash, main, texts, strict=True):
        if len(sf) != len(sg) or not len(sf):
            raise ValueError("Mismatch between paired score lengths")
        f = one(sf, len(text))
        g = one(sg, len(text))
        row = {f"flash:{k}": v for k, v in f.items()}
        row.update({f"glm53:{k}": v for k, v in g.items()})
        row.update({f"d:{k}": f[k] - g[k] for k in spec["diff_features"]})
        row.update(_single_extra(sf, "flash"))
        row.update(_single_extra(sg, "glm53"))
        row.update(_paired_token_features(sf, sg))
        rows.append(row)
    X = pd.DataFrame(rows)[spec["features_54"] + spec["features_61"]].to_numpy(np.float64)
    if X.shape != (len(texts), 115) or not np.isfinite(X).all():
        raise ValueError("Invalid inference features")
    return X


def stream_command(inputs, scores, roots, timeout):
    # The Flash executable needs a different CUDA library path. Keep it out of PyTorch.
    env = os.environ.copy()
    if "NTL_ORIGINAL_LIBS" in env:
        env["LD_LIBRARY_PATH"] = env.pop("NTL_ORIGINAL_LIBS")
    cmd = [
        sys.executable,
        str(Path(__file__).with_name("stream_author.py")),
        "--input",
        str(inputs),
        "--out",
        str(scores),
        "--roots",
        *map(str, roots),
    ]
    subprocess.run(cmd, check=True, timeout=timeout, env=env)


def flash_command(a, work, inputs, frame, timeout):
    frame[["id", "text"]].to_csv(work / "passages.csv", index=False)
    # The same token archive is handed to the segmented reader. A late timeout
    # may shorten the queue at a segment boundary, never change passage order.
    cmd = [
        sys.executable,
        a.pipeline,
        "--bin",
        a.bin,
        "--segs",
        a.flash_segs,
        "--csv",
        str(work / "passages.csv"),
        "--out",
        str(work),
        "--tag",
        "flash",
        "--work",
        str(work / "state"),
        "--seq-batch",
        str(PACKET_SIZE),
        "--state-dtype",
        "auto",
        "--locked-tokens",
        str(inputs),
        "--max-text-tokens",
        str(MAX_TEXT_TOKENS),
        "--shrink-min",
        str(a.min_texts),
        "--budget-s",
        str(max(1, int(timeout) - 15)),
    ]
    subprocess.run(cmd, check=True)


def paired_read(
    a, frame, order, labels, left, save, predict, root=Path("/kaggle/input"), base_logits=None
):
    """Return the 18-way prediction and the exact rows read. Never write submissions here."""

    reserve = [0.0]  # ours v21-H56: seconds kept back for the Kimi pass

    def remaining():
        return left() - GPT_RESERVE - reserve[0]

    if remaining() < 3450:
        raise TimeoutError("Too little time for the INT4 plan")
    start = time.monotonic()
    data, roots, tokfile = assets(root)
    spec = json.loads((Path(a.pb115_dir) / "spec.json").read_text())
    tk, prefix, X, y = prepare(data, tokfile, a.train_csv, labels, spec)
    share_enabled = False
    if base_logits is not None and os.environ.get("NTL_KIMI") == "1":
        try:
            import kimi_plan

            # ours v21-H56 (R43): plan the V1 queue as if the Kimi time were already spent
            first = frame.iloc[order[: int(a.max_cover * len(frame))]].text.tolist()
            lens = [min(len(v.ids), MAX_TEXT_TOKENS) for v in tk.encode_batch(first, add_special_tokens=False)]
            fit = queue_size(lens, len(prefix), remaining() - KIMI_RES, a.fixed_s_flash, a.row_s_flash,
                             TOKEN_LIMIT - kimi_plan.GLM_POSITIONS_FOR_KIMI)
            if fit < KIMI_MIN_COVER * len(frame):
                raise TimeoutError(f"A Kimi pass would leave V1 {fit} of {len(frame)} rows")
            kimi_plan.verify_inputs(root)
            order = kimi_plan.shared_priority(base_logits, labels, order)
            share_enabled = True
            reserve[0] = KIMI_RES  # ours v21-H56
        except Exception as exc:
            print("Using the original GLM queue", repr(exc)[:180], flush=True)
    candidates = order[: int(a.max_cover * len(frame))]
    passages = frame.iloc[candidates]
    texts = passages.text.tolist()
    enc = tk.encode_batch(texts, add_special_tokens=False)
    answers = [v.ids[:MAX_TEXT_TOKENS] for v in enc]
    n = queue_size(
        [len(t) for t in answers], len(prefix), remaining(), a.fixed_s_flash, a.row_s_flash
    )
    if n < a.min_texts:
        raise TimeoutError("Too few complete passages fit")
    # Reserve GLM positions for close Kimi decisions only when a second pass can fit.
    # This can shorten the Flash queue. The prefix and tokenizer stay fixed.
    extra, side = [], []
    cache = Path(a.work, "kimi_reference.npz")
    cache.unlink(missing_ok=True)
    share = False
    if share_enabled:
        try:
            pos = np.cumsum([len(v) + 1 for v in answers[:n]])
            count = int(np.count_nonzero(pos <= TOKEN_LIMIT - kimi_plan.GLM_POSITIONS_FOR_KIMI))
            if count >= a.min_texts:
                extra, side = kimi_plan.extra_references(
                    frame,
                    base_logits,
                    labels,
                    order[:count],
                    tk,
                    min(kimi_plan.GLM_POSITIONS_FOR_KIMI, TOKEN_LIMIT - int(pos[count - 1])),
                )
                if len(extra) >= 24:
                    # Only make room for positions we will use.
                    used = sum(1 + len(v) for v in side)
                    n = int(np.count_nonzero(pos <= TOKEN_LIMIT - used))
                    primary = set(order[:n])
                    keep = [i for i, k in enumerate(extra) if k not in primary]
                    extra, side = [extra[i] for i in keep], [side[i] for i in keep]
                    share = True
                else:
                    extra, side = [], []
        except Exception as exc:
            print("Kimi references skipped", repr(exc)[:180], flush=True)
            extra, side = [], []
    if reserve[0] and not share:
        # ours v21-H56: no Kimi references will be saved, so V1 gets the reserved time back
        reserve[0] = 0.0
        n = queue_size(
            [len(t) for t in answers], len(prefix), remaining(), a.fixed_s_flash, a.row_s_flash
        )
        if n < a.min_texts:
            raise TimeoutError("Too few complete passages fit")
    rows = [(np.asarray(prefix + v, dtype=np.int32), len(prefix)) for v in answers[:n] + side]
    ids = passages.id.iloc[:n].tolist() + frame.id.iloc[extra].tolist()
    if len(set(ids)) != len(rows) or sum(len(a) - p + 1 for a, p in rows) > TOKEN_LIMIT:
        raise ValueError("The shared queue contains duplicates or exceeds its token limit")
    save(
        status="reading_int4",
        kimi_reserve_s=reserve[0],  # ours v21-H56
        requested=n,
        extra_references=len(extra),
        text_tokens=sum(len(a) - p for a, p in rows),
        seconds_left=left(),
    )
    Path(a.work).mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=a.work, prefix="aligned-") as tmp:
        job = Path(tmp)
        shared = job / "shared.bin"
        segio.write_tokens(shared, rows)
        stream_command(shared, job / "int4.npz", roots, min(2200.0, remaining() - 1450))
        main = check_scores(job / "int4.npz", rows, ids)
        if share:
            try:
                kimi_plan.save_reference(cache, frame, order[:n].tolist() + extra, main)
            except Exception as exc:
                print("No Kimi contrast cache", repr(exc)[:180], flush=True)
        # Flash receives only the contiguous primary queue, identical to the INT4 prefix.
        if extra:
            shared = job / "flash-only.bin"
            segio.write_tokens(shared, rows[:n])
        mid = time.monotonic()
        save(status="reading_flash", int4_seconds=mid - start, seconds_left=left())
        timeout = remaining() - FIT_RESERVE
        if timeout < 900:
            raise TimeoutError("Insufficient time to read Flash")
        flash_command(a, job, shared, passages.iloc[:n], timeout)
        flash = check_scores(job / "flash_scores.npz", rows[:n], ids[:n], allow_shrink=True)
        if len(flash) < a.min_texts:
            raise ValueError("Too few Flash passages survived")
        read_end = time.monotonic()
        kept = len(flash)
        XT = paired_matrix(flash, main[:kept], texts[:kept], spec)
    ll = predict(X, y, XT, len(labels))
    if ll.shape != (kept, len(labels)) or not np.isfinite(ll).all():
        raise ValueError("Invalid likelihood vote")
    timing = dict(int4=mid - start, flash=read_end - mid, fit=time.monotonic() - read_end)
    return order[:kept], ll, timing