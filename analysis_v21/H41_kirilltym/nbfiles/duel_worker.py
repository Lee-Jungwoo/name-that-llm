"""Score a length-sorted batch of close decisions on one offline device."""

import argparse
import os
import time
from pathlib import Path

os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false")

import atlas_duel
import numpy as np
import pandas as pd
import torch


def batches(lengths, positions=3072, prefix=8):
    """Keep both source conditions of an answer in the same batch."""
    pending = []
    longest = 0
    for i in np.argsort(-lengths, kind="stable"):
        if pending and 2 * (len(pending) + 1) * (longest + prefix) > positions:
            yield pending
            pending = []
        if not pending:
            longest = lengths[i]
        if 2 * (longest + prefix) > positions:
            raise ValueError("An individual pair exceeds the batch budget")
        pending.append(int(i))
    if pending:
        yield pending


def predict(frame, reader, tokenizer, cfg, deadline):
    """Reject incomplete output. The parent can fall back to an existing parquet."""
    labels = cfg["labels"]
    pairs = np.array(
        [
            [labels.index(a), labels.index(b)]
            for a, b in zip(frame.first_label, frame.second_label, strict=True)
        ]
    )
    tokens = atlas_duel.encode(tokenizer, frame.text, reader.eos, reader.max_tokens)
    lengths = np.array([len(s) for s in tokens])
    if not np.array_equal(lengths, frame.n_tokens):
        raise ValueError("The parent and worker tokenizers disagree")
    result = np.full((len(frame), 2), np.nan)
    for batch in batches(lengths):
        if time.monotonic() > deadline:
            raise TimeoutError("Pair reader stopped at a safe batch boundary")
        scores = reader.score([tokens[i] for i in batch], pairs[batch])
        if scores.shape != (len(batch), 2):
            raise ValueError("Wrong score dimensions")
        result[batch] = scores
    if not np.isfinite(result).all():
        raise ValueError("Missing ATLAS likelihoods")
    return {
        "ids": frame.id.to_numpy(dtype=str),
        "a": frame.first_label.to_numpy(dtype=str),
        "b": frame.second_label.to_numpy(dtype=str),
        "n": lengths,
        "values": result,
    }


def main():
    parser = argparse.ArgumentParser()
    for key in ("base", "adapter", "request", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--deadline", type=float, required=True)
    parser.add_argument("--device", type=int, choices=[0, 1], required=True)
    args = parser.parse_args()
    if torch.cuda.device_count() != 2:
        raise RuntimeError("Two GPUs required for the pair reader")
    torch.cuda.set_device(args.device)
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    data = pd.read_parquet(args.request)
    if not data.id.is_unique or data.empty:
        raise ValueError("Invalid request")
    started = time.monotonic()
    reader, tokenizer, cfg = atlas_duel.load(args.base, args.adapter, f"cuda:{args.device}")
    out = predict(data, reader, tokenizer, cfg, args.deadline)
    np.savez(args.output, **out)
    print(
        "ATLAS device",
        args.device,
        "paired",
        len(data),
        "texts in",
        round(time.monotonic() - started, 1),
        "s",
        flush=True,
    )


if __name__ == "__main__":
    main()