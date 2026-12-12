"""Use one comparison only when the second-ranked class can reasonably win.

The ATLAS bundle provides out-of-fold likelihoods for all training passages.
They calibrate the likelihood difference for each pair of candidate authors.
"""

import numpy as np
import pandas as pd

WEIGHT = 0.40
MAX_GAP = 1.75
CLIP = 8.0


def fit_pairs(scores, truth, lengths):
    """Estimate an equal-prior log likelihood ratio for every ordered pair.

    A passage with n tokens supplies the statistic sqrt(n) * (LL_b - LL_a),
    where LL is a mean over tokens, including EOS.
    """
    h = np.asarray(scores, dtype=np.float64)
    n, k = h.shape
    truth = np.asarray(truth)
    lengths = np.asarray(lengths)
    if (
        not np.isfinite(h).all()
        or (h > 0.0).any()
        or truth.shape != (n,)
        or truth.dtype.kind not in "iu"
        or (truth < 0).any()
        or (truth >= k).any()
        or lengths.shape != (n,)
        or not np.isfinite(lengths).all()
        or (lengths < 1).any()
        or (lengths > 384).any()
        or np.bincount(truth, minlength=k).min() < 80
    ):
        raise ValueError("Invalid calibration rows")
    center = np.zeros((k, k))
    slope = np.zeros((k, k))
    for a in range(k):
        for b in range(a + 1, k):
            diff = (h[:, b] - h[:, a]) * np.sqrt(lengths)
            first = diff[truth == a]
            second = diff[truth == b]
            mid = (first.mean() + second.mean()) / 2
            pooled = (first.var() + second.var()) / 2
            center[a, b] = mid
            center[b, a] = -mid
            slope[a, b] = slope[b, a] = (second.mean() - first.mean()) / (pooled + 1e-8)
    return center, slope


def read_train(train_file, archived, labels, asset_labels):
    train = pd.read_csv(train_file, dtype={"id": str})
    scores = pd.read_parquet(archived)
    if (
        not train.id.is_unique
        or not scores.id.is_unique
        or set(train.id) != set(scores.id)
        or set(labels) != set(asset_labels)
        or len(set(asset_labels)) != 18
        or len(labels) != 18
    ):
        raise ValueError("Training rows or labels changed")
    scores = scores.set_index("id").loc[train.id]
    if [asset_labels[i] for i in scores.y] != train.model.tolist():
        raise ValueError("Label mismatch in training archive")
    target = np.array([labels.index(m) for m in train.model])
    data = scores[["LL_" + label for label in labels]].to_numpy(float)
    return train, data, target


def request(frame, logits, current, protected, labels, keep_kimi):
    """Skip previous corrections, the GLMs and the classes with a dedicated reader."""
    from kimi_plan import can_write

    n = len(frame)
    if (
        logits.shape != (n, 18)
        or not np.isfinite(logits).all()
        or len(set(labels)) != 18
        or protected.dtype != bool
        or protected.shape != (n,)
        or current.shape != (n,)
        or current.dtype.kind not in "iu"
        or (current < 0).any()
        or (current >= 18).any()
    ):
        raise ValueError("Unexpected input to the pair selector")
    pairs = np.argsort(-logits, axis=1, kind="stable")[:, :2]
    a, b = pairs.T
    gap = logits[np.arange(n), a] - logits[np.arange(n), b]
    skip = np.array(
        [
            column.startswith(("glm-", "gpt-")) or (keep_kimi and column == "kimi-k3")
            for column in labels
        ]
    )
    use = (a == current) & ~protected & ~skip[a] & ~skip[b] & (gap < MAX_GAP)
    rows = np.flatnonzero(use)
    rows = [i for i in rows if can_write(labels[b[i]], frame.text.iloc[i])]
    rows = np.asarray(rows, dtype=np.int64)
    rows = rows[np.argsort(gap[rows], kind="stable")]
    return rows, pairs[rows], gap[rows]


def compare(moments, pairs, lengths, values):
    """Positive values support the challenger. Reversing a pair reverses the sign."""
    center, slope = moments
    n = len(pairs)
    if (
        pairs.shape != (n, 2)
        or pairs.dtype.kind not in "iu"
        or (pairs < 0).any()
        or (pairs >= len(center)).any()
        or (pairs[:, 0] == pairs[:, 1]).any()
        or lengths.shape != (n,)
        or lengths.dtype.kind not in "iu"
        or (lengths < 1).any()
        or (lengths > 384).any()
        or values.shape != pairs.shape
        or not np.isfinite(values).all()
        or (values > 1e-4).any()
    ):
        raise ValueError("Invalid paired likelihoods")
    a, b = pairs.T
    diff = (values[:, 1].astype(np.float64) - values[:, 0]) * np.sqrt(lengths)
    logits = (diff - center[a, b]) * slope[a, b]
    if not np.isfinite(logits).all():
        raise ValueError("Nonfinite pair evidence")
    return np.clip(logits, -CLIP, CLIP)
