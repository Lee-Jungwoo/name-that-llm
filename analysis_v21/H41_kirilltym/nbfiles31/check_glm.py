"""Optional CPU study for the two GLM likelihood classifiers. No test rows or model weights.

Use the files written by this notebook. For both rows of the comparison, add the
CC BY 4.0 scores from teddybrown414/glm53-user-prefix-likelihood-ntl-train v1.
No fitting is started automatically when you save or submit the notebook.
"""

from pathlib import Path
import argparse
import json

import numpy as np
import pandas as pd
from scipy.special import softmax
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

from paired_reader import FEATURES, paired_matrix
from v1_stage import build_54_matrix, predict_pb115


def folder(path, category, author, name, required=True):
    if path:
        return path
    root = Path("/kaggle/input")
    locations = [root / category / author / name, root / name]
    for p in locations:
        if p.is_dir():
            return p
    if required:
        raise FileNotFoundError(f"Point this script at the unpacked {name} folder.")
    return None


def grouped_folds(prompt_id):
    groups, group = np.unique(prompt_id, return_inverse=True)
    fold = np.argsort(np.random.RandomState(0).permutation(len(groups))) % 5
    return group, fold[group]


def read_traces(path, name, ids):
    with np.load(path / f"{name}_prefix_scores.npz", allow_pickle=False) as f:
        values = f["scores"]
        offsets = f["offsets"]
        if not np.array_equal(f["ids"], ids) or len(offsets) != len(ids) + 1:
            raise ValueError("Passage IDs or counts differ in the token archive")
        if offsets[0] != 0 or offsets[-1] != len(values) or not (np.diff(offsets) > 0).all():
            raise ValueError("Invalid token bounds")
        return [values[a : min(a + 160, b)] for a, b in zip(offsets, offsets[1:])]


def reference(pb, traces, train, spec):
    """Fit the existing 54+61 training columns and simulate its 160-token test reads."""
    frames = {
        tag: pd.read_csv(pb / f"{tag}_features.csv", dtype={"id": str}).set_index("id")
        for tag in ("flash", "glm53")
    }
    ids = train.id.to_numpy(dtype=str)
    x54 = build_54_matrix(frames, ids, spec["features_54"], spec["diff_features"])
    x61 = (
        pd.read_parquet(pb / "paired_token_features.parquet")
        .loc[ids, spec["features_61"]]
        .to_numpy(float)
    )
    x_test = paired_matrix(
        read_traces(traces, "glm53flash", ids), read_traces(traces, "glm53", ids), train.text, spec
    )
    return np.column_stack((x54, x61)), x_test


def cross_fit(name, x_train, x_read, y, fold, n_classes):
    if x_train.shape != x_read.shape or x_train.shape != (len(y), 115):
        raise ValueError("Expected two matching matrices of 115 features")
    if not (np.isfinite(x_train).all() and np.isfinite(x_read).all()):
        raise ValueError("Missing likelihoods")
    logits = np.full((len(y), n_classes), np.nan)
    for f in range(5):
        held = fold == f
        print(f"{name}   fold {f + 1}/5   {held.sum()} held-out passages", flush=True)
        logits[held] = predict_pb115(x_train[~held], y[~held], x_read[held], n_classes)
    if not np.isfinite(logits).all():
        raise ValueError("At least one passage has no prediction")
    return logits


def describe(name, logits, y, labels, fold):
    glm, flash = labels.index("glm-5.3"), labels.index("glm-5.3-flash")
    p = softmax(logits, axis=1)
    other = np.delete(p, [glm, flash], axis=1).sum(1)
    prob = np.column_stack((p[:, glm], p[:, flash], other))
    actual = np.where(y == glm, 0, np.where(y == flash, 1, 2))
    family = actual != 2
    loss = -np.log(prob[np.arange(len(y)), actual])
    auc = roc_auc_score(family, 1 - other)
    pair = roc_auc_score(actual[family] == 0, (logits[:, glm] - logits[:, flash])[family])
    print(
        f"{name}   3-way log loss {loss.mean():.5f}   GLM family AUC {auc:.5f}   sibling AUC {pair:.5f}"
    )
    print("Loss by prompt fold", np.round([loss[fold == f].mean() for f in range(5)], 5))
    return loss


def paired_interval(int4, iq3, group):
    # Bootstrap whole prompts. Predictions are held fixed in each resample.
    total = np.bincount(group, weights=int4 - iq3)
    count = np.bincount(group)
    draws = np.random.default_rng(136).integers(len(count), size=(10000, len(count)))
    spread = total[draws].sum(1) / count[draws].sum(1)
    lo, hi = np.quantile(spread, [0.025, 0.975])
    print(
        f"Change in 3-way loss (INT4 minus IQ3) {(int4 - iq3).mean():+.5f}   95% prompt bootstrap [{lo:+.5f}, {hi:+.5f}]"
    )


def check_family(data, train, ll, y, labels, fold):
    """Hold label rankings within both groups fixed. Change only the boundary."""
    from scipy.special import log_softmax, logsumexp
    from v1_stage import adjust_glm, match_temperature, compute_hybrid_delta

    path = data / "oof__q38r4__oof.npz"
    with np.load(path, allow_pickle=False) as archive:
        ids = pd.Index(archive["ids"])
        names = archive["labels"].tolist()
        raw = archive["lp"].astype(float)
    if not ids.is_unique or set(ids) != set(train.id) or sorted(names) != labels:
        raise ValueError("The Qwen archive and the training file disagree")
    raw = raw[ids.get_indexer(train.id)][:, [names.index(x) for x in labels]]
    if raw.shape != ll.shape or not np.isfinite(raw).all():
        raise ValueError("Expected one finite 18-way score per answer")

    z = log_softmax(raw * match_temperature(raw, 0.75), axis=1)
    glm = [labels.index("glm-5.3"), labels.index("glm-5.3-flash")]
    other = np.setdiff1d(np.arange(len(labels)), glm)
    mass = np.exp(z[:, glm]).sum(1)
    # Use a fixed count. No unknown GPU timing enters this training replay.
    selected = np.argsort(-mass, kind="stable")[: int(0.30 * len(y))]
    spec = json.loads(Path(__file__).with_name("ll_model.json").read_text())
    delta, cal = compute_hybrid_delta(
        z, ll[selected], labels, spec["W"], spec["entropy_ref"], hybrid_alpha=0.55
    )
    before = z.copy()
    before[selected] += delta
    after = before.copy()
    amount = 0.50 * cal["w3"]
    after[selected] = adjust_glm(before[selected], labels, amount)
    np.testing.assert_allclose(
        before[:, glm[0]] - before[:, glm[1]],
        after[:, glm[0]] - after[:, glm[1]],
        atol=1e-12,
    )
    np.testing.assert_array_equal(before[:, other], after[:, other])
    np.testing.assert_array_equal(
        before[mass < mass[selected[-1]]], after[mass < mass[selected[-1]]]
    )

    family = np.isin(y, glm)
    weights = 1.0 / (len(labels) * np.bincount(y)[y])
    print("One-reader test", len(selected), "pairs. Offset", round(amount, 5))
    for name, score in [("original", before), ("adjusted", after)]:
        pred = score.argmax(1)
        margin = logsumexp(score[:, glm], axis=1) - logsumexp(score[:, other], axis=1)
        loss = np.logaddexp(0, margin * (1 - 2 * family)).mean()
        print(
            name,
            "GLM picks",
            np.isin(pred, glm).sum(),
            "family log loss",
            round(loss, 5),
            "balanced accuracy",
            round(float(weights @ (pred == y)), 5),
        )
    a, b = before.argmax(1), after.argmax(1)
    assert not np.any(np.isin(b[a != b], glm))
    diff = (b == y).astype(int) - (a == y)
    print(
        "changed",
        (a != b).sum(),
        "won",
        (diff > 0).sum(),
        "lost",
        (diff < 0).sum(),
        "net by fold",
        [int(diff[fold == i].sum()) for i in range(5)],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ["competition", "pb115", "int4", "traces"]:
        parser.add_argument("--" + name, type=Path)
    parser.add_argument(
        "--family-only", action="store_true",
        help="Test the shared GLM offset using Qwen and the INT4 folds",
    )
    args = parser.parse_args()
    competition = folder(args.competition, "competitions", "", "name-that-llm")
    pb = folder(args.pb115, "datasets", "lumibee", "ntl-prefixb-full-115")
    data = folder(args.int4, "datasets", "siddhantrajhans", "name-that-llm-pipeline-code")
    traces = folder(
        args.traces,
        "datasets",
        "teddybrown414",
        "glm53-user-prefix-likelihood-ntl-train",
        required=False,
    )
    train = pd.read_csv(competition / "train.csv", dtype={"id": str})
    labels, y = np.unique(train.model, return_inverse=True)
    group, fold = grouped_folds(train.prompt_id)
    print(f"{len(train)} passages   {len(np.unique(group))} distinct prompts   {len(labels)} labels")
    spec = json.loads((pb / "spec.json").read_text())
    cols = spec["features_54"] + spec["features_61"]
    frame = pd.read_parquet(data / FEATURES).set_index("id")
    if not frame.index.is_unique or set(frame.index) != set(train.id):
        raise ValueError("Expected one feature row per training example")
    X = frame.loc[train.id, cols].to_numpy(float)
    logits = cross_fit("INT4 + Flash", X, X, y, fold, len(labels))
    loss = describe("INT4 + Flash", logits, y, labels.tolist(), fold)
    if args.family_only:
        check_family(data, train, logits, y, labels.tolist(), fold)
        return
    if traces is None:
        print("Add --traces with the public token archive to run the IQ3 comparison.")
        return
    X0, X160 = reference(pb, traces, train, spec)
    logits0 = cross_fit("IQ3 + Flash", X0, X160, y, fold, len(labels))
    loss0 = describe("IQ3 + Flash", logits0, y, labels.tolist(), fold)
    paired_interval(loss, loss0, group)


if __name__ == "__main__":
    with threadpool_limits(limits=1, user_api="blas"):
        main()