"""Optional CPU check. Replay the two-reader comparison on training predictions.

Only the tokenizer, official training file, two public score tables and the
ATLAS label order are needed. No GPU, model parameters or test passages.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from atlas_rules import WEIGHT, compare, fit_pairs, read_train, request
from tokenizers import Tokenizer


def use_folder(value, relative):
    if value:
        return value
    root = Path("/kaggle/input")
    locations = (root / relative, root / Path(relative).name)
    return next(p for p in locations if p.is_dir())


def read_qwen(source, train, labels):
    with np.load(source / "oof__q38r4__oof.npz", allow_pickle=False) as obj:
        ids, names, scores = obj["ids"].tolist(), obj["labels"].tolist(), obj["lp"]
    if (
        set(ids) != set(train.id)
        or len(set(ids)) != len(ids)
        or set(names) != set(labels)
    ):
        raise ValueError("Qwen IDs or labels do not match")
    index = {item: i for i, item in enumerate(ids)}
    logits = scores[[index[i] for i in train.id]][
        :, [names.index(label) for label in labels]
    ].astype(float)
    if not np.isfinite(logits).all() or not np.allclose(np.exp(logits).sum(1), 1.0):
        raise ValueError("Expected normalized Qwen predictions")
    return logits


def sensitivity(gap, vote, pairs, valid, has_winner, has_runner, counts, base):
    """Each step reruns only the decision rule, keeping both readers fixed."""
    for step in range(101):
        weight = step / 100
        margin = gap - weight * vote
        change = margin < 0
        gained = change & has_runner
        lost = change & has_winner
        # A gain or loss changes recall of the *true* author by 1 / its count.
        per_class_gain = np.sum(1 / counts[pairs[gained, 1]])
        per_class_loss = np.sum(1 / counts[pairs[lost, 0]])
        ba = base + (per_class_gain - per_class_loss) / len(counts)
        nll = np.logaddexp(0.0, np.where(has_winner, -margin, margin))[valid]
        yield {
            "weight": f"{weight:.2f}",
            "changed": int(change.sum()),
            "corrected": int(gained.sum()),
            "lost": int(lost.sum()),
            "still_wrong": int((change & ~valid).sum()),
            "net": int(gained.sum() - lost.sum()),
            "balanced_accuracy": f"{ba:.7f}",
            "pair_log_loss": f"{nll.mean():.7f}",
        }


def replay(train, labels, qwen, ll, answers, lengths, keep_kimi, curve=None):
    """Each pair's two means and pooled variance come from other prompts."""
    n = len(train)
    old = qwen.argmax(1)
    rows, pairs, gap = request(train, qwen, old, np.zeros(n, bool), labels, keep_kimi)
    groups, prompt = np.unique(train.prompt_id, return_inverse=True)
    fold = (np.argsort(np.random.RandomState(0).permutation(len(groups))) % 5)[prompt]
    d = np.full(len(rows), np.nan)
    for j in range(5):
        fit = fold != j
        pos = fold[rows] == j
        ix = rows[pos]
        if np.intersect1d(prompt[fit], prompt[ix]).size:
            raise ValueError("Prompt overlap in calibration")
        params = fit_pairs(ll[fit], answers[fit], lengths[fit])
        d[pos] = compare(params, pairs[pos], lengths[ix], ll[ix[:, None], pairs[pos]])
    if not np.isfinite(d).all():
        raise ValueError("Missing calibrated pairs")
    adjusted = gap - WEIGHT * d
    new = old.copy()
    new[rows[adjusted < 0]] = pairs[adjusted < 0, 1]
    target = answers[rows]
    has_winner = target == pairs[:, 0]
    has_runner = target == pairs[:, 1]
    valid = has_winner | has_runner

    def loss(margin):
        return np.logaddexp(0.0, np.where(has_winner, -margin, margin))[valid].mean()

    changed = adjusted < 0
    print("Original winner correct", int(has_winner.sum()))
    print("Runner-up correct", int(has_runner.sum()))
    print("Neither label correct", int((~valid).sum()))
    print("Changed but neither correct", int((changed & ~valid).sum()))
    # Keep the number of replacements fixed. Flip only the closest baseline calls.
    same_count = np.argsort(gap, kind="stable")[: changed.sum()]
    print(
        "Net from switching the smallest gaps",
        int(has_runner[same_count].sum() - has_winner[same_count].sum()),
    )
    print("Margin     read  changed  gained  lost")
    for lower, upper in ((0, 0.25), (0.25, 0.5), (0.5, 1.0), (1.0, 1.75)):
        eligible = (gap >= lower) & (gap < upper)
        take = eligible & changed
        print(
            f"{lower:4.2f}-{upper:4.2f} {eligible.sum():5} {take.sum():8} {(take & has_runner).sum():7} {(take & has_winner).sum():5}"
        )
    for description, subset in [("Correction", has_runner), ("Mistake", has_winner)]:
        cases = np.flatnonzero(changed & subset)
        if not len(cases):
            continue
        k = cases[len(cases) // 2]
        i = rows[k]
        print(
            description,
            train.id.iloc[i],
            labels[old[i]],
            "to",
            labels[new[i]],
            "gap",
            round(float(gap[k]), 4),
            "weighted vote",
            round(float(WEIGHT * d[k]), 4),
        )

    print("Read", len(rows), "pairs, with the true label present in", int(valid.sum()))
    print("Conditional log loss", round(loss(gap), 5), "to", round(loss(adjusted), 5))
    print(
        "Changed",
        (old != new).sum(),
        "corrected",
        ((new == answers) & (old != new)).sum(),
        "lost",
        ((old == answers) & (old != new)).sum(),
    )
    print(
        "Correct choices gained per fold",
        [
            int(
                np.sum((new == answers) & (fold == j))
                - np.sum((old == answers) & (fold == j))
            )
            for j in range(5)
        ],
    )

    def ba(p):
        return np.mean(
            np.bincount(answers, weights=(p == answers)) / np.bincount(answers)
        )

    if curve:
        import csv

        changes = list(
            sensitivity(
                gap,
                d,
                pairs,
                valid,
                has_winner,
                has_runner,
                np.bincount(answers),
                ba(old),
            )
        )
        if (
            abs(float(changes[round(100 * WEIGHT)]["balanced_accuracy"]) - ba(new))
            > 1e-6
        ):
            raise ValueError("Sensitivity and full predictions disagree")
        with curve.open("x", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=list(changes[0]))
            writer.writeheader()
            writer.writerows(changes)
        print("Saved 101 settings with fixed training predictions to", curve)

    print("Balanced accuracy")
    for name, p in [
        ("ATLAS alone", ll.argmax(1)),
        ("Qwen alone", old),
        ("Qwen with a second opinion", new),
    ]:
        print(f"{name:<28} {ba(p):.5f}")
    # Prompt resampling recomputes each class denominator, including a missing training row.
    rng = np.random.default_rng(315)
    change = (new == answers).astype(int) - (old == answers).astype(int)
    boot = rng.multinomial(
        len(groups), np.full(len(groups), 1.0 / len(groups)), size=10000
    )
    totals = np.zeros((len(groups), len(labels)), dtype=float)
    increments = np.zeros_like(totals)
    np.add.at(totals, (prompt, answers), 1)
    np.add.at(increments, (prompt, answers), change)
    delta = ((boot @ increments) / np.maximum(boot @ totals, 1)).mean(1)
    print(
        "Prompt bootstrap 95% interval for change",
        np.quantile(delta, [0.025, 0.975]).round(5),
    )
    return new


def main():
    ap = argparse.ArgumentParser()
    for name in ("competition", "features", "atlas", "base"):
        ap.add_argument("--" + name, type=Path)
    ap.add_argument("--keep-kimi", action="store_true")
    ap.add_argument(
        "--curve",
        type=Path,
        help="New CSV file for 101 weights in [0, 1]. Existing files are kept.",
    )
    args = ap.parse_args()
    comp = use_folder(args.competition, "competitions/name-that-llm")
    features = use_folder(
        args.features, "datasets/siddhantrajhans/name-that-llm-pipeline-code"
    )
    atlas = use_folder(args.atlas, "datasets/harshitakumari256/ntl-atlas-bundle")
    base = args.base
    if not base:
        base = next(
            p.parent
            for p in Path("/kaggle/input").rglob("tokenizer.json")
            if "/qwen-3/transformers/4b-base/1/" in str(p).lower()
        )
    cfg = json.loads((atlas / "atlas_config.json").read_text())
    labels = sorted(cfg["labels"])
    train, ll, answers = read_train(
        comp / "train.csv", atlas / "oof_all.parquet", labels, cfg["labels"]
    )
    qwen = read_qwen(features, train, labels)
    tokenizer = Tokenizer.from_file(str(base / "tokenizer.json"))
    tokens = tokenizer.encode_batch(train.text.tolist(), add_special_tokens=False)
    lengths = np.array([min(len(t.ids) + 1, cfg["max_len"]) for t in tokens])
    replay(train, labels, qwen, ll, answers, lengths, args.keep_kimi, args.curve)
    print("The inference ensemble and its test-set score are separate from this check.")


if __name__ == "__main__":
    main()
