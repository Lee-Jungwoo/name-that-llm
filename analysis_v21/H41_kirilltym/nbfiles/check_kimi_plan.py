"""Optional CPU exercise using out-of-fold Qwen3.8-27B predictions on training prompts.

Run this file with the adjacent kimi_plan.py and the two public inputs already
attached to the notebook. No test labels, language models or accelerators are used.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from kimi_plan import GLM_POSITIONS_FOR_KIMI, kimi_margin, shared_priority


def resolve(given, relative, name):
    if given:
        return given
    root = Path("/kaggle/input")
    return next(d for d in [root / relative / name, root / name] if d.is_dir())


def select_by_cost(order, cost, budget):
    return order[np.cumsum(cost[order]) <= budget]


def compare(frame, lp, labels, positions, limit, share, soften=False):
    """Which rows get a likelihood under each policy, before any new prediction?"""
    glm = [labels.index("glm-5.3"), labels.index("glm-5.3-flash")]
    rank, gap = kimi_margin(lp, labels)
    top_glm = np.isin(lp.argmax(1), glm)
    close = (rank <= 3) & (gap < 2.0) & ~top_glm
    mass = np.exp(lp[:, glm]).sum(1)
    order = np.argsort(-mass, kind="stable")
    if soften:
        order = shared_priority(lp, labels, order)
    order = order[: int(0.40 * len(lp))]
    main = select_by_cost(order, positions, limit - share)
    side = np.zeros(0, dtype=int)
    if share:
        pending = rank <= 3
        pending[main] = False
        extra = np.flatnonzero(pending)
        extra = extra[np.argsort(gap[extra], kind="stable")]
        side = select_by_cost(extra, positions, share)
        # If the reserved space did not fill, restore primary rows first.
        main = select_by_cost(order, positions, limit - positions[side].sum())
        side = side[~np.isin(side, main)]
    used = np.r_[main, side]
    assert len(np.unique(used)) == len(used) and positions[used].sum() <= limit
    # Labels are used for reporting only, after the queue has been selected.
    actual = frame.model.isin(("glm-5.3", "glm-5.3-flash")).to_numpy()
    return dict(
        primary=len(main),
        extra=len(side),
        positions=int(positions[used].sum()),
        covered=int(close[used].sum()),
        close=int(close.sum()),
        glm=int(actual[main].sum()),
        actual_glm=int(actual.sum()),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--competition", type=Path)
    ap.add_argument("--features", type=Path)
    a = ap.parse_args()
    comp = resolve(a.competition, "competitions", "name-that-llm")
    src = resolve(a.features, "datasets/siddhantrajhans", "name-that-llm-pipeline-code")
    train = pd.read_csv(comp / "train.csv", dtype={"id": str})
    with np.load(src / "oof__q38r4__oof.npz", allow_pickle=False) as raw:
        labels = raw["labels"].tolist()
        scores = pd.DataFrame(raw["lp"].astype(float), index=raw["ids"])
    token_counts = pd.read_parquet(
        src / "pb_train_int4_d9.parquet", columns=["id", "glm53:n_tok"]
    ).set_index("id")
    assert train.id.is_unique and scores.index.is_unique and token_counts.index.is_unique
    assert set(train.id) == set(scores.index) == set(token_counts.index)
    assert sorted(train.model.unique()) == sorted(labels) and len(labels) == 18
    lp = scores.loc[train.id].to_numpy()
    assert np.isfinite(lp).all() and np.allclose(np.exp(lp).sum(1), 1.0)
    positions = 1 + token_counts.loc[train.id, "glm53:n_tok"].to_numpy(dtype=int)
    assert positions.min() >= 18 and positions.max() <= 513
    # Scale both fixed budgets by the same factor because train has fewer passages.
    limit = int(184_000 * len(train) / 4_000)
    reserve = int(GLM_POSITIONS_FOR_KIMI * len(train) / 4_000)
    print("Rows", len(train), "prompts", train.prompt_id.nunique(), "position cap", limit)
    for name, share, soften in [
        ("GLM only", 0, False),
        ("Reserve", reserve, False),
        ("Reorder", reserve, True),
    ]:
        r = compare(train, lp, labels, positions, limit, share, soften)
        print(
            f"{name:9}  {r['positions']:,} positions  {r['primary']} paired GLM rows  "
            f"{r['extra']} extra references  close Kimi coverage {r['covered']}/{r['close']}  "
            f"GLM labels in primary {r['glm']}/{r['actual_glm']}"
        )
    print(
        "This exercise measures availability of a comparison. It does not run Kimi or predict its accuracy."
    )


if __name__ == "__main__":
    main()