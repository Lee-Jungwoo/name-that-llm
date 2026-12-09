"""v20-T: candidate 5-fold prompt-grouped splits ("seed 0") that the public Run 6A-closest author may have used.

The adapter never saw its fold 0 (540 passages, 30 prompts). K0 scores 4 rows per prompt and picks the candidate whose fold 0
has a much higher loss than its other folds. Output: ids, prompt_id, one fold column per candidate (no passage text).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, KFold, StratifiedGroupKFold

ROOT = Path(__file__).resolve().parents[2]
tr = pd.read_csv(ROOT / "data/name-that-llm/train.csv", usecols=["id", "prompt_id", "model"])
out = tr[["id", "prompt_id"]].copy()
g, y = tr.prompt_id.values, tr.model.values


def from_split(split):
    f = np.full(len(tr), -1)
    for k, (_, te) in enumerate(split):
        f[te] = k
    assert (f >= 0).all()
    return f


def from_prompt_perm(prompts):
    m = {p: i * 5 // len(prompts) for i, p in enumerate(prompts)}   # 5 equal chunks of the permuted prompt list
    return tr.prompt_id.map(m).values


def from_prompt_kfold(prompts, **kw):
    m = {}
    for k, (_, te) in enumerate(KFold(5, **kw).split(prompts)):
        for i in te:
            m[prompts[i]] = k
    return tr.prompt_id.map(m).values


u_sorted = np.array(sorted(tr.prompt_id.unique()))
u_first = tr.prompt_id.drop_duplicates().values
cands = {
    "gkf_shuf0": from_split(GroupKFold(5, shuffle=True, random_state=0).split(tr, y, g)),
    "gkf_plain": from_split(GroupKFold(5).split(tr, y, g)),
    "sgkf_shuf0": from_split(StratifiedGroupKFold(5, shuffle=True, random_state=0).split(tr, y, g)),
    "sgkf_plain": from_split(StratifiedGroupKFold(5).split(tr, y, g)),
    "perm_rs0_sorted": from_prompt_perm(u_sorted[np.random.RandomState(0).permutation(len(u_sorted))]),
    "perm_rs0_first": from_prompt_perm(u_first[np.random.RandomState(0).permutation(len(u_first))]),
    "perm_rng0_sorted": from_prompt_perm(u_sorted[np.random.default_rng(0).permutation(len(u_sorted))]),
    "perm_rng0_first": from_prompt_perm(u_first[np.random.default_rng(0).permutation(len(u_first))]),
    "kf_shuf0_sorted": from_prompt_kfold(u_sorted, shuffle=True, random_state=0),
    "kf_shuf0_first": from_prompt_kfold(u_first, shuffle=True, random_state=0),
    "mod5_sorted": tr.prompt_id.map({p: i % 5 for i, p in enumerate(u_sorted)}).values,
}
keep = {}
for k, f in cands.items():
    n0, p0 = int((f == 0).sum()), tr.prompt_id[f == 0].nunique()
    sig = tuple(sorted(tr.prompt_id[f == 0].unique()))
    dup = [kk for kk, (s, _) in keep.items() if s == sig]
    print(f"{k:18s} fold0 rows {n0} prompts {p0} folds {np.bincount(f).tolist()}" + (f" (same fold0 as {dup[0]})" if dup else ""))
    if not dup:
        keep[k] = (sig, f)
for k, (_, f) in keep.items():
    out[k] = f
dst = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "out/v20/T/data/folds_cand.csv"
dst.parent.mkdir(parents=True, exist_ok=True)
out.to_csv(dst, index=False)
print("wrote", dst, out.shape, "candidates", list(keep))
