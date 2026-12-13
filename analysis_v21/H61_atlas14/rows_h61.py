"""v21-H61 rows (before any result): Cq base (R78, analysis_v21/H54_cqerr/cq_base.py) → train ids the P0 kernel scores.
  .venv/bin/python -I -W ignore analysis_v21/H61_atlas14/rows_h61.py   → analysis_v21/H61_atlas14/ids_h61.json
Order (design.md 3):
  ref  : the 16 ids of atl_ref16_14g.npz (gate), in the npz order
  gem  : Cq top-2 holds a Gemini label (author topk 2), lowest Cq confidence (1st − 2nd) first,
         then Cq top-3-but-not-top-2 Gemini rows (measurement ring, not in the judge), same order.
Only ids go into the notebook (no labels)."""
import json, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'analysis_v21/H54_cqerr'))
import cq_base  # noqa: E402

HERE = Path(__file__).resolve().parent
SIDD = ROOT / 'out/v21/H35/ext/sidd_code'


def main():
    c = cq_base.load(); Cq, ids, L, y = c['Cq'], c['ids'], c['LABELS'], c['y']
    gm = [i for i, l in enumerate(L) if l.startswith('gemini')]
    assert gm == [5, 6, 7, 8] and [L[i] for i in gm] == ['gemini-3.1-pro-preview', 'gemini-3.6-flash', 'gemini-3.7-flash', 'gemini-3.8-flash']
    s = np.sort(Cq, 1); conf = s[:, -1] - s[:, -2]; top = np.argsort(-Cq, 1)
    t2 = np.isin(top[:, :2], gm).any(1); t3 = np.isin(top[:, :3], gm).any(1) & ~t2
    r2 = np.flatnonzero(t2); r2 = r2[np.argsort(conf[r2], kind='stable')]
    r3 = np.flatnonzero(t3); r3 = r3[np.argsort(conf[r3], kind='stable')]
    ref = np.load(SIDD / 'atl_ref16_14g.npz')
    rid = [str(x) for x in ref['ids']]
    pos = {s_: i for i, s_ in enumerate(ids)}
    assert all(r in pos for r in rid) and [pos[r] for r in rid] == [int(x) for x in ref['rows']], 'ref rows ≠ train order'
    gem = [str(ids[i]) for i in np.r_[r2, r3]]
    meta = dict(n_ref=len(rid), n_top2=int(len(r2)), n_ring3=int(len(r3)),
                true_gem_in_top2=int(np.isin(y[r2], gm).sum()), true_gem_total=int(np.isin(y, gm).sum()))  # counts only, never sent
    (HERE / 'ids_h61.json').write_text(json.dumps(dict(ref=rid, gem=gem, meta=meta)))
    print(meta)


if __name__ == '__main__':
    main()
