"""v21-H16 카드 2 대리(design 4장, 결과 전 f5ffe46): 묶음 되찾기 상한 — 참 prompt 묶음 vs A capped_agglo 묶음, 중심화 · Hungarian.
    nice -n 10 .venv/bin/python analysis_v21/H16_pcprep/grp_gap.py analysis_v21/H16_pcprep/out"""
import json, sys
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.feature_extraction.text import TfidfVectorizer
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'analysis_v21/H9_ideas2'))
from measure_h9 import load_base, paired  # noqa: E402
from e2_real import capped_agglo  # noqa: E402

LAM = 0.35


def center(Ls, G):
    out = Ls.copy()
    for g in np.unique(G):
        r = np.flatnonzero(G == g)
        if len(r) >= 2:
            out[r] = Ls[r] + LAM * (Ls[r] - Ls[r].mean(0))
    return out


def hung(Ls, G):
    pred = Ls.argmax(1).copy()
    for g in np.unique(G):
        r = np.flatnonzero(G == g)
        if len(r) >= 2:
            ri, ci = linear_sum_assignment(-Ls[r]); pred[r[ri]] = ci
    return pred


def main(out):
    tr, L, y, fold = load_base(); pid = np.unique(tr.prompt_id.astype(str).values, return_inverse=True)[1]
    texts = tr.text.fillna('').astype(str).values; res = {}
    for m in (2, 3, 6):
        acc = {k: [] for k in ('y', 'none', 'c_agg', 'c_true', 'h_agg', 'h_true', 'g')}; reps = []
        for r in range(5):
            rs = np.random.RandomState(200 + r)   # H9 e2_real과 같은 표본
            ix = np.concatenate([rs.choice(np.flatnonzero(pid == p), m, replace=False) for p in np.unique(pid)])
            v = TfidfVectorizer(sublinear_tf=True, stop_words='english', min_df=2, max_df=0.05)
            Xc = v.fit_transform(texts[ix]); Ga = capped_agglo((Xc @ Xc.T).toarray(), 18, 0.15); Gt = pid[ix]
            Ls = L[ix]
            row = dict(none=Ls.argmax(1), c_agg=center(Ls, Ga).argmax(1), c_true=center(Ls, Gt).argmax(1), h_agg=hung(Ls, Ga), h_true=hung(Ls, Gt))
            for k, v_ in row.items(): acc[k].append(v_)
            acc['y'].append(y[ix]); acc['g'].append(pid[ix] * 10 + r)
            reps.append({k: round(paired(y[ix], row[a], row[b], pid[ix], seed=r)['delta'], 4) for k, (a, b) in
                         dict(gap_center=('c_agg', 'c_true'), gap_hung=('h_agg', 'h_true'), center_agg=('none', 'c_agg')).items()})
        C = {k: np.concatenate(v_) for k, v_ in acc.items()}
        res[m] = dict(center_agg_vs_none=paired(C['y'], C['none'], C['c_agg'], C['g']),
                      center_true_vs_none=paired(C['y'], C['none'], C['c_true'], C['g']),
                      gap_center=paired(C['y'], C['c_agg'], C['c_true'], C['g']),
                      gap_hung=paired(C['y'], C['h_agg'], C['h_true'], C['g']), reps=reps)
        g = res[m]['gap_center']
        res[m]['card2'] = 'OPEN' if (g['delta'] >= 0.004 and g['ci95'][0] > 0) else ('CLOSE' if g['delta'] < 0.002 else 'LOW')
        print(m, json.dumps(res[m]), flush=True)
    Path(out).mkdir(parents=True, exist_ok=True); (Path(out) / 'grp_gap.json').write_text(json.dumps(res, indent=1))
    print('== H16 grp_gap m3 card2', res[3]['card2'])


if __name__ == '__main__':
    main(sys.argv[1])
