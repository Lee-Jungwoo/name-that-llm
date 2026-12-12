"""v21-H29 K2 대리: E2 Hungarian vs kirilltym 정확 DP 주변확률(· MIX_FROM 10) — H9 e2_real 틀 그대로. design 덧붙임(결과 전)."""
import json, sys
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.special import softmax
from sklearn.feature_extraction.text import TfidfVectorizer
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'analysis_v21/H9_ideas2')); sys.path.append(str(ROOT / 'out/v21/H29/kmods'))
from measure_h9 import load_base, paired  # noqa
from e2_real import capped_agglo  # noqa
from prompt_dp import distinct_marginals  # noqa


def main():
    tr, L, y, fold = load_base(); pid = np.unique(tr.prompt_id.astype(str).values, return_inverse=True)[1]; texts = tr.text.fillna('').astype(str).values
    res = {}; pool = {k: [] for k in ('y', 'a', 'b', 'c', 'd', 'g')}
    import os
    for m in [int(x) for x in os.environ.get('K2_M', '3,6,18').split(',')]:
        acc = {k: [] for k in pool}; sizes_all = []
        for r in range(5):
            rs = np.random.RandomState(200 + r)
            ix = np.concatenate([rs.choice(np.flatnonzero(pid == p), min(m, int((pid == p).sum())), replace=False) for p in np.unique(pid)])
            v = TfidfVectorizer(sublinear_tf=True, stop_words='english', min_df=2, max_df=0.05)
            Xc = v.fit_transform(texts[ix]); G = capped_agglo((Xc @ Xc.T).toarray(), 18, 0.15)
            Ls = L[ix]; a = Ls.argmax(1); b = a.copy(); c = a.copy(); d = a.copy()
            for g in np.unique(G):
                rows = np.flatnonzero(G == g); sizes_all.append(len(rows))
                if len(rows) < 2: continue
                ri, ci = linear_sum_assignment(-Ls[rows]); b[rows[ri]] = ci
                mg = distinct_marginals(Ls[rows]); c[rows] = mg.argmax(1)
                d[rows] = (0.5 * mg + 0.5 * softmax(Ls[rows], 1)).argmax(1) if len(rows) >= 10 else mg.argmax(1)
            for k, val in (('y', y[ix]), ('a', a), ('b', b), ('c', c), ('d', d), ('g', pid[ix] * 10 + r)):
                acc[k].append(val)
        cat = {k: np.concatenate(v) for k, v in acc.items()}
        res[m] = dict(size_hist=np.bincount(sizes_all).tolist(), b_vs_a=paired(cat['y'], cat['a'], cat['b'], cat['g']), c_vs_a=paired(cat['y'], cat['a'], cat['c'], cat['g']),
                      c_vs_b=paired(cat['y'], cat['b'], cat['c'], cat['g']), d_vs_b=paired(cat['y'], cat['b'], cat['d'], cat['g']))
        print(m, json.dumps(res[m]), flush=True)
        if m in (3, 6):
            for k in pool: pool[k].append(cat[k])
    P = {k: np.concatenate(v) for k, v in pool.items()}
    res['MAIN_m3m6'] = dict(c_vs_b=paired(P['y'], P['b'], P['c'], P['g']), d_vs_b=paired(P['y'], P['b'], P['d'], P['g']), c_vs_a=paired(P['y'], P['a'], P['c'], P['g']))
    for k in ('c_vs_b', 'd_vs_b'):
        r = res['MAIN_m3m6'][k]; r['pass'] = bool(r['delta'] >= r['two_sd'] and r['ci95'][0] > 0 and r['fix'] > 1.3 * r['brk'])
    print('MAIN', json.dumps(res['MAIN_m3m6']), flush=True)
    (ROOT / 'analysis_v21/H29_pubdiff/logs/proxy_k2_dp.json').write_text(json.dumps(res, indent=1, default=int))


if __name__ == '__main__':
    main()
