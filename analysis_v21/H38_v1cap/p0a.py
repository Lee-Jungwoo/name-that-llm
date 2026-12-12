"""v21-H38 P0a (design 244e218, 결과 전). 
  python p0a.py check            # ① teddy 160 vs lumibee 열별 상관
  python p0a.py arm <name>       # ② 팔 OOF ll 계산 → logs/ll_<name>.npy  (t160, t384, lum160, shuf384)
  python p0a.py judge            # ② 판정
"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'analysis_v20/H20_sibclm')); sys.path.append(str(ROOT / 'out/v21/H29/kmods'))
from judge_h20 import load_base, paired, LABELS  # noqa
from threadpoolctl import threadpool_limits
import v1_stage as vs  # noqa  (kirilltym 판: predict_pb115 = A fit_and_predict_pb115 머리와 같은 초매개변수)
from paired_reader import paired_matrix  # noqa
TED = ROOT / 'out/v21/H29/ext/teddy'; PB = ROOT / 'out/v20/H5/pb115_public'; OUT = ROOT / 'analysis_v21/H38_v1cap/logs'
LL = json.load(open(ROOT / 'out/v20/H5/payload/ll_model.json')); W, HREF = LL['W'], LL['entropy_ref']; PFX = 30
SPEC = json.loads((PB / 'spec.json').read_text()); COLS = SPEC['features_54'] + SPEC['features_61']


def traces(cap, ids):
    out = []
    for name in ('glm53flash', 'glm53'):
        f = np.load(TED / f'{name}_prefix_scores.npz'); assert np.array_equal(f['ids'].astype(str), ids)
        v, o = f['scores'], f['offsets']; out.append([v[a:min(a + cap, b)] for a, b in zip(o, o[1:])])
    return out


def X_teddy(cap, tr):
    fl, g = traces(cap, tr.id.astype(str).values); return paired_matrix(fl, g, tr.text.values, SPEC)


def X_lumibee(tr):
    ids = tr.id.astype(str).values
    fr = {t: pd.read_csv(PB / f'{t}_features.csv', dtype={'id': str}).set_index('id') for t in ('flash', 'glm53')}
    x54 = vs.build_54_matrix(fr, ids, SPEC['features_54'], SPEC['diff_features'])
    x61 = pd.read_parquet(PB / 'paired_token_features.parquet').loc[ids, SPEC['features_61']].to_numpy(float)
    return np.column_stack((x54, x61))


def corr_cols(A, B):
    r = []
    for j in range(A.shape[1]):
        a, b = A[:, j], B[:, j]
        if a.std() == 0 or b.std() == 0: r.append(1.0 if np.allclose(a, b) else 0.0)
        else: r.append(float(np.corrcoef(a, b)[0, 1]))
    return np.array(r)


def check():
    tr, *_ = load_base(); T = X_teddy(160, tr); L = X_lumibee(tr); r = corr_cols(T, L)
    bad = [(COLS[j], round(r[j], 4)) for j in np.argsort(r) if r[j] < 0.98]
    f160 = pd.read_csv(TED / 'features_160.csv', dtype={'id': str}).set_index('id').loc[tr.id.astype(str).values]
    fr = {t: pd.read_csv(PB / f'{t}_features.csv', dtype={'id': str}).set_index('id').loc[tr.id.astype(str).values] for t in ('flash', 'glm53')}
    r2 = [float(np.corrcoef(f160[f'{t}:{c}'], fr[t][c])[0, 1]) if f160[f'{t}:{c}'].std() > 0 else 1.0 for t in ('flash', 'glm53') for c in fr[t].columns if f'{t}:{c}' in f160]
    res = dict(n_cols=len(COLS), min_corr=round(float(r.min()), 5), median_corr=round(float(np.median(r)), 5), n_below_098=len(bad), below=bad[:40],
               csv160_vs_lumibee_min=round(min(r2), 5), csv160_vs_lumibee_n=len(r2), max_abs_diff_54=float(np.abs(T[:, :54] - L[:, :54]).max()),
               pass_=bool(r.min() >= 0.98))
    json.dump(res, open(OUT / 'p0a_check.json', 'w'), indent=1); print(json.dumps(res, indent=1))


def arm(name):
    tr, logA, y, fold = load_base(); n = len(y)
    if name == 't160': Xf = Xr = X_teddy(160, tr)
    elif name == 't384': Xf = Xr = X_teddy(384, tr)
    elif name == 'shuf384': Xf = Xr = X_teddy(384, tr)[np.random.RandomState(1).permutation(n)]
    elif name == 'lum160': Xf, Xr = X_lumibee(tr), X_teddy(160, tr)
    ll = np.full((n, 18), np.nan)
    for k in range(5):
        h = fold == k; ll[h] = vs.predict_pb115(Xf[~h], y[~h], Xr[h], 18); print(name, 'fold', k, flush=True)
    np.save(OUT / f'll_{name}.npy', ll)


def update(logA, ll, rows, n):
    frac = np.arange(len(rows)) / n; ramp = np.clip((frac - 0.30) / 0.10, 0, 1); s = ll[rows]
    d, info = vs.compute_hybrid_delta(logA, s, LABELS, W, HREF, hybrid_alpha=0.55, marg_w=1.2, marg_href=0.90)
    d = d + 0.10 * ramp[:, None] * (info['w3'] * vs.marginal_logodds(s, LABELS) - info['w18'] * s)
    z = logA.copy(); z[rows] += d; return z.argmax(1)


def judge():
    tr, logA, y, fold = load_base(); n = len(y); grp = tr.prompt_id.values; rs = np.random.RandomState(0)
    L = np.diff(np.load(TED / 'glm53_prefix_scores.npz')['offsets'])
    g = [LABELS.index('glm-5.3'), LABELS.index('glm-5.3-flash')]; order = np.argsort(-np.exp(logA)[:, g].sum(1), kind='stable')
    n40 = int(round(0.40 * n)); budget = (np.minimum(L, 160) + PFX)[order[:n40]].sum()
    m384 = int(np.searchsorted(np.cumsum((np.minimum(L, 384) + PFX)[order]), budget, side='right'))
    ll = {k: np.load(OUT / f'll_{k}.npy') for k in ('t160', 't384', 'shuf384', 'lum160')}
    base = logA.argmax(1); p = {'t160': update(logA, ll['t160'], order[:n40], n), 't384': update(logA, ll['t384'], order[:m384], n),
                                'lum160': update(logA, ll['lum160'], order[:n40], n), 'shuf384': update(logA, ll['shuf384'], order[:m384], n)}
    rec = lambda q: [round(float((q[y == c] == c).mean()), 4) for c in g]
    res = dict(cover384=round(m384 / n, 4), glm_recall={k: rec(v) for k, v in p.items()},
               vs_base={k: paired(y, base, v, grp, rs) for k, v in p.items()},
               MAIN_t384_vs_t160=paired(y, p['t160'], p['t384'], grp, rs), ref_t384_vs_lum160=paired(y, p['lum160'], p['t384'], grp, rs))
    n25 = int(round(0.247 * n)); b25 = (np.minimum(L, 160) + PFX)[order[:n25]].sum()
    m25 = int(np.searchsorted(np.cumsum((np.minimum(L, 384) + PFX)[order]), b25, side='right'))
    q160, q384, ql = update(logA, ll['t160'], order[:n25], n), update(logA, ll['t384'], order[:m25], n), update(logA, ll['lum160'], order[:n25], n)
    res['ref_cover0247'] = dict(cover384=round(m25 / n, 4), t384_vs_t160=paired(y, q160, q384, grp, rs), t384_vs_lum160=paired(y, ql, q384, grp, rs))
    m = res['MAIN_t384_vs_t160']
    res['pass_'] = bool(m['delta'] >= m['two_sd'] and m['ci95'][0] > 0 and m['fix'] > 1.3 * m['brk'] and res['vs_base']['shuf384']['delta'] <= 0)
    json.dump(res, open(OUT / 'p0a_judge.json', 'w'), indent=1); print(json.dumps({k: v for k, v in res.items() if k != 'vs_base'}, indent=1)); print('shuf', res['vs_base']['shuf384'])


if __name__ == '__main__':
    with threadpool_limits(limits=1, user_api='blas'):
        {'check': check, 'arm': lambda: arm(sys.argv[2]), 'judge': judge}[sys.argv[1]]()
