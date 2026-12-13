"""v21-H24 ATLAS 8B 몫 곡선(측정, 판정 아님; design 4c3075c). judge_atlas.py와 같은 fuse.
  inner : 원래 top-k 행 중 낮은 확신 q % 까지만 점수 있다고 칠 때 Δ(merged 점수)
  wide  : 가족별 모든 행을 낮은 확신 순으로 q % (of 2,699)까지(merged + pcw rest 점수)"""
import json, sys
from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
sys.path.insert(0, str(Path(__file__).resolve().parent))
import atlas_base as AB  # noqa: E402
b = AB.base(); y, fold, G, BQ, wba, J = b['y'], b['fold'], b['G'], b['BQ'], b['wba'], b['J']
OUT = AB.OUT; N = len(y); mode = sys.argv[1]
srt = np.sort(BQ, 1); conf = srt[:, -1] - srt[:, -2]
R0 = {f: np.load(OUT / f'rows_{f}.npy') for f in AB.TOPK}; S0 = {f: np.load(OUT / f'merged/{f}.npy') for f in AB.TOPK}
if mode == 'wide':
    for f in AB.TOPK:
        rr = np.load(OUT / f'rows_{f}_rest.npy'); sr = np.load(OUT / f'pcw/{f}_rest.npy')
        allr = np.concatenate([R0[f], rr]); alls = np.concatenate([S0[f], sr]); o = np.argsort(conf[allr], kind='stable')
        R0[f], S0[f] = allr[o], alls[o]
GRID = np.round(np.arange(0, 2.01, 0.1), 2)


def fuse(base, fam):
    cols = AB.FAMC[fam]; r = rows[fam]; X = S[fam].astype(np.float64)
    ok = np.isfinite(X).all(1); r, X = r[ok], X[ok] - X[ok].mean(1, keepdims=True)
    F = np.full((len(y), X.shape[1]), np.nan); F[r] = X; sel = np.zeros(len(y), bool); sel[r] = True
    isf = np.isin(y, cols); out = base.copy(); ws = []
    def fit(m):
        sc = StandardScaler().fit(F[m]); lr = LogisticRegression(C=1.0, max_iter=3000).fit(sc.transform(F[m]), [cols.index(v) for v in y[m]])
        def pr(mm):
            q = np.full((int(mm.sum()), len(cols)), 1e-9); q[:, lr.classes_] = lr.predict_proba(sc.transform(F[mm])); return np.log(np.clip(q, 1e-9, 1))
        return pr
    def add(lp):
        return lp - lp.mean(1, keepdims=True)
    for k in range(5):
        tr_k = (fold != k); te = sel & (fold == k)
        # 안쪽 OOF로 w 고르기
        inner = np.full((len(y), len(cols)), np.nan)
        for j in range(5):
            if j == k: continue
            m = tr_k & (fold != j) & sel & isf; a = sel & (fold == j)
            if a.any(): inner[a] = add(fit(m)(a))
        a = sel & tr_k
        def ba_w(w):
            t = base.copy(); t[np.ix_(np.flatnonzero(a), cols)] += w * inner[a]; return wba(y[tr_k], t[tr_k].argmax(1))
        w = max(GRID, key=lambda w: (ba_w(w), -w)); ws.append(float(w))
        if te.any():
            out[np.ix_(np.flatnonzero(te), cols)] += w * add(fit(tr_k & sel & isf)(te))
    return out, ws, int(sel.sum()), int((~ok).sum())



res = []
QS = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
for q in QS:
    rows, S = {}, {}
    for f in AB.TOPK:
        k = int(np.ceil(q * (len(R0[f]) if mode == 'inner' else N))); k = min(k, len(R0[f]))
        rows[f], S[f] = R0[f][:k], S0[f][:k]
    globals().update(rows=rows, S=S)
    o1, _, _, _ = fuse(BQ, 'gpt'); o2, w2, _, _ = fuse(o1, 'claude')
    r = J.paired(y, BQ.argmax(1), o2.argmax(1), G, np.random.RandomState(0))
    nr = {f: int(np.isfinite(S[f]).all(1).sum()) for f in S}
    line = dict(q=q, rows=nr, passes=5 * sum(nr.values()), delta=r['delta'], ci95=r['ci95'], two_sd=r['two_sd'], fix=r['fix'], brk=r['brk'])
    res.append(line); print(f"{mode} q {q:.1f} rows GPT {nr['gpt']} Claude {nr['claude']} ({line['passes']} 통과) Δ {r['delta']:+.4f} [{r['ci95'][0]:+.4f}, {r['ci95'][1]:+.4f}] 2SD {r['two_sd']:.4f} 고침 {r['fix']} / 망침 {r['brk']}", flush=True)
(OUT / f'curve_{mode}.json').write_text(json.dumps(res, indent=1, default=str))
