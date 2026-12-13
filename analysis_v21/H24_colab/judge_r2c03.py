"""v21-H24 카드 R2C-03 판정(결과 전 커밋). 바탕 = B + q38r4 + ATLAS(GPT · Claude 원래 점수; judge_atlas.py PASS 판 다시 셈) BA 0.7398.
주: 새 Claude 점수(H46으로 이어 학습한 source 0 ~ 4)를 같은 1,121 Claude 행에서 같은 fuse로 바탕 위에 한 번 더 더함.
참고: 바꿔 끼우기(B + q38r4 → GPT → 새 Claude) vs 바탕.
PASS = Δ ≥ max(+0.006, 2 SD) ∧ 95 % 아래 > 0 ∧ Claude 고침 > 1.5 × 망침. 묶음 0 < Δ, FAIL Δ ≤ 0, 점수 빈 행 있으면 미결.
  .venv/bin/python -I -W ignore analysis_v21/H24_colab/judge_r2c03.py <claude_new.npy>"""
import json, sys
from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
sys.path.insert(0, str(Path(__file__).resolve().parent))
import atlas_base as AB  # noqa: E402
b = AB.base(); y, fold, G, BQ, wba, J = b['y'], b['fold'], b['G'], b['BQ'], b['wba'], b['J']
OUT = AB.OUT; M = OUT / 'merged'
S = {'gpt': np.load(M / 'gpt.npy'), 'claude': np.load(M / 'claude.npy'), 'claude2': np.load(sys.argv[1])}
rows = {f: np.load(OUT / f'rows_{f}.npy') for f in ('gpt', 'claude')}; rows['claude2'] = rows['claude']
AB.FAMC['claude2'] = AB.FAMC['claude']
GRID = np.round(np.arange(0, 2.01, 0.1), 2)


def fuse(base, fam):
    cols = AB.FAMC[fam]; r = rows[fam]; X = S[fam].astype(np.float64)
    ok = np.isfinite(X).all(1); r, X = r[ok], X[ok] - X[ok].mean(1, keepdims=True)
    F = np.full((len(y), X.shape[1]), np.nan); F[r] = X; sel = np.zeros(len(y), bool); sel[r] = True
    isf = np.isin(y, cols); out = base.copy(); ws = []
    def fit(m):
        sc = StandardScaler().fit(F[m]); lr = LogisticRegression(C=1.0, max_iter=3000).fit(sc.transform(F[m]), [cols.index(v) for v in y[m]])
        return lambda mm: np.log(np.clip(lr.predict_proba(sc.transform(F[mm])), 1e-9, 1))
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




o1, _, _, _ = fuse(BQ, 'gpt'); base, _, _, _ = fuse(o1, 'claude')
miss = int((~np.isfinite(S['claude2']).all(1)).sum())
o3, w3, n3, _ = fuse(base, 'claude2')
alt, walt, _, _ = fuse(o1, 'claude2')
cl = np.isin(y, AB.FAMC['claude']); out = {}
for tag, new in (('main', o3), ('swap', alt)):
    r = J.paired(y, base.argmax(1), new.argmax(1), G, np.random.RandomState(0)); p0, p1 = base.argmax(1), new.argmax(1)
    cf = int(((p1 == y) & (p0 != y) & cl).sum()); cb = int(((p1 != y) & (p0 == y) & cl).sum())
    out[tag] = dict(r=r, cfix=cf, cbrk=cb, ba=round(wba(y, p1), 4))
r = out['main']['r']; cf, cb = out['main']['cfix'], out['main']['cbrk']
ok = r['delta'] >= max(0.006, r['two_sd']) and r['ci95'][0] > 0 and cf > 1.5 * cb
v = f'미결(점수 없는 행 {miss})' if miss else ('PASS' if ok else ('FAIL' if r['delta'] <= 0 else '묶음'))
res = dict(base_ba=round(wba(y, base.argmax(1)), 4), main=out['main'], swap=out['swap'], w_main=w3, w_swap=walt, verdict=v)
print(json.dumps(res, default=str))
rs_ = out['swap']['r']
print(f"판정 입력 R2C-03 ATLAS Claude 이어 학습: {v} — Δ {r['delta']:+.4f} [{r['ci95'][0]:+.4f}, {r['ci95'][1]:+.4f}] (2 SD {r['two_sd']:.4f}), 고침 {r['fix']} / 망침 {r['brk']}; Claude 고침 {cf} / 망침 {cb}; w {w3}; 바탕 {res['base_ba']} → {out['main']['ba']} | 참고 바꿔 끼우기 Δ {rs_['delta']:+.4f} [{rs_['ci95'][0]:+.4f}, {rs_['ci95'][1]:+.4f}] Claude {out['swap']['cfix']} / {out['swap']['cbrk']}")
(OUT / 'judge_r2c03.json').write_text(json.dumps(res, indent=1, default=str))
