"""v21-H24 ATLAS 8B GLM · Kimi · Qwen source(9, 10, 16, 17) P0 (결과 전 커밋). 바탕 = B + q38r4 + ATLAS(GPT · Claude; judge_atlas.py 그대로 다시 셈, PASS 판 0.7398).
  rows : 바탕 top-2에 Gemini 라벨 있는 행 → out/v21/H24/atlas/rows_oth.npy(낮은 확신 먼저)
  judge <gpt.npy> <claude.npy> <gemini.npy> : 같은 fuse(특징 = source LL − 행 평균, 로지스틱, w 안쪽 OOF)로 Gemini 열에 더함.
PASS = Δ(vs 바탕) ≥ max(+0.006, 2 SD) ∧ 95 % 아래 > 0 ∧ Gemini 고침 > 1.5 × 망침. 묶음 0 < Δ, FAIL Δ ≤ 0, 점수 빈 행 있으면 미결."""
import json, sys
from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
sys.path.insert(0, str(Path(__file__).resolve().parent))
import atlas_base as AB  # noqa: E402
b = AB.base(); y, fold, G, BQ, wba, J = b['y'], b['fold'], b['G'], b['BQ'], b['wba'], b['J']
OUT = AB.OUT
AB.FAMC['gemini'] = [i for i, l in enumerate(AB.LABELS) if l.split('-')[0] in ('glm', 'kimi', 'qwen3.8')]  # 'gemini' 이름은 자리; 실제 = GLM 둘 · Kimi · Qwen
mode = sys.argv[1]
M = OUT / 'merged'
S = {'gpt': np.load(M / 'gpt.npy'), 'claude': np.load(M / 'claude.npy')}
rows = {f: np.load(OUT / f'rows_{f}.npy') for f in ('gpt', 'claude')}
if mode == 'judge':
    S['gemini'] = np.load(sys.argv[2]); rows['gemini'] = np.load(OUT / 'rows_oth.npy')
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
print('바탕 B+q38r4+ATLAS(GC) BA', round(wba(y, base.argmax(1)), 4))
if mode == 'rows':
    srt = np.sort(base, 1); conf = srt[:, -1] - srt[:, -2]
    top = np.argsort(-base, 1)[:, :2]; sel = np.flatnonzero(np.isin(top, AB.FAMC['gemini']).any(1)); sel = sel[np.argsort(conf[sel], kind='stable')]
    np.save(OUT / 'rows_oth.npy', sel); print('rows_oth', len(sel), 'cols', AB.FAMC['gemini'])
else:
    o3, w3, n3, miss3 = fuse(base, 'gemini')
    r = J.paired(y, base.argmax(1), o3.argmax(1), G, np.random.RandomState(0))
    p0, p3 = base.argmax(1), o3.argmax(1); gm = np.isin(y, AB.FAMC['gemini'])
    gfix = int(((p3 == y) & (p0 != y) & gm).sum()); gbrk = int(((p3 != y) & (p0 == y) & gm).sum())
    ok = r['delta'] >= max(0.006, r['two_sd']) and r['ci95'][0] > 0 and gfix > 1.5 * gbrk
    v = f'미결(점수 없는 행 {miss3})' if miss3 else ('PASS' if ok else ('FAIL' if r['delta'] <= 0 else '묶음'))
    res = dict(base_ba=round(wba(y, p0), 4), new_ba=round(wba(y, p3), 4), all=r, w=w3, n_sel=n3, gem_fix_brk=(gfix, gbrk), verdict=v)
    print(json.dumps(res, default=str))
    print(f"판정 입력 ATLAS 8B GLM·Kimi·Qwen: {v} — Δ {r['delta']:+.4f} [{r['ci95'][0]:+.4f}, {r['ci95'][1]:+.4f}] (2 SD {r['two_sd']:.4f}), 고침 {r['fix']} / 망침 {r['brk']}; Gemini 고침 {gfix} / 망침 {gbrk}; w {w3}; 바탕 {res['base_ba']} → {res['new_ba']}")
    (OUT / 'judge_atlas_oth.json').write_text(json.dumps(res, indent=1, default=str))
