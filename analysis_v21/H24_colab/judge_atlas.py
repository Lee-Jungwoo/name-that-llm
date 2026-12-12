"""v21-H24 ATLAS 8B P0 판정(결과 전 커밋). 바탕 = H34 'B + q38r4' nested(BA 0.7309).
퓨전(atl_fusion_s1_s1set4_t4.json 꼴을 B0로 다시 맞춤): 가족 F ∈ (GPT top-2, 그다음 Claude top-3) 행마다 특징 = ATLAS source LL(5) − 행 평균.
바깥 fold k: fold ≠ k의 정답 F 행(점수 있음)으로 StandardScaler + 로지스틱(C 1.0) → fold k 고른 행의 F 열에 w · (log p − 행 평균) 더함.
w ∈ {0, 0.1, …, 2.0}는 fold ≠ k 안의 안쪽 4 fold OOF 확률로 BA 최대(동점이면 작은 w). GPT 다음 Claude(GPT 결과 위).
PASS = Δ(18-way vs 바탕) ≥ max(+0.006, 2 SD) ∧ 95 % 아래 > 0 ∧ Claude 고침 > 1.5 × 망침(8B 판엔 Gemini source 없음). 묶음 0 < Δ. FAIL Δ ≤ 0.
점수 없는 고른 행이 있으면 '미결(진행 중)'.
  .venv/bin/python -I -W ignore analysis_v21/H24_colab/judge_atlas.py <gpt.npy> <claude.npy>"""
import json, sys
from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
sys.path.insert(0, str(Path(__file__).resolve().parent))
import atlas_base as AB  # noqa: E402
b = AB.base(); y, fold, G, BQ, wba, J = b['y'], b['fold'], b['G'], b['BQ'], b['wba'], b['J']
OUT = AB.OUT; rows = {f: np.load(OUT / f'rows_{f}.npy') for f in AB.TOPK}
S = {'gpt': np.load(sys.argv[1]), 'claude': np.load(sys.argv[2])}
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


res = {}
done = all(np.isfinite(S[f]).all() for f in S)
o1, w1, n1, miss1 = fuse(BQ, 'gpt'); o2, w2, n2, miss2 = fuse(o1, 'claude')
rs = np.random.RandomState(0); r = J.paired(y, BQ.argmax(1), o2.argmax(1), G, rs)
p0, p2 = BQ.argmax(1), o2.argmax(1); cl = np.isin(y, AB.FAMC['claude'])
cfix = int(((p2 == y) & (p0 != y) & cl).sum()); cbrk = int(((p2 != y) & (p0 == y) & cl).sum())
rg = J.paired(y, BQ.argmax(1), o1.argmax(1), G, np.random.RandomState(0))
ok = r['delta'] >= max(0.006, r['two_sd']) and r['ci95'][0] > 0 and cfix > 1.5 * cbrk
v = ('미결(진행 중: 점수 없는 행 GPT %d · Claude %d)' % (miss1, miss2)) if not done else ('PASS' if ok else ('FAIL' if r['delta'] <= 0 else '묶음'))
res = dict(base_ba=round(wba(y, p0), 4), new_ba=round(wba(y, p2), 4), gpt_only=rg, all=r, w_gpt=w1, w_claude=w2, n_sel=(n1, n2), claude_fix_brk=(cfix, cbrk), verdict=v)
line = (f"판정 입력 ATLAS 8B P0: {v} — Δ {r['delta']:+.4f} [{r['ci95'][0]:+.4f}, {r['ci95'][1]:+.4f}] (2 SD {r['two_sd']:.4f}), 고침 {r['fix']} / 망침 {r['brk']}; "
        f"Claude 고침 {cfix} / 망침 {cbrk}; GPT만 Δ {rg['delta']:+.4f}; w GPT {w1} · Claude {w2}; 바탕 B+q38r4 {res['base_ba']} → {res['new_ba']}")
print(json.dumps(res, default=str)); print(line)
(OUT / 'judge_atlas.json').write_text(json.dumps(res, indent=1, default=str))
