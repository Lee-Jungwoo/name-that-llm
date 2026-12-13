"""v21-H59 판정(결과 전 고정, design.md '판정' 절 그대로): 같은 바탕 여러 선생 증류 우도 대조 → ① 짝 AUC ② Cq 위 nested 집 경계 짝 head.
  OMP_NUM_THREADS=2 nice -n 10 .venv/bin/python -I -W ignore analysis_v21/H59_teachers/judge_h59.py out/v21/H59/pc [--fake] > analysis_v21/H59_teachers/logs/judge_h59.log
입력: <dir>/nll_<키>.npz (nll_h59.py). 행 = 모든 있는 판에서 셈된 행(done). --fake: 우도 대신 무작위(smoke, 판정 아님).
① A_CG = AUC(C_CG; 양성 참 GLM 둘, 음성 참 Claude 다섯), A_KG = AUC(−C_KG; 양성 참 kimi, 음성 참 gpt-5.5).
   통과 max ≥ 0.68, 즉시 닫음 둘 다 < 0.62. C_CG = NLL_opus − NLL_glm, C_KG = NLL_kimi − ½(NLL_opus + NLL_glm).
② 짝 CG · KG: 바깥 fold k; 적용 = Cq 1 · 2위가 짝의 두 집에 하나씩 ∧ 특징 있음. head = Scaler → LR(C 0.1), 특징 = C_CG, C_KG,
   선생 중심화 NLL, ΔNLL(base 있으면), Cq 1 · 2위 차; 학습 = fold≠k ∧ 참 라벨 ∈ 짝 두 집(목표 = GLM / kimi 쪽).
   적용: 짝 쪽 열 +w·z/2, 맞은편 열 −w·z/2(1 · 2위 두 열만). w = fold≠k 안쪽 4 fold OOF z로 fold≠k BA 최고(0 ~ 2 / 0.1, 같으면 작은 w).
   PASS: ① ∧ Δ ≥ 2SD ∧ 95 % 아래 > 0 ∧ 고침 > 1.3 망침 ∧ Δ − Δ_shuf ≥ 2SD. 묶음 0 < Δ < 2SD. FAIL Δ ≤ 0 또는 ① 닫음."""
import json, sys
from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE.parent / 'H54_cqerr')); import cq_base  # noqa: E402
c = cq_base.load(); y, fold, G, J, wba, LABELS, ids, Cq = c['y'], c['fold'], c['G'], c['J'], c['wba'], c['LABELS'], c['ids'], c['Cq']
N = len(y); D = Path(sys.argv[1]); FAKE = '--fake' in sys.argv
KEYS = ['opus', 'glm', 'kimi', 'base', 'gemini', 'dsv4f']; TEACH = [k for k in KEYS if k != 'base']
pos = {s: i for i, s in enumerate(ids)}; NLL = {}
for k in KEYS:
    f = D / f'nll_{k}.npz'
    if not f.exists(): print('없음', f); continue
    z = np.load(f, allow_pickle=False); ok = z['done'] & (z['ntok'] > 0); v = np.full(N, np.nan)
    rr = np.array([pos[str(s)] for s in z['ids']]); lp = z['lp'].astype(np.float64); nt = np.maximum(z['ntok'], 1)
    v[rr[ok]] = -(lp.sum(1) / nt)[ok]; NLL[k] = v
    print(f'{k}: 행 {int(ok.sum())} nll/tok 평균 {np.nanmean(v):.3f}')
assert all(k in NLL for k in ('opus', 'glm', 'kimi')), '핵심 셋(opus · glm · kimi) 없음 → 미결(예산 부족)'
have = np.all([np.isfinite(NLL[k]) for k in NLL], 0)
if FAKE:
    rs = np.random.default_rng(0)
    for k in NLL: NLL[k] = np.where(have, rs.normal(3, 0.3, N), np.nan)
T = [k for k in TEACH if k in NLL]; mT = np.mean([NLL[k] for k in T], 0)
F = {'C_CG': NLL['opus'] - NLL['glm'], 'C_KG': NLL['kimi'] - 0.5 * (NLL['opus'] + NLL['glm'])}
for k in T: F[f'cen_{k}'] = NLL[k] - mT
if 'base' in NLL:
    for k in T: F[f'd_{k}'] = NLL[k] - NLL['base']
FN = list(F); X = np.stack([F[n] for n in FN], 1)
s = np.sort(Cq, 1); mg = s[:, -1] - s[:, -2]; X = np.concatenate([X, mg[:, None]], 1); FN.append('cq_margin')
lab = np.array(LABELS); CL = [i for i, l in enumerate(LABELS) if l.startswith('claude')]; GL = [i for i, l in enumerate(LABELS) if l.startswith('glm')]
KI = [LABELS.index('kimi-k3')]; G5 = [LABELS.index('gpt-5.5')]
PAIRS = {'CG': (GL, CL), 'KG': (KI, G5)}   # (짝 쪽 = 양성, 맞은편)
print(dict(D=str(D), fake=FAKE, models=list(NLL), rows_feat=int(have.sum()), ba_Cq=round(wba(y, Cq.argmax(1)), 4), feats=FN))

# ① 짝 AUC
def auc(score, pos_, neg_):
    m = have & (np.isin(y, pos_) | np.isin(y, neg_)); return float(roc_auc_score(np.isin(y[m], pos_), score[m])), int(m.sum())
A_CG, nCG = auc(F['C_CG'], GL, CL); A_KG, nKG = auc(-F['C_KG'], KI, G5)
one = max(A_CG, A_KG) >= 0.68; close1 = A_CG < 0.62 and A_KG < 0.62
print(f'① A_CG {A_CG:.4f} (n {nCG}) · A_KG {A_KG:.4f} (n {nKG}) → {"통과" if one else ("즉시 닫음" if close1 else "모자람")}')
ref = {}
for n in FN[:-1]:
    ref[n] = [round(auc(F[n], GL, CL)[0], 4), round(auc(-F[n], KI, G5)[0], 4)]
print('참고 특징별 AUC [GLM vs Claude, kimi vs gpt-5.5(부호 −)]:', ref)
# 참고: R3d-03 ① 패널 LR(선생 중심화 + ΔNLL) Claude vs GLM 5-fold AUC
m = have & np.isin(y, GL + CL); Xp = X[:, [i for i, n in enumerate(FN) if n.startswith(('cen_', 'd_'))]]; P = np.zeros(N)
for k in range(5):
    tr_, te_ = m & (fold != k), m & (fold == k)
    sc = StandardScaler().fit(Xp[tr_]); h = LogisticRegression(C=0.1, max_iter=3000).fit(sc.transform(Xp[tr_]), np.isin(y[tr_], GL))
    P[te_] = h.decision_function(sc.transform(Xp[te_]))
print(f'참고 R3d-03 ① 패널 LR 5-fold AUC GLM vs Claude {roc_auc_score(np.isin(y[m], GL), P[m]):.4f} (문턱 0.75)')

GRID = np.round(np.arange(0, 2.01, 0.1), 2)


def apply_rows(pair):
    a, b = PAIRS[pair]; o = np.argsort(-Cq, 1)[:, :2]
    ina, inb = np.isin(o, a), np.isin(o, b)
    return have & ina.any(1) & inb.any(1), o, ina


def headfit(Xtr, ytr):
    sc = StandardScaler().fit(Xtr); h = LogisticRegression(C=0.1, max_iter=3000).fit(sc.transform(Xtr), ytr)
    return lambda A: h.decision_function(sc.transform(A))


def add(base, rows, o, ina, z, w):
    out = base.copy(); r = np.flatnonzero(rows)
    for j, i in enumerate(r):
        ca = o[i][ina[i]][0]; cb = o[i][~ina[i]][0]; out[i, ca] += w * z[j] / 2; out[i, cb] -= w * z[j] / 2
    return out


def run(pair, Xu, base):
    a, b = PAIRS[pair]; app, o, ina = apply_rows(pair); out = base.copy(); info = []
    lab_rows = have & (np.isin(y, a) | np.isin(y, b))
    for k in range(5):
        trk = lab_rows & (fold != k)
        Zin = np.full(N, np.nan)      # 안쪽 OOF z (fold≠k)
        for j in range(5):
            if j == k: continue
            m = trk & (fold != j); t = app & (fold == j)
            if t.any(): Zin[t] = headfit(Xu[m], np.isin(y[m], a))(Xu[t])
        ai = app & (fold != k) & np.isfinite(Zin); tk = fold != k
        w = max(GRID, key=lambda w: (wba(y[tk], add(base, ai, o, ina, Zin[ai], w)[tk].argmax(1)), -w))
        te = app & (fold == k)
        if te.any() and w > 0:
            z = headfit(Xu[trk], np.isin(y[trk], a))(Xu[te]); out = add(out, te, o, ina, z, w)
        info.append(dict(k=k, w=float(w), n_app=int(te.sum())))
    return out, info


def shuf_X(pair):
    a, b = PAIRS[pair]; Xs = X.copy(); m = np.flatnonzero(have & (np.isin(y, a) | np.isin(y, b) | apply_rows(pair)[0]))
    Xs[m, :-1] = X[np.random.RandomState(0).permutation(m), :-1]; return Xs   # cq_margin 열은 그대로


res = {}; cur = Cq.copy(); cur_s = Cq.copy()
for pair in PAIRS:
    o1, info = run(pair, X, Cq); o2, _ = run(pair, shuf_X(pair), Cq)
    r = J.paired(y, Cq.argmax(1), o1.argmax(1), G, np.random.RandomState(0)); rsh = J.paired(y, Cq.argmax(1), o2.argmax(1), G, np.random.RandomState(0))
    res[pair] = dict(main=r, shuf=rsh, folds=info); print(f'[{pair}] Δ {r["delta"]:+.4f} {r["ci95"]} 고침 {r["fix"]} / 망침 {r["brk"]} 2SD {r["two_sd"]} | 섞음 Δ {rsh["delta"]:+.4f} | w {[d["w"] for d in info]} 적용 {sum(d["n_app"] for d in info)}')
    cur, _ = run(pair, X, cur); cur_s, _ = run(pair, shuf_X(pair), cur_s)
r = J.paired(y, Cq.argmax(1), cur.argmax(1), G, np.random.RandomState(0)); rsh = J.paired(y, Cq.argmax(1), cur_s.argmax(1), G, np.random.RandomState(0))
two = r['two_sd']
if close1 or r['delta'] <= 0: verdict = 'FAIL'
elif one and r['delta'] >= two and r['ci95'][0] > 0 and r['fix'] > 1.3 * r['brk'] and r['delta'] - rsh['delta'] >= two: verdict = 'PASS'
elif r['delta'] < two: verdict = '묶음'
else: verdict = '묶음(① 또는 고침/섞음 조건 모자람)'
print(f'[합침 CG+KG] Δ {r["delta"]:+.4f} {r["ci95"]} 고침 {r["fix"]} / 망침 {r["brk"]} 2SD {two} | 섞음 Δ {rsh["delta"]:+.4f} | ① {A_CG:.4f}/{A_KG:.4f} → {verdict}')
print(f'판정 입력: H59 {"FAKE " if FAKE else ""}① A_CG {A_CG:.4f} A_KG {A_KG:.4f}; Cq 위 짝 head Δ {r["delta"]:+.4f} {r["ci95"]} 고침 {r["fix"]}/망침 {r["brk"]} 2SD {two} 섞음 {rsh["delta"]:+.4f} → {verdict}')
out = D / ('judge_h59' + ('_fake' if FAKE else '') + '.json')
out.write_text(json.dumps(dict(auc=dict(A_CG=A_CG, A_KG=A_KG, ref=ref), pairs=res, joint=r, joint_shuf=rsh, verdict=verdict), indent=1, default=str)); print('wrote', out)
