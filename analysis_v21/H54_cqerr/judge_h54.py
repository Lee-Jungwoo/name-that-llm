"""v21-H54 K2 · K4 판정(결과 전 고정): 27B 베이스 중간층 pooled 특징 → 무리 안 head → Cq 위 정직 nested 대리.
  OMP_NUM_THREADS=2 nice -n 10 .venv/bin/python -I -W ignore analysis_v21/H54_cqerr/judge_h54.py out/v21/H54/feat/feat_gg.npz [--fake] > logs/judge_h54_gg.log
규칙(design 3장):
 - 무리 f마다(특징 있는 무리: 참 라벨 행이 특징 파일에 다 있는 무리만): 바깥 fold k(B0 5 fold).
   층 고르기 = fold≠k 행의 안쪽 4 fold CV 무리 안 BA 최고 층(후보 8 · 16 · 24 · 32 · 40 · 48 · 56 · 63),
   head = StandardScaler → PCA 128(fit 행만) → LogisticRegression(C 0.05, max_iter 3000), 학습 = fold≠k · 참 라벨 ∈ f.
   add = log p − 행 평균, Cq top1 ∈ f 행의 f 열에만 더함. w = 안쪽 OOF add로 fold≠k BA 최고(격자 0 ~ 2 / 0.1, 같으면 작은 w).
 - 대조: 같은 길에 무리 안 라벨을 행 단위로 섞은 head(씨앗 0) — Δ_shuf.
 - PASS(전부): Δ ≥ max(2 SD, +0.006) ∧ 95 % 아래 끝 > 0 ∧ 고침 > 1.3 × 망침 ∧ Δ − Δ_shuf ≥ 2 SD.
   묶음: 0 < Δ < 문턱. FAIL: Δ ≤ 0. (+0.006 = R43 추가 패스 0.3h의 V1 손실 −0.002(H49 장부) + R74 잡음 0.002 × 2, 추정)
 - --fake: 특징 대신 무작위(smoke용, 판정 아님)."""
import json, sys
from pathlib import Path
import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE)); import cq_base  # noqa: E402
c = cq_base.load(); y, fold, G, J, wba, LABELS, ids, Cq = c['y'], c['fold'], c['G'], c['J'], c['wba'], c['LABELS'], c['ids'], c['Cq']
N = len(y); fam = np.array([l.split('-')[0] for l in LABELS]); FAKE = '--fake' in sys.argv
z = np.load(sys.argv[1], allow_pickle=False); LAY = [int(l) for l in z['layers']]
pos = {s: i for i, s in enumerate(ids)}; rr = np.array([pos[str(s)] for s in z['ids']])
X = np.full((N, len(LAY), z['X'].shape[2]), np.nan, np.float32); X[rr] = z['X'].astype(np.float32)
if FAKE: X[rr] = np.random.default_rng(0).normal(size=X[rr].shape).astype(np.float32)
has = np.zeros(N, bool); has[rr] = True
CAND = [l for l in (8, 16, 24, 32, 40, 48, 56, 63) if l in LAY]; GRID = np.round(np.arange(0, 2.01, 0.1), 2); NPC = 128; C = 0.05


def fit(Xf, yl):
    sc = StandardScaler().fit(Xf); pc = PCA(min(NPC, len(Xf) - 1, Xf.shape[1]), random_state=0).fit(sc.transform(Xf))
    lr = LogisticRegression(C=C, max_iter=3000).fit(pc.transform(sc.transform(Xf)), yl); return lambda A: lr.predict_proba(pc.transform(sc.transform(A)))


def addv(pr, k):
    lp = np.log(np.clip(pr, 1e-9, 1)); return lp - lp.mean(1, keepdims=True)


def run(f, ylab):
    cols = [i for i in range(len(LABELS)) if fam[i] == f]; isf = np.isin(ylab, cols)
    assert has[np.isin(y, cols)].all(), f'{f}: 참 라벨 행 특징 없음'
    app = np.isin(Cq.argmax(1), cols) & has; out = Cq.copy(); info = []
    for k in range(5):
        trk = (fold != k) & isf & has
        # 층 고르기: 안쪽 4 fold 무리 안 BA
        def inner_oof(li):
            P = np.full((N, len(cols)), np.nan)
            for j in range(5):
                if j == k: continue
                m = trk & (fold != j); a = (fold == j) & (fold != k) & has & (isf | app)
                h = fit(X[m, li], [cols.index(v) for v in ylab[m]]); P[a] = h(X[a, li])
            return P
        sc = {}
        for l in CAND:
            li = LAY.index(l); P = inner_oof(li); m = trk & np.isfinite(P).all(1)
            sc[l] = (wba(ylab[m], np.array(cols)[P[m].argmax(1)]), li, P)
        lbest = max(sc, key=lambda l: sc[l][0]); _, li, P = sc[lbest]
        a = app & (fold != k) & np.isfinite(P).all(1); ia = np.flatnonzero(a); tk = fold != k
        def bw(w):
            t = Cq.copy(); t[np.ix_(ia, cols)] += w * addv(P[a], k); return wba(ylab[tk], t[tk].argmax(1))
        w = max(GRID, key=lambda w: (bw(w), -w))
        te = app & (fold == k)
        if te.any() and w > 0:
            h = fit(X[trk, li], [cols.index(v) for v in ylab[trk]]); out[np.ix_(np.flatnonzero(te), cols)] += w * addv(h(X[te, li]), k)
        info.append(dict(k=k, layer=lbest, inner_ba=round(sc[lbest][0], 4), w=float(w), all_layers={l: round(sc[l][0], 4) for l in CAND}))
    return out, info


def shuffled(f):
    """무리 안 라벨을 행 단위로 섞음(무리 밖 행은 그대로, 씨앗 0)."""
    rs = np.random.RandomState(0); yl = y.copy(); cols = [i for i in range(len(LABELS)) if fam[i] == f]; m = np.isin(y, cols)
    idx = np.flatnonzero(m); yl[idx] = rs.permutation(y[idx]); return yl


fams = [f for f in dict.fromkeys(fam) if has[np.isin(y, [i for i in range(len(LABELS)) if fam[i] == f])].all()]
print(dict(file=sys.argv[1], fake=FAKE, rows=int(has.sum()), layers=LAY, fams=fams, ba_Cq=round(wba(y, Cq.argmax(1)), 4)))
res = {}; cur = Cq.copy(); cur_s = Cq.copy()
for f in fams:
    o, info = run(f, y); os_, info_s = run(f, shuffled(f))
    rs = lambda: np.random.RandomState(0)
    r = J.paired(y, Cq.argmax(1), o.argmax(1), G, rs()); rsh = J.paired(y, Cq.argmax(1), os_.argmax(1), G, rs())
    cols = [i for i in range(len(LABELS)) if fam[i] == f]; mf = np.isin(y, cols)
    r['fam_ba_in'] = [round(wba(y[mf], Cq[mf].argmax(1)), 4), round(wba(y[mf], o[mf].argmax(1)), 4)]
    thr = max(r['two_sd'], 0.006)
    r['verdict'] = 'PASS' if (r['delta'] >= thr and r['ci95'][0] > 0 and r['fix'] > 1.3 * r['brk'] and r['delta'] - rsh['delta'] >= r['two_sd']) else ('FAIL' if r['delta'] <= 0 else '묶음')
    res[f] = dict(main=r, shuf=rsh, folds=info, folds_shuf=info_s, thr=thr)
    print(f"[{f}] Δ {r['delta']:+.4f} {r['ci95']} 고침 {r['fix']} / 망침 {r['brk']} 2SD {r['two_sd']} 문턱 {thr:.4f} | 섞음 Δ {rsh['delta']:+.4f} | 무리 BA {r['fam_ba_in']} | {r['verdict']}")
    print(f"[{f}] fold 층 · w: " + ' '.join(f"k{d['k']}:L{d['layer']}({d['inner_ba']}) w{d['w']}" for d in info))
    print(f"[{f}] 층별 안쪽 BA(fold 0): {info[0]['all_layers']}")
    cur[:, cols] = o[:, cols]
r = J.paired(y, Cq.argmax(1), cur.argmax(1), G, np.random.RandomState(0))
print(f"[합침 {'+'.join(fams)}] Δ {r['delta']:+.4f} {r['ci95']} 고침 {r['fix']} / 망침 {r['brk']} 2SD {r['two_sd']}")
out = Path(sys.argv[1]).with_name(Path(sys.argv[1]).stem + ('_fake' if FAKE else '') + '_judge.json')
out.write_text(json.dumps(dict(res=res, joint=r), indent=1, default=str)); print('wrote', out)
