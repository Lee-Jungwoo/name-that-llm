"""v21-H49 몫 · 덮개 곡선 · 융합 json (design f922541 4장, 규칙은 결과 전 고정; 값은 한 번만 잼).
바탕: Bn = log_softmax(B / 3.0)(H37 T*), A안 Cq = Bn + 1.2 · q38r4 · [Bn 낮은 확신 25 %](H37 셀 꼴), B안 Bn.
ATLAS 특징 = H24 merged {gpt,claude}.npy(rows_{f} = BQ로 고른 행). 그 바탕에서 고른 행 중 특징 없는 행은 그대로.
  OMP_NUM_THREADS=2 nice -n 10 .venv/bin/python -I -W ignore analysis_v21/H49_q38atlas/weight_h49.py > analysis_v21/H49_q38atlas/logs/weight_h49.log"""
import json, sys
from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / 'analysis_v21/H24_colab'))
import atlas_base as AB  # noqa: E402
b = AB.base(); y, fold, G, B, wba, J, LABELS = b['y'], b['fold'], b['G'], b['B'], b['wba'], b['J'], b['LABELS']
N = len(y); T = json.loads((ROOT / 'analysis_v21/H37_q38r/weight_h37.json').read_text())['T']; assert T == 3.0
W37 = json.loads((ROOT / 'analysis_v21/H37_q38r/weight_h37.json').read_text())['w_A']; assert W37 == 1.2
Bn = J.lsm(B / T)
z = np.load(ROOT / 'out/v21/H34/dl/code/oof__q38r4__oof.npz', allow_pickle=False); lab = [str(x) for x in z['labels']]
Q = J.lsm(z['lp'][:, [lab.index(l) for l in LABELS]].astype(np.float64))
srt = np.sort(Bn, 1); mg = srt[:, -1] - srt[:, -2]; sel25 = mg <= np.quantile(mg, 0.25)
Cq = Bn + W37 * Q * sel25[:, None]
MER = ROOT / 'out/v21/H24/atlas/merged'
FEAT = {}
for f in ('gpt', 'claude'):
    r = np.load(AB.OUT / f'rows_{f}.npy'); X = np.load(MER / f'{f}.npy').astype(np.float64); assert X.shape == (len(r), 5) and np.isfinite(X).all()
    F = np.full((N, 5), np.nan); F[r] = X - X.mean(1, keepdims=True); FEAT[f] = F
FAMC, TOPK = AB.FAMC, AB.TOPK
GRID = np.round(np.arange(0, 2.001, 0.05), 2)
CHUNK_TR = 64 * N / 4000          # 시험 64행 조각을 train 행 수 비율로


def pick(base, f):
    """그 바탕에서 고른 행(top-k에 가족 라벨), 낮은 확신 먼저; 특징 있는 행 표시."""
    top = np.argsort(-base, 1)[:, :TOPK[f]]; r = np.flatnonzero(np.isin(top, FAMC[f]).any(1))
    s = np.sort(base, 1); m = s[:, -1] - s[:, -2]; r = r[np.argsort(m[r], kind='stable')]
    return r, np.isfinite(FEAT[f][r]).all(1)


def fitter(f, m):
    cols = FAMC[f]; X = FEAT[f][m]
    sc = StandardScaler().fit(X); lr = LogisticRegression(C=1.0, max_iter=3000).fit(sc.transform(X), [cols.index(v) for v in y[m]])
    return sc, lr


def addv(sc, lr, X):
    lp = np.log(np.clip(lr.predict_proba(sc.transform(X)), 1e-9, 1)); return lp - lp.mean(1, keepdims=True)


def nested(base):
    """judge_atlas fuse 그대로(격자만 0.05): 바깥 fold k, 안쪽 4 fold OOF로 w. GPT 다음 Claude."""
    out = base.copy(); ws = {}; info = {}
    for f in ('gpt', 'claude'):
        r, ok = pick(base, f); sel = np.zeros(N, bool); sel[r[ok]] = True; cols = FAMC[f]; isf = np.isin(y, cols)
        info[f] = dict(n_sel=int(len(r)), n_feat=int(ok.sum()), n_nofeat=int((~ok).sum()))
        cur = out.copy(); ws[f] = []
        for k in range(5):
            tr_k = fold != k; te = sel & (fold == k)
            inner = np.full((N, len(cols)), np.nan)
            for j in range(5):
                if j == k: continue
                m = tr_k & (fold != j) & sel & isf; a = sel & (fold == j)
                if a.any(): sc, lr = fitter(f, m); inner[a] = addv(sc, lr, FEAT[f][a])
            a = sel & tr_k; ia = np.flatnonzero(a)
            def ba_w(w):
                t = cur.copy(); t[np.ix_(ia, cols)] += w * inner[a]; return wba(y[tr_k], t[tr_k].argmax(1))
            w = max(GRID, key=lambda w: (ba_w(w), -w)); ws[f].append(float(w))
            if te.any():
                sc, lr = fitter(f, tr_k & sel & isf); out[np.ix_(np.flatnonzero(te), cols)] += w * addv(sc, lr, FEAT[f][te])
    return out, ws, info


def outer_adds(base):
    """고정 w용: 가족마다 고른 행(특징 있음)의 바깥 fold 로지스틱 add (행 → 5열)."""
    A = {}
    for f in ('gpt', 'claude'):
        r, ok = pick(base, f); rr = r[ok]; cols = FAMC[f]; isf = np.isin(y, cols); sel = np.zeros(N, bool); sel[rr] = True
        add = np.full((N, 5), np.nan)
        for k in range(5):
            te = sel & (fold == k)
            if te.any(): sc, lr = fitter(f, (fold != k) & sel & isf); add[te] = addv(sc, lr, FEAT[f][te])
        A[f] = (r, ok, add)
    return A


def apply_cov(base, A, w, cov):
    """design 3장 순서(관문 뒤 가족 번갈아 64행 조각)로 통과 덮개 cov까지 점수 받은 행만 더함."""
    rg, rc = A['gpt'][0], A['claude'][0]; ch = []
    ng, nc = int(np.ceil(len(rg) / CHUNK_TR)), int(np.ceil(len(rc) / CHUNK_TR))
    for i in range(max(ng, nc)):
        if i < ng: ch.append(('gpt', rg[int(round(i * CHUNK_TR)):int(round((i + 1) * CHUNK_TR))]))
        if i < nc: ch.append(('claude', rc[int(round(i * CHUNK_TR)):int(round((i + 1) * CHUNK_TR))]))
    tot = 5 * (len(rg) + len(rc)); done = 0; cover = {'gpt': [], 'claude': []}
    for f, rows in ch:
        if done + 5 * len(rows) > cov * tot + 1e-9: break
        done += 5 * len(rows); cover[f].extend(rows.tolist())
    out = base.copy(); scored = []
    for f in ('gpt', 'claude'):
        r, ok, add = A[f]; m = np.zeros(N, bool); m[cover[f]] = True; m &= np.isfinite(add).all(1)
        out[np.ix_(np.flatnonzero(m), FAMC[f])] += w[f] * add[m]; scored.extend(np.flatnonzero(m).tolist())
    scored = np.unique(scored)
    c = float((out[scored].argmax(1) != base[scored].argmax(1)).mean()) if len(scored) else 0.0
    return out, done / tot, c, len(scored)


def run(name, base):
    rs = lambda: np.random.RandomState(0)
    o, ws, info = nested(base)
    w = {f: float(np.median(ws[f])) for f in ws}
    A = outer_adds(base)
    fx, _, cfull, _ = apply_cov(base, A, w, 1.0)
    curve = []
    for cov in (0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0):
        oc, real, c, ns = apply_cov(base, A, w, cov); r = J.paired(y, base.argmax(1), oc.argmax(1), G, rs())
        curve.append(dict(cov=cov, cov_real=round(real, 4), n_scored=ns, delta=r['delta'], ci95=r['ci95'], fix=r['fix'], brk=r['brk'], c=round(c, 4)))
    cl = np.isin(y, FAMC['claude']); p0, p2 = base.argmax(1), o.argmax(1)
    res = dict(base=name, base_ba=round(wba(y, p0), 4), info=info, fold_w=ws, w=w,
               nested=J.paired(y, p0, p2, G, rs()), fixed_w=J.paired(y, p0, fx.argmax(1), G, rs()),
               claude_fix_brk_nested=(int(((p2 == y) & (p0 != y) & cl).sum()), int(((p2 != y) & (p0 == y) & cl).sum())),
               c_proxy_full=round(cfull, 4), curve=curve)
    print(f"[{name}] base BA {res['base_ba']} | sel {info} | fold w {ws} → w {w}")
    print(f"[{name}] nested Δ {res['nested']['delta']:+.4f} {res['nested']['ci95']} 고침 {res['nested']['fix']} / 망침 {res['nested']['brk']} (2SD {res['nested']['two_sd']}) | "
          f"fixed w Δ {res['fixed_w']['delta']:+.4f} {res['fixed_w']['ci95']} | Claude 고침/망침 {res['claude_fix_brk_nested']} | c_proxy(1.0) {cfull:.4f}")
    for p in curve:
        print(f"[{name}] cov {p['cov']:.2f} (real {p['cov_real']:.3f}, rows {p['n_scored']}): Δ {p['delta']:+.4f} {p['ci95']} 고침 {p['fix']} / 망침 {p['brk']} c {p['c']:.3f}")
    return res


def fusion_json(res_a, res_b):
    fam = {}
    for f in ('gpt', 'claude'):
        cols = FAMC[f]; isf = np.isin(y, cols); m = isf & np.isfinite(FEAT[f]).all(1)
        sc, lr = fitter(f, m)
        assert list(lr.classes_) == list(range(5))
        fam[f] = dict(labels=[LABELS[c] for c in cols], sources=[sorted(LABELS).index(LABELS[c]) for c in cols], topk=TOPK[f], n_fit=int(m.sum()),   # ATLAS source id = alphabetical label position (≠ ntl_eval order)
                      scaler_mean=sc.mean_.tolist(), scaler_scale=sc.scale_.tolist(), coef=lr.coef_.tolist(), intercept=lr.intercept_.tolist())
    pick_c = lambda r: dict(w=r['w'], c_proxy=[[p['cov_real'], p['c']] for p in r['curve']])
    return dict(note='v21-H49 ATLAS 8B fusion fitted on train (H24 merged features, B0 all folds); add = w * (log softmax(scaled X @ coef.T + intercept) - row mean) on the family columns, GPT then Claude',
                labels18=sorted(LABELS), families=fam, plan_A=pick_c(res_a), plan_B=pick_c(res_b), T=T, q38r_w=W37,
                atl8_sha256='bfc1d332c72602c685c81e0325d37f5936d7ed8943cc5bf5ba6be9b69e14c37a',
                script_sha256='e34e8fcc3025e6d053613c67ef2f2ee003c7537c9d99ed5bc12fb3b59b0513ba')


if __name__ == '__main__':
    print(dict(T=T, q38r_w=W37, n_sel25=int(sel25.sum()), ba_Bn=round(wba(y, Bn.argmax(1)), 4), ba_Cq=round(wba(y, Cq.argmax(1)), 4), chunk_tr=round(CHUNK_TR, 2)))
    ra = run('A: Cq = Bn + 1.2·q38r4·[25%]', Cq); rb = run('B: Bn', Bn)
    J0 = fusion_json(ra, rb)
    (HERE / 'atl8_fusion_h49.json').write_text(json.dumps(J0, indent=1))
    (HERE / 'weight_h49.json').write_text(json.dumps(dict(A=ra, B=rb), indent=1, default=str))
    print('wrote atl8_fusion_h49.json, weight_h49.json')
