"""v21-H61 judge (before any result; design.md 5). Base = Cq (R78, cq_base.py, BA 0.7302). Rows = Cq top-2 holds Gemini (608).
Feature = ATLAS 14B Gemini source LL (sources 5..8) centred over the 4 sources (author: 'centred on the 4 Gemini sources').
Main (PASS input): author's rule refit on B0 outer folds — StandardScaler (= z-score) + LogisticRegression C 1.0 (= W) on
fold≠k Gemini-label rows of the selection; add = log p − row mean onto the 4 Gemini columns of fold k rows; w from the inner
4-fold OOF of fold≠k (grid 0..2 / 0.1, ties → smaller w)  [= v21-H24 atlas_gem.py fuse, base swapped to Cq].
PASS = Δ ≥ max(+0.006, 2 SD) ∧ 95 % low > 0 ∧ Gemini fixed > 1.5 × broken (∧ gate PASS from the kernel). bundle 0 < Δ, FAIL Δ ≤ 0,
unscored rows among the 608 → undecided. References (not for PASS): author-fixed json (mean/scale/W) with nested w; Gemini-label shuffle.
  .venv/bin/python -I -W ignore judge_h61.py <kernel out dir with h61/>        → logs, out/v21/H61/judge.json
  .venv/bin/python -I -W ignore judge_h61.py --selftest                     → random features (expect ≈ 0) · label leak (expect PASS)"""
import json, sys
from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]
IDS = json.loads((HERE / 'ids_h61.json').read_text())
FUS = ROOT / 'out/v21/H35/ext/sidd_code/atl_fusion_avg14g_s1set4_t4.json'
GRID = np.round(np.arange(0, 2.01, 0.1), 2)
COLS = [5, 6, 7, 8]


def read_kernel(outd):
    """gem.npy rows (ids_h61 'gem' order) → train order is done in judge(); here [n_gem, 4]."""
    outd = Path(outd); outd = outd / 'h61' if (outd / 'h61').is_dir() else outd
    v = np.load(outd / 'gem.npy').astype(np.float64); assert v.shape == (len(IDS['gem']), 4), v.shape
    return v


def load():
    sys.path.insert(0, str(ROOT / 'analysis_v21/H54_cqerr')); import cq_base  # noqa: E402
    return cq_base.load()


def fuse(c, Xn, sel, ylab):
    """Xn: [N,4] centred feature (NaN where unscored); sel: rows that receive the add; ylab: labels used to fit."""
    y, fold, wba, Cq = c['y'], c['fold'], c['wba'], c['Cq']; N = len(y)
    isf = np.isin(ylab, COLS); out = Cq.copy(); ws = []
    def fit(m):
        sc = StandardScaler().fit(Xn[m]); lr = LogisticRegression(C=1.0, max_iter=3000).fit(sc.transform(Xn[m]), [COLS.index(v) for v in ylab[m]])
        return lambda mm: (lambda lp: lp - lp.mean(1, keepdims=True))(np.log(np.clip(lr.predict_proba(sc.transform(Xn[mm])), 1e-9, 1)))
    for k in range(5):
        trk = fold != k; te = sel & (fold == k)
        inner = np.full((N, 4), np.nan)
        for j in range(5):
            if j == k: continue
            m = trk & (fold != j) & sel & isf; a = sel & (fold == j)
            if a.any(): inner[a] = fit(m)(a)
        a = sel & trk; ia = np.flatnonzero(a)
        def bw(w):
            t = Cq.copy(); t[np.ix_(ia, COLS)] += w * inner[a]; return wba(y[trk], t[trk].argmax(1))
        w = max(GRID, key=lambda w: (bw(w), -w)); ws.append(float(w))
        if te.any(): out[np.ix_(np.flatnonzero(te), COLS)] += w * fit(trk & sel & isf)(te)
    return out, ws


def fixed_author(c, Xn, sel):
    J = json.loads(FUS.read_text())['gemini']; assert J['cols'] == COLS and J['sources'] == COLS
    add = np.zeros((len(c['y']), 4)); add[sel] = ((Xn[sel] - np.array(J['mean'])) / np.array(J['scale'])) @ np.array(J['W'])
    y, fold, wba, Cq = c['y'], c['fold'], c['wba'], c['Cq']; out = Cq.copy(); ws = []
    for k in range(5):
        trk = fold != k; te = fold == k
        def bw(w):
            t = Cq[trk].copy(); t[:, COLS] += w * add[trk]; return wba(y[trk], t.argmax(1))
        w = max(GRID, key=lambda w: (bw(w), -w)); ws.append(float(w)); out[np.ix_(np.flatnonzero(te), COLS)] += w * add[te]
    return out, ws


def judge(c, V, tag, gate='PASS'):
    y, Cq, G, J = c['y'], c['Cq'], c['G'], c['J']; N = len(y)
    pos = {s: i for i, s in enumerate(c['ids'])}; rr = np.array([pos[s] for s in IDS['gem']])
    n2 = IDS['meta']['n_top2']; X = np.full((N, 4), np.nan); X[rr] = V
    top2 = np.zeros(N, bool); top2[rr[:n2]] = True
    ok = np.isfinite(X).all(1); miss = int((top2 & ~ok).sum())
    Xn = X - X.mean(1, keepdims=True); sel = top2 & ok
    o, ws = fuse(c, Xn, sel, y)
    p0, p1 = Cq.argmax(1), o.argmax(1); gm = np.isin(y, COLS)
    r = J.paired(y, p0, p1, G, np.random.RandomState(0))
    gfix = int(((p1 == y) & (p0 != y) & gm).sum()); gbrk = int(((p1 != y) & (p0 == y) & gm).sum())
    thr = max(0.006, r['two_sd']); passed = r['delta'] >= thr and r['ci95'][0] > 0 and gfix > 1.5 * gbrk
    if miss: v = f'미결(점수 없는 행 {miss})'
    elif passed: v = 'PASS' if gate == 'PASS' else f'PASS(관문 {gate})'
    else: v = 'FAIL' if r['delta'] <= 0 else '묶음'
    of, wf = fixed_author(c, Xn, sel); rf = J.paired(y, p0, of.argmax(1), G, np.random.RandomState(0))
    ys = y.copy(); ii = np.flatnonzero(gm); ys[ii] = np.random.RandomState(0).permutation(y[ii])
    osh, _ = fuse(c, Xn, sel, ys); rs = J.paired(y, p0, osh.argmax(1), G, np.random.RandomState(0))
    gin = lambda p: c['wba'](y[gm], p[gm])   # Gemini-row 18-way BA (in-cluster read)
    res = dict(tag=tag, n_sel=int(sel.sum()), miss=miss, base_ba=round(c['wba'](y, p0), 4), new_ba=round(c['wba'](y, p1), 4), all=r, w=ws,
               gem_fix_brk=(gfix, gbrk), thr=round(thr, 4), gem_rows_ba=(round(gin(p0), 4), round(gin(p1), 4)),
               ref_author_fixed=dict(delta=rf['delta'], ci95=rf['ci95'], fix=rf['fix'], brk=rf['brk'], w=wf),
               ref_shuffle=dict(delta=rs['delta'], ci95=rs['ci95']), gate=gate, verdict=v)
    line = (f"판정 입력 v21-H61 ATLAS 14B Gemini ({tag}): {v} — Cq 위 Δ {r['delta']:+.4f} [{r['ci95'][0]:+.4f}, {r['ci95'][1]:+.4f}] "
            f"(문턱 {thr:.4f}, 2 SD {r['two_sd']:.4f}), 고침 {r['fix']} / 망침 {r['brk']}; Gemini 고침 {gfix} / 망침 {gbrk}; w {ws}; "
            f"BA {res['base_ba']} → {res['new_ba']}; 참고 저자 고정 W Δ {rf['delta']:+.4f} · 섞음 Δ {rs['delta']:+.4f}; 관문 {gate}")
    return res, line


def main():
    c = load(); print('Cq BA', round(c['wba'](c['y'], c['Cq'].argmax(1)), 4))
    if sys.argv[1] == '--selftest':
        pos = {s: i for i, s in enumerate(c['ids'])}; rr = np.array([pos[s] for s in IDS['gem']]); rng = np.random.default_rng(0)
        V = rng.normal(-2, 0.05, (len(rr), 4)); print(judge(c, V, 'selftest 무작위')[1])
        L = V.copy(); yy = c['y'][rr]
        for j, col in enumerate(COLS): L[yy == col, j] += 0.05
        print(judge(c, L, 'selftest 정답 누설 0.05')[1])
        return
    outd = Path(sys.argv[1]); h = outd / 'h61' if (outd / 'h61').is_dir() else outd
    S = json.loads((h / 'summary.json').read_text()); gate = (S.get('gate') or {}).get('verdict', 'NONE')
    res, line = judge(c, read_kernel(h), 'P0', gate)
    res['gate_detail'] = S.get('gate'); res['summary'] = {k: v for k, v in S.items() if k != 'atlas_tail'}
    print(json.dumps(res, default=str)); print(line)
    o = ROOT / 'out/v21/H61'; o.mkdir(parents=True, exist_ok=True)
    (o / 'judge.json').write_text(json.dumps(res, indent=1, default=str)); (HERE / 'logs').mkdir(exist_ok=True)
    (HERE / 'logs/verdict_line.txt').write_text(line + '\n')


if __name__ == '__main__':
    main()
