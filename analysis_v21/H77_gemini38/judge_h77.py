"""v21-H77 judge (written before any result; design.md 5). H61 frame (judge_h61.fuse) with COLS = [3.7, 3.8] and a 1-D feature.
Bases (R78, analysis_v21/H54_cqerr/cq_base.py): Bn = log_softmax(B/3) (BA 0.7109, PRIMARY) and Cq (BA 0.7302, reported).
Rows that receive the add: base top-2 == {gemini-3.7-flash, gemini-3.8-flash} (Bn 252 rows, Cq 253).
Feature s = reader logit(3.8) - logit(3.7) (external-only reader -> honest on every train row).
Fusion (nested): for outer fold k, StandardScaler + LogisticRegression C 1.0 on selected fold != k rows whose label is 3.7/3.8,
  add = log p - row mean onto the 2 columns of fold-k selected rows; w = argmax inner-4-fold OOF BA over grid 0..2 / 0.1 (ties -> smaller).
Pair BA = 2-way BA over ALL 300 true 3.7/3.8 rows comparing the two columns (Bn 0.6367, Cq 0.6433 — S1 card 'Bn 짝 BA 0.637').
PASS (all, Bn): fused pair BA >= 0.6367 + 0.05 = 0.6867  AND  Δ(18-way BA, paired over prompt groups) >= 2 SD  AND  95 % low > 0.
  bundle: not PASS and Δ > 0; reject: Δ <= 0; undecided (budget): not PASS and the official zero-shot pair BA rose > 0.02 over the
  last quarter of the training curve (curve.json). Cq is reported with its own pair threshold 0.6433 + 0.05 (not the verdict).
  Spec frame flag (info): Δ >= +0.007 ∧ low > 0 ('채택 후보' of spec_v19).
References (not for the verdict): reader-alone pair BA on the 300 official rows; panel pair BA by split; label-shuffle control.
  .venv/bin/python -I -W ignore judge_h77.py <dir with h77_scores.npz [curve.json]> [--dry]   → logs/judge_h77.log, out/v21/H77/judge/judge_h77.json
  .venv/bin/python -I -W ignore judge_h77.py --selftest                                     → random feature (expect ≈ 0) · label leak (expect PASS)
"""
import json, sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]
GRID = np.round(np.arange(0, 2.01, 0.1), 2)
COLS = [7, 8]
PAIR0 = {'Bn': 0.6367, 'Cq': 0.6433}
LIFT = 0.05


def load():
    sys.path.insert(0, str(ROOT / 'analysis_v21/H54_cqerr')); import cq_base  # noqa: E402
    c = cq_base.load(); assert [c['LABELS'][i] for i in COLS] == ['gemini-3.7-flash', 'gemini-3.8-flash']
    return c


def pair_ba(S, y):
    m = np.isin(y, COLS); p = np.where(S[m, 8] > S[m, 7], 8, 7)
    return float(np.mean([np.mean(p[y[m] == k] == k) for k in COLS]))


def fuse(c, base, x, sel, ylab):
    """x: [N] feature (NaN where unscored); sel: rows that receive the add; ylab: labels used to fit (shuffle control swaps them)."""
    y, fold, wba = c['y'], c['fold'], c['wba']; N = len(y); X = x[:, None]
    isf = np.isin(ylab, COLS); out = base.copy(); ws = []
    def fit(m):
        sc = StandardScaler().fit(X[m]); lr = LogisticRegression(C=1.0, max_iter=3000).fit(sc.transform(X[m]), [COLS.index(v) for v in ylab[m]])
        return lambda mm: (lambda lp: lp - lp.mean(1, keepdims=True))(np.log(np.clip(lr.predict_proba(sc.transform(X[mm])), 1e-9, 1)))
    for k in range(5):
        trk = fold != k; te = sel & (fold == k)
        inner = np.full((N, 2), np.nan)
        for j in range(5):
            if j == k: continue
            m = trk & (fold != j) & sel & isf; a = sel & (fold == j)
            if a.any(): inner[a] = fit(m)(a)
        a = sel & trk; ia = np.flatnonzero(a)
        def bw(w):
            t = base.copy(); t[np.ix_(ia, COLS)] += w * inner[a]; return wba(y[trk], t[trk].argmax(1))
        w = max(GRID, key=lambda w: (bw(w), -w)); ws.append(float(w))
        if te.any(): out[np.ix_(np.flatnonzero(te), COLS)] += w * fit(trk & sel & isf)(te)
    return out, ws


def one(c, name, x, curve_rise):
    y, J, wba = c['y'], c['J'], c['wba']; base = c[name]
    top2 = np.argsort(-base, 1)[:, :2]; sel = np.array([set(r) == set(COLS) for r in top2]) & np.isfinite(x)
    o, ws = fuse(c, base, x, sel, y)
    p0, p1 = base.argmax(1), o.argmax(1)
    r = J.paired(y, p0, p1, c['G'], np.random.RandomState(0))
    pb0, pb1 = pair_ba(base, y), pair_ba(o, y); thr = PAIR0[name] + LIFT
    passed = pb1 >= thr and r['delta'] >= r['two_sd'] and r['ci95'][0] > 0
    if passed: v = 'PASS'
    elif curve_rise is not None and curve_rise > 0.02: v = '미결(예산 부족)'
    else: v = '묶음' if r['delta'] > 0 else '기각'
    gm = np.isin(y, COLS)
    ys = y.copy(); ii = np.flatnonzero(gm); ys[ii] = np.random.RandomState(0).permutation(y[ii])
    osh, _ = fuse(c, base, x, sel, ys); rs = J.paired(y, p0, osh.argmax(1), c['G'], np.random.RandomState(0))
    return dict(base=name, n_sel=int(sel.sum()), sel_true_pair=int((sel & gm).sum()), pair_ba=(round(pb0, 4), round(pb1, 4)), pair_thr=round(thr, 4),
                all=r, w=ws, spec_frame_007=bool(r['delta'] >= 0.007 and r['ci95'][0] > 0),
                ref_shuffle=dict(delta=rs['delta'], ci95=rs['ci95']), verdict=v,
                pair_rows_changed=int(((p0 != p1) & gm).sum()))


def judge(c, x, tag, curve=None, panel=None):
    y = c['y']; gm = np.isin(y, COLS)
    s = x[gm]; ya = y[gm]; ra = float(np.mean([np.mean((s > 0)[ya == 8]), np.mean((s <= 0)[ya == 7])]))
    rise = None
    if curve and len(curve) >= 2:
        rise = round(curve[-1]['official_pair_ba'] - curve[-2]['official_pair_ba'], 4)
    res = dict(tag=tag, reader_alone_official_pair_ba=round(ra, 4), curve_last_quarter_rise=rise, curve=curve)
    for nm in ('Bn', 'Cq'):
        res[nm] = one(c, nm, x, rise)
    if panel is not None:
        res['panel'] = panel
    b, q = res['Bn'], res['Cq']; r = b['all']
    line = (f"판정 입력 v21-H77 Gemini 3.7↔3.8 2-way 판독기 ({tag}): {b['verdict']} — Bn 위 Δ {r['delta']:+.4f} [{r['ci95'][0]:+.4f}, {r['ci95'][1]:+.4f}] "
            f"(2 SD {r['two_sd']:.4f}), 짝 BA {b['pair_ba'][0]} → {b['pair_ba'][1]} (문턱 {b['pair_thr']}), 고침 {r['fix']} / 망침 {r['brk']}, f {r['f']}, "
            f"고른 행 {b['n_sel']}, w {b['w']}; 판독기 단독 짝 BA {res['reader_alone_official_pair_ba']}; 곡선 마지막 1/4 {rise}; "
            f"Cq 위 Δ {q['all']['delta']:+.4f} [{q['all']['ci95'][0]:+.4f}, {q['all']['ci95'][1]:+.4f}] 짝 BA {q['pair_ba'][0]} → {q['pair_ba'][1]} ({q['verdict']}); "
            f"섞음 Bn Δ {b['ref_shuffle']['delta']:+.4f}")
    return res, line


def panel_read(npz):
    if 'panel_ids' not in npz or len(npz['panel_ids']) == 0: return None
    P = pd.read_parquet(ROOT / 'out/v21/H77/data/h77_panel.parquet'); pos = {s: i for i, s in enumerate(npz['panel_ids'].astype(str))}
    P['s'] = [npz['panel_s'][pos[i]] if i in pos else np.nan for i in P.id]; P = P[np.isfinite(P.s)]
    ba = lambda d: round(float(np.mean([np.mean((d.s > 0)[d.y == 1]), np.mean((d.s <= 0)[d.y == 0])])), 4) if d.y.nunique() == 2 else None
    out = dict(all=dict(n=len(P), pair_ba=ba(P)))
    for k, d in P.groupby('split'): out[k] = dict(n=len(d), pair_ba=ba(d))
    return out


def main():
    c = load(); N = len(c['y'])
    for nm in ('Bn', 'Cq'): print(nm, 'BA', round(c['wba'](c['y'], c[nm].argmax(1)), 4), 'pair BA', round(pair_ba(c[nm], c['y']), 4))
    (HERE / 'logs').mkdir(exist_ok=True)
    if sys.argv[1] == '--selftest':
        rng = np.random.default_rng(0); y = c['y']
        x = rng.normal(0, 1, N); print(judge(c, x, 'selftest 무작위')[1])
        x2 = x.copy(); x2[y == 8] += 1.5; x2[y == 7] -= 1.5; print(judge(c, x2, 'selftest 정답 누설 1.5')[1])
        return
    d = Path(sys.argv[1]); z = np.load(d / 'h77_scores.npz', allow_pickle=False)
    pos = {s: i for i, s in enumerate(z['train_ids'].astype(str))}
    x = np.array([z['train_s'][pos[s]] if s in pos else np.nan for s in c['ids']], np.float64)
    miss = int((~np.isfinite(x)).sum()); assert miss == 0, f'{miss} train rows without a score'
    curve = json.loads((d / 'curve.json').read_text()) if (d / 'curve.json').exists() else None
    dry = '--dry' in sys.argv
    res, line = judge(c, x, 'R80 dry-run (작은 무작위 모델)' if dry else 'PC', curve, panel_read(z))
    print(json.dumps(res, default=str)); print(line)
    if dry: return
    o = ROOT / 'out/v21/H77/judge'; o.mkdir(parents=True, exist_ok=True)
    (o / 'judge_h77.json').write_text(json.dumps(res, indent=1, default=str)); (HERE / 'logs/verdict_line.txt').write_text(line + '\n')


if __name__ == '__main__':
    main()
