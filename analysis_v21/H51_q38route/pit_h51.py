"""v21-H51 R2C-01 (design 8b0be56 덧붙임, S1 09:5x; thresholds fixed before results): scale-free PIT/probit fusion of the base and the
ATLAS 8B family add, with a disagreement / uncertainty gate, in the H49 frame (Bn = lsm(B/3), Cq = Bn + 1.2 q38r4 [25 %]; T 1 twins).

    OMP_NUM_THREADS=2 nice -n 10 .venv/bin/python -I -W ignore analysis_v21/H51_q38route/pit_h51.py > analysis_v21/H51_q38route/logs/pit_h51.log
"""
import json, sys, time
from pathlib import Path
from statistics import NormalDist
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / 'analysis_v21/H49_q38atlas'))
import weight_h49 as W  # noqa: E402
np, J, wba, y, fold, G, N, LABELS = W.np, W.J, W.wba, W.y, W.fold, W.G, W.N, W.LABELS
B, Bn, Cq, Qr, FAMC, FEAT = W.B, W.Bn, W.Cq, W.Q, W.FAMC, W.FEAT
t0 = time.time(); RS = lambda: np.random.RandomState(0)
srt = np.sort(B, 1); mg1 = srt[:, -1] - srt[:, -2]; Cq1 = B + W.W37 * Qr * (mg1 <= np.quantile(mg1, 0.25))[:, None]
# JS disagreement of q14v5 · q8v5 · ll8v5 · q38r4 (label-free)
RD = [J.lsm(np.load(ROOT / f'out/v20/H7/kaushik_ref/judge_{n}/{n}_oof_B0.npz')['logits'].astype(np.float64)) for n in ('q14v5', 'q8v5', 'll8v5')] + [Qr]
Pm = np.exp(np.stack(RD)); H = lambda p: -(p * np.log(np.clip(p, 1e-12, 1))).sum(-1)
JS = H(Pm.mean(0)) - H(Pm).mean(0)
ND = NormalDist(); probit = np.vectorize(ND.inv_cdf)
GW = np.round(np.arange(0, 3.001, 0.1), 2); THETA = (0.0, 45.0, 90.0); TT = (0.0, 0.2, 0.4, 0.6, 0.8)


def cdf(ref, x):
    r = np.sort(ref); n = len(r); u = (np.searchsorted(r, x, 'left') + np.searchsorted(r, x, 'right')) / 2.0 + 0.5
    return np.clip(u / (n + 1), 0.5 / n, 1 - 0.5 / n)


def zcols(ref, X):
    return np.column_stack([probit(cdf(ref[:, j], X[:, j])) for j in range(X.shape[1])])


def fam_lsm(base, rows, cols):
    v = base[np.ix_(rows, cols)]; return J.lsm(v)


def apply(cur, rows, cols, zb, za, gate, w):
    """rows whose current argmax is in cols and gate is on: swap so the argmax becomes cols[argmax(zb + w za)]."""
    out = cur.copy(); cs = np.array(cols)
    inf = np.isin(cur[rows].argmax(1), cs) & gate
    if not inf.any(): return out
    rr = rows[inf]; old = cur[rr].argmax(1); new = cs[(zb[inf] + w * za[inf]).argmax(1)]
    a = out[rr, old].copy(); out[rr, old] = out[rr, new]; out[rr, new] = a
    return out


def gate_of(Dt, gt, th, t):
    if t == 0: return np.ones(len(Dt), bool)
    c, s = np.cos(np.radians(th)), np.sin(np.radians(th)); return (c * Dt + s * (1 - gt)) / (c + s) >= t - 1e-12


def pit_nested(base, variant):
    out = base.copy(); fw = {}
    srt_ = np.sort(base, 1); gm = srt_[:, -1] - srt_[:, -2]
    for f in ('gpt', 'claude'):
        r, ok = W.pick(base, f); sel = np.zeros(N, bool); sel[r[ok]] = True; cols = FAMC[f]; isf = np.isin(y, cols)
        cur = out.copy(); fw[f] = []
        for k in range(5):
            trk = fold != k; ref_rows = np.flatnonzero(sel & trk); te = np.flatnonzero(sel & (fold == k))
            inner = np.full((N, 5), np.nan)
            for j in range(5):
                if j == k: continue
                m = trk & (fold != j) & sel & isf; a = sel & (fold == j)
                if a.any(): sc, lr = W.fitter(f, m); inner[a] = W.addv(sc, lr, FEAT[f][a])
            zb_ref = fam_lsm(base, ref_rows, cols); za_ref = inner[ref_rows]
            ZB = zcols(zb_ref, zb_ref); ZA = zcols(za_ref, za_ref)
            Dt, gt = cdf(JS[ref_rows], JS[ref_rows]), cdf(gm[ref_rows], gm[ref_rows])
            combos = [(w, th, t) for w in GW for th in (THETA if variant == 'P3' else (0.0,)) for t in (TT if variant != 'P1' else (0.0,))
                      if not (t == 0 and th != 0.0)]
            tri = np.flatnonzero(trk)
            def score(c):
                w, th, t = c; o = apply(cur, ref_rows, cols, ZB, ZA, gate_of(Dt, gt, th, t), w); return wba(y[tri], o[tri].argmax(1))
            best = max(combos, key=lambda c: (score(c), -c[0], c[2], -c[1])); fw[f].append(list(best))
            if len(te):
                sc, lr = W.fitter(f, trk & sel & isf); za_te = W.addv(sc, lr, FEAT[f][te])
                zb_te = zcols(zb_ref, fam_lsm(base, te, cols)); za_te = zcols(za_ref, za_te)
                g = gate_of(cdf(JS[ref_rows], JS[te]), cdf(gm[ref_rows], gm[te]), best[1], best[2])
                out = apply(out, te, cols, zb_te, za_te, g, best[0])
    return out, fw


cl = np.isin(y, FAMC['claude'])


def summary(base, o):
    p0, p1 = base.argmax(1), o.argmax(1); r = J.paired(y, p0, p1, G, RS())
    r['claude_fix'] = int(((p1 == y) & (p0 != y) & cl).sum()); r['claude_brk'] = int(((p1 != y) & (p0 == y) & cl).sum())
    r['nonclaude_brk'] = r['brk'] - r['claude_brk']; return r


res = {}
BASES = (('Bn', Bn), ('Cq', Cq), ('B_T1', B), ('Cq_T1', Cq1))
for bn, base in BASES:
    o, ws, _ = W.nested(base); res[f'{bn}_linear'] = dict(**summary(base, o), w=ws)
    print(bn, 'BA', round(wba(y, base.argmax(1)), 4), 'linear', json.dumps(res[f'{bn}_linear']), f'{time.time() - t0:.0f}s', flush=True)
assert abs(res['Bn_linear']['delta'] - (-0.0018)) <= 0.0001 and abs(res['Cq_linear']['delta'] - 0.0008) <= 0.0001, 'H49 linear reproduction: stop'
for var in ('P3', 'P1', 'P2'):
    for bn, base in BASES:
        o, fw = pit_nested(base, var); r = summary(base, o); r['fold_w_theta_t'] = fw; res[f'{bn}_{var}'] = r
        print(bn, var, json.dumps(r), f'{time.time() - t0:.0f}s', flush=True)


def card(var):
    bn, cq = res[f'Bn_{var}'], res[f'Cq_{var}']; L = res['Bn_linear']
    c = dict(Bn_ok=bool(bn['delta'] >= max(0.004, bn['two_sd'])), Cq_ok=bool(cq['delta'] >= max(0.004, cq['two_sd'])),
             T_sens_Bn=round(abs(bn['delta'] - res[f'B_T1_{var}']['delta']), 4), T_sens_Cq=round(abs(cq['delta'] - res[f'Cq_T1_{var}']['delta']), 4),
             claude_fix=bn['claude_fix'], claude_fix_need=round(0.8 * L['claude_fix'], 1), nonclaude_brk=bn['nonclaude_brk'], nonclaude_brk_max=round(0.6 * L['nonclaude_brk'], 1),
             ci_low_Bn=bn['ci95'][0], ci_low_Cq=cq['ci95'][0])
    c['T_ok'] = c['T_sens_Bn'] <= 0.0015 and c['T_sens_Cq'] <= 0.0015
    c['fam_ok'] = bn['claude_fix'] >= c['claude_fix_need'] and bn['nonclaude_brk'] <= c['nonclaude_brk_max']
    c['pass_'] = bool(c['Bn_ok'] and c['Cq_ok'] and c['T_ok'] and c['fam_ok']); return c


res['verdict'] = {v: card(v) for v in ('P3', 'P1', 'P2')}; res['verdict']['main'] = 'P3'
print('verdict', json.dumps(res['verdict']))
res['cpu_s'] = round(time.time() - t0, 1)
(HERE / 'pit_h51.json').write_text(json.dumps(res, indent=1, default=str)); print('wrote pit_h51.json', res['cpu_s'], 's')
