"""v21-H69 (design.md, fixed before results): H64's 11-step bundle with the stacking changed — HIER (R2e-03 b, hierarchical
shrinkage stacking of the 4 reader steps), OVO (R2e-01, per-pair reader meta), NNLS (R2e-03 a, ref), DIR (R2e-06 ODIR, ref).

    OMP_NUM_THREADS=2 nice -n 10 .venv/bin/python -I -W ignore analysis_v21/H69_stack/stack_h69.py test  > analysis_v21/H69_stack/logs/test_h69.log
    OMP_NUM_THREADS=2 nice -n 10 .venv/bin/python -I -W ignore analysis_v21/H69_stack/stack_h69.py judge > analysis_v21/H69_stack/logs/judge_h69.log

Every H64 step is H64's own code (bundle_h64 imported as a library); only steps 1-4 (stacking) and the new OVO / DIR cells are new.
"""
import json, sys, time
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp, softmax

HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]
OUT = ROOT / 'out/v21/H69'; OUT.mkdir(parents=True, exist_ok=True)
MODE69 = sys.argv[1] if len(sys.argv) > 1 else 'judge'
assert MODE69 in ('test', 'judge'), MODE69
T0 = time.time()


def log(*a):
    print(f'[{time.time() - T0:7.1f}s]', *a, flush=True)


# ---- H64 as a library (its import loads every step; MODE 'lib' runs nothing) ----
sys.path.insert(0, str(ROOT / 'analysis_v21/H64_bundle'))
_argv = sys.argv; sys.argv = [_argv[0], 'lib']
import bundle_h64 as H  # noqa: E402
sys.argv = _argv
y, fold, L, N, Bn, Cq, wba, paired, J = H.y, H.fold, H.L, H.N, H.Bn, H.Cq, H.wba, H.paired, H.J
STEPS = H.STEPS; RN = STEPS[:4]
log('H64 loaded')

# ---- reader matrices: A_r = lp_r * rows_r (H64 READ) ----
A = {}
for nm in RN:
    lp, rows = H.READ[nm]; a = np.where(rows[:, None], lp, 0.0); assert np.isfinite(a).all(), nm; A[nm] = (a, rows)

# ---- base components (atlas_base / cq_base files) for OVO features ----
_ids = H.ids
COMP = {n: J.lsm(np.load(ROOT / f'out/v20/H7/kaushik_ref/judge_{n}/{n}_oof_B0.npz')['logits'].astype(np.float64)) for n in J.READERS}
_bank = np.load(ROOT / 'out/v20/H9/dl/stage1_10model_oof_bank.npz', allow_pickle=True)
_bl = [str(x) for x in _bank['labels']]; _perm = [_bl.index(l) for l in L]
_pos = {s: i for i, s in enumerate(_bank['ids'].astype(str))}; _ix = np.array([_pos[s] for s in _ids])


def _lp(p):
    p = p[_ix][:, _perm].astype(np.float64)
    return J.lsm(p) if p.min() < 0 else np.log(np.clip(p / p.sum(1, keepdims=True), 1e-6, 1))


COMP['nq8'] = _lp(_bank['m_nq8'])
_pb = np.load(ROOT / 'out/v21/H5/dl/pb115_L160_max_diverse_oofs.npz', allow_pickle=False); COMP['PBmt'] = _lp(_pb['mt_lr'])
_z = np.load(ROOT / 'out/v21/H34/dl/code/oof__q38r4__oof.npz', allow_pickle=False); _lab = [str(x) for x in _z['labels']]
assert (_z['ids'].astype(str) == _ids).all()
COMP['q38r4'] = J.lsm(_z['lp'][:, [_lab.index(l) for l in L]].astype(np.float64))
for k, v in COMP.items():
    assert v.shape == (N, 18) and np.isfinite(v).all(), k
FEATR = [(k, v, None) for k, v in COMP.items()] + [(nm, A[nm][0], A[nm][1]) for nm in RN]

# ---- groups (company of argmax X) ----
COMPANY = ['claude', 'gemini', 'gpt', 'glm', 'kimi', 'qwen']
CO = np.array([COMPANY.index(next(c for c in COMPANY if l.startswith(c))) for l in L])
YOH = np.eye(18)[y]


def bawt(rows):
    """BA weights 1 / (18 n_y) over `rows` (bool), normalised to sum 1 over those rows."""
    w = np.zeros(N); cnt = np.bincount(y[rows], minlength=18).astype(float); w[rows] = 1.0 / np.maximum(cnt[y[rows]], 1); return w / w.sum()


# ================= linear stacking: NNLS (a) / HIER (b) =================
LAMS = [1e-4, 1e-3, 1e-2, 1e-1, 1.0]


def lin_obj(M, gi, rows, kind, lam, G=6):
    """M: (C, N, 18), gi: (N,) group ids. kind 'nnls': coef (C); 'hier': mu (C) + delta (G, C). Returns f (loss, grad), x0, bounds."""
    C = M.shape[0]; r = np.flatnonzero(rows); Mr = M[:, r]; Y = YOH[r]; w = bawt(rows)[r]; g = gi[r]
    if kind == 'nnls':
        x0 = np.r_[1.0, np.zeros(C - 1)]; bnd = [(0.1, None)] + [(0, None)] * (C - 1)
    else:
        x0 = np.r_[1.0, np.zeros(C - 1), np.zeros(G * C)]; bnd = [(0.1, None)] + [(0, None)] * (C - 1) + [(None, None)] * (G * C)

    def coef_rows(p):
        if kind == 'nnls':
            return np.broadcast_to(p[:C], (len(r), C))
        return p[:C][None, :] + p[C:].reshape(G, C)[g]

    def f(p):
        cr = coef_rows(p); Z = np.einsum('nc,cnk->nk', cr, Mr); lse = logsumexp(Z, 1)
        loss = -(w * ((Z * Y).sum(1) - lse)).sum(); Gz = w[:, None] * (np.exp(Z - lse[:, None]) - Y)
        S = np.einsum('nk,cnk->nc', Gz, Mr)
        if kind == 'nnls':
            grad = S.sum(0); pen = lam * (p[1:C] ** 2).sum(); grad[1:C] += 2 * lam * p[1:C]
        else:
            d = p[C:].reshape(G, C); gd = np.zeros((G, C)); np.add.at(gd, g, S)
            grad = np.r_[S.sum(0), gd.ravel()]
            pen = lam * (d ** 2).sum() + 1e-4 * (p[1:C] ** 2).sum()
            grad[C:] += 2 * lam * p[C:]; grad[1:C] += 2e-4 * p[1:C]
        return loss + pen, grad
    return f, x0, bnd


def lin_fit(M, gi, rows, kind, lam, G=6):
    f, x0, bnd = lin_obj(M, gi, rows, kind, lam, G); C = M.shape[0]
    res = minimize(f, x0, jac=True, method='L-BFGS-B', bounds=bnd, options=dict(maxiter=500))
    return dict(kind=kind, p=res.x, C=C, G=G, ok=bool(res.success), nit=int(res.nit))


def lin_apply(par, M, gi, rows):
    r = np.flatnonzero(rows); C = par['C']; p = par['p']
    cr = np.broadcast_to(p[:C], (len(r), C)) if par['kind'] == 'nnls' else p[:C][None, :] + p[C:].reshape(par['G'], C)[gi[r]]
    return np.einsum('nc,cnk->nk', cr, M[:, r])


def wnll(Z, rows):
    r = np.flatnonzero(rows); w = bawt(rows)[r]; Zr = Z[r]; return float(-(w * (Zr[np.arange(len(r)), y[r]] - logsumexp(Zr, 1))).sum())


def stack_readers(X, kind):
    """steps 1-4 replaced: fold-out fit with inner-fold lambda (BA-weighted NLL). Returns Z, info."""
    M = np.stack([X] + [A[nm][0] for nm in RN]); gi = CO[X.argmax(1)]; Z = X.copy(); info = []
    for k in range(5):
        trk = fold != k; scores = {}
        for lam in LAMS:
            s = 0.0
            for j in range(5):
                if j == k: continue
                par = lin_fit(M, gi, trk & (fold != j), kind, lam); te = fold == j
                Zj = np.zeros((N, 18)); Zj[te] = lin_apply(par, M, gi, te); s += wnll(Zj, te)
            scores[lam] = s
        lam = min(LAMS, key=lambda l: (scores[l], -l)); par = lin_fit(M, gi, trk, kind, lam)
        te = fold == k; Z[te] = lin_apply(par, M, gi, te)
        C = par['C']; p = par['p']
        info.append(dict(lam=lam, ok=par['ok'], mu=np.round(p[:C], 3).tolist(),
                         **({} if kind == 'nnls' else dict(coef_by_group=np.round(p[:C][None] + p[C:].reshape(6, C), 3).tolist()))))
    return Z, info


# ================= OVO pair meta (R2e-01) =================
P = lambda a, b: (L.index(a), L.index(b))
K10 = [P('gemini-3.7-flash', 'gemini-3.8-flash'), P('gpt-5.6-sol', 'gpt-5.6-terra'), P('claude-fable-5', 'glm-5.3'), P('kimi-k3', 'gpt-5.5'),
       P('gemini-3.7-flash', 'gemini-3.6-flash'), P('gpt-5.6-sol', 'gpt-5.6-luna'), P('claude-fable-5', 'glm-5.3-flash')]
K20 = K10 + [P('claude-opus-4-8', 'claude-sonnet-5'), P('gpt-5.6-terra', 'gpt-5.5'), P('gemini-3.6-flash', 'gemini-3.8-flash'),
             P('gpt-5.6-terra', 'gpt-5.6-luna'), P('claude-fable-5', 'claude-opus-5')]
assert len(set(map(frozenset, K20))) == 12


def ovo_feats(Z, X, rows, a, b):
    cols = [Z[rows, a] - Z[rows, b], X[rows, a] - X[rows, b]]
    for nm, lp, cov in FEATR:
        cols.append(lp[rows, a] - lp[rows, b])
        if cov is not None and not cov.all():
            cols.append(cov[rows].astype(float))
    return np.column_stack(cols)


def ovo(Z, X, pairs):
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    top2 = np.sort(np.argsort(-Z, 1)[:, :2], 1); out = Z.copy(); info = {}
    cw = np.bincount(y, minlength=18).astype(float)
    for a, b in pairs:
        lo, hi = min(a, b), max(a, b); route = (top2[:, 0] == lo) & (top2[:, 1] == hi); nm = f'{L[a]}|{L[b]}'; it = dict(routed=int(route.sum()), fit=[])
        for k in range(5):
            tr = route & (fold != k) & np.isin(y, [a, b]); te = route & (fold == k)
            na, nb = int((y[tr] == a).sum()), int((y[tr] == b).sum())
            if not te.any(): continue
            if tr.sum() < 20 or min(na, nb) < 5:
                it['fit'].append('skip'); continue
            Xtr = ovo_feats(Z, X, tr, a, b); sc = StandardScaler().fit(Xtr)
            sw = 1.0 / cw[y[tr]]; sw = sw / sw.mean()   # R55 code fix (after v0): mean-1 weights so C = 0.3 has sklearn's per-row meaning (v0 1/n: coef ~0.05, logs/diag_ovo.log)
            lr = LogisticRegression(C=0.3, max_iter=3000).fit(sc.transform(Xtr), (y[tr] == a).astype(int), sample_weight=sw)
            p = np.clip(lr.predict_proba(sc.transform(ovo_feats(Z, X, te, a, b)))[:, 1], 1e-6, 1 - 1e-6)
            r = np.flatnonzero(te); m = logsumexp(np.c_[Z[r, a], Z[r, b]], 1)
            out[r, a] = m + np.log(p); out[r, b] = m + np.log(1 - p); it['fit'].append(int(tr.sum()))
        info[nm] = it
    return out, info


# ================= DIR (R2e-06 ODIR, ref) =================
DLAMS = [1e-4, 1e-3, 1e-2, 1e-1]


def dir_obj(Lz, rows, lam):
    r = np.flatnonzero(rows); X_ = Lz[r]; Y = YOH[r]; w = bawt(rows)[r]; off = ~np.eye(18, dtype=bool)

    def f(p):
        W = p[:324].reshape(18, 18); bb = p[324:]; Z = X_ @ W.T + bb; lse = logsumexp(Z, 1)
        loss = -(w * ((Z * Y).sum(1) - lse)).sum(); Gz = w[:, None] * (np.exp(Z - lse[:, None]) - Y)
        gW = Gz.T @ X_; gb = Gz.sum(0)
        loss += lam * ((W[off] ** 2).sum() + (bb ** 2).sum()); gW = gW + 2 * lam * W * off; gb = gb + 2 * lam * bb
        return loss, np.r_[gW.ravel(), gb]
    return f


def dir_fit(Lz, rows, lam):
    res = minimize(dir_obj(Lz, rows, lam), np.r_[np.eye(18).ravel(), np.zeros(18)], jac=True, method='L-BFGS-B', options=dict(maxiter=1000))
    return res.x


def dir_apply(p, Lz):
    return Lz @ p[:324].reshape(18, 18).T + p[324:]


def dirc(Z):
    Lz = J.lsm(Z); out = Z.copy(); info = []; off = ~np.eye(18, dtype=bool)
    for k in range(5):
        trk = fold != k; sc = {}
        for lam in DLAMS:
            s = 0.0
            for j in range(5):
                if j == k: continue
                p = dir_fit(Lz, trk & (fold != j), lam); te = fold == j; Zj = np.zeros((N, 18)); Zj[te] = dir_apply(p, Lz[te]); s += wnll(Zj, te)
            sc[lam] = s
        lam = min(DLAMS, key=lambda l: (sc[l], -l)); p = dir_fit(Lz, trk, lam); te = fold == k; out[te] = dir_apply(p, Lz[te])
        W = p[:324].reshape(18, 18); info.append(dict(lam=lam, offdiag_rms=round(float(np.sqrt((W[off] ** 2).mean())), 5), diag_mean=round(float(np.diag(W).mean()), 3)))
    return out, info


# ================= pipeline (H64 run with the stacking switched) =================
def run69(X, stack='seq', ovo_pairs=None, use_dir=False, late=True, path=None):
    """stack: 'seq' (H64 nested62 x4) | 'hier' | 'nnls'; late=False stops after the reader steps (argmax)."""
    Z = X.copy(); info = {}
    rec = (lambda nm, lab: path.append((nm, paired(X.argmax(1), lab)))) if path is not None else (lambda nm, lab: None)
    if stack == 'seq':
        for nm in RN:
            lp, rows = H.READ[nm]; Z, ws = H.nested62(Z, lp, rows); info[nm] = ws
    else:
        Z, info['stack'] = stack_readers(Z, stack)
    rec(f'readers_{stack}', Z.argmax(1))
    if not late:
        return Z.argmax(1), info
    Z, ws, i49 = H.W49.nested(Z); info['H49'] = dict(w=ws); rec('H49_atlas8_gc', Z.argmax(1))
    Z, i61 = H.step61(Z); info['H61'] = i61; rec('H61_atlas14_gem', Z.argmax(1))
    Z, ig = H.step_glo(Z); rec('H53_glo', Z.argmax(1))
    if ovo_pairs is not None:
        Z, info['ovo'] = ovo(Z, X, ovo_pairs); rec('OVO', Z.argmax(1))
    if use_dir:
        Z, info['dir'] = dirc(Z); rec('DIR', Z.argmax(1))
    lab = Z.argmax(1)
    lab, _ = H.step_pair(Z, lab); rec('H43_pair', lab)
    lab = H.step_cell(Z, lab, rt=True, adk=True, lm=True); rec('H19_cell+H33_lm', lab)
    lab, nd = H.step_duel(Z, lab); info['duel_pairs'] = nd; rec('H31_duel4b', lab)
    return lab, info


fmt = H.fmt


def test():
    """gradient checks on small random data + OVO/DIR shape checks + H64 combined reproduction (K0)."""
    from scipy.optimize import check_grad
    rs = np.random.RandomState(0); ok = True
    M = rs.randn(5, N, 18) * 0.5; gi = rs.randint(0, 6, N); rows = fold != 0
    for kind in ('nnls', 'hier'):
        f, x0, _ = lin_obj(M, gi, rows, kind, 0.01); p0 = x0 + rs.randn(len(x0)) * 0.1
        e = check_grad(lambda p: f(p)[0], lambda p: f(p)[1], p0) / max(np.linalg.norm(f(p0)[1]), 1e-12); g_ok = e < 1e-4; ok &= g_ok
        par = lin_fit(M, gi, rows, kind, 0.01); dec = f(par['p'])[0] <= f(x0)[0] + 1e-12; ok &= dec
        log(f'test {kind}: rel grad err {e:.1e} ({g_ok}), fit lowers loss {f(x0)[0]:.4f} → {f(par["p"])[0]:.4f} ({dec}), converged {par["ok"]}')
    fd = dir_obj(J.lsm(Cq), rows, 0.01); p0 = np.r_[np.eye(18).ravel(), np.zeros(18)] + rs.randn(342) * 0.05
    e = check_grad(lambda p: fd(p)[0], lambda p: fd(p)[1], p0) / np.linalg.norm(fd(p0)[1]); g_ok = e < 1e-4; ok &= g_ok; log(f'test dir: rel grad err {e:.1e} ({g_ok})')
    # real-data runs print no BA / Δ (design 커밋 전 결과 없음): only finiteness, fold-wise lambda chosen, row mass kept
    Zs, inf = stack_readers(Cq, 'hier'); fin = bool(np.isfinite(Zs).all()); ok &= fin; log('test hier on Cq finite:', fin, 'conv', [i['ok'] for i in inf])
    Zo, io = ovo(Cq, Cq, K20); lse_ok = bool(np.allclose(logsumexp(Zo, 1), logsumexp(Cq, 1))); ok &= lse_ok
    log('test ovo K20 keeps row mass:', lse_ok, 'routed', {k: v['routed'] for k, v in io.items()})
    lab, _ = H.run(Cq, set(STEPS)); r = paired(Cq.argmax(1), lab); k0 = abs(r['delta'] - 0.0093) <= 0.0005; ok &= k0
    log('K0 H64 combined on Cq', fmt(r), '(card +0.0093) →', 'OK' if k0 else 'MISMATCH')
    lab2, _ = run69(Cq, 'seq'); same = bool((lab2 == lab).all()); ok &= same; log('K0 run69(seq) == H64 run:', same)
    log('== H69 TEST', 'PASS' if ok else 'FAIL')


def judge():
    res = {}
    for bname, X in (('Bn', Bn), ('Cq', Cq)):
        p0 = X.argmax(1); r = dict(base_ba=round(wba(y, p0), 4), single={}, arms={})
        for nm in STEPS:
            lab, _ = H.run(X, {nm}); r['single'][nm] = paired(p0, lab); log(bname, 'single', nm, fmt(r['single'][nm]))
        for kn, kp in (('OVO10', K10), ('OVO20', K20)):
            Zo, io = ovo(X, X, kp); r['single'][kn] = dict(paired(p0, Zo.argmax(1)), info=io); log(bname, 'single', kn, fmt(r['single'][kn]))
        Zd, idr = dirc(X); r['ref_DIR_alone'] = dict(paired(p0, Zd.argmax(1)), info=idr); log(bname, 'ref DIR alone', fmt(r['ref_DIR_alone']), idr)
        arms = {'M10': dict(stack='hier', ovo_pairs=K10), 'M20': dict(stack='hier', ovo_pairs=K20),
                'S0_H64': dict(stack='seq'), 'Hn': dict(stack='hier'), 'Nn': dict(stack='nnls'),
                'O10': dict(stack='seq', ovo_pairs=K10), 'O20': dict(stack='seq', ovo_pairs=K20)}
        for an, kw in arms.items():
            path = []; lab, inf = run69(X, path=path, **kw); q = paired(p0, lab)
            r['arms'][an] = dict(q, ba=round(wba(y, lab), 4), info=inf, path=[(nm, dict(delta=v['delta'], fix=v['fix'], brk=v['brk'])) for nm, v in path])
            log(f'[{bname}] arm {an}: {fmt(q)} | path', ' → '.join(f"{nm} {v['delta']:+.4f}" for nm, v in path))
        mk = min(('M10', 'M20'), key=lambda k: r['arms'][k]['delta']); MD = dict(stack='hier', ovo_pairs=K10 if mk == 'M10' else K20, use_dir=True)
        path = []; lab, inf = run69(X, path=path, **MD); r['arms'][f'{mk}+DIR'] = dict(paired(p0, lab), info=inf); log(f'[{bname}] ref {mk}+DIR: {fmt(r["arms"][mk + "+DIR"])}')
        for st in ('hier', 'nnls', 'seq'):
            lab, inf = run69(X, st, late=False); r['arms'][f'readers_only_{st}'] = dict(paired(p0, lab), info=inf); log(f'[{bname}] readers only {st}: {fmt(r["arms"][f"readers_only_{st}"])}')
        comb = r['arms'][mk]; mx_name = max(r['single'], key=lambda k: r['single'][k]['delta']); mx = r['single'][mx_name]['delta']
        T = mx + comb['two_sd']; ok = comb['delta'] >= T and comb['ci95'][0] > 0
        r['verdict_arm'] = mk; r['threshold'] = dict(max_single=mx_name, max_single_delta=mx, two_sd=comb['two_sd'], T=round(T, 4)); r['verdict'] = 'PASS' if ok else 'FAIL'
        r['ref_over_T'] = [an for an, v in r['arms'].items() if v['delta'] >= T and v['ci95'][0] > 0]
        log(f"[{bname}] 판정 판 {mk}: {fmt(comb)} vs T {T:.4f} (max 단독 {mx_name} {mx:+.4f} + 2SD) → {r['verdict']} | 참고 판 중 T 넘음: {r['ref_over_T']}")
        res[bname] = r
    line = ' | '.join(f"{k}: {res[k]['verdict']} — {res[k]['verdict_arm']} {fmt(res[k]['arms'][res[k]['verdict_arm']])} vs T {res[k]['threshold']['T']:.4f} "
                      f"(max 단독 {res[k]['threshold']['max_single']} {res[k]['threshold']['max_single_delta']:+.4f}), BA {res[k]['base_ba']} → {res[k]['arms'][res[k]['verdict_arm']]['ba']}"
                      for k in ('Bn', 'Cq'))
    res['line'] = '판정 입력 v21-H69: ' + line; log(res['line'])
    js = json.dumps(res, indent=1, default=lambda o: o.tolist() if hasattr(o, 'tolist') else str(o))
    (OUT / 'judge_h69.json').write_text(js); (HERE / 'judge_h69.json').write_text(js)


if __name__ == '__main__':
    test() if MODE69 == 'test' else judge()
