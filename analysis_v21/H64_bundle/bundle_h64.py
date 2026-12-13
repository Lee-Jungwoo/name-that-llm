"""v21-H64 (design.md, fixed before results): R74 combined proxy of the bundle stock over Bn and Cq (R78).

    OMP_NUM_THREADS=2 nice -n 10 .venv/bin/python -I -W ignore analysis_v21/H64_bundle/bundle_h64.py glo    > analysis_v21/H64_bundle/logs/glo_h64.log
    OMP_NUM_THREADS=2 nice -n 10 .venv/bin/python -I -W ignore analysis_v21/H64_bundle/bundle_h64.py self   > analysis_v21/H64_bundle/logs/self_h64.log
    OMP_NUM_THREADS=2 nice -n 10 .venv/bin/python -I -W ignore analysis_v21/H64_bundle/bundle_h64.py judge  > analysis_v21/H64_bundle/logs/judge_h64.log

Each step re-uses the code of its own card (imported, not rewritten); 'self' reproduces every card's own number first (K0-style code-equality probes).
"""
import json, sys, time
from pathlib import Path
import numpy as np, pandas as pd

HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]
OUT = ROOT / 'out/v21/H64'; OUT.mkdir(parents=True, exist_ok=True)
for p in ('analysis_v21/H54_cqerr', 'analysis_v21/H62_honestoof', 'analysis_v21/H63_honestoof2', 'analysis_v21/H49_q38atlas', 'analysis_v21/H61_atlas14',
          'analysis_v21/H38_v1cap', 'analysis_v21/H40_tokentrace', 'out/v21/H19/ds', 'analysis_v21/H19_resid_cell', 'analysis_v21/H17_resid',
          'analysis_v20/H20_sibclm', 'tools/eval', 'analysis_v21/H43_offpair', 'analysis_v21/H33_r2cpu', 'analysis_v21/H31_atlas/ext_kt'):
    sys.path.insert(0, str(ROOT / p))
T0 = time.time()


def log(*a):
    print(f'[{time.time() - T0:7.1f}s]', *a, flush=True)


MODE = sys.argv[1] if len(sys.argv) > 1 else 'judge'

# ---------------- H53 Glo (step 7): features + arm, into out/v21/H64 ----------------
import p0a  # noqa: E402  (H38: load_base, vs, X_lumibee, X_teddy, W, HREF, LABELS, paired)
LL_LUM = ROOT / 'analysis_v21/H38_v1cap/logs/ll_lum160.npy'
LL_GLO = OUT / 'll_Glo.npy'


def make_glo():
    from threadpoolctl import threadpool_limits
    import p0 as h40  # H40 p0.feats (fe483fb) unchanged, OUT redirected (as H53 did)
    h40.OUT = OUT
    if not (OUT / 'feats_Glo.npy').exists():
        h40.feats()
    tr, logA, y, fold = p0a.load_base(); n = len(y)
    Lf, Lr = p0a.X_lumibee(tr), p0a.X_teddy(160, tr); E = np.load(OUT / 'feats_Glo.npy')
    Xf, Xr = np.hstack([Lf, E]), np.hstack([Lr, E])
    ll = np.full((n, 18), np.nan)
    with threadpool_limits(2):
        for k in range(5):
            h = fold == k; ll[h] = p0a.vs.predict_pb115(Xf[~h], y[~h], Xr[h], 18); log('Glo fold', k)
    np.save(LL_GLO, ll); log('saved', LL_GLO)


if MODE == 'glo':
    make_glo(); sys.exit(0)

# ---------------- shared base ----------------
import cq_base  # noqa: E402
b = cq_base.load(); y, fold, G, J, LABELS, wba, Bn, Cq = (b[k] for k in ('y', 'fold', 'G', 'J', 'LABELS', 'wba', 'Bn', 'Cq'))
L = list(LABELS); N = len(y)
tr = pd.read_csv(ROOT / 'data/name-that-llm/train.csv'); ids = tr.id.astype(str).values; pid = tr.prompt_id.values
assert (np.array(L)[y] == tr.model.values).all() and list(p0a.LABELS) == L
allr = np.ones(N, bool)
paired = lambda a, c: J.paired(y, a, c, G, np.random.RandomState(0))

# ---- steps 1-4: H62 nested (verbatim) ----
GRID = np.round(np.arange(0, 3.0001, 0.05), 2)


def nested62(base, add, sel):
    out = base.copy(); ws = []; A = add * sel[:, None]
    for k in range(5):
        a = fold != k; bm = fold == k
        w = max(GRID, key=lambda w: (wba(y[a], (base[a] + w * A[a]).argmax(1)), -w)); ws.append(float(w)); out[bm] = base[bm] + w * A[bm]
    return out, ws


import cands_h62 as C62  # noqa: E402
import cands_h63 as C63  # noqa: E402
_c62 = C62.load_all(L, ids, tr.model.values); _c63 = C63.load_all(L, ids, tr.model.values, y, fold, G, wba)
READ = {}
for nm, src in (('sd_q14_seth', _c63), ('am_d_mt_lgb', _c63), ('jj_qwen3_1_7b_l24', _c62), ('rs_exp020_linear', _c62)):
    c = src[nm]; assert c['cols'] is None
    READ[nm] = (c['lp'], c['rows'])
del _c62, _c63
log('readers', {k: int(v[1].sum()) for k, v in READ.items()})

# ---- step 5: H49 ----
import weight_h49 as W49  # noqa: E402  (runs AB.base on import; FEAT, nested)
assert np.allclose(W49.Cq, Cq) and np.allclose(W49.Bn, Bn)

# ---- step 6: H61 ----
import judge_h61 as J61  # noqa: E402
_V61 = J61.read_kernel(ROOT / 'out/v21/H61/kernel_out_p0b')
_pos = {s: i for i, s in enumerate(ids)}; _rr = np.array([_pos[s] for s in J61.IDS['gem']])
X61 = np.full((N, 4), np.nan); X61[_rr] = _V61; OK61 = np.isfinite(X61).all(1); Xn61 = X61 - X61.mean(1, keepdims=True)


def step61(Z):
    top2 = np.argsort(-Z, 1)[:, :2]; want = np.isin(top2, J61.COLS).any(1); sel = want & OK61
    o, ws = J61.fuse(dict(y=y, fold=fold, wba=wba, Cq=Z), Xn61, sel, y)
    return o, dict(w=ws, n_sel=int(sel.sum()), n_unscored=int((want & ~OK61).sum()))


# ---- step 7: H53 Glo as V1 delta swap ----
ll_lum = np.load(LL_LUM); ll_glo = np.load(LL_GLO) if LL_GLO.exists() else None
GLM = [L.index('glm-5.3'), L.index('glm-5.3-flash')]


def v1_delta(Z, ll, rows):
    """H38 p0a.update without argmax: the delta added to Z[rows]."""
    frac = np.arange(len(rows)) / N; ramp = np.clip((frac - 0.30) / 0.10, 0, 1); s = ll[rows]
    d, info = p0a.vs.compute_hybrid_delta(Z, s, L, p0a.W, p0a.HREF, hybrid_alpha=0.55, marg_w=1.2, marg_href=0.90)
    return d + 0.10 * ramp[:, None] * (info['w3'] * p0a.vs.marginal_logodds(s, L) - info['w18'] * s)


def step_glo(Z, cover=0.247):
    order = np.argsort(-np.exp(Z)[:, GLM].sum(1), kind='stable'); rows = order[:int(round(cover * N))]
    o = Z.copy(); o[rows] += v1_delta(Z, ll_glo, rows) - v1_delta(Z, ll_lum, rows); return o, dict(rows=len(rows))


# ---- step 8: H43 pair step ----
import measure_h43 as M43  # noqa: E402
H43 = dict(np.load(ROOT / 'out/v21/H43/head_E1.npz'))


def step_pair(Z, cur):
    R = M43.routing(Z); new, info = M43.pair_step(Z, cur, fold, R, H43, w=M43.W)
    return new, {g: int(R[g].sum()) for g in R}


# ---- steps 9-10: H19 cell (+ H33 LM term) ----
import h19core as C  # noqa: E402  (shipped copy)
from build_assets import fit_rt, m3_groups, FAMCLS  # noqa: E402
_ref = np.load(ROOT / 'out/v21/H19/ds/h19_ref.npz'); assert (_ref['ids'].astype(str) == ids).all()
S19, T19 = _ref['S'], _ref['T']; ADK = {f: _ref[f'adk_{f}'] for f in C.ADK_FAMS}
_, _, META = C.load_heads(str(ROOT / 'out/v21/H19/ds')); G3 = m3_groups(pid); X19 = np.c_[S19, C.rel(S19, G3), T19]
LMP = dict(np.load(ROOT / 'out/v21/H33/head_lm_oof.npz'))
FAMCOLS = {f: [L.index(c) for c in META['classes'][f]] for f in C.FAMS}
import measure_h17 as M17  # noqa: E402
assert all(FAMCOLS[f] == M17.FAMS[f] for f in C.FAMS), 'class order'
RT = {}
for k in range(5):
    RT[k] = {}
    for f in C.FAMS:
        m = (fold != k) & np.isin(y, [L.index(c) for c in FAMCLS[f]])
        RT[k][f] = fit_rt(X19[m], np.array([FAMCLS[f].index(L[v]) for v in y[m]]), pid[m])[0]
RTP = {}
for k in range(5):
    r = np.flatnonzero(fold == k)
    for f in C.FAMS:
        RTP.setdefault(f, np.zeros((N, len(FAMCOLS[f]))))[r] = C.lr_proba(X19[r], RT[k][f])
log('H19 rt heads fitted')


def step_cell(Z, cur, rt=True, adk=True, lm=False, w=C.W, maxch=C.MAXCH):
    """h19core.decide / H33 decide_h19lm per fold (same arithmetic), terms selectable."""
    new = cur.copy()
    for k in range(5):
        fk = fold == k
        for f in C.FAMS:
            cols = FAMCOLS[f]; rows = np.flatnonzero(fk & np.isin(cur, cols))
            if not len(rows): continue
            s = Z[rows][:, cols].copy()
            if rt: s = s + w * np.log(RTP[f][rows] + 1e-9)
            if adk and f in ADK: s = s + w * np.log(ADK[f][rows] + 1e-9)
            if lm: s = s + w * np.log(LMP[f][rows] + 1e-9)
            cand = np.asarray(cols)[s.argmax(1)]
            if (cand != cur[rows]).sum() / len(rows) <= maxch: new[rows] = cand
    return new


# ---- step 11: H31 4B duel ----
from atlas_rules import WEIGHT, MAX_GAP, fit_pairs, compare, read_train  # noqa: E402
from kimi_plan import can_write  # noqa: E402
_AD = ROOT / 'out/v21/H31/atlas4b'; _cfg = json.loads((_AD / 'atlas_config.json').read_text()); _labs = sorted(_cfg['labels'])
_t, LL4, _ans = read_train(ROOT / 'data/name-that-llm/train.csv', _AD / 'oof_all.parquet', _labs, _cfg['labels'])
assert (_t.id.astype(str).values == ids).all()
LL4 = LL4[:, [_labs.index(l) for l in L]]
from tokenizers import Tokenizer  # noqa: E402
_tok = Tokenizer.from_file('/home/ubuntu/.cache/huggingface/hub/models--Qwen--Qwen3-8B-Base/snapshots/49e3418fbbbca6ecbdf9608b4d22e5a407081db4/tokenizer.json')
LEN4 = np.array([min(len(t.ids) + 1, _cfg['max_len']) for t in _tok.encode_batch(tr.text.tolist(), add_special_tokens=False)])
PRM4 = {j: fit_pairs(LL4[fold != j], y[fold != j], LEN4[fold != j]) for j in range(5)}
SKIP4 = np.array([c.startswith(('glm-', 'gpt-')) or c == 'kimi-k3' for c in L])
TXT = tr.text.tolist()


def step_duel(Z, cur):
    order = np.argsort(-Z, 1, kind='stable')[:, :2]; a, bb = order.T; gap = Z[np.arange(N), a] - Z[np.arange(N), bb]
    use = ~SKIP4[a] & ~SKIP4[bb] & (gap < MAX_GAP) & (cur == a)
    rows = np.array([i for i in np.flatnonzero(use) if can_write(L[bb[i]], TXT[i])], dtype=np.int64)
    new = cur.copy()
    if not len(rows): return new, 0
    pairs = order[rows]; d = np.full(len(rows), np.nan)
    for j in range(5):
        pos = fold[rows] == j; ix = rows[pos]
        if pos.any(): d[pos] = compare(PRM4[j], pairs[pos], LEN4[ix], LL4[ix[:, None], pairs[pos]])
    ch = gap[rows] - WEIGHT * d < 0; new[rows[ch]] = pairs[ch, 1]
    return new, int(len(rows))


# ---------------- pipeline ----------------
STEPS = ['sd_q14_seth', 'am_d_mt_lgb', 'jj_qwen3_1_7b_l24', 'rs_exp020_linear', 'H49_atlas8_gc', 'H61_atlas14_gem', 'H53_glo',
         'H43_pair', 'H19_cell', 'H33_lm', 'H31_duel4b']
KSUB = ['H53_glo', 'H43_pair', 'H19_cell', 'H33_lm']   # design 4 (r2): Kaggle CPU subset


def run(X, use, path=None):
    """apply the steps in `use` in A order (design 3) on base X; returns final labels and info."""
    Z = X.copy(); info = {}
    rec = (lambda nm, lab: path.append((nm, paired(X.argmax(1), lab)))) if path is not None else (lambda nm, lab: None)
    for nm in STEPS[:4]:
        if nm in use:
            lp, rows = READ[nm]; Z, ws = nested62(Z, lp, rows); info[nm] = ws; rec(nm, Z.argmax(1))
    if 'H49_atlas8_gc' in use:
        Z, ws, i49 = W49.nested(Z); info['H49_atlas8_gc'] = dict(w=ws, sel=i49); rec('H49_atlas8_gc', Z.argmax(1))
    if 'H61_atlas14_gem' in use:
        Z, i61 = step61(Z); info['H61_atlas14_gem'] = i61; rec('H61_atlas14_gem', Z.argmax(1))
    if 'H53_glo' in use:
        Z, ig = step_glo(Z); info['H53_glo'] = ig; rec('H53_glo', Z.argmax(1))
    lab = Z.argmax(1)
    if 'H43_pair' in use:
        lab, ip = step_pair(Z, lab); info['H43_pair'] = ip; rec('H43_pair', lab)
    if 'H19_cell' in use or 'H33_lm' in use:
        lab = step_cell(Z, lab, rt='H19_cell' in use, adk='H19_cell' in use, lm='H33_lm' in use); rec('H19_cell+H33_lm', lab)
    if 'H31_duel4b' in use:
        lab, nd = step_duel(Z, lab); info['H31_duel4b'] = dict(pairs=nd); rec('H31_duel4b', lab)
    return lab, info


def fmt(r):
    return f"Δ {r['delta']:+.4f} [{r['ci95'][0]:+.4f}, {r['ci95'][1]:+.4f}] 고침 {r['fix']} / 망침 {r['brk']} (2SD {r['two_sd']:.4f})"


def selfcheck():
    """reproduce each card's own number with this file's step code (K0 probes; tolerance 0.001)."""
    res = {}
    tr0, logA0, y0, fold0 = J.load_base(); assert (y0 == y).all() and (fold0 == fold).all()
    p = step_cell(logA0, logA0.argmax(1)); res['H19_P1_on_B0'] = paired(logA0.argmax(1), p)             # card +0.0115
    p2 = step_cell(logA0, logA0.argmax(1), lm=True); res['H33_L2_on_B0'] = paired(logA0.argmax(1), p2)  # card +0.0159
    pp, _ = step_pair(logA0, logA0.argmax(1)); p3 = step_cell(logA0, pp); res['H43_E1_comb_on_B0'] = paired(logA0.argmax(1), p3)  # card +0.0126
    BQ = b['B'] if False else None
    import atlas_base as AB
    bb = AB.base(); BQ = bb['BQ']
    pd_, nd = step_duel(BQ, BQ.argmax(1)); res['H31_duel_on_BQ'] = dict(paired(BQ.argmax(1), pd_), pairs=nd)  # card +0.0011, 175 pairs
    res['H49_on_Cq'] = paired(Cq.argmax(1), W49.nested(Cq)[0].argmax(1))                                   # card +0.0008
    res['H61_on_Cq'] = paired(Cq.argmax(1), step61(Cq)[0].argmax(1))                                       # card +0.0022
    for nm in STEPS[:4]:
        lp, rows = READ[nm]; res[f'{nm}_on_Cq'] = paired(Cq.argmax(1), nested62(Cq, lp, rows)[0].argmax(1))  # card +0.0063 +0.0019 +0.0019 +0.0015
    # H53: update(logA_p0a, lum) vs update(lum) + (dGlo - dlum) on H53 frame (card +0.0045, 17/5)
    trp, logAp, yp, foldp = p0a.load_base(); assert (yp == y).all()
    order = np.argsort(-np.exp(logAp)[:, GLM].sum(1), kind='stable'); rows = order[:int(round(0.247 * N))]
    ul = p0a.update(logAp, ll_lum, rows, N); ug = p0a.update(logAp, ll_glo, rows, N)
    mine = logAp.copy(); mine[rows] += v1_delta(logAp, ll_glo, rows); mine = mine.argmax(1)
    res['H53_glo_vs_lum_p0a'] = paired(ul, ug); res['H53_mine_equals_update'] = bool((mine == ug).all())
    card = {'H19_P1_on_B0': 0.0115, 'H33_L2_on_B0': 0.0159, 'H43_E1_comb_on_B0': 0.0126, 'H31_duel_on_BQ': 0.0011, 'H49_on_Cq': 0.0008,
            'H61_on_Cq': 0.0022, 'sd_q14_seth_on_Cq': 0.0063, 'am_d_mt_lgb_on_Cq': 0.0019, 'jj_qwen3_1_7b_l24_on_Cq': 0.0019,
            'rs_exp020_linear_on_Cq': 0.0015, 'H53_glo_vs_lum_p0a': 0.0045}
    ok = {}
    for k, v in card.items():
        ok[k] = abs(res[k]['delta'] - v) <= 0.001; log(f'K0 {k}: {fmt(res[k])} card {v:+.4f} →', 'OK' if ok[k] else 'MISMATCH')
    log('H53 delta form equals p0a.update:', res['H53_mine_equals_update'])
    res['ok'] = ok; res['all_ok'] = bool(all(ok.values()) and res['H53_mine_equals_update'])
    (OUT / 'self_h64.json').write_text(json.dumps(res, indent=1, default=str)); log('selfcheck all_ok', res['all_ok'])
    return res


def judge():
    res = {}
    for bname, X in (('Bn', Bn), ('Cq', Cq)):
        p0 = X.argmax(1); r = dict(base_ba=round(wba(y, p0), 4), single={})
        for nm in STEPS:
            lab, inf = run(X, {nm}); r['single'][nm] = dict(paired(p0, lab), info=inf); log(bname, 'single', nm, fmt(r['single'][nm]))
        path = []; lab, inf = run(X, set(STEPS), path); comb = paired(p0, lab)
        r['combined'] = dict(comb, info=inf, ba=round(wba(y, lab), 4)); r['path'] = [(nm, dict(delta=q['delta'], fix=q['fix'], brk=q['brk'])) for nm, q in path]
        mx_name = max(STEPS, key=lambda k: r['single'][k]['delta']); mx = r['single'][mx_name]['delta']
        T = mx + comb['two_sd']; ok = comb['delta'] >= T and comb['ci95'][0] > 0
        r['threshold'] = dict(max_single=mx_name, max_single_delta=mx, two_sd=comb['two_sd'], T=round(T, 4))
        r['verdict'] = 'PASS' if ok else 'FAIL'
        labK, _ = run(X, set(KSUB)); r['ref_Ksub'] = paired(p0, labK)
        labH, _ = run(X, {'H19_cell'}); r['ref_comb_minus_H19'] = paired(labH, lab)
        log(f"[{bname}] BA {r['base_ba']} → {r['combined']['ba']} | 합친 {fmt(comb)} vs T {T:.4f} (= max 단독 {mx_name} {mx:+.4f} + 2SD) → {r['verdict']}")
        log(f"[{bname}] path", ' → '.join(f"{nm} {q['delta']:+.4f}" for nm, q in r['path']))
        log(f"[{bname}] ref K부분집합 {fmt(r['ref_Ksub'])} | 합친 − H19 단독 {fmt(r['ref_comb_minus_H19'])}")
        res[bname] = r
    line = ' | '.join(f"{k}: {res[k]['verdict']} — 합친 {fmt(res[k]['combined'])} vs T {res[k]['threshold']['T']:.4f} "
                      f"(max 단독 {res[k]['threshold']['max_single']} {res[k]['threshold']['max_single_delta']:+.4f}), BA {res[k]['base_ba']} → {res[k]['combined']['ba']}"
                      for k in ('Bn', 'Cq'))
    res['line'] = '판정 입력 v21-H64: ' + line; log(res['line'])
    (OUT / 'judge_h64.json').write_text(json.dumps(res, indent=1, default=str)); (HERE / 'judge_h64.json').write_text(json.dumps(res, indent=1, default=str))
    return res


if __name__ == '__main__':
    if MODE == 'self':
        selfcheck()
    elif MODE == 'judge':
        s = json.loads((OUT / 'self_h64.json').read_text())
        if not s['all_ok']: log('WARNING selfcheck not all OK — see self_h64.json (R55: code-equality only)')
        judge()
