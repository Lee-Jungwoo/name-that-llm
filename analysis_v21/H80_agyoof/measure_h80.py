"""v21-H80 (design in analysis_v21/H80_agyoof/design.md, fixed before results): agy R2 (R2E) + agy R1 (R1E) public honest OOF over **Bn** (main),
guard Bnl (= Bn + lora24 nested, A-overlap), Cq / low25 for reference. nested / g3_rho / split_gate copied verbatim from v21-H63 measure_h63.py
(that module runs on import); verdict rule = H62/H63 with base Bn instead of Cq.
    OMP_NUM_THREADS=2 nice -n 10 .venv/bin/python -I -W ignore analysis_v21/H80_agyoof/measure_h80.py gates   > analysis_v21/H80_agyoof/logs/gates_h80.log
    OMP_NUM_THREADS=2 nice -n 10 .venv/bin/python -I -W ignore analysis_v21/H80_agyoof/measure_h80.py measure > analysis_v21/H80_agyoof/logs/measure_h80.log
"""
import json, sys, hashlib, pickle
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(ROOT / 'analysis_v21/H54_cqerr')); sys.path.insert(0, str(ROOT / 'analysis_v21/H44_mounted'))
import cq_base  # noqa: E402
import cands_h44 as C44  # noqa: E402
import cands_h80 as CC  # noqa: E402
MODE = sys.argv[1] if len(sys.argv) > 1 else 'gates'
b = cq_base.load(); y, fold, G, J, LABELS, wba, Bn, Cq, Q = (b[k] for k in ('y', 'fold', 'G', 'J', 'LABELS', 'wba', 'Bn', 'Cq', 'Q'))
tr = pd.read_csv(ROOT / 'data/name-that-llm/train.csv'); ids = tr.id.astype(str).values; N = len(y)
assert (np.array(LABELS)[y] == tr.model.values).all()
allr = np.ones(N, bool)
GRID = np.round(np.arange(0, 3.0001, 0.05), 2)
CACHE = ROOT / 'out/v21/H80/cands_h80.pkl'


def nested(base, add, sel, cols=None):
    """bare H34 nested, grid 0..3/0.05; add only on rows `sel` (and columns `cols` if given); BA on all rows of fold != k."""
    out = base.copy(); ws = []
    A = add if cols is None else np.where(np.isin(np.arange(18), cols)[None, :], add, 0.0)
    A = A * sel[:, None]
    for k in range(5):
        a = fold != k; bm = fold == k
        w = max(GRID, key=lambda w: (wba(y[a], (base[a] + w * A[a]).argmax(1)), -w)); ws.append(float(w)); out[bm] = base[bm] + w * A[bm]
    return out, ws


def g3_rho(lp, cols, rs, nrep=200, rows=None):
    """true-prompt-group signature: var over prompts of per-prompt column means, vs label-stratified within-fold pseudo-groups (H62; rows= restricts)."""
    X = lp if cols is None else lp[:, cols]
    m_ = allr if rows is None else rows
    ug, gi = np.unique(G[m_], return_inverse=True); X = X[m_]; fo, yy = fold[m_], y[m_]
    def stat(gidx):
        s = np.zeros((len(ug), X.shape[1])); n = np.bincount(gidx, minlength=len(ug))[:, None]
        np.add.at(s, gidx, X); m = s / n; return float(m.var(0).mean())
    t = stat(gi); null = []
    cells = [np.flatnonzero((fo == k) & (yy == c)) for k in range(5) for c in range(18)]
    for _ in range(nrep):
        g2 = gi.copy()
        for cl in cells:
            if len(cl) > 1: g2[cl] = gi[rs.permutation(cl)]
        null.append(stat(g2))
    return round(t / float(np.median(null)), 3)


def split_gate(fo, rows):
    k = rows & (fo >= 0)
    if k.sum() == 0: return dict(known=False)
    cross = int(sum(len(set(fo[k & (G == g)])) > 1 for g in np.unique(G[k])))
    ct = pd.crosstab(fo[k], fold[k]); same = bool(((ct > 0).sum(1) == 1).all() and ((ct > 0).sum(0) == 1).all())
    return dict(known=True, n_known=int(k.sum()), prompts_crossing=cross, same_as_B0=same, b0_folds=sorted(set(fold[k].tolist())))


# ---------- candidates (cached: our LR heads take minutes) ----------
if CACHE.exists() and MODE == 'measure':
    CAND = pickle.load(open(CACHE, 'rb'))
else:
    CAND = CC.load_all(LABELS, ids, tr.model.values, y, fold, G, wba); CACHE.parent.mkdir(parents=True, exist_ok=True); pickle.dump(CAND, open(CACHE, 'wb'))


def mean_of(names, nm, card):
    lp = CC.lsm(sum(CAND[n]['lp'] for n in names) / len(names))
    CAND[nm] = dict(card=card, lp=lp, cols=None, kind='mean', src='mean of ' + ' + '.join(names), lab_src='-', fold=np.full(N, -1), rows=allr, parts=names)


mean_of(['rl_gemma2_9b_v5', 'rl_glm4_9b_v5'], 'rl_v5_mean2', 'R2E-03')
mean_of(['rl_gemma2_9b_v5', 'rl_glm4_9b_v5', 'rl_qemb8b_v5', 'rl_q14b_v5'], 'rl_v5_mean4', 'R2E-03/07/R1E-10')
mean_of(['su_encoder', 'su_sparse'], 'su_mean2', 'R2E-10/R1E-15')
mean_of(['lz_rob_s43', 'lz_rob_s44'], 'lz_rob_mean2', 'R1E-16')
REF = {'rl_qemb8b_v4': 'older version of rl_qemb8b_v5', 'ay_g4deep_ref': 'author bf16 re-forward of ay_g4deep (R76 reference)'}
PARTIAL_ONE_FOLD = set()
WEAK = {k for k in CAND if k.startswith(('rl_ref_', 'rl_stylo', 'rl_track1', 'rl_q4b_lp', 'abh_loglik', 'dh_', 'wm_', 'ra_', 'pd_', 'nk_glm53', 'mm_affix', 'mm_skeleton', 'mm_style', 'su_sparse'))}

# ---------- gates ----------
rs3 = np.random.RandomState(3)
L24 = C44.stackfile((ROOT / 'out/v21/H63/dl/lv') / 'notebook-inputs/notebook-inputs/ntl-lora24-fivefold-training/lora24_oof.npz', ids, LABELS, 'plain', 0)[0]
SELF = {'_self_Bn': (Bn, None), '_self_q38r4': (Q, None), '_self_lora24': (L24, None)}
gate = {}
print('self-check G3 rho (honest row-wise readers should be >= 0.5):', {k: g3_rho(v[0], None, rs3) for k, v in SELF.items()}, flush=True)
for k, c in CAND.items():
    lp, cols, rows = c['lp'], c['cols'], c['rows']
    pc = lp[rows].argmax(1) if cols is None else np.asarray(cols)[lp[rows][:, cols].argmax(1)]
    yy = y[rows]; infam = np.ones(len(yy), bool) if cols is None else np.isin(yy, cols)
    acc = float((pc[infam] == yy[infam]).mean()); thr = 0.14     # addendum 1 (before results): G0 = 0.14 for every line (H62 WEAK meaning)
    ours = 'our B0 LR head' in c['src']                              # our own heads are aligned by construction
    g0 = ours or acc >= thr; acc_txt = f'acc {acc:.3f} >= {thr}' + (' (our head: aligned by construction)' if ours else '') + ('' if cols is None else ' (in-family rows)')
    for extra in ('csv_argmax_agree',):
        if extra in c: acc_txt += f' | {extra} {c[extra]:.4f}'
    if 'pred_col' in c: acc_txt += f" | pred col agree {float((np.array(LABELS)[lp.argmax(1)] == c['pred_col']).mean()):.4f}"
    sg = split_gate(c['fold'], rows) if 'parts' not in c else dict(known='parts', parts=c['parts'])
    if 'prompts_file' in c: sg['prompts_file_eq_train_prompt'] = float((c['prompts_file'] == G.astype(str)).mean())
    rho = g3_rho(lp, cols, rs3, rows=None if rows.all() else rows)
    if not rows.all() and sg.get('known') is True and len(sg['b0_folds']) == 1: PARTIAL_ONE_FOLD.add(k)
    gate[k] = dict(card=c['card'], src=c['src'], lab_src=c['lab_src'], kind=c['kind'], rows=int(rows.sum()), G0=bool(g0), G0_txt=acc_txt, G2=sg, G3_rho=rho, G3=bool(rho >= 0.5), ref=REF.get(k))
    print(k, json.dumps(gate[k], default=str), flush=True)
print('ay_g4deep vs ref argmax agree', round(float((CAND['ay_g4deep']['lp'].argmax(1) == CAND['ay_g4deep_ref']['lp'].argmax(1)).mean()), 4))
print('train.csv sha256', hashlib.sha256((ROOT / 'data/name-that-llm/train.csv').read_bytes()).hexdigest())
print('partial rows inside one B0 fold:', sorted(PARTIAL_ONE_FOLD))
json.dump(gate, open(HERE / 'fmt_h80.json', 'w'), indent=1, default=str)
if MODE == 'gates':
    sys.exit(0)

# ---------- judgement (H62/H63 rule, base = Bn) ----------
Bnl, wl = nested(Bn, L24, allr); srt = np.sort(Bn, 1); low25 = (srt[:, -1] - srt[:, -2]) <= np.quantile(srt[:, -1] - srt[:, -2], 0.25)
res = dict(Bn=round(wba(y, Bn.argmax(1)), 4), Cq=round(wba(y, Cq.argmax(1)), 4), Bnl=round(wba(y, Bnl.argmax(1)), 4), Bnl_w=wl)
print('\nBn', res['Bn'], '| Bnl', res['Bnl'], wl, '| Cq', res['Cq'], flush=True)
for k in list(CAND) + ['_self_q38r4', '_self_lora24']:
    if k.startswith('_self'):
        lp, cols, rows = SELF[k][0], None, allr; gk = dict(G0=True, G2=dict(known=False), G3=True)
    else:
        c = CAND[k]; lp, cols, rows = c['lp'], c['cols'], c['rows']; gk = gate[k]
    sel = rows.copy(); pc = lp.argmax(1)
    r = dict(card=CAND[k]['card'] if k in CAND else 'self', n_sel=int(sel.sum()))
    eb, ec = (Bn[rows].argmax(1) != y[rows]).astype(float), (pc[rows] != y[rows]).astype(float)
    r.update(ba_single=round(wba(y[rows], pc[rows]), 4), agree=round(float((Bn[rows].argmax(1) == pc[rows]).mean()), 4),
             err_phi=round(float(np.corrcoef(eb, ec)[0, 1]), 4), acc_on_Bn_wrong=round(float(1 - ec[eb == 1].mean()), 4))
    r['leak'] = bool(r['ba_single'] > 0.76) and cols is None
    out = {}
    for tag, base in (('over_Bn', Bn), ('over_Bnl', Bnl), ('over_Cq_ref', Cq)):
        Cc, w = nested(base, lp, sel, cols); out[tag] = dict(w=w, **J.paired(y, base.argmax(1), Cc.argmax(1), G, np.random.RandomState(62)))
        if tag == 'over_Bn' and not rows.all():
            out['over_Bn_rows_only_ref'] = dict(ba_base=round(wba(y[rows], Bn[rows].argmax(1)), 4), ba_new=round(wba(y[rows], Cc[rows].argmax(1)), 4))
    Cc, w = nested(Bn, lp, sel & low25, cols); out['over_Bn_low25_ref'] = dict(w=w, **J.paired(y, Bn.argmax(1), Cc.argmax(1), G, np.random.RandomState(62)))
    r.update(out)
    o, g = out['over_Bn'], out['over_Bnl']; gates_ok = gk['G0'] and gk['G3'] and not r['leak'] and (gk['G2'].get('prompts_crossing', 0) == 0)
    core = o['delta'] >= o['two_sd'] and o['ci95'][0] > 0 and g['delta'] > 0
    if not gates_ok: v = 'GATE-FAIL'
    elif k in PARTIAL_ONE_FOLD: v = 'NO-PROXY(one B0 fold; see supp)'
    elif core:
        v = 'PASS' + ('(strong)' if o['delta'] >= 1.5 * o['two_sd'] else '')
        if gk['G2'].get('known') is False: v += '(split unconfirmed)'
    elif o['delta'] > 0 and o['ci95'][0] > -0.002: v = 'BUNDLE'
    else: v = 'FAIL'
    if k in REF or k.startswith('_self'): v = 'REF:' + v
    r['verdict'] = v; res[k] = r
    print(k, v, json.dumps(r), flush=True)

# ---------- partial rows inside one B0 fold: inner GroupKFold(5) nested within those rows (H63 supp_nv form, judged by same rule on those rows) ----------
for k in sorted(PARTIAL_ONE_FOLD):
    c = CAND[k]; R = np.flatnonzero(c['rows']); yy, gg = y[R], G[R]; inner = list(GroupKFold(5).split(R, groups=gg))
    def nest(base, add, cols=c['cols']):
        A = add if cols is None else np.where(np.isin(np.arange(18), cols)[None, :], add, 0.0); out = base.copy(); ws = []
        for a, bm in inner:
            w = max(GRID, key=lambda w: (wba(yy[a], (base[a] + w * A[a]).argmax(1)), -w)); ws.append(float(w)); out[bm] = base[bm] + w * A[bm]
        return out, ws
    BnR = Bn[R]; BnlR, _ = nest(BnR, L24[R], None)
    o = dict(zip(('new', 'w'), nest(BnR, c['lp'][R]))); og = nest(BnlR, c['lp'][R])[0]
    s = dict(rows=len(R), prompts=int(len(np.unique(gg))), w=o['w'], over_Bn=J.paired(yy, BnR.argmax(1), o['new'].argmax(1), gg, np.random.RandomState(62)),
             over_Bnl=J.paired(yy, BnlR.argmax(1), og.argmax(1), gg, np.random.RandomState(62)),
             self_q38r4_over_Bn=J.paired(yy, BnR.argmax(1), nest(BnR, Q[R], None)[0].argmax(1), gg, np.random.RandomState(62)))
    ob = s['over_Bn']; s['verdict_rows'] = 'PASS' if (ob['delta'] >= ob['two_sd'] and ob['ci95'][0] > 0 and s['over_Bnl']['delta'] > 0) else ('BUNDLE' if ob['delta'] > 0 and ob['ci95'][0] > -0.002 else 'FAIL')
    res[k]['supp_rows'] = s; res[k]['verdict'] = f"{s['verdict_rows']}(rows-only {len(R)})"; print('supp', k, json.dumps(s), flush=True)

# ---------- R1E-02 swap line: arbaazk q14v2 in place of q14v5 in B's spine (atlas_base B lines, q14 replaced) ----------
def build_B(q14):
    tr_, S0m, y_, fold_ = J.load_base()
    Rr = {n: J.lsm(np.load(ROOT / f'out/v20/H7/kaushik_ref/judge_{n}/{n}_oof_B0.npz')['logits'].astype(np.float64)) for n in J.READERS}
    if q14 is not None: Rr['q14v5'] = q14
    spine = J.lsm((3 * Rr['q14v5'] + 2 * Rr['q8v5'] + Rr['ll8v5']) / 6)
    bank = np.load(ROOT / 'out/v20/H9/dl/stage1_10model_oof_bank.npz', allow_pickle=True)
    bl = [str(x) for x in bank['labels']]; perm = [bl.index(l) for l in LABELS]
    pos = {s: i for i, s in enumerate(bank['ids'].astype(str))}; ix = np.array([pos[s] for s in ids])
    def lp_(p):
        p = p[ix][:, perm].astype(np.float64)
        return J.lsm(p) if p.min() < 0 else np.log(np.clip(p / p.sum(1, keepdims=True), 1e-6, 1))
    nq8 = lp_(bank['m_nq8']); pb = np.load(ROOT / 'out/v21/H5/dl/pb115_L160_max_diverse_oofs.npz', allow_pickle=False); PBmt = lp_(pb['mt_lr'])
    S1, w1 = b['nested'](spine, nq8, allr); B_, w2 = b['nested'](S1, PBmt, allr)
    return J.lsm(B_ / 3.0), Rr['q14v5'], (w1, w2)
Bn0, q14v5, w0 = build_B(None); assert np.allclose(Bn0, Bn), 'swap self-check: B rebuild != Bn'
Bsw, _, wsw = build_B(CAND['ab_q14v2']['lp'])
sw = dict(ba_single_q14v5_ours=round(wba(y, q14v5.argmax(1)), 4), ba_single_ab_q14v2=round(wba(y, CAND['ab_q14v2']['lp'].argmax(1)), 4),
          argmax_agree=round(float((q14v5.argmax(1) == CAND['ab_q14v2']['lp'].argmax(1)).mean()), 4), w_orig=w0, w_swap=wsw,
          swap_over_Bn=J.paired(y, Bn.argmax(1), Bsw.argmax(1), G, np.random.RandomState(62)))
Bswl, _ = nested(Bsw, L24, allr); sw['swap_over_Bnl'] = J.paired(y, Bnl.argmax(1), Bswl.argmax(1), G, np.random.RandomState(62))
d, tsd, lo = sw['swap_over_Bn']['delta'], sw['swap_over_Bn']['two_sd'], sw['swap_over_Bn']['ci95'][0]
sw['verdict'] = 'SWAP-GAIN' if (d >= tsd and lo > 0) else ('SWAP-OK(no loss)' if d > -tsd else 'SWAP-LOSS')
res['ab_q14v2_swap'] = sw; print('ab_q14v2_swap', json.dumps(sw), flush=True)

res['verdicts'] = {k: res[k]['verdict'] for k in res if isinstance(res[k], dict) and 'verdict' in res[k]}
print('\nverdicts', json.dumps(res['verdicts'], indent=0))
json.dump(res, open(HERE / 'measure_h80.json', 'w'), indent=1, default=str)
np.savez_compressed(ROOT / 'out/v21/H80/our_heads_h80.npz', **{k: CAND[k]['lp'] for k in CAND if 'our B0 LR head' in CAND[k]['src']})
