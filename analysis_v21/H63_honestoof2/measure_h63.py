"""v21-H63 (design de44d9a + addendum 1, thresholds = v21-H62 fixed before results): R1 agy 14 cards over Cq (R78) / Cql guard.
nested / g3_rho / split_gate / verdict rule are copied verbatim from analysis_v21/H62_honestoof/measure_h62.py (that module runs on import).
    OMP_NUM_THREADS=2 nice -n 10 .venv/bin/python -I -W ignore analysis_v21/H63_honestoof2/measure_h63.py > analysis_v21/H63_honestoof2/logs/measure_h63.log
"""
import json, sys, hashlib
from pathlib import Path
import numpy as np
import pandas as pd
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(ROOT / 'analysis_v21/H54_cqerr')); sys.path.insert(0, str(ROOT / 'analysis_v21/H44_mounted'))
import cq_base  # noqa: E402
import cands_h44 as C44  # noqa: E402
import cands_h63 as CC  # noqa: E402

b = cq_base.load(); y, fold, G, J, LABELS, wba, Bn, Cq, Q = (b[k] for k in ('y', 'fold', 'G', 'J', 'LABELS', 'wba', 'Bn', 'Cq', 'Q'))
tr = pd.read_csv(ROOT / 'data/name-that-llm/train.csv'); ids = tr.id.astype(str).values; N = len(y)
assert (np.array(LABELS)[y] == tr.model.values).all()
allr = np.ones(N, bool)
GRID = np.round(np.arange(0, 3.0001, 0.05), 2)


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


L24 = C44.stackfile((ROOT / 'out/v21/H63/dl/lv') / 'notebook-inputs/notebook-inputs/ntl-lora24-fivefold-training/lora24_oof.npz', ids, LABELS, 'plain', 0)[0]
CAND = CC.load_all(LABELS, ids, tr.model.values, y, fold, G, wba)


def mean_of(names, nm):
    lp = CC.lsm(sum(CAND[n]['lp'] for n in names) / len(names))
    CAND[nm] = dict(lp=lp, cols=None, kind='mean', src='mean of ' + ' + '.join(names), lab_src='-', fold=np.full(N, -1), rows=allr, parts=names)


mean_of(['am_d_eng_lgb1', 'am_d_eng_lgb2', 'am_d_eng_et', 'am_d_eng_mlp', 'am_d_eng_xgb', 'am_d_eng_cat'], 'am_d_nlmean6')
mean_of(['ak_minicpm5_2b_base', 'ak_gemma3_1b'], 'ak_cl1_mean2')
mean_of(['az_qwen4b', 'az_stylo_cbm', 'az_tfidf_comb'], 'az_mean3')
REF = {'am_d_mt_lr': 'already inside B (H5 M1b PB-115 mt_lr)'}
WEAK = {k for k in CAND if k.startswith(('az_stylo', 'az_tfidf', 'ms_', 'sd_chatc', 'am_d', 'am_depth'))}   # stylometric / tokenizer / LL-feature heads: G0 acc >= 0.14

# ---------- gates ----------
rs3 = np.random.RandomState(3)
SELF = {'_self_Bn': (Bn, None), '_self_q38r4': (Q, None), '_self_lora24': (L24, None)}
gate = {}
print('self-check G3 rho (honest row-wise readers should be >= 0.5):', {k: g3_rho(v[0], None, rs3) for k, v in SELF.items()})
# extra G0 for andreshzapke: text_sha256 vs our train text
sha = {i: hashlib.sha256(t.encode('utf-8')).hexdigest() for i, t in zip(ids, tr.text.values)} if 'text' in tr.columns else None
for k, c in CAND.items():
    lp, cols, rows = c['lp'], c['cols'], c['rows']
    pc = lp[rows].argmax(1); acc = float((pc == y[rows]).mean()); thr = 0.14 if k in WEAK else 0.35
    g0 = acc >= thr; acc_txt = f'acc {acc:.3f} >= {thr}'
    if 'text_sha' in c and sha is not None:
        acc_txt += f" | text_sha256 match {np.mean([sha[i] == s for i, s in c['text_sha'].items()]):.4f}"
    if 'target_ok' in c: acc_txt += f" | target==train {c['target_ok']}"
    sg = split_gate(c['fold'], rows) if 'parts' not in c else dict(known='parts', parts=c['parts'])
    if 'groups_file' in c: sg['groups_file_eq_train_prompt'] = float((c['groups_file'] == G.astype(str)).mean()) if c['groups_file'].dtype.kind in 'OU' else None
    rho = g3_rho(lp, cols, rs3, rows=None if rows.all() else rows)
    gate[k] = dict(src=c['src'], lab_src=c['lab_src'], kind=c['kind'], rows=int(rows.sum()), G0=bool(g0), G0_txt=acc_txt, G2=sg, G3_rho=rho, G3=bool(rho >= 0.5), ref=REF.get(k))
    print(k, json.dumps(gate[k], default=str), flush=True)
print('train.csv sha256', hashlib.sha256((ROOT / 'data/name-that-llm/train.csv').read_bytes()).hexdigest())
json.dump(gate, open(HERE / 'fmt_h63.json', 'w'), indent=1, default=str)

# ---------- judgement (H62 rule) ----------
Cql, wl = nested(Cq, L24, allr); srt = np.sort(Bn, 1); low25 = (srt[:, -1] - srt[:, -2]) <= np.quantile(srt[:, -1] - srt[:, -2], 0.25)
res = dict(Bn=round(wba(y, Bn.argmax(1)), 4), Cq=round(wba(y, Cq.argmax(1)), 4), Cql=round(wba(y, Cql.argmax(1)), 4), Cql_w=wl)
print('\nBn', res['Bn'], '| Cq', res['Cq'], '| Cql', res['Cql'], wl, flush=True)
for k in list(CAND) + ['_self_q38r4', '_self_lora24']:
    if k.startswith('_self'):
        lp, cols, rows = SELF[k][0], None, allr; gk = dict(G0=True, G2=dict(known=False), G3=True)
    else:
        c = CAND[k]; lp, cols, rows = c['lp'], c['cols'], c['rows']; gk = gate[k]
    sel = rows.copy(); pc = lp.argmax(1)
    r = dict(n_sel=int(sel.sum()))
    eb, ec = (Cq[rows].argmax(1) != y[rows]).astype(float), (pc[rows] != y[rows]).astype(float)
    r.update(ba_single=round(wba(y[rows], pc[rows]), 4), agree=round(float((Cq[rows].argmax(1) == pc[rows]).mean()), 4),
             err_phi=round(float(np.corrcoef(eb, ec)[0, 1]), 4), acc_on_Cq_wrong=round(float(1 - ec[eb == 1].mean()), 4))
    r['leak'] = bool(r['ba_single'] > 0.76)
    out = {}
    for tag, base in (('over_Cq', Cq), ('over_Cql', Cql), ('over_Bn_ref', Bn)):
        Cc, w = nested(base, lp, sel, cols); out[tag] = dict(w=w, **J.paired(y, base.argmax(1), Cc.argmax(1), G, np.random.RandomState(62)))
        if tag == 'over_Cq' and not rows.all():
            out['over_Cq_rows_only_ref'] = dict(ba_base=round(wba(y[rows], Cq[rows].argmax(1)), 4), ba_new=round(wba(y[rows], Cc[rows].argmax(1)), 4))
    Cc, w = nested(Cq, lp, sel & low25, cols); out['over_Cq_low25'] = dict(w=w, **J.paired(y, Cq.argmax(1), Cc.argmax(1), G, np.random.RandomState(62)))
    r.update(out)
    o, g = out['over_Cq'], out['over_Cql']; gates_ok = gk['G0'] and gk['G3'] and not r['leak'] and (gk['G2'].get('prompts_crossing', 0) == 0)
    core = o['delta'] >= o['two_sd'] and o['ci95'][0] > 0 and g['delta'] > 0
    if not gates_ok: v = 'GATE-FAIL'
    elif core:
        v = 'PASS' + ('(strong)' if o['delta'] >= 1.5 * o['two_sd'] else '')
        if gk['G2'].get('known') is False: v += '(split unconfirmed)'
    elif o['delta'] > 0 and o['ci95'][0] > -0.002: v = 'BUNDLE'
    else: v = 'FAIL'
    if k in REF or k.startswith('_self'): v = 'REF:' + v
    r['verdict'] = v; res[k] = r
    print(k, v, json.dumps(r), flush=True)

# R1D-01 reference (not judged): replace q38r4 by run6a on the 540 rows (Bn there), add run6a on low25 of those rows
nv = CAND['nv_run6a_f0']; rr = nv['rows']; base_rep = np.where(rr[:, None], Bn, Cq)
Cc, w = nested(base_rep, nv['lp'], rr & low25)
res['nv_run6a_replace_ref'] = dict(w=w, **J.paired(y, Cq.argmax(1), Cc.argmax(1), G, np.random.RandomState(62)),
                                   rows540_ba_Cq=round(wba(y[rr], Cq[rr].argmax(1)), 4), rows540_ba_new=round(wba(y[rr], Cc[rr].argmax(1)), 4))
print('nv_run6a_replace_ref', json.dumps(res['nv_run6a_replace_ref']))
res['verdicts'] = {k: res[k]['verdict'] for k in res if isinstance(res[k], dict) and 'verdict' in res[k]}
print('\nverdicts', json.dumps(res['verdicts'], indent=0))
json.dump(res, open(HERE / 'measure_h63.json', 'w'), indent=1, default=str)
np.savez_compressed(ROOT / 'out/v21/H63/our_heads_h63.npz', **{k: CAND[k]['lp'] for k in CAND if k.startswith(('sd_chatc', 'ms_'))})
