"""v21-H62 (design 2a94703 + addendum, thresholds fixed before results): public honest OOFs over Cq (R78) / Cql guard.

    OMP_NUM_THREADS=2 nice -n 10 .venv/bin/python -I -W ignore analysis_v21/H62_honestoof/measure_h62.py --fmt > analysis_v21/H62_honestoof/logs/fmt_h62.log
    OMP_NUM_THREADS=2 nice -n 10 .venv/bin/python -I -W ignore analysis_v21/H62_honestoof/measure_h62.py       > analysis_v21/H62_honestoof/logs/measure_h62.log
"""
import json, sys, hashlib
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(ROOT / 'analysis_v21/H54_cqerr')); sys.path.insert(0, str(ROOT / 'analysis_v21/H44_mounted'))
import cq_base  # noqa: E402
import cands_h44 as C44  # noqa: E402
import cands_h62 as CC  # noqa: E402

FMT = '--fmt' in sys.argv
b = cq_base.load(); y, fold, G, J, LABELS, wba, Bn, Cq, Q = (b[k] for k in ('y', 'fold', 'G', 'J', 'LABELS', 'wba', 'Bn', 'Cq', 'Q'))
tr = b['tr'] if 'tr' in b else None
import pandas as pd  # noqa: E402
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


L24 = C44.stackfile(C44.LV / 'notebook-inputs/notebook-inputs/ntl-lora24-fivefold-training/lora24_oof.npz', ids, LABELS, 'plain', 0)[0]
CAND = CC.load_all(LABELS, ids, tr.model.values)
SBY = CAND.pop('_sb_y')
# producer means (fixed before results)
def mean_of(names, nm):
    lp = CC.lsm(sum(CAND[n]['lp'] for n in names) / len(names))
    CAND[nm] = dict(lp=lp, cols=None, kind='mean', src='mean of ' + ' + '.join(names), lab_src='-', fold=np.full(N, -1), rows=allr, parts=names)
mean_of(['wc_exp61b_q35_9b', 'wc_exp57c_glm4_9b', 'wc_exp60d_gemma4_12b'], 'wc_mean3_hetero')
mean_of(['jj_' + c for c in ('modernbert_large', 'deberta_v3_large', 'qwen3_4b_l24', 'qwen3_1_7b_l24', 'qwen3_0_6b_l24', 'qwen25_0_5b_l24')], 'jj_mean6')
mean_of(['em_mistral7b', 'em_olmo2_7b'], 'em_mean2')
mean_of(['wc_exp66_modernbert', 'wc_exp67_deberta', 'wc_exp69_electra', 'ar_deberta_typo'], 'enc_mean4')
mean_of(['rs_exp020_linear', 'rs_exp020_modernbert'], 'rs_mean2')
mean_of(['zr_m02_tfidf', 'zr_llama8_mid', 'zr_q8_mid'], 'zr_mean3')
mean_of(['oz_tokattn_deb', 'oz_tokattn_q35', 'oz_tokattn_q8l22'], 'oz_mean3')
GPT4 = [LABELS.index(l) for l in ('gpt-5.5', 'gpt-5.6-luna', 'gpt-5.6-sol', 'gpt-5.6-terra')]
mean_of(['dn_qwen3_14b', 'dn_qwen35_9b', 'dn_gemma4_12b', 'dn_llama31_8b'], 'dn_mean4')
mean_of(['ak_cl8_gemma3_4b_s2', 'ak_cl7_olmo2_7b_s2', 'ak_cl6_llama32_3b_s2'], 'ak_mean3_s2')
mean_of(['pv_q35_0p8b_full', 'pv_q35_4b_lora16', 'pv_linear_ext_regen'], 'pv_mean3')
CAND['wcF_mean_exp75_75b'] = dict(lp=None, cols=GPT4, kind='mean', src='mean exp75 + exp75b', lab_src='-', fold=CAND['wcF_exp75_gpt4']['fold'], rows=allr)
tmp = np.zeros((N, 18)); tmp[:, GPT4] = CC.lsm((CAND['wcF_exp75_gpt4']['lp'][:, GPT4] + CAND['wcF_exp75b_gpt4_supcon']['lp'][:, GPT4]) / 2); CAND['wcF_mean_exp75_75b']['lp'] = tmp

REF = {'oz_lora24s7': 'A duplicate (lora24 s7)', 'wcF_exp74_gem3_ce': 'CE control of exp74b',
       'ak_cl8_gemma3_4b_s1': 'stage1 of stage2 line', 'ak_cl7_olmo2_7b_s1': 'stage1 of stage2 line', 'ak_cl6_llama32_3b_s1': 'stage1 of stage2 line',
       'ly_qwen27_sentmean': 'partial rows (2,159)', 'ly_modernbert': 'partial rows (2,159)', 'as_q8pool_a': 'partial rows (540)', 'as_q8pool_b': 'partial rows (540)',
       'ak_cl6_llama32_3b_s2': 'same as H5 bank m_cl6 (argmax agreement 1.000) - already measured in v21-H5',
       'pt_e05_shared_prompt_gaussi': 'R79: recovered prompt-group structure', 'pt_e16_mldeb': 'R79: selected variant centered_recovered (recovered groups)'}
WEAK = {'wc_exp68_standalone18', 'wc_exp70b_joint_super', 'wc_exp70b_joint_mahal', 'wc_exp70c_joint_super', 'wc_exp70c_joint_mahal', 'wc_exp70c_mahal_olmo2_7b',
        'vg_style_lr', 'ya_6view_sparse' if False else 'ya_blend_sparse', 'am_cleavage', 'pt_e15_lf'}
FAMTHR = {'wcF_exp74b_gem3_supcon': 0.025, 'wcF_exp74_gem3_ce': 0.025, 'wcF_exp75_gpt4': 0.020, 'wcF_exp75b_gpt4_supcon': 0.020, 'wcF_mean_exp75_75b': 0.020,
          'wcF_exp80_kimi7': 0.025, 'wcF_exp85_mbert_fgk4': 0.025, 'wcF_exp86_deb_fgk4': 0.025,
          'wcF_exp68_gate_google_flash': 0.020, 'wcF_exp68_gate_gpt56': 0.020, 'wcF_exp68_gate_glm_fable': 0.020}

# ---------- gates ----------
def g3_rho(lp, cols, rs, nrep=200):
    """true-prompt-group signature: var over prompts of per-prompt column means, vs label-stratified within-fold pseudo-groups."""
    X = lp if cols is None else lp[:, cols]
    ug, gi = np.unique(G, return_inverse=True)
    def stat(gidx):
        s = np.zeros((len(ug), X.shape[1])); n = np.bincount(gidx, minlength=len(ug))[:, None]
        np.add.at(s, gidx, X); m = s / n; return float(m.var(0).mean())
    t = stat(gi); null = []
    cells = [np.flatnonzero((fold == k) & (y == c)) for k in range(5) for c in range(18)]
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
    return dict(known=True, n_known=int(k.sum()), prompts_crossing=cross, same_as_B0=same)


rs3 = np.random.RandomState(3)
SELF = {'_self_Bn': (Bn, None), '_self_q38r4': (Q, None), '_self_lora24': (L24, None)}
gate = {}
print('self-check G3 rho (honest row-wise readers should be >= 0.5):', {k: g3_rho(v[0], None, rs3) for k, v in SELF.items()})
srt = np.sort(Cq, 1); top2 = np.argsort(-Cq, 1)[:, :2]
for k, c in CAND.items():
    lp, cols, rows = c['lp'], c['cols'], c['rows']
    if cols is None:
        pc = lp[rows].argmax(1); acc = float((pc == y[rows]).mean()); thr = 0.14 if k in WEAK else 0.35
        g0 = acc >= thr; acc_txt = f'acc {acc:.3f} >= {thr}'
    else:
        tgt = rows & np.isin(y, cols); pc = np.array(cols)[lp[tgt][:, cols].argmax(1)]; acc = float((pc == y[tgt]).mean()); thr = 1 / len(cols) + 0.10
        g0 = acc >= thr; acc_txt = f'fam acc {acc:.3f} >= {thr:.3f}'
    sg = split_gate(c['fold'], rows) if 'parts' not in c else dict(known='parts', parts=c['parts'])
    rho = g3_rho(lp, cols, rs3)
    gate[k] = dict(src=c['src'], lab_src=c['lab_src'], kind=c['kind'], rows=int(rows.sum()), cols=None if cols is None else [LABELS[i] for i in cols],
                   G0=bool(g0), G0_txt=acc_txt, G2=sg, G3_rho=rho, G3=bool(rho >= 0.5), ref=REF.get(k))
    print(k, json.dumps(gate[k], default=str))
if FMT:
    # sb y_true check + jj train sha
    SBY = np.asarray(SBY); print('sb y_true dtype', SBY.dtype, SBY[:3], '| == train labels (str):', float((SBY.astype(str) == tr.model.values).mean()),
                                 '| as alphabetical int:', float((np.array(CC.ALPHA)[SBY.astype(int)] == tr.model.values).mean()) if SBY.dtype.kind in 'iu' else '-')
    bank = np.load(ROOT / 'out/v20/H9/dl/stage1_10model_oof_bank.npz', allow_pickle=True); bl = [str(x) for x in bank['labels']]; pos = {s_: i for i, s_ in enumerate(bank['ids'].astype(str))}; ix = np.array([pos[s_] for s_ in ids])
    for k in ('ak_cl8_gemma3_4b_s2', 'ak_cl7_olmo2_7b_s2', 'ak_cl6_llama32_3b_s2', 'ak_cl8_gemma3_4b_s1', 'ak_cl7_olmo2_7b_s1', 'ak_cl6_llama32_3b_s1'):
        a = CAND[k]['lp'].argmax(1)
        print('H5 bank version check (argmax agreement)', k, {m: round(float((a == np.array([LABELS.index(bl[j]) for j in bank[m][ix].argmax(1)])).mean()), 3) for m in ('m_cl6', 'm_cl5_llama32_3b', 'm_cl5_olmo2_1b')})
    from scipy.optimize import linear_sum_assignment
    for k in ('oz_tokattn_deb', 'oz_tokattn_q35', 'oz_tokattn_q8l22'):
        cm = np.zeros((18, 18)); np.add.at(cm, (CAND[k]['lp'].argmax(1), y), 1); r_, c_ = linear_sum_assignment(-cm)
        print('ozertuu label-order diagnostic (not used for judgement)', k, 'best-permutation acc', round(cm[r_, c_].sum() / N, 3))
    print('train.csv sha256', hashlib.sha256((ROOT / 'data/name-that-llm/train.csv').read_bytes()).hexdigest())
    json.dump(gate, open(HERE / 'fmt_h62.json', 'w'), indent=1, default=str); sys.exit(0)

# ---------- judgement ----------
def fam_ba(P, fam):
    s = np.isin(y, fam); return wba(y[s], np.array(fam)[P[s][:, fam].argmax(1)])


Cql, wl = nested(Cq, L24, allr); srt = np.sort(Bn, 1); low25 = (srt[:, -1] - srt[:, -2]) <= np.quantile(srt[:, -1] - srt[:, -2], 0.25)
res = dict(Bn=round(wba(y, Bn.argmax(1)), 4), Cq=round(wba(y, Cq.argmax(1)), 4), Cql=round(wba(y, Cql.argmax(1)), 4), Cql_w=wl)
print('\nBn', res['Bn'], '| Cq', res['Cq'], '| Cql', res['Cql'], wl)
for k in list(CAND) + ['_self_q38r4', '_self_lora24']:
    if k.startswith('_self'):
        lp, cols, rows = SELF[k][0], None, allr; gk = dict(G0=True, G2=dict(known=False), G3=True)
    else:
        c = CAND[k]; lp, cols, rows = c['lp'], c['cols'], c['rows']; gk = gate[k]
    sel = rows.copy()
    if cols is not None: sel &= np.isin(top2, cols).any(1)
    pc = lp.argmax(1) if cols is None else None
    r = dict(n_sel=int(sel.sum()))
    if cols is None:
        eb, ec = (Cq[rows].argmax(1) != y[rows]).astype(float), (pc[rows] != y[rows]).astype(float)
        r.update(ba_single=round(wba(y[rows], pc[rows]), 4), agree=round(float((Cq[rows].argmax(1) == pc[rows]).mean()), 4),
                 err_phi=round(float(np.corrcoef(eb, ec)[0, 1]), 4), acc_on_Cq_wrong=round(float(1 - ec[eb == 1].mean()), 4))
    else:
        r['fam_ba_single'] = round(fam_ba(lp, cols), 4); r['fam_ba_Cq'] = round(fam_ba(Cq, cols), 4)
    r['leak'] = bool(cols is None and r['ba_single'] > 0.76)
    out = {}
    for tag, base in (('over_Cq', Cq), ('over_Cql', Cql), ('over_Bn_ref', Bn)):
        Cc, w = nested(base, lp, sel, cols); out[tag] = dict(w=w, **J.paired(y, base.argmax(1), Cc.argmax(1), G, np.random.RandomState(62)))
        if tag == 'over_Cq' and cols is not None: out['fam_delta_over_Cq'] = round(fam_ba(Cc, cols) - fam_ba(Cq, cols), 4)
    Cc, w = nested(Cq, lp, sel & low25, cols); out['over_Cq_low25'] = dict(w=w, **J.paired(y, Cq.argmax(1), Cc.argmax(1), G, np.random.RandomState(62)))
    r.update(out)
    o, g = out['over_Cq'], out['over_Cql']; gates_ok = gk['G0'] and gk['G3'] and not r['leak'] and (gk['G2'].get('prompts_crossing', 0) == 0)
    core = o['delta'] >= o['two_sd'] and o['ci95'][0] > 0 and g['delta'] > 0 and (cols is None or out['fam_delta_over_Cq'] >= FAMTHR[k])
    if not gates_ok: v = 'GATE-FAIL'
    elif core:
        v = 'PASS' + ('(strong)' if o['delta'] >= 1.5 * o['two_sd'] else '')
        if gk['G2'].get('known') is False: v += '(split unconfirmed)'
    elif o['delta'] > 0 and o['ci95'][0] > -0.002: v = 'BUNDLE'
    else: v = 'FAIL'
    if k in REF or k.startswith('_self'): v = 'REF:' + v
    r['verdict'] = v; res[k] = r
    print(k, v, json.dumps(r))
res['verdicts'] = {k: res[k]['verdict'] for k in res if isinstance(res[k], dict) and 'verdict' in res[k]}
print('\nverdicts', json.dumps(res['verdicts'], indent=0))
json.dump(res, open(HERE / 'measure_h62.json', 'w'), indent=1, default=str)
