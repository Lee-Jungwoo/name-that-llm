"""v21-H55 K3 (design 4장 덧붙임 bd12de3, thresholds fixed before results): published-but-unmeasured honest OOFs over B / Bq / Bq + lora24 guard.

    OMP_NUM_THREADS=2 nice -n 10 .venv/bin/python -I -W ignore analysis_v21/H55_foldoof/measure_pub_h55.py > analysis_v21/H55_foldoof/logs/measure_pub_h55.log
"""
import json, runpy, io, contextlib, sys
from pathlib import Path
import pandas as pd
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / 'analysis_v21/H44_mounted'))
with contextlib.redirect_stdout(io.StringIO()):
    ns = runpy.run_path(str(ROOT / 'analysis_v21/H34_r3readers/measure_h34.py'))
B, M, nested, J, y, G, allr, np, wba, LABELS, tr, fold = (ns[k] for k in ('B', 'M', 'nested', 'J', 'y', 'G', 'allr', 'np', 'wba', 'LABELS', 'tr', 'fold'))
import cands_h44 as C  # noqa: E402
ids = tr.id.astype(str).values; N = len(y); D = ROOT / 'out/v21/H55/dl/oof'
A_LAB = ['claude-fable-5', 'claude-opus-4-6', 'claude-opus-4-8', 'claude-opus-5', 'claude-sonnet-5', 'gemini-3.1-pro-preview', 'gemini-3.6-flash',
         'gemini-3.7-flash', 'gemini-3.8-flash', 'glm-5.3', 'glm-5.3-flash', 'gpt-5.5', 'gpt-5.6-luna', 'gpt-5.6-sol', 'gpt-5.6-terra', 'gpt-6-astra', 'kimi-k3', 'qwen3.8-max']
PERM = [A_LAB.index(l) for l in LABELS]   # A order -> ntl_eval order
baB = wba(y, B.argmax(1)); assert abs(baB - 0.7109) <= 0.001
Bq, wq = nested(B, M['q38r4_oof'], allr); baBq = wba(y, Bq.argmax(1)); assert abs(baBq - 0.7309) <= 0.001
L24 = C.stackfile(C.LV / 'notebook-inputs/notebook-inputs/ntl-lora24-fivefold-training/lora24_oof.npz', ids, LABELS, 'plain', 0)[0]
Bql, _ = nested(Bq, L24, allr)
srt = np.sort(B, 1); mg = srt[:, -1] - srt[:, -2]; low25 = mg <= np.quantile(mg, 0.25)
print('B', round(baB, 4), '| Bq', round(baBq, 4), wq, '| Bq+lora24', round(wba(y, Bql.argmax(1)), 4))

def tolp(P, kind):
    P = P.astype(np.float64)
    return J.lsm(P) if kind == 'logit' else np.log(np.clip(P / P.sum(1, keepdims=True), 1e-7, 1))
CAND, ROWS, GATE = {}, {}, {}
def csv(f):
    d = pd.read_csv(f); pos = {s: i for i, s in enumerate(ids)}; r = np.array([pos[s] for s in d.id.astype(str)])
    L = np.zeros((N, 18)); L[r] = tolp(d[[f'p_{l}' for l in LABELS]].values, 'prob'); sel = np.zeros(N, bool); sel[r] = True
    return L, sel
CAND['g4_qwen3_4b'], ROWS['g4_qwen3_4b'] = csv(D / 'g4/oof_4b.csv')
CAND['g9_qwen35_9b_f01'], ROWS['g9_qwen35_9b_f01'] = csv(D / 'g9/oof_9b.csv')
t = np.load(D / 'fc/cardia_qwen3_lora_out/oof_targets.npy'); lab = json.load(open(D / 'fc/cardia_qwen3_lora_out/label_classes.json'))
GATE['fc_cardia_targets_equal'] = bool((np.array(lab)[t] == tr.model.values).all())
CAND['fc_cardia_q8'] = tolp(np.load(D / 'fc/cardia_qwen3_lora_out/oof_probs.npy')[:, [lab.index(l) for l in LABELS]], 'prob')
CAND['ut_lora_v3_q8'] = tolp(np.load(D / 'ut/ntl_lora_v3/lora_oof_logits.npy')[:, PERM], 'logit')
ar = json.load(open(D / 'ar/qwen3_meta.json'))
CAND['ar_model1_q8i'] = tolp(np.load(D / 'ar/oof_qwen3_8b_logits.npy')[:, [ar['labels'].index(l) for l in LABELS]], 'logit')
for k in CAND: ROWS.setdefault(k, allr)
GEM = [LABELS.index(c) for c in LABELS if c.startswith('gemini')]
def fam_ba(P, fam, sel):
    s = np.isin(y, fam) & sel; return wba(y[s], np.array(fam)[P[s][:, fam].argmax(1)])
rs = np.random.RandomState(56); res = dict(B=round(baB, 4), Bq=round(baBq, 4), gates=GATE)
for k, L in CAND.items():
    sel = ROWS[k]; pc = L[sel].argmax(1); acc = float((pc == y[sel]).mean())
    r = dict(rows=int(sel.sum()), acc=round(acc, 4), ba_single=round(wba(y[sel], pc), 4), align_ok=acc >= 0.35)
    if k == 'fc_cardia_q8': r['align_ok'] &= GATE['fc_cardia_targets_equal']
    eb, ec = (Bq[sel].argmax(1) != y[sel]).astype(float), (pc != y[sel]).astype(float)
    r.update(agree=round(float((Bq[sel].argmax(1) == pc).mean()), 4), err_phi=round(float(np.corrcoef(eb, ec)[0, 1]), 4), acc_on_Bq_wrong=round(float(1 - ec[eb == 1].mean()), 4))
    r['leak'] = r['ba_single'] > 0.76
    if r['align_ok']:
        for tag, base in (('over_B', B), ('over_Bq', Bq), ('over_guard_lora24', Bql)):
            Cc, w = nested(base, L, sel); r[tag] = dict(w=w, **J.paired(y[sel], base[sel].argmax(1), Cc[sel].argmax(1), G[sel], rs))
            if tag == 'over_Bq': r['gem4_delta_over_Bq'] = round(fam_ba(Cc, GEM, sel) - fam_ba(Bq, GEM, sel), 4)
        Cc, w = nested(Bq, L * low25[:, None], sel); r['over_Bq_low25'] = dict(w=w, **J.paired(y[sel], Bq[sel].argmax(1), Cc[sel].argmax(1), G[sel], rs))
        o, g = r['over_Bq'], r['over_guard_lora24']
        if k == 'g9_qwen35_9b_f01': v = 'REF(partial rows)'
        elif not r['leak'] and o['delta'] >= o['two_sd'] and o['ci95'][0] > 0 and g['delta'] > 0: v = 'PASS'
        elif o['delta'] > 0: v = 'BUNDLE'
        else: v = 'FAIL'
    else:
        v = 'ALIGN-FAIL'
    r['verdict'] = v; res[k] = r; print(k, json.dumps(r))
print('\nverdicts', {k: res[k]['verdict'] for k in CAND})
json.dump(res, open(HERE / 'measure_pub_h55.json', 'w'), indent=1)
