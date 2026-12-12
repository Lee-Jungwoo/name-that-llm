"""v21-H44 (design 19a62d7, thresholds fixed before results): public OOFs of mounted-but-unused Av734p20 inputs and
halley1812 LoRA readers, one nested share each over B and over Bq = B + q38r4_oof (H34 frame, same code).

    OMP_NUM_THREADS=2 nice -n 10 .venv/bin/python -I -W ignore analysis_v21/H44_mounted/measure_h44.py > analysis_v21/H44_mounted/logs/measure_h44.log
"""
import json, runpy, io, contextlib, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
with contextlib.redirect_stdout(io.StringIO()):
    ns = runpy.run_path(str(ROOT / 'analysis_v21/H34_r3readers/measure_h34.py'))
B, M, nested, J, y, G, allr, np, wba, LABELS, tr = (ns[k] for k in ('B', 'M', 'nested', 'J', 'y', 'G', 'allr', 'np', 'wba', 'LABELS', 'tr'))
import cands_h44 as C  # noqa: E402
ids = tr.id.astype(str).values; N = len(y)
baB = wba(y, B.argmax(1)); assert abs(baB - 0.7109) <= 0.001, 'B reproduction off: stop'
Bq, wq = nested(B, M['q38r4_oof'], allr); print('B', round(baB, 4), '| Bq', round(wba(y, Bq.argmax(1)), 4), wq)

CAND, MAIN = {}, []
def add(k, L, main):
    CAND[k] = L
    if main: MAIN.append(k)
for k, m, mn in (('H1_olmo13b_p4', 'olmo13b_p4', 1), ('H2_olmo13b_p5', 'olmo13b_p5', 1), ('H3_gemma9b_v1', 'gemma9b_v1', 1), ('H4_glm9b_p4', 'glm9b_p4', 1), ('H0_q27b_p2x', 'q27b_p2x', 0)):
    add(k, C.halley(m, LABELS, N)[0], mn)
add('W1_wemm4_plain', C.wemm(LABELS, N, 'plain')[0], 1); add('W1c_wemm4_centered', C.wemm(LABELS, N, 'centered')[0], 0)
add('D1_modernbert_e2', C.docenc('modernbert', 2, LABELS, y), 1); add('D2_deberta_e2', C.docenc('deberta', 2, LABELS, y), 1)
add('D1e1_modernbert_e1', C.docenc('modernbert', 1, LABELS, y), 0); add('D2e1_deberta_e1', C.docenc('deberta', 1, LABELS, y), 0)
for k, fn, mn in (('V1_diverse', 'ntl-oof-validation-cache/diverse_oof.npz', 1), ('V2_finetuned', 'ntl-oof-validation-cache/finetuned_oof.npz', 1), ('V3_q35heads', 'ntl-oof-q35-heads/oof_predictions.npz', 1)):
    for s, tag in ((0, 's1'), (1, 's3'), (2, 's6')):
        if tag == 's3' and k != 'V1_diverse': continue
        add(f'{k}_{tag}', C.stackfile(C.ART / fn, ids, LABELS, 'nested', s)[0], mn and tag == 's1')
z = np.load(C.LV / 'notebook-inputs/notebook-inputs/ntl-remote-tail-oof/large_context_stress_oof.npz', allow_pickle=False)
add('T1_tail_stress', C.to_lp(z['plain'], [str(s) for s in z['labels']], LABELS, 'prob' if z['plain'].min() >= 0 else 'logit'), 0)
NQ = C.wemm(LABELS, N, 'plain', 'ntl-native-q8-multidepth-fivefold-0679')[0]
L24 = C.stackfile(C.LV / 'notebook-inputs/notebook-inputs/ntl-lora24-fivefold-training/lora24_oof.npz', ids, LABELS, 'plain', 0)[0]
GEM = [LABELS.index(c) for c in LABELS if c.startswith('gemini')]; isG = np.isin(y, GEM)

def ortho(base, cand):
    pb_, pc = base.argmax(1), cand.argmax(1); eb, ec = (pb_ != y).astype(float), (pc != y).astype(float)
    return dict(ba_single=round(wba(y, pc), 4), agree=round(float((pb_ == pc).mean()), 4), err_phi=round(float(np.corrcoef(eb, ec)[0, 1]), 4),
                base_wrong_cand_right=int(((eb == 1) & (ec == 0)).sum()), acc_on_base_wrong=round(float(1 - ec[eb == 1].mean()), 4))

rs = np.random.RandomState(7); res = dict(B=round(baB, 4), Bq=round(wba(y, Bq.argmax(1)), 4), Bq_w=wq)
srt = np.sort(B, 1); mg = srt[:, -1] - srt[:, -2]; low25 = mg <= np.quantile(mg, 0.25)
Bqn, _ = nested(Bq, NQ, allr); Bql, _ = nested(Bq, L24, allr)
res['guard_bases'] = dict(Bq_plus_nativeq8=round(wba(y, Bqn.argmax(1)), 4), Bq_plus_lora24=round(wba(y, Bql.argmax(1)), 4))
for k, L in CAND.items():
    r = ortho(Bq, L); r['main'] = k in MAIN; r['leak'] = r['ba_single'] > 0.76
    C1, w1 = nested(B, L, allr); r['over_B'] = dict(w=w1, **J.paired(y, B.argmax(1), C1.argmax(1), G, rs))
    C2, w2 = nested(Bq, L, allr); r['over_Bq'] = dict(w=w2, **J.paired(y, Bq.argmax(1), C2.argmax(1), G, rs))
    r['gem4_ba_delta_over_B'] = round(wba(y[isG], np.array(GEM)[C1[isG][:, GEM].argmax(1)]) - wba(y[isG], np.array(GEM)[B[isG][:, GEM].argmax(1)]), 4)
    C3, w3 = nested(Bq, L * low25[:, None], allr); r['over_Bq_low25'] = dict(w=w3, **J.paired(y, Bq.argmax(1), C3.argmax(1), G, rs))
    gb = Bqn if k.startswith('W') else (Bql if k[0] in 'HV' else None)
    if gb is not None:
        C4, w4 = nested(gb, L, allr); r['over_guard'] = dict(guard='nativeq8' if k.startswith('W') else 'lora24', w=w4, **J.paired(y, gb.argmax(1), C4.argmax(1), G, rs))
    o = r['over_Bq']; r['PASS'] = bool(r['main'] and not r['leak'] and o['delta'] >= o['two_sd'] and o['ci95'][0] > 0)
    res[k] = r; print(k, json.dumps(r))
res['pass_list'] = sorted([k for k in MAIN if res[k]['PASS']], key=lambda k: -res[k]['over_Bq']['delta'])
print('\nPASS', res['pass_list'])
json.dump(res, open(HERE / 'measure_h44.json', 'w'), indent=1)
