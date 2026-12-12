"""v21-H37 덧붙임 1 (thresholds committed before running): R3b-01 halley1812 q27b_p2x honest OOF in the H34 frame.

    OMP_NUM_THREADS=2 nice -n 10 .venv/bin/python -I -W ignore analysis_v21/H37_q38r/r3b01.py > analysis_v21/H37_q38r/logs/r3b01.log
"""
import json, runpy, io, contextlib, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]
with contextlib.redirect_stdout(io.StringIO()):
    ns = runpy.run_path(str(ROOT / 'analysis_v21/H34_r3readers/measure_h34.py'))
B, M, nested, J, y, G, allr, np, wba, LABELS = ns['B'], ns['M'], ns['nested'], ns['J'], ns['y'], ns['G'], ns['allr'], ns['np'], ns['wba'], ns['LABELS']
D = ROOT / 'out/v21/H37/dl/halley'
lab = json.loads((D / 'full_meta.json').read_text())['labels']
X = np.load(D / 'oof_logp.npy', allow_pickle=False); assert X.shape == (len(y), 18), X.shape
Q = J.lsm(X[:, [lab.index(l) for l in LABELS]].astype(np.float64))
ba = wba(y, Q.argmax(1)); print('q27b single BA', round(ba, 4))
if abs(ba - 0.6042) > 0.002:
    print('STOP: single BA not 0.6042 +- 0.002 (row or label order)'); sys.exit(1)
rs = np.random.RandomState(4); res = dict(single_ba=round(ba, 4), agree_q38r=round(float((Q.argmax(1) == M['q38r4_oof'].argmax(1)).mean()), 4),
                                          agree_B=round(float((Q.argmax(1) == B.argmax(1)).mean()), 4))
C1, w1 = nested(B, Q, allr); res['1_over_B'] = dict(w=w1, **J.paired(y, B.argmax(1), C1.argmax(1), G, rs))
Bq, wq = nested(B, M['q38r4_oof'], allr); C2, w2 = nested(Bq, Q, allr); res['2_over_B_q38r'] = dict(w_q38r=wq, w=w2, **J.paired(y, Bq.argmax(1), C2.argmax(1), G, rs))
srt = np.sort(B, 1); sel = (srt[:, -1] - srt[:, -2]) <= np.quantile(srt[:, -1] - srt[:, -2], 0.25)
C3, w3 = nested(Bq, Q * sel[:, None], allr); res['3_over_B_q38r_low25'] = dict(w=w3, **J.paired(y, Bq.argmax(1), C3.argmax(1), G, rs))
v = lambda r: bool(r['delta'] >= r['two_sd'] and r['ci95'][0] > 0)
res['verdict'] = '짝' if v(res['2_over_B_q38r']) else ('대체' if v(res['1_over_B']) else 'FAIL')
print(json.dumps(res, indent=1, ensure_ascii=False)); json.dump(res, open(HERE / 'r3b01.json', 'w'), indent=1, ensure_ascii=False)
