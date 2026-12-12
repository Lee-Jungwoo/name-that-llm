"""v21-H34 supplementary (after measure_h34, does NOT change the design verdict, R55): how much of the q38r4 gain is left
when another honest Qwen3.8-27B reader is already in the proxy base (stand-in for A's GSQ-27B, whose train scores are
in-sample only, v20-H7 gsqf0c)? Stand-ins: their q38_mix (27B stage-1 mix, 5-fold OOF) and q38r4 stage 1.

    OMP_NUM_THREADS=2 nice -n 10 .venv/bin/python -I -W ignore analysis_v21/H34_r3readers/supp_27b.py > analysis_v21/H34_r3readers/logs/supp_27b.log
"""
import json, runpy, sys, io, contextlib
from pathlib import Path
HERE = Path(__file__).resolve().parent
buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    ns = runpy.run_path(str(HERE / 'measure_h34.py'))
B, M, nested, J, y, G, allr, np = ns['B'], ns['M'], ns['nested'], ns['J'], ns['y'], ns['G'], ns['allr'], ns['np']
rs = np.random.RandomState(1); res = {}
for sk in ('q38_mix', 'q38r4_s1'):
    B27, w27 = nested(B, M[sk], allr)
    for k in ('q38r4_oof', 'q14_seth', 'bundle_R104'):
        C, ws = nested(B27, M[k], allr)
        res[f'{sk}->{k}'] = dict(w_stand=w27, w=ws, **J.paired(y, B27.argmax(1), C.argmax(1), G, rs)); print(f'B+{sk} then +{k}', json.dumps(res[f'{sk}->{k}']))
Bq, _ = nested(B, M['q38r4_oof'], allr); C, ws = nested(Bq, M['q14_seth'], allr)
res['q38r4->q14_seth'] = dict(w=ws, **J.paired(y, Bq.argmax(1), C.argmax(1), G, rs)); print('B+q38r4 then +q14_seth', json.dumps(res['q38r4->q14_seth']))
json.dump(res, open(HERE / 'supp_27b.json', 'w'), indent=1)
