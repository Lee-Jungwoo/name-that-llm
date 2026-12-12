"""v21-H34 card-design aid (after the verdict; does NOT change it, R55): q38r4 added only on the share s of rows with the
smallest base top-1 - top-2 margin (the rows a time-capped T4 run would score first). Gives the gain/time curve for R43.

    OMP_NUM_THREADS=2 nice -n 10 .venv/bin/python -I -W ignore analysis_v21/H34_r3readers/supp_subset.py > analysis_v21/H34_r3readers/logs/supp_subset.log
"""
import json, runpy, io, contextlib
from pathlib import Path
HERE = Path(__file__).resolve().parent
with contextlib.redirect_stdout(io.StringIO()):
    ns = runpy.run_path(str(HERE / 'measure_h34.py'))
B, M, nested, J, y, G, np = ns['B'], ns['M'], ns['nested'], ns['J'], ns['y'], ns['G'], ns['np']
srt = np.sort(B, 1); margin = srt[:, -1] - srt[:, -2]
rs = np.random.RandomState(2); res = {}
for k in ('q38r4_oof', 'q14_seth'):
    for s in (0.15, 0.25, 0.35, 0.5, 1.0):
        sel = margin <= np.quantile(margin, s)
        C, ws = nested(B, M[k] * sel[:, None], np.ones(len(y), bool))
        r = dict(share=s, rows=int(sel.sum()), w=ws, **J.paired(y, B.argmax(1), C.argmax(1), G, rs)); res[f'{k}_{s}'] = r; print(k, json.dumps(r))
json.dump(res, open(HERE / 'supp_subset.json', 'w'), indent=1)
