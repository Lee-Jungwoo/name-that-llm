"""v22-H4 follow-up (after sim_h4; reference only, no threshold): (1) NLL-optimal temperature of the A-like S10 stand-in zA vs
proxy B (T*=3), (2) q38r gain on the low-25 % rows by text length (the reader scores shortest first when its deadline hits).
    OMP_NUM_THREADS=2 nice -n 10 .venv/bin/python -I -W ignore analysis_v22/H4_q38diag/sim_h4b.py > analysis_v22/H4_q38diag/logs/sim_h4b.log
"""
import json, runpy, io, contextlib
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
with contextlib.redirect_stdout(io.StringIO()):
    ns = runpy.run_path(str(HERE / 'sim_h4.py'))
y, zA, Q, J, wba, N, G, low25, B = (ns[k] for k in ('y', 'zA', 'Q', 'J', 'wba', 'N', 'G', 'low25', 'B'))
tr = ns['ns']['tr']; L = tr.text.fillna('').str.len().values
def nll(z, T): l = J.lsm(z / T); return float(-l[np.arange(N), y].mean())
grid = np.arange(0.25, 8.001, 0.25)
res = dict(zA_T=float(grid[int(np.argmin([nll(zA, t) for t in grid]))]), zA_nll_T1=round(nll(zA, 1), 4),
           B_T=float(grid[int(np.argmin([nll(B, t) for t in grid]))]))
sel = low25(zA); acc_z = (zA[sel].argmax(1) == y[sel]); new = (zA[sel] + 1.2 * Q[sel]).argmax(1) == y[sel]
q = np.quantile(L[sel], [1 / 3, 2 / 3]); res['len_terciles_chars'] = [int(x) for x in q]
for name, m in (('short', L[sel] <= q[0]), ('mid', (L[sel] > q[0]) & (L[sel] <= q[1])), ('long', L[sel] > q[1])):
    res[name] = dict(n=int(m.sum()), acc_zA=round(float(acc_z[m].mean()), 4), acc_after_w1_2=round(float(new[m].mean()), 4),
                     net_rows=int(new[m].sum() - acc_z[m].sum()))
print(json.dumps(res, indent=1)); json.dump(res, open(HERE / 'sim_h4b.json', 'w'), indent=1)
