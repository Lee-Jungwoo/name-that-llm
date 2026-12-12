"""v21-H37 w_A rule (design b9721e0 5장, fixed before running): put the proxy base B (H34) on one log-prob scale
(Bn = log_softmax(B / T*), T* = NLL-min on 2,699 rows, grid 1..8 step 0.25), take the 25 % lowest-margin rows of Bn,
choose the q38r weight nested over B0 folds (grid 0..1.5 step 0.05), w_A = median of the fold weights; c_proxy = share of
the selected rows whose argmax changes at w_A.

    OMP_NUM_THREADS=2 nice -n 10 .venv/bin/python -I -W ignore analysis_v21/H37_q38r/weight_h37.py > analysis_v21/H37_q38r/logs/weight_h37.log
"""
import json, runpy, io, contextlib
from pathlib import Path
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]
with contextlib.redirect_stdout(io.StringIO()):
    ns = runpy.run_path(str(ROOT / 'analysis_v21/H34_r3readers/measure_h34.py'))
B, M, J, y, G, fold, wba, np = ns['B'], ns['M'], ns['J'], ns['y'], ns['G'], ns['fold'], ns['wba'], ns['np']
def nll(T):
    L = J.lsm(B / T); return float(-L[np.arange(len(y)), y].mean())
grid_T = np.arange(1, 8.001, 0.25); Ts = [nll(t) for t in grid_T]; T = float(grid_T[int(np.argmin(Ts))])
Bn = J.lsm(B / T); Q = M['q38r4_oof']
srt = np.sort(Bn, 1); margin = srt[:, -1] - srt[:, -2]; sel = margin <= np.quantile(margin, 0.25)
grid = np.round(np.arange(0, 1.501, 0.05), 2); ws = []; out = Bn.copy()
for k in range(5):
    a = fold != k; b = fold == k
    w = max(grid, key=lambda w: (wba(y[a], (Bn[a] + w * Q[a] * sel[a, None]).argmax(1)), -w)); ws.append(float(w)); out[b] = Bn[b] + w * Q[b] * sel[b, None]
wA = float(np.median(ws)); C = Bn + wA * Q * sel[:, None]
c_proxy = float((C[sel].argmax(1) != Bn[sel].argmax(1)).mean())
rs = np.random.RandomState(3)
res = dict(T=T, nll_T=round(min(Ts), 4), nll_T1=round(Ts[0], 4), n_sel=int(sel.sum()), fold_w=ws, w_A=wA, c_proxy=round(c_proxy, 4),
           agree_q38r_sel=round(float((Q[sel].argmax(1) == Bn[sel].argmax(1)).mean()), 4),
           nested=J.paired(y, Bn.argmax(1), out.argmax(1), G, rs), fixed_wA=J.paired(y, Bn.argmax(1), C.argmax(1), G, rs),
           guard_cmax=round(max(1.5 * c_proxy, c_proxy + 0.05), 4))
print(json.dumps(res, indent=1)); json.dump(res, open(HERE / 'weight_h37.json', 'w'), indent=1)
