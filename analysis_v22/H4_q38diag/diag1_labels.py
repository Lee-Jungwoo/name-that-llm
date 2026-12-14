"""v22-H4 step 1: label order of the q38r reader output on the R88 rehearsal rows (train texts, in-sample for q38r full).
Per-column correspondence with the truth: confusion matrix diagonal; best permutation (Hungarian) vs identity."""
import json, sys, numpy as np, pandas as pd
from scipy.optimize import linear_sum_assignment
ROOT = '/home/ubuntu/develop/jungwoo/cau/26_2/name-that-llm'
tr = pd.read_csv(f'{ROOT}/data/name-that-llm/train.csv', dtype={'id': str}).set_index('id')
res = {}
for tag, p in [('h83_rehearsal_c', 'out/v21/H83/kernel_out_c/q38r_rehearsal/q38r_lp.npz'),
               ('v22h1_h84_rehearsal', 'out/v22/H1/kernel_out/h84_rehearsal/q38r_reader_out/q38r_lp.npz')]:
    z = np.load(f'{ROOT}/{p}', allow_pickle=False); ids = z['ids'].astype(str); lab = z['labels'].astype(str).tolist()
    lp = z['lp'].astype(float); sc = z['scored'].astype(bool)
    ok = np.array([i in tr.index for i in ids]); m = sc & ok
    y = np.array([lab.index(t) for t in tr.loc[ids[m], 'model']]); pr = lp[m].argmax(1)
    C = np.zeros((18, 18), int); np.add.at(C, (y, pr), 1)
    r, c = linear_sum_assignment(-C)
    top = np.exp(lp[m]).max(1); srt = np.sort(lp[m], 1)
    res[tag] = dict(n=int(m.sum()), n_in_train=int(ok.sum()), labels_sorted=lab == sorted(lab), acc_identity=round(float((pr == y).mean()), 4),
                    diag=int(np.trace(C)), offdiag=int(C.sum() - np.trace(C)), best_perm_is_identity=bool((c == r).all()),
                    best_perm_hits=int(C[r, c].sum()), per_label_recall={lab[k]: f'{C[k, k]}/{C[k].sum()}' for k in range(18) if C[k].sum()},
                    q38r_mean_top=round(float(top.mean()), 4), q38r_top_q=[round(float(x), 3) for x in np.quantile(top, [.1, .25, .5, .75, .9])],
                    q38r_margin_med=round(float(np.median(srt[:, -1] - srt[:, -2])), 3))
print(json.dumps(res, indent=1))
