"""v21-H1 (b): zangty oof_members.npz vs our v20-H7 B0 honest OOF (q8v5 / q14v5). CPU, read only."""
import json, sys
import numpy as np, pandas as pd
sys.path.insert(0, 'tools/eval')
R = {}
fb = pd.read_csv('out/v20/H7/judge/fold_B0.csv', dtype={'id': str})
for m, ours in [('q8v5', 'out/v20/H7/judge/q8v5_oof_B0.npz'),
                ('q14v5', 'out/v20/H7/kaushik_ref/judge_q14v5/q14v5_oof_B0.npz')]:
    z = np.load(f'out/v21/H1/zangty/{m}/oof_members.npz', allow_pickle=False)
    o = np.load(ours, allow_pickle=True)
    r = {'keys': sorted(z.files), 'shape': list(z[m].shape), 'labels': [str(x) for x in z['labels']]}
    zl = list(r['labels'])
    zid = z['ids'].astype(str)
    r['rows'] = int(len(zid)); r['unique_ids'] = int(len(set(zid)))
    # fold vs B0
    f = pd.Series(z['fold'], index=zid)
    b0 = fb.set_index('id')['fold'].reindex(zid).to_numpy()
    r['fold_counts'] = {int(k): int(v) for k, v in zip(*np.unique(z['fold'], return_counts=True))}
    r['fold_eq_B0'] = float((f.to_numpy() == b0).mean())
    # label order -> ntl_eval / v4 order
    from ntl_eval import LABELS as EL
    EL = list(EL)
    r['labels_eq_ntl_eval_order'] = zl == EL
    perm = [zl.index(l) for l in EL]
    P = z[m][:, perm]
    yz = np.array([EL.index(zl[i]) for i in z['y']])
    # ours (y in ours = oof_v4 y, ntl_eval order)
    oid = o['ids'].astype(str)
    r['ids_eq_ours_set'] = bool(set(zid) == set(oid))
    oi = pd.Series(np.arange(len(oid)), index=oid).reindex(zid).to_numpy()
    r['y_eq_oof_v4'] = float((yz == o['y'][oi]).mean())
    r['labels_ours_eq_ntl_eval'] = [str(x) for x in o['labels']] == EL
    OL = o['logits'][oi]
    Op = np.exp(OL - OL.max(1, keepdims=True)); Op /= Op.sum(1, keepdims=True)
    r['argmax_agree_ours'] = float((P.argmax(1) == OL.argmax(1)).mean())
    r['prob_maxabs_diff'] = float(np.abs(P - Op).max())
    r['prob_meanabs_diff'] = float(np.abs(P - Op).mean())
    r['lp_corr'] = float(np.corrcoef(np.log(np.maximum(P, 1e-12)).ravel(), np.log(np.maximum(Op, 1e-12)).ravel())[0, 1])
    r['acc_zangty'] = float((P.argmax(1) == o['y'][oi]).mean())
    yy = o['y'][oi]; pr = P.argmax(1)
    r['macro_recall_zangty'] = float(np.mean([(pr[yy == c] == c).mean() for c in np.unique(yy)]))
    R[m] = r
print(json.dumps(R, indent=1))
json.dump(R, open('analysis_v21/H1_frontier/logs/check_zangty.json', 'w'), indent=1)
print('== CHECK ZANGTY DONE ==')
