"""v21-H1 (b) reference numbers for the card draft: mean3 vs production-weight (q14v5 3 / q8v5 2 / ll8v5 1) L24 OOF, B0 honest. CPU < 5 s."""
import numpy as np, json
src = {'q8v5': 'out/v20/H7/kaushik_ref/judge_q8v5/q8v5_oof_B0.npz', 'll8v5': 'out/v20/H7/kaushik_ref/judge_ll8v5/ll8v5_oof_B0.npz',
       'q14v5': 'out/v20/H7/kaushik_ref/judge_q14v5/q14v5_oof_B0.npz'}
Z = {k: np.load(v, allow_pickle=True) for k, v in src.items()}
ids = Z['q8v5']['ids'].astype(str); y = Z['q8v5']['y']; fold = Z['q8v5']['fold']
for k in Z: assert (Z[k]['ids'].astype(str) == ids).all() and (Z[k]['y'] == y).all()
lsm = lambda z: z - z.max(1, keepdims=True) - np.log(np.exp(z - z.max(1, keepdims=True)).sum(1, keepdims=True))
L = {k: lsm(Z[k]['logits'].astype(np.float64)) for k in Z}
ba = lambda P, m=None: float(np.mean([(P[m][y[m] == c].argmax(1) == c).mean() for c in np.unique(y)])) if m is not None else float(np.mean([(P[y == c].argmax(1) == c).mean() for c in np.unique(y)]))
R = {}
for k in L: R[k] = ba(L[k])
mean3 = (L['q8v5'] + L['ll8v5'] + L['q14v5']) / 3; R['mean3'] = ba(mean3); R['mean3_B0f0'] = ba(mean3, fold == 0)
w321 = (3 * L['q14v5'] + 2 * L['q8v5'] + 1 * L['ll8v5']) / 6; R['w321'] = ba(w321); R['w321_B0f0'] = ba(w321, fold == 0)
z = np.load('out/v21/H1/zangty/q14v5/oof_members.npz'); R['note'] = 'BA = macro recall over 18 classes, plain argmax (no Sinkhorn); reference only'
print(json.dumps(R, indent=1)); json.dump(R, open('analysis_v21/H1_frontier/logs/card_b_ref.json', 'w'), indent=1)
