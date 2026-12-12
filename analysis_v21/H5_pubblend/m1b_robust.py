"""v21-H5 M1b (supplementary, after M1; does NOT change the design verdict, R55): does the cl gain survive when
A-like stronger columns are added to the proxy base? PB-115 L160 max OOF (GLM/Flash prefix-likelihood head) on all rows,
and Qwen3.8-27B Run6A-closest fold0 union logits (954 honest rows), both from amanatar bank (CC BY-SA 4.0).

    nice -n 10 .venv/bin/python -I -W ignore analysis_v21/H5_pubblend/m1b_robust.py > analysis_v21/H5_pubblend/logs/m1b_robust.log
"""
import json, sys, os
os.environ.setdefault('OMP_NUM_THREADS', '2')
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'analysis_v20/H20_sibclm')); sys.path.insert(0, str(ROOT / 'tools/eval'))
import judge_h20 as J  # noqa: E402
from ntl_eval import LABELS, wba  # noqa: E402

tr, _, y, fold = J.load_base(); ids = tr.id.astype(str).values; G = tr.prompt_id.values
R = {n: J.lsm(np.load(ROOT / f'out/v20/H7/kaushik_ref/judge_{n}/{n}_oof_B0.npz')['logits'].astype(np.float64)) for n in J.READERS}
spine = J.lsm((3 * R['q14v5'] + 2 * R['q8v5'] + R['ll8v5']) / 6)
bank = np.load(ROOT / 'out/v20/H9/dl/stage1_10model_oof_bank.npz', allow_pickle=True)
bl = [str(x) for x in bank['labels']]; perm = [bl.index(l) for l in LABELS]
pos = {s: i for i, s in enumerate(bank['ids'].astype(str))}; ix = np.array([pos[s] for s in ids])
def lp(p):
    p = p[ix][:, perm].astype(np.float64)
    return J.lsm(p) if p.min() < 0 else np.log(np.clip(p / p.sum(1, keepdims=True), 1e-6, 1))  # bank = log-probs, PB-115 = probs
M = {str(m): lp(bank['m_' + str(m)]) for m in bank['members']}
clm = J.lsm(sum(M[m] for m in M if m.startswith('cl')) / 6)
pb = np.load(ROOT / 'out/v21/H5/dl/pb115_L160_max_diverse_oofs.npz', allow_pickle=False)
assert (pb['y'] == bank['y']).all()  # same row order as bank
PB = {k: lp(pb[k]) for k in ('mt_lr', 'eng_lr', 'eng_lgb1')}
for k, v in PB.items(): print(f'PB-115 {k} BA {wba(y, v.argmax(1)):.4f}')
r6 = np.load(ROOT / 'out/v21/H5/dl/oof_run6a_fold0_union.npz')
rl = [str(x) for x in r6['labels']]; p6 = [rl.index(l) for l in LABELS]
rows27 = np.array([np.flatnonzero(ids == s)[0] for s in r6['ids'].astype(str)])
L27 = np.full((len(y), 18), np.nan); L27[rows27] = J.lsm(r6['logits'][:, p6].astype(np.float64))
print('27B rows', len(rows27), 'B0 folds of those rows', np.bincount(fold[rows27], minlength=5), 'BA 27B', round(wba(y[rows27], L27[rows27].argmax(1)), 4))

g = np.round(np.arange(0, 2.01, 0.1), 2)
def nested(base, add, sel, grid=g):
    """weight for `add` chosen on other folds (BA within sel), applied per fold. returns logits."""
    out = base.copy(); ws = []
    for k in range(5):
        a = sel & (fold != k); b = sel & (fold == k)
        if b.sum() == 0: continue
        w = max(grid, key=lambda w: (wba(y[a], (base[a] + w * add[a]).argmax(1)), -w)); ws.append(float(w)); out[b] = base[b] + w * add[b]
    return out, ws
allr = np.ones(len(y), bool); rs = np.random.RandomState(0); res = {}
S1, w = nested(spine, M['nq8'], allr); print('S1 BA', round(wba(y, S1.argmax(1)), 4), w)
for pk in PB:
    B2, w2 = nested(S1, PB[pk], allr); C2, wc = nested(B2, clm, allr)
    res[f'B2_{pk}'] = dict(w_pb=w2, w_cl=wc, base=round(wba(y, B2.argmax(1)), 4), **J.paired(y, B2.argmax(1), C2.argmax(1), G, rs)); print(f'+cl over S1+PB({pk})', res[f'B2_{pk}'])
B2, _ = nested(S1, PB["eng_lgb1"], allr)
sel = ~np.isnan(L27[:, 0]); L27z = np.nan_to_num(L27)
LEAK = wba(y[rows27], L27[rows27].argmax(1)) > 0.80
print('27B union leaky (BA > 0.80 vs honest fold0 0.711):', LEAK)
if LEAK:
    json.dump(res, open(ROOT / 'analysis_v21/H5_pubblend/m1b_robust.json', 'w'), indent=1); sys.exit(0)
# within 27B rows: base B3 = B2 + 27B (nested over folds present), then + cl
B3, w3 = nested(B2, L27z, sel); C3, wc3 = nested(B3, clm, sel)
r = sel
res['B3_27B'] = dict(w_27=w3, w_cl=wc3, base_B2=round(wba(y[r], B2[r].argmax(1)), 4), base_B3=round(wba(y[r], B3[r].argmax(1)), 4), **J.paired(y[r], B3[r].argmax(1), C3[r].argmax(1), G[r], rs))
print('+cl over S1+PB+27B (954 rows)', res['B3_27B'])
res['27B_over_B2'] = J.paired(y[r], B2[r].argmax(1), B3[r].argmax(1), G[r], rs); print('27B over S1+PB (954 rows)', res['27B_over_B2'])
# cl over B2 on the same 954 rows (to compare shrinkage)
C2, _ = nested(B2, clm, allr); res['cl_over_B2_954'] = J.paired(y[r], B2[r].argmax(1), C2[r].argmax(1), G[r], rs); print('+cl over S1+PB (same 954 rows)', res['cl_over_B2_954'])
json.dump(res, open(ROOT / 'analysis_v21/H5_pubblend/m1b_robust.json', 'w'), indent=1)
