"""v21-H5 M1: cl6 + cl5x5 (small-reader family) proxy blend over A-approx stage 1 (design 9ca298d).

    nice -n 10 .venv/bin/python -I -W ignore analysis_v21/H5_pubblend/m1_clblend.py > analysis_v21/H5_pubblend/logs/m1_clblend.log
"""
import json, sys, os
os.environ.setdefault('OMP_NUM_THREADS', '2'); os.environ.setdefault('OPENBLAS_NUM_THREADS', '2')
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'analysis_v20/H20_sibclm')); sys.path.insert(0, str(ROOT / 'tools/eval'))
import judge_h20 as J  # noqa: E402
from ntl_eval import LABELS, wba  # noqa: E402
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

tr, _, y, fold = J.load_base()
ids = tr.id.astype(str).values
R = {}
for n in J.READERS:
    d = np.load(ROOT / f'out/v20/H7/kaushik_ref/judge_{n}/{n}_oof_B0.npz', allow_pickle=True); R[n] = J.lsm(d['logits'].astype(np.float64))
S0 = 3 * R['q14v5'] + 2 * R['q8v5'] + 1 * R['ll8v5']
ba0 = wba(y, S0.argmax(1)); print('S0 w321 BA', round(ba0, 4), '(design 재현 0.6428)'); assert abs(ba0 - 0.6428) <= 0.001

bank = np.load(ROOT / 'out/v20/H9/dl/stage1_10model_oof_bank.npz', allow_pickle=True)
bl = [str(x) for x in bank['labels']]; perm = [bl.index(l) for l in LABELS]
pos = {s: i for i, s in enumerate(bank['ids'].astype(str))}; ix = np.array([pos[s] for s in ids])
assert (np.array(bl)[bank['y'][ix]] == np.array(LABELS)[y]).all()
M = {}
for m in [str(x) for x in bank['members']]:
    p = bank['m_' + m][ix][:, perm].astype(np.float64)
    M[m] = np.log(np.clip(p / p.sum(1, keepdims=True), 1e-6, 1)) if p.min() >= 0 else J.lsm(p)
    print(f'  bank {m:22s} BA {wba(y, M[m].argmax(1)):.4f}')
CL = [m for m in M if m.startswith('cl')]
clm = J.lsm(sum(M[m] for m in CL) / len(CL)); print('cl mean BA', round(wba(y, clm.argmax(1)), 4))
spine = J.lsm(S0 / 6)
# error correlation
e_sp = spine.argmax(1) != y; e_cl = clm.argmax(1) != y
print('err spine', e_sp.mean().round(4), 'err cl', e_cl.mean().round(4), 'both', (e_sp & e_cl).mean().round(4), 'cl right where spine wrong', (e_sp & ~e_cl).sum())

def nested_w(base, add, grid):
    """outer B0 fold: weight chosen on other 4 folds by BA, applied to held fold."""
    pred = np.empty(len(y), int); ws = []
    for k in range(5):
        tr_ = fold != k
        best = max(grid, key=lambda w: (wba(y[tr_], (base[tr_] + w * add[tr_]).argmax(1)), -w))
        ws.append(best); te = fold == k; pred[te] = (base[te] + best * add[te]).argmax(1)
    return pred, ws

g = np.round(np.arange(0, 1.01, 0.05), 2)
p1, w_nq = nested_w(spine, M['nq8'], g); S1 = None
print('S1 = spine + nq8 nested BA', round(wba(y, p1), 4), 'w', w_nq)
# S1 as fixed-weight per fold logits for downstream
w_nq_k = np.array(w_nq)[fold]; S1 = spine + w_nq_k[:, None] * M['nq8']
base_pred = S1.argmax(1); print('S1 BA (per-fold w)', round(wba(y, base_pred), 4))
rs = np.random.RandomState(0); out = {'S0': round(ba0, 4), 'S1': round(wba(y, base_pred), 4), 'w_nq8': w_nq}
# (a) one weight on cl mean
pa, wa = nested_w(S1, clm, g); out['a'] = dict(w=wa, **J.paired(y, base_pred, pa, tr.prompt_id.values, rs)); print('(a)', out['a'])
# (b) amanatar style: 0.65 * linear(S1 + cl mean, nested w from a) + 0.35 * MetaLR10(C=0.015) on 10 bank members (+ none of ours)
X = np.concatenate([np.maximum(M[m], -12.0) for m in M], 1)
meta = np.zeros((len(y), 18))
for k in range(5):
    a, b = fold != k, fold == k
    sc = StandardScaler().fit(X[a]); lr = LogisticRegression(C=0.015, max_iter=3000).fit(sc.transform(X[a]), y[a])
    meta[b] = np.log(np.clip(lr.predict_proba(sc.transform(X[b])), 1e-9, 1))
print('MetaLR10 alone BA', round(wba(y, meta.argmax(1)), 4))
lin = J.lsm(S1 + np.array(wa)[fold][:, None] * clm)
pb = (0.65 * lin + 0.35 * meta).argmax(1); out['b'] = J.paired(y, base_pred, pb, tr.prompt_id.values, rs); print('(b)', out['b'])
# (b0) same but meta without cl (spine members only) -> isolates cl
Xs = np.concatenate([np.maximum(M[m], -12.0) for m in ['q14v5', 'q8v5', 'll8v5', 'nq8']], 1); meta0 = np.zeros_like(meta)
for k in range(5):
    a, b = fold != k, fold == k
    sc = StandardScaler().fit(Xs[a]); lr = LogisticRegression(C=0.015, max_iter=3000).fit(sc.transform(Xs[a]), y[a])
    meta0[b] = np.log(np.clip(lr.predict_proba(sc.transform(Xs[b])), 1e-9, 1))
pb0 = (0.65 * J.lsm(S1) + 0.35 * meta0).argmax(1); out['b0_noCL'] = J.paired(y, base_pred, pb0, tr.prompt_id.values, rs); print('(b0 no cl)', out['b0_noCL'])
out['b_vs_b0'] = J.paired(y, pb0, pb, tr.prompt_id.values, rs); print('(b vs b0: cl part only)', out['b_vs_b0'])
# (c) sibling tie-break only
fam = np.array([next((p for p in ('gpt', 'gemini', 'claude', 'glm') if l.startswith(p)), l) for l in LABELS])
L1 = J.lsm(S1); o = np.argsort(-L1, 1); t1, t2 = o[:, 0], o[:, 1]
mar = L1[np.arange(len(y)), t1] - L1[np.arange(len(y)), t2]; sib = (fam[t1] == fam[t2]) & (mar < 0.3)
pc = base_pred.copy(); rows = np.flatnonzero(sib)
for r in rows:
    c = [t1[r], t2[r]]; pc[r] = c[int(np.argmax(L1[r, c] + 0.5 * clm[r, c]))]
out['c'] = dict(rows=int(len(rows)), **J.paired(y, base_pred, pc, tr.prompt_id.values, rs)); print('(c)', out['c'])
thr = 0.010
out['verdict'] = {k: bool(out[k]['delta'] >= thr and out[k]['ci95'][0] > 0) for k in ('a', 'b', 'c')}
out['pass'] = any(out['verdict'].values()); print('PASS(design 문턱 +0.010 & 구간 아래 > 0):', out['pass'], out['verdict'])
json.dump(out, open(ROOT / 'analysis_v21/H5_pubblend/m1_clblend.json', 'w'), indent=1)
