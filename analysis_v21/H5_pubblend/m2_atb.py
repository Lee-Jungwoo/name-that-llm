"""v21-H5 M2: card 1 CPU P0 — ATB sibling tie-break rule (public aikhmelnytskyy kernel, fixed params) on proxy base
B = S1 (w321 + nq8) + PB-115 L160 max mt_lr. Threshold committed in design 07fe7fd.

    nice -n 10 .venv/bin/python -I -W ignore analysis_v21/H5_pubblend/m2_atb.py > analysis_v21/H5_pubblend/logs/m2_atb.log
"""
import json, sys, os
os.environ.setdefault('OMP_NUM_THREADS', '2')
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'analysis_v20/H20_sibclm')); sys.path.insert(0, str(ROOT / 'tools/eval')); sys.path.insert(0, str(ROOT / 'analysis_v21/H5_pubblend'))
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
    return J.lsm(p) if p.min() < 0 else np.log(np.clip(p / p.sum(1, keepdims=True), 1e-6, 1))
M = {str(m): lp(bank['m_' + str(m)]) for m in bank['members']}
pb = np.load(ROOT / 'out/v21/H5/dl/pb115_L160_max_diverse_oofs.npz', allow_pickle=False); assert (pb['y'] == bank['y']).all()
g = np.round(np.arange(0, 2.01, 0.1), 2); allr = np.ones(len(y), bool)
def nested(base, add, grid=g):
    out = base.copy()
    for k in range(5):
        a, b = fold != k, fold == k
        w = max(grid, key=lambda w: (wba(y[a], (base[a] + w * add[a]).argmax(1)), -w)); out[b] = base[b] + w * add[b]
    return out
S1 = nested(spine, M['nq8'])
fam = np.array([next((p for p in ('gpt', 'gemini', 'claude', 'glm') if l.startswith(p)), l) for l in LABELS])
cl5 = np.exp(sum(M[m] for m in M if m.startswith('cl5_')) / 5); cl5 /= cl5.sum(1, keepdims=True)
cl6 = np.exp(M['cl6']); cl6 /= cl6.sum(1, keepdims=True)
OUR = 0.3 * cl6 + 0.7 * cl5
rs = np.random.RandomState(0); res = {}
for pk in ('mt_lr', 'eng_lr', 'eng_lgb1'):
    B = nested(S1, lp(pb[pk])); P = np.exp(J.lsm(B)); bp = B.argmax(1)
    o = np.argsort(-P, 1); t1, t2 = o[:, 0], o[:, 1]; n_ = np.arange(len(y))
    gap = P[n_, t1] - P[n_, t2]
    cand = (fam[t1] == fam[t2]) & np.isin(fam[t1], ['claude', 'gpt', 'gemini']) & (gap < 0.2)
    q1 = OUR[n_, t1] / (OUR[n_, t1] + OUR[n_, t2]); q2 = 1 - q1
    new = bp.copy(); flip = cand & (q2 >= 0.7); new[flip] = t2[flip]
    r = dict(base_ba=round(wba(y, bp), 4), cand_rows=int(cand.sum()), flipped=int(flip.sum()), **J.paired(y, bp, new, G, rs))
    r['pass'] = bool(r['delta'] >= 0.005 and r['ci95'][0] > 0 and r['fix'] >= 1.5 * max(r['brk'], 1e-9) and r['fix'] > 0)
    res[pk] = r; print(pk, r)
print('M2 판정(design 07fe7fd, 주 입력 mt_lr):', 'PASS' if res['mt_lr']['pass'] else 'FAIL')
json.dump(res, open(ROOT / 'analysis_v21/H5_pubblend/m2_atb.json', 'w'), indent=1)
