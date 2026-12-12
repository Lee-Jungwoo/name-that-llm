"""v21-H34 (design 5f208c0, thresholds fixed before results): orthogonality of public siddhantrajhans OOFs and
Ministral-3-8B locked-540 predictions vs the B0 A-approx OOF (H5 M1b base: w321 + nq8 + PB-115 mt_lr).

    OMP_NUM_THREADS=2 nice -n 10 .venv/bin/python -I -W ignore analysis_v21/H34_r3readers/measure_h34.py > analysis_v21/H34_r3readers/logs/measure_h34.log
"""
import json, sys, os
os.environ.setdefault('OMP_NUM_THREADS', '2')
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'analysis_v20/H20_sibclm')); sys.path.insert(0, str(ROOT / 'tools/eval'))
import judge_h20 as J  # noqa: E402
from ntl_eval import LABELS, wba  # noqa: E402

DL = ROOT / 'out/v21/H34/dl'
tr, S0m, y, fold = J.load_base(); ids = tr.id.astype(str).values; G = tr.prompt_id.values; N = len(y)
R = {n: J.lsm(np.load(ROOT / f'out/v20/H7/kaushik_ref/judge_{n}/{n}_oof_B0.npz')['logits'].astype(np.float64)) for n in J.READERS}
spine = J.lsm((3 * R['q14v5'] + 2 * R['q8v5'] + R['ll8v5']) / 6)
bank = np.load(ROOT / 'out/v20/H9/dl/stage1_10model_oof_bank.npz', allow_pickle=True)
bl = [str(x) for x in bank['labels']]; perm = [bl.index(l) for l in LABELS]
pos = {s: i for i, s in enumerate(bank['ids'].astype(str))}; ix = np.array([pos[s] for s in ids])
def lp(p):
    p = p[ix][:, perm].astype(np.float64)
    return J.lsm(p) if p.min() < 0 else np.log(np.clip(p / p.sum(1, keepdims=True), 1e-6, 1))
nq8 = lp(bank['m_nq8'])
pb = np.load(ROOT / 'out/v21/H5/dl/pb115_L160_max_diverse_oofs.npz', allow_pickle=False); assert (pb['y'] == bank['y']).all()
PBmt = lp(pb['mt_lr'])

g = np.round(np.arange(0, 2.01, 0.1), 2)
def nested(base, add, sel, grid=g):
    out = base.copy(); ws = []
    for k in range(5):
        a = sel & (fold != k); b = sel & (fold == k)
        if b.sum() == 0: continue
        w = max(grid, key=lambda w: (wba(y[a], (base[a] + w * add[a]).argmax(1)), -w)); ws.append(float(w)); out[b] = base[b] + w * add[b]
    return out, ws
allr = np.ones(N, bool)
S1, w1 = nested(spine, nq8, allr); B, w2 = nested(S1, PBmt, allr)
baB = wba(y, B.argmax(1)); print('S0 w321 BA', round(wba(y, spine.argmax(1)), 4), '| S1 BA', round(wba(y, S1.argmax(1)), 4), w1, '| B BA', round(baB, 4), w2, '| S0m BA', round(wba(y, S0m.argmax(1)), 4))
assert abs(baB - 0.7109) <= 0.001, 'base B reproduction outside +-0.001 of H5 0.7109: stop'

# public siddhantrajhans OOFs
def load_sid(f):
    z = np.load(DL / 'code' / f, allow_pickle=False); lab = [str(x) for x in z['labels']]; p = [lab.index(l) for l in LABELS]
    assert (z['ids'].astype(str) == ids).all()
    return J.lsm(z['lp'][:, p].astype(np.float64))
SID = {'q38r4_oof': 'oof__q38r4__oof.npz', 'q14_seth': 'oof__q14_seth__stage1_on_train.npz', 'q14_gfl': 'oof__q14_gfl__stage1_on_train.npz',
       'q25_v5e2': 'oof__q25_v5e2__stage1_on_train.npz', 'q38_mix': 'oof__q38_mix__stage1_on_train.npz', 'q8_mix': 'oof__q8_mix__stage1_on_train.npz',
       'q38r4_s1': 'oof__q38r4__stage1_on_train.npz'}
M = {k: load_sid(v) for k, v in SID.items()}
M['bundle_R104'] = J.lsm((M['q14_seth'] + M['q14_gfl'] + M['q38r4_oof']) / 3)
M['bundle_R301'] = J.lsm(sum(M[k] for k in ('q38r4_oof', 'q14_seth', 'q14_gfl', 'q25_v5e2', 'q38_mix', 'q8_mix')) / 6)
GEM = [LABELS.index('gemini-3.7-flash'), LABELS.index('gemini-3.8-flash')]
def rec(pred, cls, sel=None):
    sel = allr if sel is None else sel
    return sum(float(((pred == c) & (y == c) & sel).sum() / max(1, ((y == c) & sel).sum())) for c in cls)

def ortho(base, cand, sel):
    pb_, pc = base[sel].argmax(1), cand[sel].argmax(1); yy = y[sel]
    eb, ec = (pb_ != yy).astype(float), (pc != yy).astype(float)
    return dict(ba_single=round(wba(yy, pc), 4), agree=round(float((pb_ == pc).mean()), 4), err_phi=round(float(np.corrcoef(eb, ec)[0, 1]), 4),
                base_wrong_cand_right=int(((eb == 1) & (ec == 0)).sum()), both_wrong=int(((eb == 1) & (ec == 1)).sum()))

rs = np.random.RandomState(0); res = dict(base=dict(S1_w=w1, B_w=w2, ba_B=round(baB, 4)))
print('\n== 2,699 rows, base B ==')
for k, L in M.items():
    o = ortho(B, L, allr); C, ws = nested(B, L, allr)
    pr = J.paired(y, B.argmax(1), C.argmax(1), G, rs)
    o.update(w=ws, gem_rec_delta=round(rec(C.argmax(1), GEM) - rec(B.argmax(1), GEM), 4), **pr)
    o['leak_flag'] = o['ba_single'] > 0.76
    o['fold_ba'] = [round(wba(y[fold == f], L[fold == f].argmax(1)), 4) for f in range(5)]
    res[k] = o; print(k, json.dumps(o))
# reference: same members over the weak base S0m (load_base mean), to see shrinkage as the base gets stronger
print('\n== reference: over S0m (equal-mean three L24) ==')
for k in ('q38r4_oof', 'q14_seth', 'bundle_R104', 'bundle_R301'):
    C, ws = nested(S0m, M[k], allr); pr = J.paired(y, S0m.argmax(1), C.argmax(1), G, rs); res[f'S0m_{k}'] = dict(w=ws, **pr); print('S0m +', k, json.dumps(res[f'S0m_{k}']))

# verdicts per design 2.3
def verdict(r): return bool(r['delta'] >= r['two_sd'] and r['ci95'][0] > 0)
res['verdict'] = dict(
    R3_01_C1=dict(pass_=verdict(res['q38r4_oof']), strong=bool(verdict(res['q38r4_oof']) and res['q38r4_oof']['delta'] >= 0.010), leak=res['q38r4_oof']['leak_flag']),
    R3_01_C9_ref=dict(pass_=verdict(res['bundle_R301'])),
    R1_04_C2=dict(pass_=bool(verdict(res['q14_seth']) and res['q14_seth']['gem_rec_delta'] >= 0.03), leak=res['q14_seth']['leak_flag']),
    R1_04_C8_ref=dict(pass_=bool(verdict(res['bundle_R104']) and res['bundle_R104']['gem_rec_delta'] >= 0.03)))

# Ministral-3-8B, locked 540
P = json.load(open(DL / 'ministral/final_results_test_predictions.json'))
cfg = json.load(open(DL / 'ministral/config.json')); mlab = [cfg['id2label'][str(i)] for i in range(18)]; mp = [mlab.index(l) for l in LABELS]
pos2 = {s: i for i, s in enumerate(ids)}
print('\n== Ministral locked 540 rows ==')
for st in ('stage1', 'stage2'):
    rows = np.array([pos2[r['id']] for r in P[st]]); sc = np.array([r['scores'] for r in P[st]], dtype=np.float64)[:, mp]
    assert all(tr.model.values[pos2[r['id']]] == r['label'] for r in P[st])
    L = np.zeros((N, 18)); L[rows] = J.lsm(sc); sel = np.zeros(N, bool); sel[rows] = True
    res[f'mini_{st}'] = dict(n=int(sel.sum()), folds=np.bincount(fold[sel], minlength=5).tolist())
    o = ortho(B, L, sel); C, ws = nested(B, L, sel); pr = J.paired(y[sel], B[sel].argmax(1), C[sel].argmax(1), G[sel], rs)
    o.update(w=ws, base_ba_540=round(wba(y[sel], B[sel].argmax(1)), 4), **pr); res[f'mini_{st}'].update(o); print('ministral', st, json.dumps(res[f'mini_{st}']))
    if st == 'stage2': sel540 = sel
for k in ('q38r4_oof', 'q14_seth'):
    C, ws = nested(B, M[k], sel540); pr = J.paired(y[sel540], B[sel540].argmax(1), C[sel540].argmax(1), G[sel540], rs)
    res[f'540_{k}'] = dict(w=ws, **pr); print('same 540 rows +', k, json.dumps(res[f'540_{k}']))
m2, m1 = res['mini_stage2'], res['mini_stage1']
res['verdict']['R3_04'] = dict(pass_=bool(m2['delta'] >= max(0.008, m2['two_sd']) and m2['ci95'][0] > 0 and m1['delta'] >= 0.005))
print('\nverdict', json.dumps(res['verdict']))
json.dump(res, open(ROOT / 'analysis_v21/H34_r3readers/measure_h34.json', 'w'), indent=1)
