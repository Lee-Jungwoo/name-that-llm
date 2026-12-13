"""v21-H79 (design e2afc66, 문턱 결과 전): tbn12321 공개 stack OOF(CC0) × 우리 Bn nested 섞기.

    OMP_NUM_THREADS=1 nice -n 10 .venv/bin/python -I -W ignore analysis_v21/H79_tbnoof/measure_h79.py > analysis_v21/H79_tbnoof/logs/measure_h79.log
"""
import json, sys, hashlib
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / 'analysis_v21/H54_cqerr'))
import cq_base  # noqa: E402

NPZ = ROOT / 'out/v21/H79/dl/stack_oof.npz'
SHA = '518af23ded315fccea98a5c2ffd8825c8eaa28a0e2ebcae3029fbaaafe5e4947'
assert hashlib.sha256(NPZ.read_bytes()).hexdigest() == SHA, 'npz 판이 design과 다름'
b = cq_base.load(); y, fold, G, J, LABELS, wba, Bn, Cq, Q = (b[k] for k in ('y', 'fold', 'G', 'J', 'LABELS', 'wba', 'Bn', 'Cq', 'Q'))
tr = pd.read_csv(ROOT / 'data/name-that-llm/train.csv'); ids = tr.id.astype(str).values; N = len(y)
assert (np.array(LABELS)[y] == tr.model.values).all()
GRID = np.round(np.arange(0, 3.0001, 0.05), 2); allr = np.ones(N, bool)
res = {}

# ---------- 1. 받기 점검 ----------
z = np.load(NPZ, allow_pickle=False); tl = [str(x) for x in z['labels']]
chk = dict(ids_same_order=bool((z['ids'].astype(str) == ids).all()), labels_eq_sorted_train=tl == sorted(tr.model.unique()),
           labels_eq_ours=tl == list(LABELS), y_matches_train=float((np.array(tl)[z['y']] == tr.model.values).mean()))
assert chk['ids_same_order'] and chk['labels_eq_sorted_train'] and chk['y_matches_train'] == 1.0
perm = [tl.index(l) for l in LABELS]
T = J.lsm(z['lp'][:, perm].astype(np.float64)); tf = z['folds'].astype(int)
chk['rowsum_exp_maxdev'] = round(float(np.abs(np.exp(z['lp'].astype(np.float64)).sum(1) - 1).max()), 4)
chk['y_after_perm_eq_ours'] = bool((np.array(LABELS)[y] == np.array(tl)[z['y']]).all())
res['check'] = chk; print('check', json.dumps(chk))

# ---------- 2. fold 정직성 ----------
cross = int(sum(len(set(tf[G == g])) > 1 for g in np.unique(G)))
ct = pd.crosstab(tf, fold); same = bool(((ct > 0).sum(1) == 1).all() and ((ct > 0).sum(0) == 1).all())
res['fold'] = dict(prompts_crossing_folds=cross, n_prompts=int(len(np.unique(G))), same_split_as_B0=same, crosstab=ct.values.tolist())
print('fold', json.dumps(res['fold']))


def g3_rho(X, rs, nrep=200):   # H62 measure_h62.py g3_rho 그대로(cols=None)
    ug, gi = np.unique(G, return_inverse=True)
    def stat(gidx):
        s = np.zeros((len(ug), X.shape[1])); n = np.bincount(gidx, minlength=len(ug))[:, None]
        np.add.at(s, gidx, X); m = s / n; return float(m.var(0).mean())
    t = stat(gi); null = []
    cells = [np.flatnonzero((fold == k) & (y == c)) for k in range(5) for c in range(18)]
    for _ in range(nrep):
        g2 = gi.copy()
        for cl in cells:
            if len(cl) > 1: g2[cl] = gi[rs.permutation(cl)]
        null.append(stat(g2))
    return round(t / float(np.median(null)), 3)


pt = T.argmax(1); pb = Bn.argmax(1); pq = Cq.argmax(1)
hon = dict(ba_single_ourfold=round(wba(y, pt), 4), leak_flag_gt_0p76=bool(wba(y, pt) > 0.76),
           ba_by_tbn_fold=[round(wba(y[tf == k], pt[tf == k]), 4) for k in range(5)],
           ba_by_B0_fold=[round(wba(y[fold == k], pt[fold == k]), 4) for k in range(5)],
           G3_rho=dict(tbn=g3_rho(T, np.random.RandomState(3)), self_Bn=g3_rho(Bn, np.random.RandomState(3)), self_q38r4=g3_rho(Q, np.random.RandomState(3))))
hon['verdict'] = '정직' if (cross == 0 and not hon['leak_flag_gt_0p76']) else '낙관(누수 가능)'
res['honesty'] = hon; print('honesty', json.dumps(hon))

# ---------- 3. 단독 · 오답 겹침 ----------
def overlap(pa, pbb, na, nb):
    ea, eb = pa != y, pbb != y
    return {f'both_wrong': int((ea & eb).sum()), f'only_{na}_wrong': int((ea & ~eb).sum()), f'only_{nb}_wrong': int((~ea & eb).sum()), 'both_right': int((~ea & ~eb).sum()),
            f'{na}_wrong_n': int(ea.sum()), f'{nb}_acc_on_{na}_wrong': round(float((pbb[ea] == y[ea]).mean()), 4),
            f'{nb}_wrong_n': int(eb.sum()), f'{na}_acc_on_{nb}_wrong': round(float((pa[eb] == y[eb]).mean()), 4),
            'err_phi': round(float(np.corrcoef(ea.astype(float), eb.astype(float))[0, 1]), 4), 'argmax_agree': round(float((pa == pbb).mean()), 4)}
res['single'] = dict(Bn=round(wba(y, pb), 4), Cq=round(wba(y, pq), 4), tbn=round(wba(y, pt), 4))
res['overlap_Bn_tbn'] = overlap(pb, pt, 'Bn', 'tbn'); res['overlap_Cq_tbn'] = overlap(pq, pt, 'Cq', 'tbn')
print('single', res['single']); print('overlap Bn×tbn', json.dumps(res['overlap_Bn_tbn'])); print('overlap Cq×tbn', json.dumps(res['overlap_Cq_tbn']))

# ---------- 4. nested 섞기 ----------
def nested(base, add, fo):   # H62 nested 그대로(전 행), fold는 인자
    out = base.copy(); ws = []
    for k in range(5):
        a = fo != k; bm = fo == k
        w = max(GRID, key=lambda w: (wba(y[a], (base[a] + w * add[a]).argmax(1)), -w)); ws.append(float(w)); out[bm] = base[bm] + w * add[bm]
    return out, ws


blend = {}
for tag, base, add, fo in (('Bn+tbn@B0', Bn, T, fold), ('Bn+tbn@tbnfold', Bn, T, tf), ('Cq+tbn@B0', Cq, T, fold), ('tbn+Bn@B0', T, Bn, fold)):
    P, w = nested(base, add, fo)
    blend[tag] = dict(w=w, **J.paired(y, base.argmax(1), P.argmax(1), G, np.random.RandomState(79)))
    if tag == 'Bn+tbn@B0': blend[tag]['vs_tbn_alone'] = round(wba(y, P.argmax(1)) - wba(y, pt), 4)
    print(tag, json.dumps(blend[tag]))
res['blend'] = blend

# ---------- 5. 판정 ----------
d = blend['Bn+tbn@B0']['delta']; acc = res['overlap_Bn_tbn']['tbn_acc_on_Bn_wrong']
c1, c2 = d >= 0.010, acc >= 0.30
res['judge'] = dict(delta_over_Bn=d, thr_delta=0.010, pass_delta=c1, tbn_acc_on_Bn_wrong=acc, thr_acc=0.30, pass_acc=c2,
                    honesty=hon['verdict'], verdict=('PASS' if c1 and c2 else 'FAIL') + ('(상한, 낙관 OOF)' if hon['verdict'] != '정직' else ''))
print('\njudge', json.dumps(res['judge'], ensure_ascii=False))
json.dump(res, open(HERE / 'measure_h79.json', 'w'), indent=1, ensure_ascii=False, default=str)
