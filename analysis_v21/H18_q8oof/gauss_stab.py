"""v21-H18 안정성 P0(design 5장, 결과 전): H16 카드 3 판정을 반복 20번 · 프롬프트 군집 bootstrap(반복 겹침 SD 과소 고침) · m · W_G · cfg 변형으로 다시 잼 (CPU).
usage: python gauss_stab.py FEATDIR OUTDIR   (FEATDIR = feats_q8.py 전체 행 출력, H16 run_pc3 꼴)"""
import json, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'analysis_v21/H11_s10pre/src')); sys.path.insert(0, str(ROOT / 'analysis_v21/H9_ideas2'))
import gauss as ga  # noqa: E402
from measure_h9 import load_base, paired  # noqa: E402
CFG = dict(red='wpca', d=128, se_shrink='lw', sp_shrink='lw', lam_floor=1e-4, n_exact=5, inj=True, iters=5, repel=True, sp_scale=1.0)
fd, out = Path(sys.argv[1]), Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
tr, LA, y, fold = load_base(); pid = np.unique(tr.prompt_id.astype(str).values, return_inverse=True)[1]
f2a = np.load(ROOT / 'out/v20/H7/kaushik_ref/judge_q8v5/q8v5_oof_B0.npz', allow_pickle=True)['pair_fold_to_adapter'].astype(int)
Z = {k: np.load(fd / f'Z_q8v5_f{f2a[k]}.npy').astype(np.float32) for k in range(5)}
Zoof = np.zeros_like(Z[0])
for k in range(5): Zoof[fold == k] = Z[k][fold == k]
VARS = {'main': CFG, 'd64': dict(CFG, d=64), 'd256': dict(CFG, d=256), 'sp0.5': dict(CFG, sp_scale=0.5)}
PRM = {}
for v, c in VARS.items():
    for k in range(5):
        I = np.flatnonzero(fold != k)
        PRM[v, k, 'base'] = dict(ga.fit(Z[k][I], y[I], pid[I], c), T1=3.0, Tg=3.0)
        PRM[v, k, 'cand'] = dict(ga.fit(Zoof[I], y[I], pid[I], c), T1=3.0, Tg=3.0)
    print('fit', v, flush=True)
res = {}
for v in VARS:
    for m in ((2, 3, 6) if v == 'main' else (3,)):
        S = {s: [] for s in ('y', 'pid', 'rep', 'sb', 'sc', 'la')}
        for r in range(20):
            for k in range(5):
                H = np.flatnonzero(fold == k); rs = np.random.RandomState(300 + 7 * r + k)
                ix = np.concatenate([rs.choice(H[pid[H] == p], min(m, int((pid[H] == p).sum())), replace=False) for p in np.unique(pid[H])])
                gl = np.unique(pid[ix], return_inverse=True)[1]
                S['sb'].append(ga.scores(Z[k][ix], gl, PRM[v, k, 'base'])); S['sc'].append(ga.scores(Z[k][ix], gl, PRM[v, k, 'cand']))
                S['y'].append(y[ix]); S['pid'].append(pid[ix]); S['rep'].append(np.full(len(ix), r)); S['la'].append(LA[ix])
        C = {s: np.concatenate(x) for s, x in S.items()}
        for wg in ((0.05, 0.073, 0.15) if (v == 'main' and m == 3) else (0.073,)):
            b = (C['la'] + wg * C['sb']).argmax(1); c = (C['la'] + wg * C['sc']).argmax(1)
            pr = paired(C['y'], b, c, C['pid'])   # 군집 = 프롬프트(반복 20번의 같은 프롬프트 행을 함께 뽑음)
            reps = [round(float(paired(C['y'][C['rep'] == r], b[C['rep'] == r], c[C['rep'] == r], C['pid'][C['rep'] == r])['delta']), 4) for r in range(20)]
            key = f'{v}|m{m}|w{wg}'
            res[key] = dict(pooled=pr, rep_deltas=reps, frac_rep_ge0=round(float(np.mean(np.array(reps) >= 0)), 3), rep_mean=round(float(np.mean(reps)), 4))
            print(key, json.dumps(res[key]), flush=True)
g = res['main|m3|w0.073']
crit = dict(i=g['pooled']['delta'] > 0 and g['pooled']['ci95'][0] > 0, ii=g['frac_rep_ge0'] >= 0.70,
            iii=res['main|m3|w0.05']['pooled']['delta'] > 0 and res['main|m3|w0.15']['pooled']['delta'] > 0,
            iv=sum(res[f'{v}|m3|w0.073']['pooled']['delta'] > 0 for v in ('d64', 'd256', 'sp0.5')) >= 2)
res['criteria'] = crit; res['verdict'] = 'STABLE' if all(crit.values()) else ('UNSTABLE' if g['pooled']['delta'] <= 0 else 'WEAK')
(out / 'gauss_stab.json').write_text(json.dumps(res, indent=1, default=float))
print('== H18 STAB', res['verdict'], json.dumps(crit), flush=True)
