"""v21-H25 gauss 단계 점수(design c5a59eb 3장 (b)): proxy_all.py와 같은 표본(반복 20, 프롬프트마다 3행, RandomState(500 + r))에서
q8v5 gauss 점수를 기준(in-sample fit: fold 어댑터 f_k 특징의 fold 밖 행) · 후보(OOF fit: Zoof의 fold 밖 행)로 셈. H16 gauss_oof와 같은 cfg · T · 묶음(참 프롬프트).
usage: python gauss_frame.py FEATDIR OUT_NPZ   (FEATDIR = feats_q8.py 전체 행 출력 Z_q8v5_f{a}.npy)"""
import json, sys, time
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'analysis_v21/H11_s10pre/src')); sys.path.insert(0, str(ROOT / 'analysis_v20/H20_sibclm')); sys.path.insert(0, str(ROOT / 'tools/eval'))
import gauss as ga  # noqa: E402  (Av734p20 셀 13 그대로)
from judge_h20 import load_base  # noqa: E402
CFG = dict(red='wpca', d=128, se_shrink='lw', sp_shrink='lw', lam_floor=1e-4, n_exact=5, inj=True, iters=5, repel=True, sp_scale=1.0)   # 셀 24 그대로
REPS, M, SEED0 = 20, 3, 500
T0 = time.time()
fd, outp = Path(sys.argv[1]), Path(sys.argv[2]); outp.parent.mkdir(parents=True, exist_ok=True)
tr, LA, y, fold = load_base(); pid = np.asarray(tr.prompt_id.astype(str).tolist())
f2a = np.load(ROOT / 'out/v20/H7/kaushik_ref/judge_q8v5/q8v5_oof_B0.npz', allow_pickle=True)['pair_fold_to_adapter'].astype(int)
Z = {k: np.load(fd / f'Z_q8v5_f{f2a[k]}.npy').astype(np.float32) for k in range(5)}
Zoof = np.zeros_like(Z[0])
for k in range(5): Zoof[fold == k] = Z[k][fold == k]
PB, PC = {}, {}
for k in range(5):
    I = np.flatnonzero(fold != k); gi = np.unique(pid[I], return_inverse=True)[1]
    PB[k] = dict(ga.fit(Z[k][I], y[I], gi, CFG), T1=3.0, Tg=3.0); PC[k] = dict(ga.fit(Zoof[I], y[I], gi, CFG), T1=3.0, Tg=3.0)
    print(f'[{time.time() - T0:.0f}s] fit fold {k}', flush=True)
out = {}; up = np.unique(pid); ch = 0
for r in range(REPS):
    rs = np.random.RandomState(SEED0 + r)
    ix = np.concatenate([rs.choice(np.flatnonzero(pid == p), M, replace=False) for p in up])
    sb = np.zeros((len(ix), 18)); sc = np.zeros((len(ix), 18))
    for k in range(5):
        s = np.flatnonzero(fold[ix] == k); gl = np.unique(pid[ix][s], return_inverse=True)[1]
        sb[s] = ga.scores(Z[k][ix[s]], gl, PB[k]); sc[s] = ga.scores(Z[k][ix[s]], gl, PC[k])
    out[f'ix_{r}'] = ix; out[f'sb_{r}'] = sb; out[f'sc_{r}'] = sc
    ch += int(((LA[ix] + 0.073 * sb).argmax(1) != (LA[ix] + 0.073 * sc).argmax(1)).sum())
    print(f'[{time.time() - T0:.0f}s] rep {r} stacked changed so far {ch}', flush=True)
assert all(np.isfinite(v).all() for v in out.values())
np.savez_compressed(outp, **out)
print('== H25 GAUSS DONE', json.dumps(dict(reps=REPS, rows=REPS * len(up) * M, stacked_changed=ch, sec=round(time.time() - T0))), flush=True)
