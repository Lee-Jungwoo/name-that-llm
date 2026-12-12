"""v21-H20 PC 길(design 6장): H21 PC 특징(out/v21/H21/feat, float32 전체 행 꼴) → H20 커널 출력 꼴(proxy_h20.py · make_oof2.py 입력)로 줄임. numpy만 씀(PC venv에서 돎).
usage: python from_pc.py PC_FEATDIR B0_Q14_NPZ OUTDIR
- Zown_q14v5.npy(float32) = fold k 행 ← Z_q14v5_f{k}.npy. 대리 fold = Z_q14v5_f{k}가 전체 행인 k(H21: f0 · f1) → Z_q14v5_f{k}_rest.npy(float16) + idx.
- Zown_q8v5.npy(float32) ← q8/Z_q8v5_f{k}.npy fold k 행(H21 시간 가드로 없을 수 있음 → 없으면 만들지 않음).
- anchor_q14v5.npz ← Z_q14v5.npy(full) 행 0 · 1. heads 복사. fold_b0.npy ← B0 npz."""
import json, shutil, sys
from pathlib import Path
import numpy as np
fd, b0p, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]); out.mkdir(parents=True, exist_ok=True)
b0 = np.load(b0p, allow_pickle=True); fold = b0['fold'].astype(int); assert (b0['pair_fold_to_adapter'].astype(int) == np.arange(5)).all()
np.save(out / 'fold_b0.npy', fold); n = len(fold); rec = dict(src=str(fd), n=n, proxy_folds=[], q8=False)
Zo = None
for k in range(5):
    Z = np.load(fd / f'Z_q14v5_f{k}.npy', mmap_mode='r'); assert Z.shape[0] == n
    if Zo is None: Zo = np.zeros(Z.shape, np.float32)
    r = fold == k; Zo[r] = Z[r]; assert (np.abs(Zo[r]).sum(1) > 0).all(), f'f{k} 자기 행 빈 칸'
    rest = np.flatnonzero(~r)
    if (np.abs(np.asarray(Z[rest[:64]])).sum(1) > 0).all() and (np.abs(np.asarray(Z[rest])).sum(1) > 0).all():   # 전체 행을 센 fold 어댑터
        np.save(out / f'Z_q14v5_f{k}_rest.npy', np.asarray(Z[rest]).astype(np.float16)); np.save(out / f'idx_q14v5_f{k}_rest.npy', rest); rec['proxy_folds'].append(k)
    shutil.copy2(fd / f'heads_q14v5_f{k}.npz', out / f'heads_q14v5_f{k}.npz'); del Z
assert np.isfinite(Zo).all(); np.save(out / 'Zown_q14v5.npy', Zo); del Zo
Zf = np.load(fd / 'Z_q14v5.npy', mmap_mode='r'); np.savez(out / 'anchor_q14v5.npz', idx=np.array([0, 1]), Z=np.asarray(Zf[[0, 1]], np.float32)); del Zf
q8 = fd / 'q8'
if all((q8 / f'Z_q8v5_f{k}.npy').exists() for k in range(5)):
    Z8 = None
    for k in range(5):
        Z = np.load(q8 / f'Z_q8v5_f{k}.npy', mmap_mode='r')
        if Z8 is None: Z8 = np.zeros(Z.shape, np.float32)
        r = fold == k; Z8[r] = Z[r]; assert (np.abs(Z8[r]).sum(1) > 0).all(), f'q8 f{k} 자기 행 빈 칸'
        shutil.copy2(q8 / f'heads_q8v5_f{k}.npz', out / f'heads_q8v5_f{k}.npz')
    assert np.isfinite(Z8).all(); np.save(out / 'Zown_q8v5.npy', Z8); rec['q8'] = True
rec['files'] = {p.name: p.stat().st_size for p in sorted(out.iterdir())}
json.dump(rec, open(out / 'from_pc.json', 'w'), indent=1); print('== FROM_PC OK', json.dumps(rec), flush=True)
