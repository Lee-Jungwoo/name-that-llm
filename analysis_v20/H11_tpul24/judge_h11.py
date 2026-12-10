"""v20-H11 판정(design a9c0b57 4장): 우리 TPU oof.npz(stage 2, A 순서 = sorted 라벨)를 ntl_eval 라벨 순서로 바꿔
`out/v20/H7/judge/q8v5_oof_B0.npz`(공개 q8v5 B0 정직 OOF 0.6142) 대비 단독 BA Δ를 ntl_eval Base.delta(프롬프트 paired bootstrap)로 잰다.

    .venv/bin/python -I analysis_v20/H11_tpul24/judge_h11.py <oof.npz> [--save out/v20/H11/judge/h11_oof_ntl.npz]
"""
import argparse, sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'tools/eval'))
import ntl_eval as E  # noqa: E402

ap = argparse.ArgumentParser(); ap.add_argument('oof'); ap.add_argument('--save', default=str(ROOT / 'out/v20/H11/judge/h11_oof_ntl.npz')); a = ap.parse_args()
B = E.Base()
z = dict(np.load(a.oof, allow_pickle=True)); z['ids'] = np.asarray(z['ids']).astype(str)   # our own kernel output: ids are saved as an object array (pandas string dtype)
ref = np.load(ROOT / 'out/v20/H7/judge/q8v5_oof_B0.npz', allow_pickle=False)
assert list(ref['labels']) == E.LABELS
perm = [list(z['labels']).index(l) for l in E.LABELS]
pos = {i: j for j, i in enumerate(B.ids)}
idx = np.array([pos[i] for i in z['ids']])
ours = np.full((B.n, E.K), np.nan); ours[idx] = z['stage2'][:, perm]
have = np.zeros(B.n, bool); have[idx] = z['have2']
assert (B.y[idx] == np.array([E.LABELS.index(l) for l in np.array(z['labels'])[z['y']]])).all(), 'y mismatch'
rpos = np.array([pos[i] for i in ref['ids']]); base = np.full((B.n, E.K), np.nan); base[rpos] = ref['logits']
fold_b0 = np.full(B.n, -1); fold_b0[idx] = z['fold']
_k = fold_b0[rpos] >= 0
assert (fold_b0[rpos][_k] == ref['fold'][_k]).all(), 'B0 fold mismatch between our run and the reference'
rows = np.where(have)[0]
pa, pb = np.nan_to_num(base).argmax(1), np.nan_to_num(ours).argmax(1)
d, lo, hi, p = B.delta(pb, pa, rows=rows if len(rows) < B.n else None)
y = B.y; m = have
fix, brk = int(((pa != y) & (pb == y) & m).sum()), int(((pa == y) & (pb != y) & m).sum())
print(f'rows with our stage-2 OOF {m.sum()}/{B.n} | B0 folds present {sorted(set(fold_b0[m].tolist()))}')
print(f'단독 BA: ours {E.wba(y[m], pb[m]):.4f} | public q8v5 B0 {E.wba(y[m], pa[m]):.4f} (all rows {E.wba(y, pa):.4f})')
for k in range(5):
    r = m & (fold_b0 == k)
    if r.any(): print(f'  B0 fold {k}: ours {E.wba(y[r], pb[r]):.4f} | public {E.wba(y[r], pa[r]):.4f} | n {r.sum()}')
rule = 'A 칸 바꾸기 후보' if (d >= 0.010 and lo > 0) else ('묶음' if d > 0 else 'FAIL')
print(f'== 판정 입력 (v20-H11, q8v5_oof_B0 대비 단독 BA): Δ {d:+.4f} [{lo:+.4f}, {hi:+.4f}] P(Δ>0) {p:.3f} | 고침 {fix} / 망침 {brk} | '
      f'f {float((pa != pb)[m].mean()):.4f} | 규칙(design 4장): {rule}' + ('' if m.all() else ' | 부분(빠진 fold 있음)'))
Path(a.save).parent.mkdir(parents=True, exist_ok=True)
np.savez(a.save, logits=ours.astype(np.float32), ids=B.ids, y=B.y, labels=np.array(E.LABELS), fold=fold_b0,
         note='v20-H11 TPU q8v5 B0 OOF, stage-2 plain log-probs, ntl_eval label order; NaN rows = fold not done')
print('saved', a.save)
