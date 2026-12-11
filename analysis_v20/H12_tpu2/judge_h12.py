"""v20-H12 판정(design 7f56087 5장): 우리 TPU2 run의 oof.npz(stage 2, A 순서 = sorted 라벨)를 ntl_eval 라벨 순서로 바꿔 기준 대비 단독 BA Δ를
ntl_eval Base.delta(프롬프트 paired bootstrap)로 잰다. 기준: q8v5·q8v5e2 → out/v20/H7/judge/q8v5_oof_B0.npz(0.6142), ll8v5 → bank m_ll8v5(0.5968).
보조: --vs <다른 oof.npz>(예: tpul24 결과)와의 Δ도 같은 방식으로.

    .venv/bin/python -I analysis_v20/H12_tpu2/judge_h12.py <run> <oof.npz> [--vs <tpul24 oof.npz>]
"""
import argparse, sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'tools/eval'))
import ntl_eval as E  # noqa: E402

ap = argparse.ArgumentParser(); ap.add_argument('run', choices=['q8v5', 'll8v5', 'q8v5e2']); ap.add_argument('oof'); ap.add_argument('--vs', default='')
ap.add_argument('--save', default=''); a = ap.parse_args()
B = E.Base(); pos = {i: j for j, i in enumerate(B.ids)}


def ours_of(path):
    z = dict(np.load(path, allow_pickle=True)); z['ids'] = np.asarray(z['ids']).astype(str)
    perm = [list(z['labels']).index(l) for l in E.LABELS]; idx = np.array([pos[i] for i in z['ids']])
    G = np.full((B.n, E.K), np.nan); G[idx] = z['stage2'][:, perm]; have = np.zeros(B.n, bool); have[idx] = z['have2']
    assert (B.y[idx] == np.array([E.LABELS.index(l) for l in np.array(z['labels'])[z['y']]])).all(), 'y mismatch'
    fold = np.full(B.n, -1); fold[idx] = z['fold']
    return G, have, fold


ours, have, fold_b0 = ours_of(a.oof)
if a.run == 'll8v5':
    bank = np.load(ROOT / 'out/v20/H9/dl/stage1_10model_oof_bank.npz', allow_pickle=True)
    perm = [list(bank['labels']).index(l) for l in E.LABELS]; rpos = np.array([pos[str(i)] for i in bank['ids']])
    base = np.full((B.n, E.K), np.nan); base[rpos] = bank['m_ll8v5'][:, perm]; ref_name = 'bank m_ll8v5'
else:
    ref = np.load(ROOT / 'out/v20/H7/judge/q8v5_oof_B0.npz', allow_pickle=False); assert list(ref['labels']) == E.LABELS
    rpos = np.array([pos[i] for i in ref['ids']]); base = np.full((B.n, E.K), np.nan); base[rpos] = ref['logits']; ref_name = 'q8v5_oof_B0'
    _k = fold_b0[rpos] >= 0
    assert (fold_b0[rpos][_k] == ref['fold'][_k]).all(), 'B0 fold mismatch between our run and the reference'
rows = np.where(have)[0]; y = B.y; m = have
pa, pb = np.nan_to_num(base).argmax(1), np.nan_to_num(ours).argmax(1)
d, lo, hi, p = B.delta(pb, pa, rows=rows if len(rows) < B.n else None)
fix, brk = int(((pa != y) & (pb == y) & m).sum()), int(((pa == y) & (pb != y) & m).sum())
print(f'{a.run}: rows with our stage-2 OOF {m.sum()}/{B.n} | B0 folds present {sorted(set(fold_b0[m].tolist()))}')
print(f'단독 BA: ours {E.wba(y[m], pb[m]):.4f} | {ref_name} {E.wba(y[m], pa[m]):.4f} (all rows {E.wba(y, pa):.4f})')
for k in range(5):
    r = m & (fold_b0 == k)
    if r.any(): print(f'  B0 fold {k}: ours {E.wba(y[r], pb[r]):.4f} | ref {E.wba(y[r], pa[r]):.4f} | n {r.sum()}')
rule = 'A 칸 바꾸기 후보' if (d >= 0.010 and lo > 0) else ('묶음' if d > 0 else 'FAIL')
print(f'== 판정 입력 (v20-H12 {a.run}, {ref_name} 대비 단독 BA): Δ {d:+.4f} [{lo:+.4f}, {hi:+.4f}] P(Δ>0) {p:.3f} | 고침 {fix} / 망침 {brk} | '
      f'f {float((pa != pb)[m].mean()):.4f} | 규칙(design 5장): {rule}' + ('' if m.all() else ' | 부분(빠진 fold 있음)'))
if a.vs:
    other, have_o, _ = ours_of(a.vs); r2 = np.where(m & have_o)[0]; po = np.nan_to_num(other).argmax(1)
    d2, lo2, hi2, p2 = B.delta(pb, po, rows=r2 if len(r2) < B.n else None)
    print(f'보조(판정 밖): vs {a.vs}: Δ {d2:+.4f} [{lo2:+.4f}, {hi2:+.4f}] P(Δ>0) {p2:.3f} on {len(r2)} rows')
if a.save:
    Path(a.save).parent.mkdir(parents=True, exist_ok=True)
    np.savez(a.save, logits=ours.astype(np.float32), ids=B.ids, y=B.y, labels=np.array(E.LABELS), fold=fold_b0,
             note=f'v20-H12 TPU2 {a.run} B0 OOF, stage-2 plain log-probs, ntl_eval label order; NaN rows = fold not done')
    print('saved', a.save)
