"""v20-H16 판정(design c0f05d1 6장): 칸마다 우리 warm-start 5 fold OOF(A LABELS 순서) → ntl_eval 순서로 바꿔, 공개 정직 B0 OOF 대비 단독 BA Δ를
ntl_eval Base.delta(프롬프트 paired bootstrap)로 잰다. 블렌드 · bootstrap 새로 안 씀.
  주 입력 = A 꼴 fp16 OOF(GPU 커널 ntl-v20-h16-astyle 출력 astyle_<run>.npz: ids, lp[N,18] A 순서, have) — R61
  1차 읽기 = TPU 학습 꼴 bf16 OOF(TPU 커널 출력 ntl_h16_tpu/<run>/oof.npz: G, have)
기준: q8v5 → out/v20/H7/judge/q8v5_oof_B0.npz(0.6142, f0 0.6241), ll8v5 → kaushik_ref ll8v5(0.5968, f0 0.5870), q14v5 → kaushik_ref q14v5(0.6346, f0 0.6278).

    .venv/bin/python -I analysis_v20/H16_tpuws/judge_h16.py <run> <oof.npz|astyle_<run>.npz> [--kind astyle|tpu] [--vs <other npz>] [--save out.npz]
run: q8v5 · ll8v5 · q14v5 · q8v5x2 · ll8v5x2 · q14v5x2
"""
import argparse, sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'tools/eval'))
import ntl_eval as E  # noqa: E402

REF = {'q8v5': 'out/v20/H7/judge/q8v5_oof_B0.npz', 'll8v5': 'out/v20/H7/kaushik_ref/judge_ll8v5/ll8v5_oof_B0.npz',
       'q14v5': 'out/v20/H7/kaushik_ref/judge_q14v5/q14v5_oof_B0.npz'}
F0_THR = {'q8v5': 0.6241, 'll8v5': 0.5870, 'q14v5': 0.6278}
ap = argparse.ArgumentParser(); ap.add_argument('run', choices=['q8v5', 'll8v5', 'q14v5', 'q8v5x2', 'll8v5x2', 'q14v5x2']); ap.add_argument('oof')
ap.add_argument('--kind', choices=['astyle', 'tpu'], default='astyle'); ap.add_argument('--vs', default=''); ap.add_argument('--save', default=''); a = ap.parse_args()
cell = a.run.replace('x2', '')
B = E.Base(); pos = {i: j for j, i in enumerate(B.ids)}


def ours_of(path, kind):
    z = dict(np.load(path, allow_pickle=False)); ids = np.asarray(z['ids']).astype(str)
    labs = list(z['labels']); perm = [labs.index(l) for l in E.LABELS]; idx = np.array([pos[i] for i in ids])
    L = z['lp'] if kind == 'astyle' else z['G']; hv = z['have']
    G = np.full((B.n, E.K), np.nan); G[idx] = L[:, perm]; have = np.zeros(B.n, bool); have[idx] = hv
    return G, have


ref = np.load(ROOT / REF[cell], allow_pickle=False); assert list(ref['labels']) == E.LABELS
rpos = np.array([pos[i] for i in ref['ids']]); base = np.full((B.n, E.K), np.nan); base[rpos] = ref['logits']; fold = np.full(B.n, -1); fold[rpos] = ref['fold']
assert (B.y[rpos] == ref['y']).all()
ours, have = ours_of(a.oof, a.kind)
y = B.y; m = have & np.isfinite(ours).all(1); rows = np.where(m)[0]
pa, pb = np.nan_to_num(base).argmax(1), np.nan_to_num(ours).argmax(1)
d, lo, hi, p = B.delta(pb, pa, rows=rows if len(rows) < B.n else None)
fix, brk = int(((pa != y) & (pb == y) & m).sum()), int(((pa == y) & (pb != y) & m).sum())
print(f'{a.run} ({a.kind}): rows {m.sum()}/{B.n} | B0 folds present {sorted(set(fold[m].tolist()))}')
print(f'단독 BA: ours {E.wba(y[m], pb[m]):.4f} | public {cell} B0 OOF {E.wba(y[m], pa[m]):.4f} (all rows {E.wba(y, pa):.4f})')
for k in range(5):
    r = m & (fold == k)
    if r.any(): print(f'  B0 fold {k}: ours {E.wba(y[r], pb[r]):.4f} | public {E.wba(y[r], pa[r]):.4f} | n {r.sum()}')
rule = 'A 칸 바꾸기 후보' if (d >= 0.010 and lo > 0) else ('묶음' if d > 0 else 'FAIL')
if a.run.endswith('x2') and rule == 'A 칸 바꾸기 후보': rule += '(x2 보조: 주가 후보가 아니면 "묶음(재확인 필요)")'
print(f'== 판정 입력 (v20-H16 {a.run}, {a.kind}, 공개 {cell} B0 OOF 대비 단독 BA): Δ {d:+.4f} [{lo:+.4f}, {hi:+.4f}] P(Δ>0) {p:.3f} | 고침 {fix} / 망침 {brk} | '
      f'f {float((pa != pb)[m].mean()):.4f} | 규칙(design 6장): {rule}' + ('' if m.all() else ' | 부분(빠진 fold 있음)'))
r0 = np.where(m & (fold == 0))[0]
if len(r0):
    d0, lo0, hi0, p0 = B.delta(pb, pa, rows=r0)
    r0rule = 'PASS' if (d0 >= 0.010 and lo0 > 0) else ('묶음' if d0 > 0 else 'FAIL')
    print(f'fold 0 (R60 비교, #4·#13 P0 문턱 vs {F0_THR[cell]}): ours {E.wba(y[r0], pb[r0]):.4f} | Δ {d0:+.4f} [{lo0:+.4f}, {hi0:+.4f}] → {r0rule}')
# R54 분포 가드 값(design 6장, 판정 밖): B0 OOF에서 우리 vs 공개 plain 확률
def probs(L):
    z = L - L.max(1, keepdims=True); e = np.exp(z); return e / e.sum(1, keepdims=True)
Pa, Pb = probs(np.nan_to_num(base[m])), probs(np.nan_to_num(ours[m]))
srt_a, srt_b = np.sort(Pa, 1), np.sort(Pb, 1)
g1 = abs(Pb.max(1).mean() - Pa.max(1).mean()); g2 = abs(np.median(srt_b[:, -1] - srt_b[:, -2]) - np.median(srt_a[:, -1] - srt_a[:, -2])); g3 = float(np.abs(Pb.mean(0) - Pa.mean(0)).max())
print(f'R54 가드 값: (i) 최대 확률 평균 차 {g1:.4f} (≤ 0.05) | (ii) top1−top2 중앙값 차 {g2:.4f} (≤ 0.08) | (iii) 클래스 평균 확률 차 최대 {g3:.4f} (≤ 0.02) → '
      + ('안' if (g1 <= 0.05 and g2 <= 0.08 and g3 <= 0.02) else '넘음(온도 하나만)'))
if a.vs:
    other, have_o = ours_of(a.vs, 'tpu' if a.kind == 'astyle' else 'astyle'); r2 = np.where(m & have_o & np.isfinite(other).all(1))[0]; po = np.nan_to_num(other).argmax(1)
    d2, lo2, hi2, p2 = B.delta(pb, po, rows=r2 if len(r2) < B.n else None)
    print(f'보조(판정 밖): vs {a.vs}: Δ {d2:+.4f} [{lo2:+.4f}, {hi2:+.4f}] P(Δ>0) {p2:.3f} on {len(r2)} rows | argmax 일치 {float((po == pb)[r2].mean()):.4f}')
if a.save:
    Path(a.save).parent.mkdir(parents=True, exist_ok=True)
    np.savez(a.save, logits=ours.astype(np.float32), ids=B.ids, y=B.y, labels=np.array(E.LABELS), fold=fold,
             note=f'v20-H16 {a.run} ({a.kind}) B0 OOF, plain log-probs, ntl_eval label order; NaN rows = fold not done')
    print('saved', a.save)
