"""v20-H2 P0 판정(next_gpu_card 2장, 결과 전 고정; v20-GPU1212 T1이 결과 전에 씀): 우리 native fold 0 plain vs 공개 native OOF 같은 540행.

    .venv/bin/python analysis_v20/H2_cellretrain/judge_nq8_p0.py out/v20/H2/nq8f0_out/nq8 [--fold 0]
기준 = `out/v20/H2/nq8_oof_plain.npz`(nq8_oof_check.py 출력, 공개 native OOF plain, LABELS 순서). 후보 = 기준에서 fold k 행만
우리 plain argmax로 바꿈. ntl_eval.Base.delta(프롬프트 paired bootstrap)로 BA Δ·95% 구간. 블렌드·bootstrap 새로 안 씀.
PASS: Δ ≥ +0.010 · 구간 아래 > 0 · v20-H4 dist_guard PASS/TEMP / 묶음: 0 < Δ < +0.010(또는 구간 0 포함) / FAIL: Δ ≤ 0 또는
GradScaler 건너뜀 멈춤 / 미결: 공식 단계 마지막 구간 오름 > (0.010 − Δ) 또는 시간 멈춤으로 공식 단계 미완.
dist_guard는 따로 부름: dist_guard.py --fold 0 --ours <out>/oof_fold0.npz (이 스크립트는 그 결과 단어를 --guard로 받음).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'tools/eval'))
import ntl_eval as E  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument('out')
p.add_argument('--fold', type=int, default=0)
p.add_argument('--guard', default='?', help='dist_guard 판정 단어 PASS/TEMP/FAIL')
a = p.parse_args()
out = Path(a.out)
z = np.load(out / f'oof_fold{a.fold}.npz', allow_pickle=True)
res = json.loads((out / f'result_fold{a.fold}.json').read_text())
ref = np.load(ROOT / 'out/v20/H2/nq8_oof_plain.npz', allow_pickle=True)
B = E.Base()
pos = {i: k for k, i in enumerate(B.ids.astype(str))}
ridx = np.array([pos[i] for i in ref['ids'].astype(str)])
pub = np.full((B.n, 18), np.nan)
pub[ridx] = ref['oof']
assert not np.isnan(pub).any()
idx = np.array([pos[i] for i in z['ids'].astype(str)])
rows = np.where(B.fold == a.fold)[0]
assert sorted(idx) == sorted(rows), 'output rows != official fold rows'
assert (ref['nat_fold'][np.argsort(ridx)][rows] == a.fold).all(), 'native fold != our fold'
perm = [list(z['labels']).index(lab) for lab in E.LABELS]
ours = np.full((B.n, 18), np.nan)
ours[idx] = z['plain'][:, perm]
pa = pub.argmax(1)
pb = pa.copy()
pb[idx] = ours[idx].argmax(1)
d, lo, hi, pp = B.delta(pb, pa, rows)
y = B.y
fix, brk = int(((pa != y) & (pb == y))[rows].sum()), int(((pa == y) & (pb != y))[rows].sum())
ba_pub, ba_our = E.wba(y[rows], pa[rows]), E.wba(y[rows], pb[rows])
ph = res.get('phases', {})
off = ph.get('official', {})
curve = [('start', res.get('start_ba'))] + [(f"{k}@{c['update']}", c['ba']) for k in ('extra', 'official') for c in ph.get(k, {}).get('curve', [])]
stopped = {k: v.get('stopped') for k, v in ph.items() if v.get('stopped')}
oc = off.get('curve', [])
late_rise = (oc[-1]['ba'] - oc[-2]['ba']) if len(oc) >= 2 else None
guard_ok = a.guard in ('PASS', 'TEMP')
if any(v == 'skipped' for v in stopped.values()):
    verdict = 'FAIL(GradScaler 건너뜀 멈춤)'
elif 'official' not in ph or stopped.get('official') == 'time' or stopped.get('extra') == 'time':
    verdict = '미결(시간 멈춤으로 단계 미완)'
elif d <= 0:
    verdict = 'FAIL'
elif d >= 0.010 and lo > 0 and guard_ok:
    verdict = 'PASS'
elif d >= 0.010 and lo > 0:
    verdict = f'묶음(Δ·구간은 통과, dist_guard {a.guard})'
elif late_rise is not None and late_rise > 0.010 - d:
    verdict = '미결(예산 부족: 마지막 구간 오름 > 문턱과의 차이)'
else:
    verdict = '묶음(0 < Δ < +0.010 또는 구간이 0 포함)'
summ = dict(verdict=verdict, rows=len(rows), ba_public=ba_pub, ba_ours=ba_our, delta=d, ci=[lo, hi], p_pos=pp, fix=fix, brk=brk,
            f=float((pa != pb)[rows].mean()), curve=curve, stopped=stopped, late_rise=late_rise, dist_guard=a.guard,
            kernel_final_ba=res.get('final_ba'), kernel_public_ba=res.get('public_oof_ba'), hours=res.get('hours'),
            skipped={k: v.get('skipped') for k, v in ph.items()}, updates={k: v.get('updates') for k, v in ph.items()},
            s_per_row={k: v.get('s_per_row') for k, v in ph.items()})
(out / f'judge_p0_fold{a.fold}.json').write_text(json.dumps(summ, indent=1, default=float))
print('CURVE', ' '.join(f'{n} {v:.4f}' for n, v in curve if v is not None))
print(f"== 판정 입력 (v20-H2 P0 native, 공식 fold {a.fold} {len(rows)}행, plain): 단독 BA {ba_our:.4f} vs 공개 OOF {ba_pub:.4f} | "
      f"Δ {d:+.4f} [{lo:+.4f}, {hi:+.4f}] P(Δ>0) {pp:.3f} | 고침 {fix} / 망침 {brk} | f {summ['f']:.4f} | dist_guard {a.guard} | {verdict}")
