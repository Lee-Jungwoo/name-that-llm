"""v20-H10 P0 판정(design 5장, 결과 전 고정): 우리 q8v5ws_f0의 B0 fold 0 lp vs 공개 정직 OOF 같은 540행.

    .venv/bin/python analysis_v20/H10_q8v5ws/judge_p0.py <kernel out dir (q8ws/)> [--key lp]
ntl_eval.Base.delta(프롬프트 paired bootstrap 1,000회, fold 0 행 mask)로 argmax BA Δ·95% 구간. 블렌드·bootstrap 새로 안 씀.
PASS: Δ ≥ +0.010이고 구간 아래 > 0 / 묶음: 0 < Δ < +0.010 / FAIL: Δ ≤ 0 / 미결: 공식 단계 미완 또는 마지막 1/4 오름 > (0.010 − Δ).
R54 분포 가드 값(판정 밖): 최대 확률 평균 차, top1−top2 중앙값 차, 클래스 평균 확률 차 최대.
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
p.add_argument('--key', default='lp')   # lp = A식(판정), lp_train = 학습 꼴(참고)
p.add_argument('--fold', type=int, default=0)
a = p.parse_args()
out = Path(a.out)
z = np.load(out / f'q8ws_f{a.fold}_oof.npz', allow_pickle=False)
res = json.loads((out / f'result_f{a.fold}.json').read_text())
ref = np.load(ROOT / 'out/v20/H7/judge/q8v5_oof_B0.npz', allow_pickle=False)
B = E.Base()
assert (ref['ids'].astype(str) == B.ids.astype(str)).all() and (ref['y'] == B.y).all()
assert list(ref['labels']) == E.LABELS
pos = {i: k for k, i in enumerate(B.ids.astype(str))}
idx = np.array([pos[i] for i in z['ids'].astype(str)])
rows = np.where(ref['fold'] == a.fold)[0]
assert sorted(idx) == sorted(rows), 'output rows != B0 fold rows'
perm = [list(z['labels']).index(l) for l in E.LABELS]
ours = np.full((B.n, 18), np.nan)
ours[idx] = z[a.key][:, perm]
pa = ref['logits'].argmax(1)
pb = pa.copy()
pb[idx] = ours[idx].argmax(1)
d, lo, hi, pp = B.delta(pb, pa, rows)
y = B.y
fix, brk = int(((pa != y) & (pb == y))[rows].sum()), int(((pa == y) & (pb != y))[rows].sum())
ba_pub, ba_our = E.wba(y[rows], pa[rows]), E.wba(y[rows], pb[rows])
# 곡선·완료
ph = res.get('phases', {})
off = ph.get('official', {})
curve = [('start', res.get('start_ba'))] + [(f"{k}@{c['update']}", c['ba']) for k in ('extra', 'official') for c in ph.get(k, {}).get('curve', [])]
complete = bool(res.get('complete'))
oc = off.get('curve', [])
late_rise = (oc[-1]['ba'] - oc[-2]['ba']) if len(oc) >= 2 else None   # 공식 단계 마지막 점검 구간(약 1/3) 오름
if not complete:
    verdict = '미결(공식 단계 미완)'
elif d >= 0.010 and lo > 0:
    verdict = 'PASS'
elif d <= 0:
    verdict = 'FAIL'
elif late_rise is not None and late_rise > 0.010 - d:
    verdict = '미결(예산 부족: 마지막 구간 오름 > 문턱과의 차이)'
else:
    verdict = '묶음(0 < Δ < +0.010 또는 구간이 0 포함)'
# R54 가드 값
P, Q = np.exp(ours[rows]), np.exp(ref['logits'][rows])
P, Q = P / P.sum(1, keepdims=True), Q / Q.sum(1, keepdims=True)
s2 = lambda X: np.sort(X, 1)[:, -1] - np.sort(X, 1)[:, -2]
guard = dict(maxprob_mean_diff=float(P.max(1).mean() - Q.max(1).mean()), top12_median_diff=float(np.median(s2(P)) - np.median(s2(Q))),
             classmean_maxabs=float(np.abs(P.mean(0) - Q.mean(0)).max()))
guard['pass'] = abs(guard['maxprob_mean_diff']) <= 0.05 and abs(guard['top12_median_diff']) <= 0.08 and guard['classmean_maxabs'] <= 0.02
summ = dict(verdict=verdict, key=a.key, rows=len(rows), ba_public=ba_pub, ba_ours=ba_our, delta=d, ci=[lo, hi], p_pos=pp, fix=fix, brk=brk,
            f=float((pa != pb)[rows].mean()), curve=curve, complete=complete, late_rise=late_rise, guard=guard,
            hours=res.get('hours'), skipped={k: v.get('skipped') for k, v in ph.items()},
            s_per_row={k: v.get('s_per_row') for k, v in ph.items()}, astyle_cos_min=res.get('astyle_cos_min'))
(out / f'judge_p0_{a.key}.json').write_text(json.dumps(summ, indent=1, default=float))
print('CURVE', ' '.join(f'{n} {v:.4f}' for n, v in curve if v is not None))
print(f'R54 guard (판정 밖): {guard}')
print(f"== 판정 입력 (v20-H10 P0, B0 fold {a.fold} {len(rows)}행, key {a.key}): 단독 BA {ba_our:.4f} vs 공개 OOF {ba_pub:.4f} | "
      f"Δ {d:+.4f} [{lo:+.4f}, {hi:+.4f}] P(Δ>0) {pp:.3f} | 고침 {fix} / 망침 {brk} | f {summ['f']:.4f} | 완료 {complete} | {verdict}")
