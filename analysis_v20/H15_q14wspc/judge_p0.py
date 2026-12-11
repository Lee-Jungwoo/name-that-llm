"""v20-H15 P0 판정(design 5장, 결과 전 고정): 우리 q14v5ws_f0의 B0 fold 0 fp16 A 꼴 lp vs 공개 정직 OOF 같은 540행.

    .venv/bin/python analysis_v20/H15_q14wspc/judge_p0.py <P0 out dir> [--key lp|lp_nf4] [--source pc|kaggle --chk <q14chk_lp.npz>]
      [--name q14v5 --ref out/v20/H7/kaushik_ref/judge_q14v5/q14v5_oof_B0.npz]
key lp = PC fp16 A 꼴 스트리밍(판정), lp_nf4 = 학습 꼴(참고 · PC fp16이 안 될 때 1차). --source kaggle = 확인 커널 출력(adapters [공개, 우리])의
우리 칸으로 판정(PC fp16이 안 될 때; 둘이 갈리면 fp16 쪽).
ntl_eval.Base.delta(프롬프트 paired bootstrap 1,000회, fold 행 mask)로 argmax BA Δ · 95% 구간. 블렌드 · bootstrap 새로 안 씀.
PASS: Δ ≥ +0.010이고 구간 아래 > 0 / 묶음: 0 < Δ < +0.010 또는 구간이 0 포함 / FAIL: Δ ≤ 0 / 미결: 공식 단계 미완 또는 마지막 구간 오름 > (0.010 − Δ).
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
p.add_argument('--key', default='lp')
p.add_argument('--fold', type=int, default=0)
p.add_argument('--name', default='q14v5')
p.add_argument('--ref', default=str(ROOT / 'out/v20/H7/kaushik_ref/judge_q14v5/q14v5_oof_B0.npz'))
p.add_argument('--source', choices=['pc', 'kaggle'], default='pc')
p.add_argument('--chk', default='')
a = p.parse_args()
out = Path(a.out)
res = json.loads((out / f'result_f{a.fold}.json').read_text())
ref = np.load(a.ref, allow_pickle=False)
B = E.Base()
assert (ref['ids'].astype(str) == B.ids.astype(str)).all() and (ref['y'] == B.y).all()
assert list(ref['labels'].astype(str)) == E.LABELS
pos = {i: k for k, i in enumerate(B.ids.astype(str))}
rows = np.where(ref['fold'] == a.fold)[0]
extra = {}
if a.source == 'pc':
    z = np.load(out / f'{a.name}ws_f{a.fold}_oof.npz', allow_pickle=False)
    ids, lab, cand = z['ids'].astype(str), list(z['labels'].astype(str)), z[a.key]
    for k in ('lp', 'lp_nf4', 'lp_pub_fp16'):
        if k in z.files:
            pk = [lab.index(l) for l in E.LABELS]
            ii = np.array([pos[i] for i in ids])
            extra[f'ba_{k}'] = E.wba(B.y[ii], z[k][:, pk].argmax(1))
    a.key = f'pc:{a.key}'
else:
    z = np.load(a.chk, allow_pickle=False)
    r = z['rows']
    assert np.isfinite(z['lp'][:, r]).all(), 'kaggle check output incomplete'
    ids, lab, cand = z['ids'].astype(str)[r], list(z['labels'].astype(str)), z['lp'][1, r]
    pk = [lab.index(l) for l in E.LABELS]
    ii = np.array([pos[i] for i in ids])
    extra['ba_kaggle_pub_fp16'] = E.wba(B.y[ii], z['lp'][0, r][:, pk].argmax(1))
    pc_p = out / f'{a.name}ws_f{a.fold}_oof.npz'
    if pc_p.exists():   # PC 쪽(nf4 또는 fp16)과 행별 비교
        zp = np.load(pc_p, allow_pickle=False)
        m = {i: k for k, i in enumerate(zp['ids'].astype(str))}
        for k in ('lp', 'lp_nf4'):
            if k in zp.files:
                extra[f'argmax_same_kaggle_vs_pc_{k}'] = float((zp[k][[m[i] for i in ids]].argmax(1) == cand.argmax(1)).mean())
    a.key = 'kaggle:ours'
perm = [lab.index(l) for l in E.LABELS]
idx = np.array([pos[i] for i in ids])
assert sorted(idx) == sorted(rows), 'output rows != B0 fold rows'
ours = np.full((B.n, 18), np.nan)
ours[idx] = cand[:, perm]
pa = ref['logits'].argmax(1)
pb = pa.copy()
pb[idx] = ours[idx].argmax(1)
d, lo, hi, pp = B.delta(pb, pa, rows)
y = B.y
fix, brk = int(((pa != y) & (pb == y))[rows].sum()), int(((pa == y) & (pb != y))[rows].sum())
ba_pub, ba_our = E.wba(y[rows], pa[rows]), E.wba(y[rows], pb[rows])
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
P_, Q = np.exp(ours[rows]), np.exp(ref['logits'][rows])
P_, Q = P_ / P_.sum(1, keepdims=True), Q / Q.sum(1, keepdims=True)
s2 = lambda X: np.sort(X, 1)[:, -1] - np.sort(X, 1)[:, -2]  # noqa: E731
guard = dict(maxprob_mean_diff=float(P_.max(1).mean() - Q.max(1).mean()), top12_median_diff=float(np.median(s2(P_)) - np.median(s2(Q))),
             classmean_maxabs=float(np.abs(P_.mean(0) - Q.mean(0)).max()))
guard['pass'] = abs(guard['maxprob_mean_diff']) <= 0.05 and abs(guard['top12_median_diff']) <= 0.08 and guard['classmean_maxabs'] <= 0.02
summ = dict(verdict=verdict, key=a.key, rows=len(rows), ba_public=ba_pub, ba_ours=ba_our, delta=d, ci=[lo, hi], p_pos=pp, fix=fix, brk=brk,
            f=float((pa != pb)[rows].mean()), curve=curve, complete=complete, late_rise=late_rise, guard=guard, extra=extra,
            hours=res.get('hours'), skipped={k: v.get('skipped') for k, v in ph.items()},
            s_per_row={k: v.get('s_per_row') for k, v in ph.items()}, astyle=res.get('astyle'),
            astyle_vs_train_cos_median=res.get('astyle_vs_train_cos_median'))
tag = a.key.replace(':', '_')
(out / f'judge_p0_{tag}.json').write_text(json.dumps(summ, indent=1, default=float))
print('CURVE (train form)', ' '.join(f'{n} {v:.4f}' for n, v in curve if v is not None))
print('참고:', {k: round(v, 4) for k, v in extra.items()})
print(f'R54 guard (판정 밖): {guard}')
print(f"== 판정 입력 (v20-H15 P0, B0 fold {a.fold} {len(rows)}행, {a.key}): 단독 BA {ba_our:.4f} vs 공개 OOF {ba_pub:.4f} | "
      f"Δ {d:+.4f} [{lo:+.4f}, {hi:+.4f}] P(Δ>0) {pp:.3f} | 고침 {fix} / 망침 {brk} | f {summ['f']:.4f} | 완료 {complete} | {verdict}")
