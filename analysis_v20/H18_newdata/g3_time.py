"""v20-H18 G3 시간(design 9ce1e92 3장): H16 셈(칸 = 3 × micro, H10 micro_batches) / 7.3 rows/s/칩(H11 실측) + 적재 0.15h + 점검 + 내보내기.
  세션 = 준비 0.25h + 가장 긴 일 + 결과 0.15h. 문턱 (a) 세션 ≤ 7.47h (b) 일 ≤ 6.5h(큐 시작 규칙). H16 셈 재현(5,004행 = 7,605칸)도 찍음.
    .venv/bin/python -I analysis_v20/H18_newdata/g3_time.py [rows parquet]
"""
import json, math, sys
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[2]
RATE = 7.3; LOAD, EXPORT, PREP, RESULTS = 0.15, 0.01, 0.25, 0.15; EVAL_ROWS, N_EVAL, EVAL_SPEED = 540, 6, 3.0
def slots(groups): return 3 * sum(math.ceil(n / 3) for n in groups)
fb = pd.read_csv(ROOT / 'out/v20/H7/judge/fold_B0.csv', dtype={'id': str}); tr = pd.read_csv(ROOT / 'data/name-that-llm/train.csv', dtype={'id': str})
tr['fold'] = tr.id.map(dict(zip(fb.id, fb.fold)))
def job_h(ex_slots, k):
    t = tr if k < 0 else tr[tr.fold != k]; cs = slots(t.groupby('prompt_id').size().values)
    ev = 0 if k < 0 else N_EVAL * EVAL_ROWS / (RATE * EVAL_SPEED)
    return (ex_slots + cs) / RATE / 3600 + LOAD + ev / 3600 + EXPORT, cs
ref = pd.read_parquet(ROOT / 'out/v20/H2/rows_nq8_p0.parquet'); rs = slots(ref.groupby('prompt_group').size().values)
print('H16 셈 재현: rows_nq8_p0 %d행 -> %d칸 (H16 design 7,605) | 일 f0 %.2fh' % (len(ref), rs, job_h(rs, 0)[0]))
p = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / 'out/v20/H18/ds/rows_h18_adisak.parquet'
d = pd.read_parquet(p, columns=['prompt_group', 'model']); es = slots(d.groupby('prompt_group').size().values)
print('H18 %s: %d행, 프롬프트 묶음 %d -> 추가 단계 %d칸 (채움 %.1f %%)' % (p.name, len(d), d.prompt_group.nunique(), es, 100.0 * len(d) / es))
out = {}
for k in (0, 1, 2, 3, 4, -1):
    h, cs = job_h(es, k); out['full' if k < 0 else 'f%d' % k] = h; print('  일 %-4s 대회 칸 %5d | 예상 %.2f h' % ('full' if k < 0 else 'f%d' % k, cs, h))
jmax = max(out.values()); sess = PREP + jmax + RESULTS
ok_a, ok_b = sess <= 8.3 * 0.9, jmax * 1.2 + 0.1 + 0.15 <= 8.3 - PREP
print('== G3: 일 최대 %.2f h | 세션 %.2f h / 8.3 h (채움 %.0f %%) | (a) 세션 ≤ 7.47h %s | (b) 일 ≤ 6.5h(예상 × 1.2 + 0.25 ≤ 8.05) %s -> %s' % (
    jmax, sess, 100 * sess / 8.3, 'PASS' if ok_a else 'FAIL', 'PASS' if ok_b else 'FAIL', 'PASS' if ok_a and ok_b else 'FAIL (행 줄임)'))
json.dump(dict(rows=len(d), extra_slots=es, jobs_h=out, job_max_h=jmax, session_h=sess, pass_a=ok_a, pass_b=ok_b, est_h_bake=round(jmax, 2)), open(Path(__file__).resolve().parent / 'logs/g3_time.json', 'w'), indent=1)
