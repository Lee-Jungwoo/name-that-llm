"""v21-H49 R43 장부 (design f922541 3장 모형, 값은 weight_h49.json 덮개 곡선).
시험 4,000행(추정), 고른 행 = 대리 비율 × 4,000, 통과 = 5 × 행. 관문 160통과, 마감 여유 120 s, 조각 64행.
  .venv/bin/python -I analysis_v21/H49_q38atlas/ledger_h49.py > analysis_v21/H49_q38atlas/logs/ledger_h49.log"""
import json
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
W = json.loads((HERE / 'weight_h49.json').read_text())
S10_END, V1_END, W20, NTEST = 6.533, 8.8, 1.825, 4000
V1C = [(0, -0.0474), (0.05, -0.0352), (0.10, -0.0192), (0.15, -0.0092), (0.20, -0.0026), (0.246, 0.0), (0.30, 0.0004), (0.40, 0.0015), (1.0, 0.0015)]


def v1_delta(win_h):
    cov = 0.20 + (win_h - W20) * 0.047 / 0.275
    return cov, float(np.interp(cov, [c for c, _ in V1C], [d for _, d in V1C]))


def atl_delta(plan, cov):
    cur = W[plan]['curve']; xs = [0.0] + [p['cov_real'] for p in cur]; ys = [0.0] + [p['delta'] for p in cur]
    return float(np.interp(cov, xs, ys))


def row(plan, s, load, q_h, dl):
    if plan == 'A' and q_h == 0.0:
        plan = 'B'   # q38r 셀이 건너뛰면 바탕에 q38r 없음 = B안 곡선
    n = sum(W[plan]['info'][f]['n_sel'] for f in ('gpt', 'claude')) * NTEST / 2699; tot = 5 * n
    t0 = S10_END + q_h; dead = dl - 120 / 3600
    need_min = 1.1 * (load + (160 + 640) * s) / 3600
    base_v1 = v1_delta(V1_END - t0)
    if t0 + need_min > dead:
        return dict(run=False, cov=0.0, end=t0, d_atl=0.0, v1cov=base_v1[0], d_v1=0.0, net=0.0, n_rows=round(n))
    avail = (dead - t0) * 3600 - load - 160 * s - 1.5 * 64 * 5 * s
    passes = max(0.0, min(tot, avail / s)); cov = passes / tot
    end = t0 + (load + (160 + passes) * s) / 3600
    end = min(end, dead) if passes < tot else end
    v1 = v1_delta(V1_END - end)
    da = atl_delta(plan, cov); dv = v1[1] - base_v1[1]
    return dict(run=True, cov=round(cov, 3), end=round(end, 3), d_atl=round(da, 4), v1cov=round(v1[0], 3), d_v1=round(dv, 4), net=round(da + dv, 4), n_rows=round(n),
                full_h=round((load + (160 + tot) * s) / 3600, 3))


out = {}
print('시험 행(추정): A안 고른 행', round(sum(W['A']['info'][f]['n_sel'] for f in ('gpt', 'claude')) * NTEST / 2699), '· B안', round(sum(W['B']['info'][f]['n_sel'] for f in ('gpt', 'claude')) * NTEST / 2699))
print('| 판 | q38r h | s/통과 | 올리기 | 마감 | 돎 | 덮개(통과) | 끝 h | ΔATLAS(고정 w 곡선) | V1 계획 덮개 | ΔV1 | net |')
print('|---|---|---|---|---|---|---|---|---|---|---|---|')
for plan, qs in (('A', (0.0, 0.289, 0.38)), ('B', (0.0,))):
    for q in qs:
        for s in (0.12, 0.20, 0.26):
            for load in (150, 300):
                for dl in (6.70, 6.975):
                    r = row(plan, s, load, q, dl); out[f'{plan}|{q}|{s}|{load}|{dl}'] = r
                    print(f"| {plan} | {q} | {s} | {load} | {dl} | {'돎' if r['run'] else '건너뜀'} | {r['cov']} | {r['end']:.3f} | {r['d_atl']:+.4f} | {r['v1cov']:.3f} | {r['d_v1']:+.4f} | **{r['net']:+.4f}** |")
print()
for plan, q in (('A', 0.0), ('A', 0.289), ('A', 0.38), ('B', 0.0)):
    a, b = out[f'{plan}|{q}|0.2|300|6.7'], out[f'{plan}|{q}|0.2|300|6.975']
    pick = 6.70 if a['net'] > b['net'] else 6.975   # 같으면 6.975(q38r 셀과 같은 마감; 같음 처리는 결과 뒤 정함, result에 표시)
    print(f'마감 규칙(nominal s 0.20 · 올리기 300 s) {plan}안 q38r {q}h: 6.70h net {a["net"]:+.4f} vs 6.975h net {b["net"]:+.4f} → {pick}')
(HERE / 'ledger_h49.json').write_text(json.dumps(out, indent=1))
