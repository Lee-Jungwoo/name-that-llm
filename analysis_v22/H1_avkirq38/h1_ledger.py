"""v22-H1 ledger: Avkir's scoring-run ledger (v21-H84 h84_ledger, measured on our node) + the q38r step after ATLAS.

q38r (cell Q1) starts when ATLAS has ended (or was skipped), runs only if 200 rows fit before Q38R_STOP_H = 9 h - 600 s (ATLAS's own
FINAL_RESERVE), its reader stops 120 s before that and the subprocess is killed at Q38R_STOP_H. Every earlier stage (S10, V1, sibling,
Kimi, CLM, ATLAS) runs before it, so none of their guards sees q38r's time. The same file is embedded in the rehearsal notebook.
"""
import math, sys
from pathlib import Path

H = 3600.0
N_FULL = 4053
Q_SHARE, Q_MIN_ROWS, Q_STOP_H, Q_DEAD_GAP, Q_MIX_S = 0.25, 200, 9.0 - 600 / 3600, 120.0, 15.0
# (load_s, s_per_row): guard constants of the build (v21-H76 P75d x 1.2 / max of two runs) and the v21-H83 rehearsal on the scoring path
SPEEDS = dict(guard=(204.5, 0.7382), h83=(172.8, 0.659), p75b=(151.6, 0.629))


def q38r_full(start_s, load_s, s_row, eligible_share=1.0, n_full=N_FULL, est_load=204.5, est_row=0.7382):
    """q38r on the scoring run that starts at start_s (seconds since notebook start)."""
    n_sel = min(int(math.ceil(Q_SHARE * n_full)), int(eligible_share * n_full))
    est = 1.1 * (est_load + min(n_sel, Q_MIN_ROWS) * est_row)
    out = dict(start_h=round(start_s / H, 3), stop_h=round(Q_STOP_H, 4), n_sel=n_sel, guard_s=round(est))
    if start_s + est > Q_STOP_H * H or n_sel <= 0:
        out.update(status='skip (guard)', rows=0, cover=0.0, seconds=0.0, end_h=round(start_s / H, 3))
        return out
    window = Q_STOP_H * H - Q_DEAD_GAP - start_s - load_s
    rows = max(0, min(n_sel, int(window / s_row)))
    sec = min(load_s + rows * s_row + Q_MIX_S, Q_STOP_H * H - start_s)
    out.update(status='used' if rows > 0 else 'skip (no rows by the deadline)', rows=rows, cover=round(rows / n_sel, 3),
               test_share=round(rows / n_full, 3), seconds=round(sec), end_h=round((start_s + sec) / H, 3))
    return out


def ledger(s10_h, v1m, sib_s, clm_m, atlas_m, n_reh, L, speed=SPEEDS['guard'], eligible_share=1.0):
    base = L.ledger(s10_h, v1m, sib_s, clm_m, atlas_m, n_reh)
    q = q38r_full(base['end_h'] * H, speed[0], speed[1], eligible_share)
    return dict(base, q38r=q, end_q_h=q['end_h'] if q['status'] == 'used' else base['end_h'])


if __name__ == '__main__':
    import json
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'analysis_v21/H84_avkirrehearsal'))
    import h84_ledger as L  # noqa: E402
    rep = json.loads(Path(sys.argv[1]).read_text())
    st = rep['stages']
    print('| S10(h) | V1 끝(h) · 행 | Kimi 문 | CLM | ATLAS 시작(h) · 예산 s · 상태 · 덮개 | ATLAS 끝 = q38r 시작(h) | q38r 행(덮개) 가드 값 | q38r 행(덮개) H83 속도 | q38r 끝(h) | 9h까지 남음(s) |')
    print('|---|---|---|---|---|---|---|---|---|---|')
    for s in (5.5, 6.0, 6.16, 6.25, 6.5, 6.7, 7.0, 7.25, 7.5):
        r = ledger(s, rep['v1m'], st['sibling_s'], rep['clm_m'], rep['atlas_m'], rep['n'], L)
        r2 = ledger(s, rep['v1m'], st['sibling_s'], rep['clm_m'], rep['atlas_m'], rep['n'], L, SPEEDS['h83'])
        a, q, q2 = r['atlas'], r['q38r'], r2['q38r']
        print(f"| {s} | {r['v1_end_h']} · {r['v1'].get('flash_rows')} | {'열림' if r['kimi']['open'] else '닫힘'}({r['kimi']['seconds']}) | {r['clm']['status']} | "
              f"{r['atlas_at_h']} · {a.get('budget_s')} · {a['status']} · {a.get('cover')} | {r['end_h']} | {q['status']} {q['rows']}({q['cover']}) | "
              f"{q2['status']} {q2['rows']}({q2['cover']}) | {r['end_q_h']} | {round(9 * H - r['end_q_h'] * H)} |")
    base = [L.ledger(s, rep['v1m'], st['sibling_s'], rep['clm_m'], rep['atlas_m'], rep['n']) for s in (6.7,)][0]
    print('check: the base ledger (no q38r) at 6.70 h is unchanged by construction ->', base['v1']['flash_rows'], base['kimi']['open'], base['atlas']['status'], base['atlas']['cover'], base['end_h'])
