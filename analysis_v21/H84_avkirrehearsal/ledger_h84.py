"""v21-H84 offline ledger (design 67e0e8a §2): read the rehearsal report.json, rebuild the 4,053-row scoring ledger over S10 5.5-7.0 h
with the same h84_ledger functions the notebook used, and print the Kimi-gate / ATLAS-cover line.

    .venv/bin/python -I analysis_v21/H84_avkirrehearsal/ledger_h84.py out/v21/H84/kernel_out/h84_rehearsal/report.json | tee analysis_v21/H84_avkirrehearsal/logs/ledger_h84.log
"""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import h84_ledger as L  # noqa: E402

rep = json.loads(Path(sys.argv[1]).read_text())
st = rep['stages']; n = rep['n']
print('rehearsal:', json.dumps(dict(setup_s=st.get('setup_s'), v1={k: v for k, v in st['v1'].items() if k != 'report'},
                                     sibling_s=st.get('sibling_s'), kimi=st.get('kimi'), clm={k: v for k, v in st.get('clm', {}).items() if k != 'readers'},
                                     clm_readers=st.get('clm', {}).get('readers'), atlas=st.get('atlas'), real_total_min=rep.get('real_total_min')),
                                default=str, ensure_ascii=False))
print('guards (rehearsal, scoring clock):', json.dumps(rep['guards']))
print('notes:', rep.get('notes'))
print('checks:', rep.get('checks'), 'verdict:', rep.get('verdict'))
print()
print('| S10(h) | V1 끝(h) | V1 INT4 · Flash 행(채점) | Kimi 문(남음 s, 3,000) | CLM | ATLAS 시작(h) · 예산 s · 필요 s | ATLAS | 덮개 | 끝(h) |')
print('|---|---|---|---|---|---|---|---|---|')
rows = []
for s in (5.5, 5.75, 6.0, 6.16, 6.25, 6.5, 6.7, 7.0):
    r = L.ledger(s, rep['v1m'], st['sibling_s'], rep.get('clm_m') or {}, rep.get('atlas_m') or {}, n)
    rows.append(r)
    a = r['atlas']; v = r['v1']
    print(f"| {s} | {r['v1_end_h']} | {v.get('int4_rows')} · {v.get('flash_rows')} | {'열림' if r['kimi']['open'] else '닫힘'} ({r['kimi']['seconds']}) | "
          f"{r['clm']['status']} | {r['atlas_at_h']} · {a.get('budget_s')} · {a.get('need_s')} | {a['status']} | {a.get('cover')} | {r['end_h']} |")
# smallest S10 at which Kimi closes / ATLAS is late, on a fine grid
grid = [round(4.5 + 0.01 * i, 2) for i in range(300)]
led = {s: L.ledger(s, rep['v1m'], st['sibling_s'], rep.get('clm_m') or {}, rep.get('atlas_m') or {}, n) for s in grid}
kimi_open_max = max([s for s in grid if led[s]['kimi']['open']], default=None)
atlas_ok = [s for s in grid if led[s]['atlas']['status'] == 'applied']
print()
print('Kimi gate opens only if S10 <=', kimi_open_max, 'h | ATLAS completes for S10 in', (min(atlas_ok), max(atlas_ok)) if atlas_ok else None,
      '(not contiguous if Kimi eats the window:', sorted(set(round(s, 1) for s in grid if led[s]['atlas']['status'] != 'applied'))[:12], ')')
p = led[rep['s10_proj_h']] if rep['s10_proj_h'] in led else L.ledger(rep['s10_proj_h'], rep['v1m'], st['sibling_s'], rep.get('clm_m') or {}, rep.get('atlas_m') or {}, n)
print(f"FIRST LINE @S10 {rep['s10_proj_h']} h: Kimi 문 {'열림' if p['kimi']['open'] else '닫힘'}(남음 {p['kimi']['seconds']} s / 필요 3,000) · "
      f"ATLAS 덮개 {100 * (p['atlas'].get('cover') or 0):.1f} % ({p['atlas']['status']}, 예산 {p['atlas'].get('budget_s')} s · 필요 {p['atlas'].get('need_s')} s) · "
      f"V1 INT4 {p['v1'].get('int4_rows')} 행 · Flash {p['v1'].get('flash_rows')} 행 ({100 * (p['v1'].get('cover') or 0):.1f} %)")
