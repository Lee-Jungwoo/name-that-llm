"""v23-H2 R97: public scoring-run times next to our ledger constant (S10 6.70 h -> run end 8.00 h).

Source: shirvani-jr/name-that-llm-leaderboard (public GitHub, data branch, comps/name-that-llm/leaderboard.json). The tracker infers
each completed submission's run time from Kaggle's LastSubmissionDate (README: up to 30 min Kaggle obfuscation, > 570 min redacted).
history[team][day] = [best, runtime_min, n_runs, [[HH:MM utc start, runtime_min, new_best_or_null], ...]].
Read-only GET of a public file; nothing of ours is sent.
    .venv/bin/python -I analysis_v23/H2_e1glm/r97_tracker.py | tee analysis_v23/H2_e1glm/logs/r97_tracker.log
"""
import json, statistics as st, subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]; HERE = Path(__file__).resolve().parent
RAW = ROOT / 'out/v23/H2/tracker_leaderboard.json'
URL = 'https://raw.githubusercontent.com/shirvani-jr/name-that-llm-leaderboard/data/comps/name-that-llm/leaderboard.json'
OUR_TEAM = '17263860'          # Blkbeansoymilk (positions row; members blkbeansoymilk, ...)
V51_PUBLISHED = ('2026-12-14', '13:27')   # kozykappa V51 scriptVersion date (web_scores.json verDate, UTC)
LEDGER_END_H = 8.002           # v21-H84 ledger at S10 6.70 h (Kimi closed), logs/ledger_h84.log

RAW.parent.mkdir(parents=True, exist_ok=True)
subprocess.run(['curl', '-sfL', '-o', str(RAW), URL], check=True)
d = json.loads(RAW.read_text())
print('tracker updated_at', d['meta']['updated_at'], '| live_runtimes', d['meta']['live_runtimes_count'], '| max_runtime_min', d['meta']['max_runtime_min'])

def runs(team):
    for day, v in sorted(d['history'].get(team, {}).items()):
        if len(v) >= 4 and v[3]:
            for t, rt, nb in v[3]:
                yield day, t, rt, nb

print('\n## our runs (team', OUR_TEAM, ')')
ours = list(runs(OUR_TEAM))
for day, t, rt, nb in ours:
    if day >= '2026-12-12':
        print(f'  {day} {t} UTC start | {rt} min = {rt / 60:.2f} h | new best {nb}')
named = {('2026-12-13', '12:03'): 'Avkir 59807275 (0.737)', ('2026-12-14', '21:29'): 'banany4 59887986 (0.738)',
         ('2026-12-14', '23:33'): 'koz51 59891383 (0.741)'}
v27_ours = [rt for day, t, rt, nb in ours if (day, t) in named]
print('  named V27-family runs:', {named[(day, t)]: rt for day, t, rt, nb in ours if (day, t) in named})

def cluster(scores, after=None):
    out = []
    for team, days in d['history'].items():
        for day, t, rt, nb in runs(team):
            if nb in scores and rt and rt <= 570 and (after is None or (day, t) >= after):
                out.append(rt)
    return sorted(out)

def q(v):
    return dict(n=len(v), median=st.median(v), q25=v[len(v) // 4], q75=v[3 * len(v) // 4], min=v[0], max=v[-1])

c741 = cluster({'0.741'}, V51_PUBLISHED)
c737 = cluster({'0.737', '0.738', '0.739', '0.740', '0.741'}, ('2026-12-12', '00:00'))
print('\n## public clusters (runs that set a new best, runtime <= 570 min)')
print('  V51 family: new best 0.741 after V51 publication', q(c741))
print('  0.737-0.741 copies since 12-12:', q(c737))
med = st.median(c741)
res = dict(ledger_end_min=round(LEDGER_END_H * 60), ours_v27=v27_ours, ours_koz51=dict(zip(['koz51'], [r for (k, r) in
           [(named[(day, t)], rt) for day, t, rt, nb in ours if (day, t) in named] if k.startswith('koz51')])),
           v51_cluster=q(c741), copies_cluster=q(c737))
gap = LEDGER_END_H * 60 - med
print(f'\nR97 line: ledger run end {LEDGER_END_H * 60:.0f} min (S10 6.70 h, Kimi closed) | our V27-family runs {v27_ours} min | '
      f'V51 cluster median {med} min (IQR {res["v51_cluster"]["q25"]}-{res["v51_cluster"]["q75"]}, n {len(c741)}) | gap {gap:.0f} min '
      f'-> {"DIVERGES" if gap > 30 else "agrees"} (30-min tracker obfuscation band)')
res['gap_min'] = gap; res['verdict'] = 'diverges' if gap > 30 else 'agrees'
(HERE / 'logs/r97_tracker.json').write_text(json.dumps(res, indent=1))
