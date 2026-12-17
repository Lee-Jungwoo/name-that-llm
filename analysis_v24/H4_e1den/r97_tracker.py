"""v24-H4 R97: scoring-run times of den42pin (ours 59953643) and the public 0.744 cluster (v23-H2 r97_tracker.py form).

Source: shirvani-jr/name-that-llm-leaderboard (public GitHub, data branch, comps/name-that-llm/leaderboard.json). The tracker infers
each completed submission's run time from Kaggle's LastSubmissionDate (README: up to 30 min obfuscation, > 570 min redacted).
history[team][day] = [best, runtime_min, n_runs, [[HH:MM utc start, runtime_min, new_best_or_null], ...]].
Read-only GET of a public file; nothing of ours is sent.
    .venv/bin/python -I analysis_v24/H4_e1den/r97_tracker.py | tee analysis_v24/H4_e1den/logs/r97_tracker.log
"""
import json, statistics as st, subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]; HERE = Path(__file__).resolve().parent
RAW = ROOT / 'out/v24/H4/tracker_leaderboard.json'
URL = 'https://raw.githubusercontent.com/shirvani-jr/name-that-llm-leaderboard/data/comps/name-that-llm/leaderboard.json'
OUR_TEAM = '17263860'
DEN42_PUBLISHED = ('2026-12-15', '00:00')   # dennis6886 v42 run 383139218 is from 12-15/16; 0.744 new-best runs after this

RAW.parent.mkdir(parents=True, exist_ok=True)
subprocess.run(['curl', '-sfL', '-o', str(RAW), URL], check=True)
d = json.loads(RAW.read_text())
print('tracker updated_at', d['meta']['updated_at'], '| live_runtimes', d['meta']['live_runtimes_count'], '| max_runtime_min', d['meta']['max_runtime_min'])

def runs(team):
    for day, v in sorted(d['history'].get(team, {}).items()):
        if len(v) >= 4 and v[3]:
            for t, rt, nb in v[3]:
                yield day, t, rt, nb

print('\n## our runs (team', OUR_TEAM, ') since 12-15')
ours = [r for r in runs(OUR_TEAM) if r[0] >= '2026-12-15']
for day, t, rt, nb in ours:
    print(f'  {day} {t} UTC start | {rt} min = {(rt or 0) / 60:.2f} h | new best {nb}')

def cluster(scores, after=None):
    out = []
    for team, days in d['history'].items():
        for day, t, rt, nb in runs(team):
            if nb in scores and rt and rt <= 570 and (after is None or (day, t) >= after):
                out.append(rt)
    return sorted(out)

def q(v):
    return dict(n=len(v), median=st.median(v), q25=v[len(v) // 4], q75=v[3 * len(v) // 4], min=v[0], max=v[-1]) if v else dict(n=0)

# dennis6886's own team id is not known from the tracker keys; list teams whose name matches
names = d.get('teams') or d.get('team_names') or {}
den_team = [k for k, v in (names.items() if isinstance(names, dict) else []) if 'dennis' in str(v).lower()]
print('\n## dennis6886 team id(s) by name:', den_team)
for tm in den_team:
    for day, t, rt, nb in runs(tm):
        if day >= '2026-12-14':
            print(f'  dennis {tm} {day} {t} | {rt} min | new best {nb}')

c744 = cluster({'0.744'}, DEN42_PUBLISHED)
c743 = cluster({'0.743', '0.744'}, DEN42_PUBLISHED)
c745 = cluster({'0.745', '0.746', '0.747', '0.748', '0.749'}, DEN42_PUBLISHED)
print('\n## public clusters (runs that set a new best, runtime <= 570 min, since 12-15 00:00Z)')
print('  new best 0.744:', q(c744))
print('  new best 0.743-0.744:', q(c743))
print('  new best 0.745-0.749:', q(c745))
ours_den = [(day, t, rt, nb) for day, t, rt, nb in ours if (day, t) >= ('2026-12-16', '06:00') and (day, t) <= ('2026-12-16', '07:00')]
print('\n  our 12-16 06:xx UTC runs (kalv5pin 59953616 15:21 KST, den42pin 59953643 15:21 KST):', ours_den)
res = dict(ours=ours, ours_1216=ours_den, c744=q(c744), c743_744=q(c743), c745_749=q(c745), meta=d['meta'])
(HERE / 'logs/r97_tracker.json').write_text(json.dumps(res, indent=1, default=str))

# tail: share of 0.744 new-best runs that would pass 540 min with +ADD min (v24-H4 ledger, design.md 0.2)
ADD = 26
for name, v in (('0.744', c744), ('0.745-0.749', c745)):
    over = sum(1 for x in v if x + ADD > 540)
    print(f'  tail {name}: runs with rt + {ADD} > 540 min: {over}/{len(v)} = {over / max(1, len(v)):.3f} | rt >= 500: {sum(1 for x in v if x >= 500)}')
