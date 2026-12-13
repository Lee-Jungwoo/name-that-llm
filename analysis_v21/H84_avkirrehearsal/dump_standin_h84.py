"""v21-H84 (design 67e0e8a): S10 stand-in = proxy B (v21-H34 measure_h34.py, BA 0.7109) log-probs for 600 train rows.

    OMP_NUM_THREADS=1 nice -n 10 .venv/bin/python -I -W ignore analysis_v21/H84_avkirrehearsal/dump_standin_h84.py | tee analysis_v21/H84_avkirrehearsal/logs/dump_standin_h84.log
"""
import contextlib, io, runpy, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
with contextlib.redirect_stdout(io.StringIO()):
    ns = runpy.run_path(str(ROOT / 'analysis_v21/H34_r3readers/measure_h34.py'))
B, y, LABELS, tr, wba, np = (ns[k] for k in ('B', 'y', 'LABELS', 'tr', 'wba', 'np'))
assert abs(wba(y, B.argmax(1)) - 0.7109) <= 0.001
labs = sorted(LABELS); perm = [list(LABELS).index(l) for l in labs]
lp = B[:, perm]
ids = tr.id.astype(str).values
rng = np.random.default_rng(0); pick = np.sort(rng.choice(len(ids), 600, replace=False))
out = ROOT / 'out/v21/H84'; out.mkdir(parents=True, exist_ok=True)
np.savez(out / 'standin_B600.npz', ids=ids[pick].astype('U'), labels=np.array(labs).astype('U'), logp=lp[pick].astype(np.float32), y=tr.model.astype(str).values[pick].astype('U'))
srt = np.sort(lp[pick], 1); gap = srt[:, -1] - srt[:, -2]
print('proxy rows', len(ids), '| picked 600 | BA all', round(wba(y, B.argmax(1)), 4), '| acc picked', round(float((np.array(labs)[lp[pick].argmax(1)] == tr.model.astype(str).values[pick]).mean()), 4))
print('top1-top2 gap quantiles 10/25/50/75/90', np.round(np.quantile(gap, [.1, .25, .5, .75, .9]), 3).tolist(), '| gap<1.75', int((gap < 1.75).sum()), '| gap<2', int((gap < 2).sum()))
print('saved', out / 'standin_B600.npz')
