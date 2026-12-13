"""v21-H84 R80 CPU dry-run (design 67e0e8a §4): run the rehearsal notebook's cells in order on a fake /kaggle tree.

Real bytes: cell 2, R0-R7, cells 33 · 35 · 60 · 63 · 64 (sibling residual, real sklearn fit on the 2,699 train rows) · 71 (Kimi, real
kimi_apply: the closed gate) · 86 (ATLAS, real duel_apply: no bundle here -> skipped) · 88 (the commit tail check). Stubs: cells 13 · 15 ·
59 (inputs, setup, V1 binaries), 61 (V1 run -> a fake report + prefix-votes), 74 (CLM -> a fake report); in path A also the ATLAS report.

    .venv/bin/python -I analysis_v21/H84_avkirrehearsal/dryrun_h84.py <scratch dir> | tee analysis_v21/H84_avkirrehearsal/logs/dryrun_h84.log
"""
import contextlib, io, json, os, shutil, sys, time
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]; HERE = ROOT / 'analysis_v21/H84_avkirrehearsal'
NB = HERE / 'kernel_rehearsal/ntl-v21-h84-avkirrehearsal.ipynb'
NBFILES = ROOT / 'analysis_v21/H41_kirilltym/nbfiles'
TRAIN = ROOT / 'data/name-that-llm/train.csv'; TEST = ROOT / 'data/name-that-llm/test.csv'
ok = True


def check(name, cond, info=''):
    global ok; ok &= bool(cond); print(('PASS ' if cond else 'FAIL ') + name + (f'  [{info}]' if info else ''), flush=True)


nb = json.loads(NB.read_text()); cells = [''.join(c['source']) for c in nb['cells']]
idx = {k: i for i, s in enumerate(cells) for k, pat in (('R0', 'H84_REHEARSAL_N = 600'), ('R1', 'cell R2 writes a stand-in'),
       ('R2', 'S10 stand-in = our proxy B'), ('R3', "V1 (cells 59-61, bytes as is)"), ('R4', 'Kimi gate at the scoring clock. Closed'),
       ('R5', 'Kimi cell done; CLM gate'), ('R6', 'CLM done; its numbers'), ('R7', 'ATLAS done; scoring ledger')) if pat in s}
base = lambda pat: next(i for i, s in enumerate(cells) if s.startswith(pat) or pat in s.split('\n')[0:3])
I = dict(c2=base('MIX_FROM = 10'), c33=next(i for i, s in enumerate(cells) if s.startswith('if not FAST_COMMIT:\n    LAYERS')),
         c35=next(i for i, s in enumerate(cells) if 'V1_DEADLINE_H = (' in s), c60=base('import signal'),
         c64=next(i for i, s in enumerate(cells) if 'Checking sibling models' in s), c71=next(i for i, s in enumerate(cells) if 'run_kimi' in s and 'R4' not in s and 'H84' not in s),
         c86=next(i for i, s in enumerate(cells) if 'compare_final_pairs' in s and 'H84' not in s), c88=base('result = validate_submission(OUT)'))
check('found 8 R cells', len(idx) == 8, idx)


def tree(td):
    shutil.rmtree(td, ignore_errors=True)
    comp = td / 'input/competitions/name-that-llm'; comp.mkdir(parents=True)
    shutil.copy(TRAIN, comp / 'train.csv'); shutil.copy(TEST, comp / 'test.csv')
    (td / 'temp').mkdir(); (td / 'working').mkdir()
    for f in NBFILES.glob('*.py'):
        shutil.copy(f, td / 'working' / f.name)


STUB_SETUP = '''
import glob, json, os, re, shutil, subprocess, sys, time
import numpy as np, pandas as pd
PB115_DIR = "/kaggle/input/pb115"
NB_T0 = time.time() - (time.monotonic() - NOTEBOOK_STARTED)
RUN_LIMIT_S = 7.0 * 3600
FINAL_LOGITS = "/kaggle/temp/final-logits.npz"
os.makedirs("/kaggle/working/deberta_v3_large", exist_ok=True)
def run(cmd, env=None):
    return 0
'''
STUB_V1 = '''
V1_DIR = Path("/kaggle/temp/v1"); V1_DIR.mkdir(parents=True, exist_ok=True)
V1_OUT = Path("/kaggle/working/v1"); V1_OUT.mkdir(parents=True, exist_ok=True)
_mode = os.environ.get("DRY_V1", "applied")
if _mode == "applied":
    with np.load(FINAL_LOGITS, allow_pickle=False) as _f:
        np.savez("/kaggle/temp/prefix-votes.npz", ids=_f["ids"], labels=_f["labels"], logits=_f["logits"])
    report = dict(status="applied", requested=240, text_tokens=33120, int4_seconds=612.0, n_selected=240, actual_coverage=0.4,
                  times=dict(int4=612.0, flash=1180.0, fit=44.0), member_mode="int4_512_flash_iq3_pb115", s10_s=time.time() - NB_T0)
else:
    report = dict(status="fallback_s10", reason="dry", s10_s=time.time() - NB_T0)
(V1_OUT / "report.json").write_text(json.dumps(report))
time.sleep(0.2)
'''
STUB_CLM = '''
_clm_report = dict(status="applied", routed=131, read=131, changed=7, warm_s=41.0, est_s=219.3, left_s_at_start=3000.0, seconds=230.0,
                   readers=[dict(status="done", load_s=150.0, seconds=200.0, s_per_text_4tags=0.45), dict(status="done", load_s=155.0, seconds=201.0, s_per_text_4tags=0.47)])
'''
STUB_ATLAS = '''
atlas_report = dict(status="applied", read=118, positions=61234, changed=5, seconds=210.4)
'''


def run_path(tag, td, n=600, s10=None, atlas_stub=True, rerun=False):
    tree(td)
    if rerun:
        os.environ['KAGGLE_IS_COMPETITION_RERUN'] = '1'
    else:
        os.environ.pop('KAGGLE_IS_COMPETITION_RERUN', None)
    cwd = os.getcwd(); os.chdir(td / 'working'); sys.path.insert(0, str(td / 'working'))
    for m in [m for m in sys.modules if m in ('kimi_plan', 'kimi_apply', 'duel_apply', 'atlas_rules', 'pngy_residual', 'prefix_decisions', 'h84_ledger')]:
        del sys.modules[m]
    g = {'__name__': '__main__', 'display': lambda *a, **k: None}
    fix = lambda s: s.replace('/kaggle/', f'{td}/')
    ex = lambda s: exec(compile(fix(s), tag, 'exec'), g)
    out = io.StringIO(); err = None
    try:
        with contextlib.redirect_stdout(out):
            ex(cells[I['c2']])
            r0 = cells[idx['R0']]
            if n != 600:
                r0 = r0.replace('H84_REHEARSAL_N = 600', f'H84_REHEARSAL_N = {n}')
            ex(r0)
            if s10 is not None:
                g['H84']['s10_proj_h'] = s10
            if not g['FAST_COMMIT']:
                ex(STUB_SETUP)
            ex(cells[idx['R1']]); ex(cells[I['c33']]); ex(cells[idx['R2']])
            ex(cells[I['c35']]); ex(cells[I['c60']])
            if not g['FAST_COMMIT']:
                ex(STUB_V1)
            ex(cells[idx['R3']]); ex(cells[I['c64']]); ex(cells[idx['R4']]); ex(cells[I['c71']]); ex(cells[idx['R5']])
            if not g['FAST_COMMIT']:
                ex(STUB_CLM)
            ex(cells[idx['R6']]); ex(cells[I['c86']])
            if atlas_stub and not g['FAST_COMMIT']:
                ex(STUB_ATLAS)
            ex(cells[idx['R7']]); ex(cells[I['c88']])
    except Exception as e:  # noqa: BLE001
        import traceback; err = traceback.format_exc()
    finally:
        os.chdir(cwd); sys.path.remove(str(td / 'working'))
    log = out.getvalue()
    return g, log, err


td = Path(sys.argv[1]) / 'dry_h84'
t = time.time()
# A: scoring clock 6.70 h -> Kimi closed by the real kimi_apply; CLM / ATLAS stub reports
g, log, err = run_path('A', td)
check('A runs to the end', err is None, (err or '')[-600:])
rep = json.loads((td / 'working/h84_rehearsal/report.json').read_text()) if (td / 'working/h84_rehearsal/report.json').is_file() else {}
check('A report final', rep.get('final') is True and '== H84 REHEARSAL REPORT ==' in log)
check('A Kimi closed by the real cell 71', rep.get('guards', {}).get('kimi', {}).get('open') is False and 'Insufficient time for Kimi' in str(rep['stages']['kimi'].get('reason')), rep.get('guards', {}).get('kimi'))
check('A Kimi queue counted (CPU)', 'queue_rows' in rep['guards']['kimi'], {k: rep['guards']['kimi'].get(k) for k in ('queue_rows', 'queue_paired', 'locked', 'queue_error')})
check('A V1 numbers', rep['stages']['v1']['int4_rows'] == 240 and rep['v1_full'].get('status') == 'applied', rep['v1_full'])
check('A ATLAS scoring estimate', rep['atlas_full'].get('status') in ('applied', 'late -> all discarded'), rep['atlas_full'])
check('A verdict PASS', rep.get('verdict') == 'PASS', rep.get('checks'))
check('A commit tail: 3 public rows, short path', 'Public example only' in log and 'Verified rows 3' in log)
check('A sibling cell ran (real bytes)', 'Applied mass-preserving sibling updates' in log)
print('A line:', rep.get('line'))
for r in rep.get('ledger_sweep', []):
    print('   A ledger', r['s10_h'], 'v1_end', r['v1_end_h'], 'kimi', r['kimi']['open'], r['kimi']['seconds'], 'clm', r['clm']['status'], 'atlas', r['atlas']['status'], r['atlas'].get('cover'), 'end', r['end_h'])
# B: a fast scoring clock (S10 4.0 h) -> Kimi gate open -> not run here (USE_KIMI off then restored); ATLAS real cell -> skipped (no bundle)
g, log, err = run_path('B', td, s10=4.0, atlas_stub=False)
check('B runs to the end', err is None, (err or '')[-600:])
rep = json.loads((td / 'working/h84_rehearsal/report.json').read_text())
check('B Kimi open -> disabled for the rehearsal, restored', rep['guards']['kimi']['open'] is True and rep['stages']['kimi'].get('status') == 'disabled' and g['USE_KIMI'] is True)
check('B ATLAS real cell skipped with a reason', rep['stages']['atlas'].get('status') == 'skipped' and rep['stages']['atlas'].get('reason'), rep['stages']['atlas'].get('reason'))
check('B commit tail', 'Verified rows 3' in log)
print('B line:', rep.get('line'))
# C: switch 0 -> nothing happens (Avkir's own short path)
g, log, err = run_path('C', td, n=0)
check('C runs, switch off', err is None and g['H84_ACTIVE'] is False and not (td / 'working/h84_rehearsal').exists() and 'Public example only' in log, (err or '')[-300:])
# D: competition rerun env -> inactive
g, log, err = run_path('D', td, rerun=True)
check('D rerun env -> inactive', g.get('H84_ACTIVE') is False, (err or '')[-200:])
os.environ.pop('KAGGLE_IS_COMPETITION_RERUN', None)
print(f'dry-run {time.time() - t:.0f} s')
shutil.rmtree(td, ignore_errors=True)
print('== DRYRUN H84', 'PASS' if ok else 'FAIL', '==')
sys.exit(0 if ok else 1)
