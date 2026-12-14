"""v22-H6 R80 CPU dry-run (design 2dd013d 3): run the rehearsal notebook's cells in order on a fake /kaggle tree.

Real bytes: cell 2, R0-R7', cells 33 · 35 · 60 · 64 (sibling residual) · 71' (the Avkirkimi69 Kimi door cell -> real kimi_apply.run ->
kimi_worker subprocess -> real apply_vote / kimi_plan.update / validate / os.replace) · 86 (real duel_apply: no bundle -> skipped, then a stub
report) · 88. Stubs: cells 13 · 15 · 59 (inputs, setup, V1 binaries), 61 (V1 -> fake report + prefix-votes), 74 (CLM report), Kimi
verify_inputs (no 1.19 TB mount), kimi_worker.py (fake: the real plan.candidates queue, random probe), the ATLAS result (read = the pool R6'
counted, or 'Too few close pairs').

Paths: A normal (2,242 s left, door open, probe only) · B worker crash · C 2,100 s left (closed) · C2 2,500 s left (open; the author's
3,000 s door would be closed) · F in-sample flips (Too many changes) · G worker past its deadline (door 10 s, 20 s left: killed) ·
D switch 0 (= the Avkirkimi69 commit) · E rerun env.

    .venv/bin/python -I analysis_v22/H6_avkirkimi69/dryrun_h6.py <scratch dir> | tee analysis_v22/H6_avkirkimi69/logs/dryrun_h6.log
"""
import contextlib, io, json, os, shutil, sys, textwrap, time
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]; HERE = ROOT / 'analysis_v22/H6_avkirkimi69'
NB = HERE / 'kernel_rehearsal/ntl-v22-h6-avkirkimi69rehearsal.ipynb'
NBK = HERE / 'kernel_Avkirkimi69/ntl-v22-h6-avkirkimi69.ipynb'
NBFILES = ROOT / 'analysis_v21/H41_kirilltym/nbfiles'
TRAIN = ROOT / 'data/name-that-llm/train.csv'; TEST = ROOT / 'data/name-that-llm/test.csv'
ok = True


def check(name, cond, info=''):
    global ok; ok &= bool(cond); print(('PASS ' if cond else 'FAIL ') + name + (f'  [{info}]' if info else ''), flush=True)


nb = json.loads(NB.read_text()); cells = [''.join(c['source']) for c in nb['cells']]
kcells = [''.join(c['source']) for c in json.loads(NBK.read_text())['cells']]
find = lambda pred: next(i for i, s in enumerate(cells) if pred(s))
I = dict(c2=find(lambda s: s.startswith('MIX_FROM = 10')), R0=find(lambda s: 'H84_REHEARSAL_N = 600' in s),
         R1=find(lambda s: 'cell R2 writes a stand-in' in s), c33=find(lambda s: s.startswith('if not FAST_COMMIT:\n    LAYERS')),
         R2=find(lambda s: 'S10 stand-in = our proxy B' in s), c35=find(lambda s: 'V1_DEADLINE_H = (' in s),
         c60=find(lambda s: s.startswith('import signal')), R3=find(lambda s: 'V1 (cells 59-61, bytes as is)' in s),
         c64=find(lambda s: 'Checking sibling models' in s), R4=find(lambda s: 'ours v22-H6: sibling cell done' in s),
         c71=find(lambda s: 'run_kimi(' in s and 'H84' not in s), R5=find(lambda s: 'ours v22-H6: Kimi cell done' in s),
         R6=find(lambda s: 'ours v22-H6 (v21-H84 R6' in s), c86=find(lambda s: 'compare_final_pairs' in s and 'H84' not in s),
         R7=find(lambda s: 'ours v22-H6 (v21-H84 R7 form)' in s), c88=find(lambda s: s.startswith('result = validate_submission(OUT)')))
check('cells found, in order', list(I.values()) == sorted(I.values()), I)
check('cell 71 bytes = Avkirkimi69, door 2,180', cells[I['c71']] in kcells and '_k69.PROBE_SECONDS = KIMI_L69_DOOR_S = 2_180' in cells[I['c71']])

FAKE_WORKER = textwrap.dedent('''
    import argparse, os, sys, time
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import numpy as np, pandas as pd
    import kimi_plan as plan
    ap = argparse.ArgumentParser()
    for a in ('--test', '--request', '--reference', '--output', '--deadline', '--root'):
        ap.add_argument(a)
    args = ap.parse_args()
    mode = os.environ.get('FAKE_KIMI', 'ok')
    if mode == 'crash':
        raise SystemExit(3)
    if mode == 'sleep':
        time.sleep(60)
    open('fake_worker_left.txt', 'w').write(str(round(float(args.deadline) - time.monotonic(), 1)))
    frame = pd.read_csv(args.test, dtype={'id': str}); frame['text'] = frame.text.fillna('').astype(str)
    from pathlib import Path
    ref = plan.load_reference(Path(args.reference), frame)
    with np.load(args.request, allow_pickle=False) as p:
        ids, labels, scores, current, locked = p['ids'].tolist(), p['labels'].tolist(), p['scores'], p['current'], p['locked']
    q, _ = plan.candidates(scores, labels, current, locked, ref)
    rows = np.asarray(q, dtype=np.int64)
    probe = np.random.default_rng(0).normal(0, 0.5, (len(rows), 18))
    if mode == 'flip':
        second = np.argsort(-scores[rows], axis=1, kind='stable')[:, 1]
        probe[np.arange(len(rows)), second] += 100.0
    probe -= probe.mean(1, keepdims=True)
    np.savez(args.output, rows=rows, ids=np.asarray([ids[i] for i in rows], dtype=str), labels=np.asarray(labels, dtype=str),
             probe=probe, contrast=np.zeros(len(rows), bool), shift=np.zeros_like(probe))
''')


def tree(td):
    shutil.rmtree(td, ignore_errors=True)
    comp = td / 'input/competitions/name-that-llm'; comp.mkdir(parents=True)
    shutil.copy(TRAIN, comp / 'train.csv'); shutil.copy(TEST, comp / 'test.csv')
    for d in ('temp', 'tmp', 'working'):
        (td / d).mkdir()
    for f in NBFILES.glob('*.py'):
        shutil.copy(f, td / 'working' / f.name)
    (td / 'working/kimi_worker.py').write_text(FAKE_WORKER)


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
with np.load(FINAL_LOGITS, allow_pickle=False) as _f:
    np.savez("/kaggle/temp/prefix-votes.npz", ids=_f["ids"], labels=_f["labels"], logits=_f["logits"])
report = dict(status="applied", requested=240, text_tokens=32467, int4_seconds=553.4, n_selected=240, actual_coverage=0.4,
              times=dict(int4=553.4, flash=1096.4, fit=46.2), member_mode="int4_512_flash_iq3_pb115", s10_s=time.time() - NB_T0)
(V1_OUT / "report.json").write_text(json.dumps(report))
'''
STUB_CLM = '''
_clm_report = dict(status="applied", routed=137, read=137, changed=7, warm_s=40.0, est_s=219.3, left_s_at_start=3000.0, seconds=130.0,
                   readers=[dict(status="done", load_s=22.6, seconds=120.0, s_per_text_4tags=0.36), dict(status="done", load_s=22.6, seconds=121.0, s_per_text_4tags=0.36)])
'''
STUB_ATLAS = '''
_pl = H84.get('atlas_pool', {}) if globals().get('H84_ACTIVE') else {}
if (_pl.get('n_K') or 0) >= 48:
    atlas_report = dict(status="applied", read=_pl['n_K'], positions=16116, changed=3, seconds=39.3)
else:
    atlas_report = dict(status="skipped", reason="ValueError('Too few close pairs')", seconds=0.4)
'''


def run_path(tag, td, n=600, worker='ok', left=None, door=None, rerun=False):
    tree(td)
    os.environ['FAKE_KIMI'] = worker
    if rerun:
        os.environ['KAGGLE_IS_COMPETITION_RERUN'] = '1'
    else:
        os.environ.pop('KAGGLE_IS_COMPETITION_RERUN', None)
    cwd = os.getcwd(); os.chdir(td / 'working'); sys.path.insert(0, str(td / 'working'))
    for m in [m for m in sys.modules if m in ('kimi_plan', 'kimi_apply', 'kimi_reader', 'duel_apply', 'atlas_rules', 'pngy_residual',
                                             'prefix_decisions', 'h84_ledger', 'h6_ledger')]:
        del sys.modules[m]
    g = {'__name__': '__main__', 'display': lambda *a, **k: None}
    fix = lambda s: s.replace('/kaggle/', f'{td}/')
    ex = lambda s, name: exec(compile(fix(s), f'{tag}:{name}', 'exec'), g)
    r4 = cells[I['R4']] if left is None else cells[I['R4']].replace('    _e = H6L.H84_E_KIMI_S\n', f'    _e = 9 * 3600 - 1800 - {left}\n')
    c71 = cells[I['c71']] if door is None else cells[I['c71']].replace('KIMI_L69_DOOR_S = 2_180', f'KIMI_L69_DOOR_S = {door}')
    out = io.StringIO(); err = None
    try:
        with contextlib.redirect_stdout(out):
            ex(cells[I['c2']], 'c2')
            r0 = cells[I['R0']] if n == 600 else cells[I['R0']].replace('H84_REHEARSAL_N = 600', f'H84_REHEARSAL_N = {n}')
            ex(r0, 'R0')
            if not g['FAST_COMMIT']:
                ex(STUB_SETUP, 'stub setup')
            ex(cells[I['R1']], 'R1'); ex(cells[I['c33']], 'c33'); ex(cells[I['R2']], 'R2'); ex(cells[I['c35']], 'c35'); ex(cells[I['c60']], 'c60')
            if not g['FAST_COMMIT']:
                ex(STUB_V1, 'stub V1')
            ex(cells[I['R3']], 'R3'); ex(cells[I['c64']], 'c64'); ex(r4, 'R4')
            if 'kimi_plan' in sys.modules:
                sys.modules['kimi_plan'].verify_inputs = lambda root=None: ([], None, None)   # no 1.19 TB mount here
            ex(c71, 'c71'); ex(cells[I['R5']], 'R5')
            if not g['FAST_COMMIT']:
                ex(STUB_CLM, 'stub CLM')
            ex(cells[I['R6']], 'R6'); ex(cells[I['c86']], 'c86')
            if not g['FAST_COMMIT']:
                ex(STUB_ATLAS, 'stub ATLAS')
            ex(cells[I['R7']], 'R7'); ex(cells[I['c88']], 'c88')
    except Exception:  # noqa: BLE001
        import traceback; err = traceback.format_exc()
    finally:
        os.chdir(cwd); sys.path.remove(str(td / 'working'))
    log = out.getvalue()
    rp = td / 'working/h84_rehearsal/report.json'
    rep = json.loads(rp.read_text()) if rp.is_file() else {}
    return g, log, err, rep


def kimi_rows_changed(td):
    b, a = td / 'temp/h6_before_kimi.parquet', td / 'temp/h6_after_kimi.parquet'
    if not (b.is_file() and a.is_file()):
        return None
    return int((pd.read_parquet(b).model.values != pd.read_parquet(a).model.values).sum())


td = Path(sys.argv[1]) / 'dry_h6'
t = time.time()
# A: fixed H84 clock (2,242 s left) -> door 2,180 open -> probe only -> applied
g, log, err, rep = run_path('A', td)
check('A runs to the end', err is None, (err or '')[-1200:])
k = rep.get('stages', {}).get('kimi', {})
kw = rep.get('kimi_worker', {})
check('A Kimi gate open at 2,242 s left (door in cell 2,180)', rep['guards']['kimi']['open'] and rep['guards']['kimi']['seconds'] == 2242 and k.get('door_in_cell') == 2180,
      (rep['guards']['kimi'], k.get('door_in_cell')))
check('A Kimi applied, worker rows > 0, probe finite', k.get('status') == 'applied' and (kw.get('rows') or 0) > 0 and kw.get('probe_finite') and kw.get('vote') == 'ok',
      dict(k, worker=kw))
check('A queue rows = worker rows', rep['guards']['kimi'].get('queue_rows') == kw.get('rows'), (rep['guards']['kimi'].get('queue_rows'), kw.get('rows')))
check('A Kimi changed rows = before/after diff', kimi_rows_changed(td) == k.get('changed'), (kimi_rows_changed(td), k.get('changed')))
check('A P_reh fallback (no tokenizer here) and scoring estimate', rep.get('kimi_m', {}).get('positions') and rep['kimi_full']['cap'].get('need_s'),
      (rep.get('kimi_m'), rep.get('kimi_full')))
_wl = float((td / 'working/fake_worker_left.txt').read_text())
check('A worker deadline = the guard budget (fake worker saw ~2,242 s)', 2200 < _wl <= 2242, _wl)
pl = rep.get('atlas_pool', {})
check('A ATLAS pools counted, keep_kimi True', 'n_noK' in pl and 'n_K' in pl and pl.get('keep_kimi') is True and pl['n_K'] <= pl['n_noK'], pl)
c = rep.get('checks', {})
check('A gates 1, 2, 4, 5 PASS', all(c.get(x) for x in ('1_kimi_open_scored', '2_v1_rows_ge_h84', '4_rows_out_eq_in', '5_end_lt_8_9h')), c)
check('A gate 3 = its rule on the dry-run pools', c.get('3_atlas_pool_read') == ((pl['n_noK'] >= 59) and (pl['n_K'] >= 48 or True)), (c.get('3_atlas_pool_read'), pl))
check('A commit tail: 3 public rows, short path', 'Public example only' in log and 'Verified rows 3' in log)
check('A end clock < 8.9 h', rep.get('end_clock_h', 9) < 8.9, rep.get('end_clock_h'))
print('A line:', rep.get('line'))
for r in rep.get('ledger_sweep', []):
    print('   A ledger', r['scaled']['s10_h'], 'kimi', r['scaled']['kimi']['status'], '/', r['cap']['kimi']['status'], 'atlas', r['scaled']['atlas']['status'],
          r['scaled']['atlas'].get('cover'), 'end', r['scaled']['end_h'], r['cap']['end_h'])
# B: worker crash -> skipped, OUT unchanged; CLM / ATLAS run; verdict FAIL by gate 1 only
g, log, err, rep = run_path('B', td, worker='crash')
k = rep.get('stages', {}).get('kimi', {})
check('B runs to the end', err is None, (err or '')[-600:])
check('B Kimi skipped (CalledProcessError), OUT unchanged', k.get('status') == 'skipped' and 'CalledProcessError' in str(k.get('reason')) and kimi_rows_changed(td) == 0, k)
check('B gate 1 FAIL, 2/4/5 PASS', rep['checks']['1_kimi_open_scored'] is False and all(rep['checks'][x] for x in ('2_v1_rows_ge_h84', '4_rows_out_eq_in', '5_end_lt_8_9h')), rep.get('checks'))
check('B ATLAS keep_kimi False', rep.get('atlas_pool', {}).get('keep_kimi') is False, rep.get('atlas_pool'))
# C: 2,100 s left -> closed by our door
g, log, err, rep = run_path('C', td, left=2100.0)
k = rep.get('stages', {}).get('kimi', {})
check('C runs, Kimi closed: Insufficient time, OUT unchanged', err is None and 'Insufficient time for Kimi' in str(k.get('reason')) and kimi_rows_changed(td) == 0
      and rep['guards']['kimi']['open'] is False, (k, (err or '')[-300:]))
# C2: 2,500 s left -> open with 2,180 (the author's 3,000 would be closed)
g, log, err, rep = run_path('C2', td, left=2500.0)
k = rep.get('stages', {}).get('kimi', {})
check('C2 runs, Kimi applied at 2,500 s left (author door 3,000 would skip)', err is None and k.get('status') == 'applied', (k, (err or '')[-300:]))
# F: in-sample flips -> the author's change cap rejects the vote; gate 1 still PASS by its rule
g, log, err, rep = run_path('F', td, worker='flip')
k = rep.get('stages', {}).get('kimi', {})
check('F runs, Too many changes -> skipped, OUT unchanged', err is None and 'Too many changes' in str(k.get('reason')) and kimi_rows_changed(td) == 0, k)
check('F gate 1 PASS (worker rows > 0, probe finite, Too many changes)', rep['checks']['1_kimi_open_scored'] is True and rep['kimi_worker'].get('rows', 0) > 0, rep.get('kimi_worker'))
check('F ATLAS keep_kimi False', rep.get('atlas_pool', {}).get('keep_kimi') is False)
# G: worker past its deadline (door 10 s, 20 s left) -> killed, OUT unchanged, the rest runs
t0 = time.time()
g, log, err, rep = run_path('G', td, worker='sleep', left=20.0, door=10)
k = rep.get('stages', {}).get('kimi', {})
check('G runs, worker killed at the deadline (TimeoutExpired), OUT unchanged', err is None and 'TimeoutExpired' in str(k.get('reason')) and kimi_rows_changed(td) == 0
      and (k.get('seconds') or 99) < 40, (k, round(time.time() - t0, 1)))
check('G CLM / ATLAS cells still reached, commit tail', rep.get('stages', {}).get('atlas') is not None and 'Verified rows 3' in log)
# D: switch 0 -> the Avkirkimi69 commit
g, log, err, rep = run_path('D', td, n=0)
check('D runs, switch off = Avkirkimi69 commit (short path)', err is None and g['H84_ACTIVE'] is False and not (td / 'working/h84_rehearsal').exists()
      and 'Public example only' in log and 'Verified rows 3' in log and 'kimi_report' not in g, (err or '')[-300:])
# E: competition rerun env -> rehearsal inactive
g, log, err, rep = run_path('E', td, rerun=True)
check('E rerun env -> inactive (then cell 33 needs the real S10 and stops, as in the H1 dry-run)', g.get('H84_ACTIVE') is False and 'H84 REHEARSAL' not in log, (err or '')[-120:])
os.environ.pop('KAGGLE_IS_COMPETITION_RERUN', None); os.environ.pop('FAKE_KIMI', None)
print(f'dry-run {time.time() - t:.0f} s')
shutil.rmtree(td, ignore_errors=True)
print('== DRYRUN H6', 'PASS' if ok else 'FAIL', '==')
sys.exit(0 if ok else 1)
