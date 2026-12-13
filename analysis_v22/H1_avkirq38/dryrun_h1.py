"""v22-H1 R80 CPU dry-run (design 2e8a2bd 3): run the rehearsal notebook's cells in order on a fake /kaggle tree.

Real bytes: cell 2, Q0 (commit q38r input check), R0-R7b, cells 33 · 35 · 60 · 64 (sibling residual, real sklearn fit) · 71 (Kimi, closed
gate) · 86 (ATLAS real duel_apply: no bundle -> skipped, then a stub report) · Q1 (q38r, the Avkirq38 bytes) · 88 · Q2. Stubs: cells 13 ·
15 · 59 (inputs, setup, V1 binaries), 61 (V1 -> fake report + prefix-votes), 74 (CLM report), the q38r reader (fake: needs
`import bitsandbytes`, writes random log-probs), the bitsandbytes wheel (py3-none-any stand-in), q38r__full.pt and the 7 NF4 shards.

Paths: A normal · B reader crash · C clock 8.80 h (guard) · D switch 0 (= the Avkirq38 commit) · E rerun env · F R54 (reader flips all).

    .venv/bin/python -I analysis_v22/H1_avkirq38/dryrun_h1.py <scratch dir> | tee analysis_v22/H1_avkirq38/logs/dryrun_h1.log
"""
import contextlib, hashlib, io, json, os, re, shutil, sys, textwrap, time
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]; HERE = ROOT / 'analysis_v22/H1_avkirq38'
sys.path.insert(0, str(ROOT / 'analysis_v21/H76_q38b'))
from q38b_common import fake_wheel  # noqa: E402

NB = HERE / 'kernel_rehearsal/ntl-v22-h1-avkirq38rehearsal.ipynb'
NBQ = HERE / 'kernel_Avkirq38/ntl-v22-h1-avkirq38.ipynb'
NBFILES = ROOT / 'analysis_v21/H41_kirilltym/nbfiles'
TRAIN = ROOT / 'data/name-that-llm/train.csv'; TEST = ROOT / 'data/name-that-llm/test.csv'
LABELS = sorted(pd.read_csv(TRAIN, usecols=['model']).model.unique())
ok = True


def check(name, cond, info=''):
    global ok; ok &= bool(cond); print(('PASS ' if cond else 'FAIL ') + name + (f'  [{info}]' if info else ''), flush=True)


nb = json.loads(NB.read_text()); cells = [''.join(c['source']) for c in nb['cells']]
qcells = [''.join(c['source']) for c in json.loads(NBQ.read_text())['cells']]
find = lambda pred: next(i for i, s in enumerate(cells) if pred(s))
I = dict(c2=find(lambda s: s.startswith('MIX_FROM = 10')), Q0=find(lambda s: 'the q38r inputs the scoring rerun needs' in s),
         R0=find(lambda s: 'H84_REHEARSAL_N = 600' in s), R1=find(lambda s: 'cell R2 writes a stand-in' in s),
         c33=find(lambda s: s.startswith('if not FAST_COMMIT:\n    LAYERS')), R2=find(lambda s: 'S10 stand-in = our proxy B' in s),
         c35=find(lambda s: 'V1_DEADLINE_H = (' in s), c60=find(lambda s: s.startswith('import signal')),
         R3=find(lambda s: 'V1 (cells 59-61, bytes as is)' in s), c64=find(lambda s: 'Checking sibling models' in s),
         R4=find(lambda s: 'Kimi gate at the scoring clock. Closed' in s), c71=find(lambda s: 'run_kimi' in s and 'H84' not in s),
         R5=find(lambda s: 'Kimi cell done; CLM gate' in s), R6=find(lambda s: 'CLM done; its numbers' in s),
         c86=find(lambda s: 'compare_final_pairs' in s and 'H84' not in s), R7a=find(lambda s: 'v21-H84 R7, first half' in s),
         Q1=find(lambda s: 'q38r (siddhantrajhans Qwen3.8-27B late reader' in s), R7b=find(lambda s: 'v21-H84 R7, second half' in s),
         c88=find(lambda s: s.startswith('result = validate_submission(OUT)')), Q2=find(lambda s: 'the q38r record next to the file' in s))
check('cells found, in order', list(I.values()) == sorted(I.values()), I)
check('Q0 · Q1 · Q2 bytes = Avkirq38', all(cells[I[k]] in qcells for k in ('Q0', 'Q1', 'Q2')))

FAKE_FULL = b'fake q38r adapter for the dry-run\n'
FAKE_READER = textwrap.dedent('''
    import argparse, glob, json, os, sys
    from pathlib import Path
    FULL_SHA = %r
    def locate(input_root='/kaggle/input'):
        full = Path(sorted(glob.glob(f'{input_root}/**/q38r__full.pt', recursive=True))[0])
        idx = sorted(glob.glob(f'{input_root}/**/qwen38-27b-nf4/model.safetensors.index.json', recursive=True))
        assert idx, 'lightningv08 qwen38-27b-nf4 (greghavens NF4) is not attached'
        lv = Path(idx[0]).parent
        return dict(full=full, shards=[lv / f'model-{i:05d}-of-00007.safetensors' for i in range(1, 8)])
    if __name__ == '__main__':
        import numpy as np, pandas as pd
        ap = argparse.ArgumentParser(); [ap.add_argument(x) for x in ('--rows', '--out', '--deadline-epoch', '--eos')]; a = ap.parse_args()
        mode = os.environ.get('FAKE_MODE', 'ok')
        if mode == 'crash': raise SystemExit(3)
        import bitsandbytes   # the real reader cannot load the NF4 base without it
        r = pd.read_csv(a.rows, dtype={'id': str}); lab = %r[::-1]
        lp = np.random.default_rng(1).normal(0, 1, (len(r), 18))
        if mode == 'flipall':
            lp[np.arange(len(r)), [lab.index('claude-opus-5') if i %% 2 else lab.index('gemini-3.5-pro') if 'gemini-3.5-pro' in lab else 0 for i in range(len(r))]] += 60.0
        lp -= np.log(np.exp(lp).sum(1, keepdims=True))
        sc = np.ones(len(r), bool); n_ok = int(os.environ.get('FAKE_N_SCORED', len(r))); sc[n_ok:] = False
        rec = dict(load_s=111.0, score=dict(scored=int(sc.sum()), s_per_row=0.7, halvings=0, deadline_hit=bool(n_ok < len(r))))
        np.savez(a.out, ids=r.id.values.astype('U'), labels=np.array(lab), lp=lp, scored=sc, rec=np.asarray(json.dumps(rec)))
''' % (hashlib.sha256(FAKE_FULL).hexdigest(), LABELS))


def tree(td):
    shutil.rmtree(td, ignore_errors=True)
    comp = td / 'input/competitions/name-that-llm'; comp.mkdir(parents=True)
    shutil.copy(TRAIN, comp / 'train.csv'); shutil.copy(TEST, comp / 'test.csv')
    q = td / 'input/datasets/blkbeansoymilk/ntl-v21-h37-q38r-ds'; q.mkdir(parents=True)
    (q / 'q38r_reader.py').write_text(FAKE_READER); (q / 'q38r__full.pt').write_bytes(FAKE_FULL)
    art = td / 'input/datasets/lightningv08/ntl-olmo2-native24-final-inference-assets/name-that-llm-artifacts'
    nf4 = art / 'qwen38-27b-nf4'; nf4.mkdir(parents=True); (nf4 / 'model.safetensors.index.json').write_text('{}')
    for i in range(1, 8):
        with open(nf4 / f'model-{i:05d}-of-00007.safetensors', 'wb') as f:
            f.truncate(1000 + i)
    (art / 'qwen38-offline-linux').mkdir(); fake_wheel(art / 'qwen38-offline-linux/bitsandbytes-0.50.2-py3-none-any.whl')
    for d in ('temp', 'tmp', 'working'):
        (td / d).mkdir()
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
with np.load(FINAL_LOGITS, allow_pickle=False) as _f:
    np.savez("/kaggle/temp/prefix-votes.npz", ids=_f["ids"], labels=_f["labels"], logits=_f["logits"])
report = dict(status="applied", requested=240, text_tokens=33120, int4_seconds=612.0, n_selected=240, actual_coverage=0.4,
              times=dict(int4=612.0, flash=1180.0, fit=44.0), member_mode="int4_512_flash_iq3_pb115", s10_s=time.time() - NB_T0)
(V1_OUT / "report.json").write_text(json.dumps(report))
'''
STUB_CLM = '''
_clm_report = dict(status="applied", routed=131, read=131, changed=7, warm_s=41.0, est_s=219.3, left_s_at_start=3000.0, seconds=230.0,
                   readers=[dict(status="done", load_s=150.0, seconds=200.0, s_per_text_4tags=0.45), dict(status="done", load_s=155.0, seconds=201.0, s_per_text_4tags=0.47)])
'''
STUB_ATLAS = '''
atlas_report = dict(status="applied", read=118, positions=61234, changed=5, seconds=210.4)
'''


def run_path(tag, td, n=600, reader='ok', clock_q1=None, rerun=False):
    tree(td)
    os.environ['FAKE_MODE'] = reader
    if rerun:
        os.environ['KAGGLE_IS_COMPETITION_RERUN'] = '1'
    else:
        os.environ.pop('KAGGLE_IS_COMPETITION_RERUN', None)
    cwd = os.getcwd(); os.chdir(td / 'working'); sys.path.insert(0, str(td / 'working'))
    for m in [m for m in sys.modules if m in ('kimi_plan', 'kimi_apply', 'duel_apply', 'atlas_rules', 'pngy_residual', 'prefix_decisions', 'h84_ledger', 'h1_ledger')]:
        del sys.modules[m]
    g = {'__name__': '__main__', 'display': lambda *a, **k: None}
    fix = lambda s: s.replace('/kaggle/', f'{td}/')
    ex = lambda s, name: exec(compile(fix(s), f'{tag}:{name}', 'exec'), g)
    out = io.StringIO(); err = None; before = None
    try:
        with contextlib.redirect_stdout(out):
            ex(cells[I['c2']], 'c2'); ex(cells[I['Q0']], 'Q0')
            r0 = cells[I['R0']] if n == 600 else cells[I['R0']].replace('H84_REHEARSAL_N = 600', f'H84_REHEARSAL_N = {n}')
            ex(r0, 'R0')
            if not g['FAST_COMMIT']:
                ex(STUB_SETUP, 'stub setup')
            ex(cells[I['R1']], 'R1'); ex(cells[I['c33']], 'c33'); ex(cells[I['R2']], 'R2'); ex(cells[I['c35']], 'c35'); ex(cells[I['c60']], 'c60')
            if not g['FAST_COMMIT']:
                ex(STUB_V1, 'stub V1')
            for k in ('R3', 'c64', 'R4', 'c71', 'R5'):
                ex(cells[I[k]], k)
            if not g['FAST_COMMIT']:
                ex(STUB_CLM, 'stub CLM')
            ex(cells[I['R6']], 'R6'); ex(cells[I['c86']], 'c86')
            if not g['FAST_COMMIT']:
                ex(STUB_ATLAS, 'stub ATLAS')
            ex(cells[I['R7a']], 'R7a')
            if clock_q1 is not None:
                g['NB_T0'] = time.time() - clock_q1 * 3600
            if g.get('H84_ACTIVE'):
                before = pd.read_parquet(g['OUT'])
            ex(cells[I['Q1']], 'Q1'); ex(cells[I['R7b']], 'R7b'); ex(cells[I['c88']], 'c88'); ex(cells[I['Q2']], 'Q2')
    except Exception:  # noqa: BLE001
        import traceback; err = traceback.format_exc()
    finally:
        os.chdir(cwd); sys.path.remove(str(td / 'working'))
    log = out.getvalue()
    rp = td / 'working/h84_rehearsal/report.json'
    rep = json.loads(rp.read_text()) if rp.is_file() else {}
    vp = td / 'working/variant-proof.json'
    proof = json.loads(vp.read_text()) if vp.is_file() else {}
    return g, log, err, rep, proof, before


def silent_pip(log):
    bad = [l for l in log.splitlines() if re.search(r"ResolutionImpossible|^ERROR:|'pip_rc': [1-9]|'installed': False", l)]
    return bad


td = Path(sys.argv[1]) / 'dry_h1'
t = time.time()
# A: scoring clock 6.70 h -> Kimi closed (real cell 71); q38r after ATLAS at the scoring ATLAS end; fake reader ok
g, log, err, rep, proof, before = run_path('A', td)
check('A runs to the end', err is None, (err or '')[-800:])
check('A Q0 commit check ran (commit mode) and passed', 'Q38R commit check:' in log and 'full sha ok True' in log and 'bitsandbytes wheels 1' in log)
q = rep.get('stages', {}).get('q38r', {})
qp = q.get('proof', {})
check('A q38r used, scored > 0', qp.get('status') == 'used' and (qp.get('rows_scored') or 0) > 0, {k: qp.get(k) for k in ('status', 'rows_selected', 'rows_scored', 'rows_eligible', 'changed', 'blocked', 'reason')})
check('A selected = ceil(25 % x 600) = 150 (eligible rows enough)', qp.get('rows_selected') == 150 and qp.get('rows_eligible', 0) >= 150, qp.get('rows_eligible'))
check('A q38r clock = scoring ATLAS end (~8.0 h), stop 8.833 h', abs((qp.get('elapsed_h') or 0) - rep['guards']['q38r']['start_h']) < 0.01 and qp.get('stop_h') == 8.8333,
      (qp.get('elapsed_h'), rep['guards']['q38r']))
bi = q.get('bnb_import', {})
check('A bnb: reader env rc 0, main env rc != 0', bi.get('reader_env', {}).get('rc') == 0 and bi.get('main_env', {}).get('rc') not in (0, None), bi)
check('A no silent pip failure', not silent_pip(log) and "'pip_rc': 0" in log and "'installed': True" in log, silent_pip(log)[:3])
check('A changed count = R7b before/after diff', rep['stages']['q38r']['ref']['changed_vs_before'] == qp.get('changed'), rep['stages']['q38r']['ref'])
check('A verdict PASS (gates 1-4)', rep.get('verdict') == 'PASS', rep.get('checks'))
check('A commit tail: 3 public rows, short path', 'Public example only' in log and 'Verified rows 3' in log)
check('A variant-proof q38r = rehearsal proof (used)', isinstance(proof.get('q38r'), dict) and proof['q38r'].get('status') == 'used' and proof.get('rows') == 3, str(proof)[:200])
check('A scoring q38r estimate', rep.get('q38r_full', {}).get('measured', {}).get('status') == 'used', rep.get('q38r_full'))
check('A ledger: base columns = H84 ledger (no q38r effect)', rep['ledger_s10_proj']['atlas']['status'] == 'applied', rep['ledger_s10_proj']['atlas'])
print('A line:', rep.get('line'))
for r in rep.get('ledger_sweep', []):
    print('   A ledger', r['s10_h'], 'atlas end', r['end_h'], 'q38r', r['q38r']['status'], r['q38r']['rows'], r['q38r']['cover'], 'end', r['end_q_h'])
# B: reader crash -> SKIPPED, OUT unchanged; the rest of the notebook ends
g, log, err, rep, proof, before = run_path('B', td, reader='crash')
qp = rep.get('stages', {}).get('q38r', {}).get('proof', {})
check('B runs to the end', err is None, (err or '')[-600:])
check('B q38r skipped (reader exit 3), OUT unchanged', qp.get('status') == 'skipped' and 'reader exit 3' in str(qp.get('reason')) and rep['stages']['q38r']['ref']['changed_vs_before'] == 0, qp)
check('B verdict FAIL by gate 1 only', rep.get('verdict') == 'FAIL' and rep['checks']['1_q38r_used_scored_bnb'] is False and all(v for k, v in rep['checks'].items() if not k.startswith('1_')), rep.get('checks'))
check('B commit tail', 'Verified rows 3' in log)
# C: clock 8.80 h at the q38r cell -> the anytime guard skips (200 rows do not fit before 8.833 h)
g, log, err, rep, proof, before = run_path('C', td, clock_q1=8.80)
qp = rep.get('stages', {}).get('q38r', {}).get('proof', {})
check('C runs to the end', err is None, (err or '')[-600:])
check('C guard skip, OUT unchanged', qp.get('status') == 'skipped' and 'not enough time' in str(qp.get('reason')) and rep['stages']['q38r']['ref']['changed_vs_before'] == 0, qp.get('reason'))
# F: reader flips every row -> R54 halves the weight once
g, log, err, rep, proof, before = run_path('F', td, reader='flipall')
qp = rep.get('stages', {}).get('q38r', {}).get('proof', {})
check('F runs to the end', err is None, (err or '')[-600:])
check('F R54: weight 1.2 -> 0.6', qp.get('status') == 'used' and qp.get('weight') == 0.6 and 'R54 guard' in log, {k: qp.get(k) for k in ('weight', 'changed', 'changed_share', 'blocked')})
# D: switch 0 -> the Avkirq38 commit (Q0 check, short path, Q2 'not run (FAST_COMMIT)')
g, log, err, rep, proof, before = run_path('D', td, n=0)
check('D runs, switch off', err is None and g['H84_ACTIVE'] is False and not (td / 'working/h84_rehearsal').exists(), (err or '')[-300:])
check('D = Avkirq38 commit: Q0 passed, public preview, variant-proof not run', 'Q38R commit check:' in log and 'Public example only' in log
      and proof.get('q38r') == 'not run (FAST_COMMIT)' and proof.get('rows') == 3, proof)
# E: competition rerun env -> rehearsal inactive, Q0 not run
g, log, err, rep, proof, before = run_path('E', td, rerun=True)
check('E rerun env -> inactive, no commit check', g.get('H84_ACTIVE') is False and 'Q38R commit check' not in log, (err or '')[-200:])
os.environ.pop('KAGGLE_IS_COMPETITION_RERUN', None); os.environ.pop('FAKE_MODE', None)
print(f'dry-run {time.time() - t:.0f} s')
shutil.rmtree(td, ignore_errors=True)
print('== DRYRUN H1', 'PASS' if ok else 'FAIL', '==')
sys.exit(0 if ok else 1)
