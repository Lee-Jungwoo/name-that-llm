"""v21-H83 R80 CPU dry-run (design 3edca8a §3): run the rehearsal notebook's cells in order on a fake /kaggle tree.

Real: train.csv (2,699 rows), test.csv (3 rows), the built notebook's cell bytes (cell 2, R0, cell 9's rehearsal head, R1, cell 27, R2,
cells 28 · 29, R3, then the commit tail 34..end). Fake: the q38r reader (imports bitsandbytes, writes the npz the real one writes), two
same-byte bitsandbytes wheels (py3-none-any stand-in), the style file (sparse, right size). Not run here: cells 3-8 and the rest of
cell 9 (they need the 49 Kaggle inputs; A's own wheel line is skipped so nothing is installed into this venv), %%writefile cells.

    .venv/bin/python -I analysis_v21/H83_q38brehearsal/dryrun_h83.py <scratch dir> | tee analysis_v21/H83_q38brehearsal/logs/dryrun_h83.log
"""
import contextlib, io, json, os, shutil, sys, textwrap, time
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]; HERE = ROOT / 'analysis_v21/H83_q38brehearsal'
sys.path.insert(0, str(ROOT / 'analysis_v21/H76_q38b')); from q38b_common import fake_wheel  # noqa: E402
NB = HERE / 'kernel_rehearsal/ntl-v21-h83-q38brehearsal.ipynb'
TRAIN = ROOT / 'data/name-that-llm/train.csv'; TEST = ROOT / 'data/name-that-llm/test.csv'
ok = True


def check(name, cond, info=''):
    global ok; ok &= bool(cond); print(('PASS ' if cond else 'FAIL ') + name + (f'  [{info}]' if info else ''), flush=True)


LABELS = sorted(pd.read_csv(TRAIN, usecols=['model']).model.unique().tolist())
FAKE_READER = textwrap.dedent('''
    import argparse, json, os, numpy as np, pandas as pd
    ap = argparse.ArgumentParser(); [ap.add_argument(x) for x in ('--rows', '--out', '--deadline-epoch', '--eos')]; a = ap.parse_args()
    mode = os.environ.get('FAKE_MODE', 'ok')
    if mode == 'crash': raise SystemExit(3)
    import bitsandbytes   # the real reader cannot load the NF4 base without it
    r = pd.read_csv(a.rows, dtype={'id': str}); lab = %r[::-1]
    lp = np.random.default_rng(1).normal(0, 1, (len(r), 18)); lp -= np.log(np.exp(lp).sum(1, keepdims=True))
    sc = np.ones(len(r), bool); n_ok = int(os.environ.get('FAKE_N_SCORED', len(r))); sc[n_ok:] = False
    rec = dict(load_s=111.0, score=dict(scored=int(sc.sum()), s_per_row=0.7, halvings=0, deadline_hit=bool(n_ok < len(r))))
    np.savez(a.out, ids=r.id.values.astype('U'), labels=np.array(lab), lp=lp, scored=sc, rec=np.asarray(json.dumps(rec)))
''' % (LABELS,))
STUB_READOUT = textwrap.dedent('''
    import numpy as np
    LABELS = %r
    def core_votes(root, texts):
        rng = np.random.default_rng(5)
        return {k: rng.normal(0, 1, (len(texts), 18)) * w for k, w in (('svc4', 12.0), ('tfidf', .25), ('distort', .10))}
''' % (LABELS,))


def tree(td):
    shutil.rmtree(td, ignore_errors=True)
    comp = td / 'input/competitions/name-that-llm'; comp.mkdir(parents=True)
    os.symlink(TRAIN, comp / 'train.csv'); shutil.copy(TEST, comp / 'test.csv')
    sty = td / 'input/ntl-olmo2-native24-final-inference-assets/gpt56-writing-style'; sty.mkdir(parents=True)
    with open(sty / 'style-language-model.npz', 'wb') as f:
        f.truncate(4088221)
    for d in ('input/datasets/dhruvtibarewal/nlm-offline-wheels', 'input/datasets/lightningv08/ntl-olmo2-native24-final-inference-assets/name-that-llm-artifacts/qwen38-offline-linux'):
        (td / d).mkdir(parents=True); fake_wheel(td / d / 'bitsandbytes-0.50.2-py3-none-any.whl')
    q = td / 'input/datasets/blkbeansoymilk/ntl-v21-h37-q38r-ds'; q.mkdir(parents=True); (q / 'q38r_reader.py').write_text(FAKE_READER)
    for d in ('temp', 'tmp', 'working'):
        (td / d).mkdir()


def cell9_head(c9):
    lines = textwrap.dedent(c9.split('\n', 1)[1]).splitlines()
    a = next(i for i, l in enumerate(lines) if l.startswith('DATA = next(p for p'))
    b = next(i for i, l in enumerate(lines) if l.startswith("print('FAST_COMMIT', FAST_COMMIT)"))
    t0 = next(l for l in lines if l.startswith('NB_T0 = time.time()')); fl = next(l for l in lines if l.startswith('FINAL_LOGITS ='))
    pf = next(l for l in lines if l.startswith("PREFIT = '/kaggle/temp/ntl666-prefit'"))
    return 'if not FAST_COMMIT:\n' + textwrap.indent('\n'.join([t0, fl] + lines[a:b + 1] + [pf]), '    ') + '\n'


def run(td, label, mode='ok', n_scored=None, stub=False, n_override=None, tail=True):
    td = Path(td); tree(td)
    nb = json.loads(NB.read_text()); cells = [''.join(c['source']) for c in nb['cells']]
    sub = lambda s: s.replace('/kaggle/', f'{td}/')
    r0 = cells[3] if n_override is None else cells[3].replace('Q38R_REHEARSAL_N = 1000', f'Q38R_REHEARSAL_N = {n_override}')
    seq = [('cell 2', cells[2]), ('R0', r0), ('cell 9 head', cell9_head(cells[10])), ('cell 26', cells[27]), ('R1', cells[28]),
           ('cell 27', cells[29]), ('R2', cells[30]), ('cell 28', cells[31]), ('cell 29', cells[32]), ('R3', cells[33])]
    if tail:
        seq += [(f'tail {i}', cells[i]) for i in range(34, len(cells)) if nb['cells'][i]['cell_type'] == 'code' and not cells[i].startswith('%%')]
    cwd = td / 'working'; os.chdir(cwd)
    if stub:
        (cwd / 'ntl660_readout.py').write_text(STUB_READOUT)
    else:
        (cwd / 'ntl660_readout.py').write_text(cells[17].split('\n', 1)[1])
    import glob, re, subprocess
    g = dict(__name__='__main__', glob=glob, json=json, os=os, re=re, shutil=shutil, subprocess=subprocess, sys=sys, time=time, np=np, pd=pd)
    os.environ['FAKE_MODE'] = mode; os.environ.pop('FAKE_N_SCORED', None)
    if n_scored is not None:
        os.environ['FAKE_N_SCORED'] = str(n_scored)
    os.environ.pop('KAGGLE_IS_COMPETITION_RERUN', None)
    sys.modules.pop('ntl660_readout', None)
    buf = io.StringIO(); err = None
    with contextlib.redirect_stdout(buf):
        for name, code in seq:
            try:
                exec(compile(sub(code), name, 'exec'), g)
            except Exception as e:
                err = f'{name}: {e!r}'; break
    log = buf.getvalue(); os.chdir(ROOT)
    print(f'--- {label}: last lines ---'); print('\n'.join(l for l in log.splitlines() if l.startswith(('Q38R', '== H83', 'FAST_COMMIT', 'V1 REHEARSAL')))[-1500:])
    rp = td / 'working/q38r_rehearsal/report.json'; vp = td / 'working/variant-proof.json'
    return dict(err=err, log=log, g=g, rep=json.loads(rp.read_text()) if rp.exists() else None, vp=json.loads(vp.read_text()) if vp.exists() else None)


def main():
    td = Path(sys.argv[1]); real_test = pd.read_csv(TEST).id.astype(str).tolist()
    # A: real ntl660_readout bytes (no prefit here -> random stand-in), reader ok
    r = run(td / 'a', 'A real readout, reader ok')
    rep = r['rep'] or {}
    check('A: no error through the commit tail (cell 40)', r['err'] is None, r['err'])
    check('A: report PASS, gates 1-4 true', rep.get('verdict') == 'PASS' and all(rep.get('gates', {}).values()), rep.get('gates'))
    check('A: 1,000 rehearsal rows, 250 selected, 250 scored, status used', rep.get('n') == 1000 and rep['q38r_proof'].get('rows_selected') == 250
          and rep['q38r_proof'].get('rows_scored') == 250 and rep['q38r_proof'].get('status') == 'used', {k: rep['q38r_proof'].get(k) for k in ('rows_selected', 'rows_scored', 'status', 'elapsed_h')})
    check('A: cell 29 saw elapsed 6.80 h (anytime guard; the old guard would skip)', abs(rep['q38r_proof'].get('elapsed_h', 0) - 6.80) < 0.01, rep['q38r_proof'].get('elapsed_h'))
    check('A: bnb import main env fails, reader env ok (one of two same-byte wheels, --target)', rep['bnb_import']['main_env']['rc'] == 1 and rep['bnb_import']['reader_env']['rc'] == 0, rep['bnb_import'])
    check('A: stand-in fell back to random (no prefit in the fake tree) and says so', str(rep.get('stand_in', '')).startswith('random'), rep.get('stand_in'))
    check('A: variant-proof q38r = rehearsal proof (used, 250), rows = real test 3', (r['vp'] or {}).get('q38r', {}).get('rows_scored') == 250 and r['vp']['rows'] == 3, r['vp'])
    sub_ = pd.read_parquet(td / 'a/working/submission.parquet')
    check('A: commit tail back on the real test (OUT ids = test.csv 3 rows, FAST_COMMIT True, DATA real)', sub_.id.astype(str).tolist() == real_test
          and r['g']['FAST_COMMIT'] is True and r['g']['DATA'].endswith('input/competitions/name-that-llm') and 'NTL_REHEARSAL_DATA' not in os.environ)
    check('A: q38r npz copied into working', (td / 'a/working/q38r_rehearsal/q38r_lp.npz').exists())
    # B: stub core votes (the prefit path), partial cover 120 rows (deadline), no tail
    r = run(td / 'b', 'B stub core votes, 120 rows scored', n_scored=120, stub=True, tail=False); rep = r['rep'] or {}
    check('B: stand-in = prefit core votes; 120 scored -> cover 0.12, PASS', rep.get('stand_in') == 'prefit core votes' and rep['q38r_proof'].get('rows_scored') == 120
          and rep.get('verdict') == 'PASS', (rep.get('stand_in'), rep.get('gates')))
    # C: reader crash -> FAIL (gate 1 · 2), tail still ends
    r = run(td / 'c', 'C reader crash', mode='crash'); rep = r['rep'] or {}
    check('C: reader crash -> report FAIL on gates 1 · 2, 3 · 4 true, tail ends at cell 40, variant-proof q38r skipped', r['err'] is None and rep.get('verdict') == 'FAIL'
          and not rep['gates']['1_scored_gt_0'] and not rep['gates']['2_cover_ge_0.10'] and rep['gates']['3_bnb_import_reader_env'] and rep['gates']['4_rows_out_eq_in']
          and r['vp']['q38r']['status'] == 'skipped' and r['vp']['q38r'].get('reader_rc') == 3, (r['err'], rep.get('gates')))
    # D: switch 0 -> nothing happens (Av734q38b behaviour: FAST_COMMIT stays True, no rehearsal files, cell 9 head not entered)
    r = run(td / 'd', 'D switch 0', n_override=0)
    check('D: N = 0 -> no rehearsal: no report, FAST_COMMIT True, cell 2 OUT kept until cell 39, variant-proof q38r "not run (FAST_COMMIT)"',
          r['err'] is None and r['rep'] is None and r['g']['FAST_COMMIT'] is True and 'Q38R REHEARSAL' not in r['log']
          and (r['vp'] or {}).get('q38r') == 'not run (FAST_COMMIT)', (r['err'], (r['vp'] or {}).get('q38r')))
    shutil.rmtree(td, ignore_errors=True)
    print('== DRYRUN H83', 'PASS' if ok else 'FAIL', '==')


if __name__ == '__main__':
    main()
