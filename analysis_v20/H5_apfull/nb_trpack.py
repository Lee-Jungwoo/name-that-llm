# v20-H5 (가) train --pack notebook cells. make_trpack.py splits this file on the '# %% CELL' lines into notebook cells and
# fills @@V1_PAYLOAD@@ / @@PAYLOAD_SHA@@ / @@BIN_SHA@@ from A' (kernel_Apack cell 30) and @@TAG@@ / @@GUARD_H@@ per kernel.
# %% CELL setup
# v20-H5 (ours): GLM likelihood features of all 2,699 train texts, computed exactly the way A' computes the test
# (V1 payload run_pipeline.py, ll_model prefix + user template, 160 tokens, --seq-batch 8, --pack, 2 GPUs -> --split-mid,
# state f32). Output files have the names and columns of the public PB-115 train features (lumibee/ntl-prefixb-full-115).
import base64, glob, hashlib, io, json, os, shutil, subprocess, sys, tarfile, time
from pathlib import Path
import numpy as np
import pandas as pd

T0 = time.time()
TAG = '@@TAG@@'           # 'glm53' or 'flash': one model per kernel
GUARD_H = @@GUARD_H@@     # quota cap: run_pipeline --budget-s ends here (it stops with exit 3 as soon as the rest does not fit)
OUTD = Path('/kaggle/working/h5'); OUTD.mkdir(parents=True, exist_ok=True)
TMP = Path('/kaggle/temp/h5'); TMP.mkdir(parents=True, exist_ok=True)
DATA = next(r for r in ('/kaggle/input/competitions/name-that-llm', '/kaggle/input/name-that-llm')
            if (Path(r) / 'train.csv').is_file())


def _sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


try:
    assert TAG in ('glm53', 'flash'), TAG
    V1_PAYLOAD = "@@V1_PAYLOAD@@"
    _raw = base64.b64decode(V1_PAYLOAD)
    assert hashlib.sha256(_raw).hexdigest() == "@@PAYLOAD_SHA@@"
    V1_DIR = Path('/kaggle/temp/v1'); V1_DIR.mkdir(parents=True, exist_ok=True)
    tarfile.open(fileobj=io.BytesIO(_raw), mode='r:gz').extractall(V1_DIR)
    MDL = json.loads((V1_DIR / 'll_model.json').read_text())
    assert MDL['format'] == 'ntl-v1-ll-model-1' and MDL['max_text_tokens'] == 160

    _cands = sorted(glob.glob('/kaggle/input/**/ntl-bin/ntl-segrun', recursive=True))
    _ok = [p for p in _cands if _sha(p) == "@@BIN_SHA@@" and Path(p).with_name('lib').joinpath('libcublasLt.so.13').exists()]
    assert _ok, f'H5: no ntl-segrun with the expected sha256 and a lib/ folder among {_cands}'
    V1_BIN = Path('/kaggle/temp/v1-bin'); V1_BIN.mkdir(exist_ok=True)
    shutil.copy(_ok[0], V1_BIN / 'ntl-segrun'); os.chmod(V1_BIN / 'ntl-segrun', 0o755)
    V1_ENV = dict(os.environ, LD_LIBRARY_PATH=str(Path(_ok[0]).with_name('lib')) + ':' + os.environ.get('LD_LIBRARY_PATH', ''))

    def _segs(pattern, n, name):
        seen = {}
        for p in sorted(glob.glob('/kaggle/input/**/' + pattern, recursive=True)):
            seen.setdefault(os.path.basename(p), p)
        assert len(seen) == n, f'H5: {len(seen)} {name} segments, expected {n}'
        d = Path(f'/kaggle/temp/v1-segs-{name}'); d.mkdir(exist_ok=True)
        for b, p in seen.items():
            if not (d / b).exists():
                (d / b).symlink_to(p)
        return d
    SEGS = (_segs('glm53_iq3xxs-seg*-of-19-*.gguf', 19, 'glm53') if TAG == 'glm53'
            else _segs('flash_iq3xxs-seg*-of-06-*.gguf', 6, 'flash'))
    _gpus = subprocess.run(['nvidia-smi', '-L'], capture_output=True, text=True).stdout
    print(_gpus, flush=True)
    print('cpus', os.cpu_count(), '| disk /kaggle/temp free GiB', round(shutil.disk_usage('/kaggle/temp').free / 2**30, 1),
          '| RAM GiB', round(os.sysconf('SC_PAGE_SIZE') * os.sysconf('SC_PHYS_PAGES') / 2**30, 1), flush=True)
    assert _gpus.count('GPU ') == 2, 'H5: expected 2 GPUs (T4 x2), as in the scoring run'
    print('H5 checks OK:', TAG, '| payload sha, binary sha + lib, segments, 2 GPUs; setup', round(time.time() - T0), 's', flush=True)
except Exception as _e:
    print('H5 TRPACK FAIL (setup):', repr(_e), flush=True)
    raise
# %% CELL run
# all train texts in train order (the stage gives the test as id,text with text.fillna('')); one run_pipeline call,
# the same arguments as the A' V1 stage builds for the test (prefix and user template from ll_model.json, --pack)
try:
    _tr = pd.read_csv(os.path.join(DATA, 'train.csv'), dtype={'id': str})
    _q = _tr[['id', 'text']].copy()
    _q['text'] = _q.text.fillna('').astype(str)
    assert len(_q) == 2699 and _q.id.is_unique
    QUERY = TMP / 'h5_train_query.csv'
    _q.to_csv(QUERY, index=False)
    _left = T0 + GUARD_H * 3600 - time.time()
    _cmd = [sys.executable, str(V1_DIR / 'run_pipeline.py'), '--bin', str(V1_BIN), '--segs', str(SEGS / '*.gguf'),
            '--csv', str(QUERY), '--out', str(OUTD), '--tag', TAG, '--work', str(TMP / 'state'), '--seq-batch', '8',
            '--state-dtype', 'auto', '--max-text-tokens', str(MDL['max_text_tokens']), '--prefix', MDL['prefix'],
            '--budget-s', f'{_left:.0f}', '--pack']
    if MDL.get('user_template'):
        _cmd += ['--user-template', MDL['user_template']]
    print('H5 RUN', TAG, 'budget_s', round(_left), '| cmd', ' '.join(_cmd[1:2] + _cmd[3:]), flush=True)
    _t = time.time()
    with open(OUTD / f'{TAG}_pipeline.txt', 'w') as _log:
        CODE = subprocess.call(_cmd, stdout=_log, stderr=subprocess.STDOUT, env=V1_ENV)
    RUN = {'tag': TAG, 'code': CODE, 'wall_s': time.time() - _t, 'budget_s': _left, 'kernel_h': (time.time() - T0) / 3600}
    shutil.rmtree(TMP / 'state', ignore_errors=True)
    print('H5 RUN', json.dumps(RUN), flush=True)
    print(''.join(open(OUTD / f'{TAG}_pipeline.txt').readlines()[-8:]), flush=True)
    assert CODE == 0, f'run_pipeline exit {CODE} (3 = time budget: rest projected past the guard)'
except Exception as _e:
    print('H5 TRPACK FAIL (run):', repr(_e), flush=True)
    raise
# %% CELL check
# the outputs must be complete and shaped like the public PB-115 train features (names, columns, train order, finite)
try:
    PUB_COLS = ['id', 'n_tok', 'lp_mean', 'lp_std', 'lp_q05', 'lp_q10', 'lp_q25', 'lp_q50', 'lp_q75', 'lp_q90', 'lp_min',
                'ent_mean', 'ent_std', 'fdg', 'surprise_mean', 'z_mean', 'logrank_mean', 'top1', 'top5', 'top20', 'rank_ge100',
                'lp_mean_first', 'lp_mean_second', 'bpc', 'tok_per_char']
    _f = pd.read_csv(OUTD / f'{TAG}_features.csv', dtype={'id': str})
    _z = np.load(OUTD / f'{TAG}_scores.npz', allow_pickle=True)
    _T = json.loads((OUTD / f'{TAG}_timing.json').read_text())
    CHECK = {'rows': len(_f), 'cols_equal': _f.columns.tolist() == PUB_COLS, 'order_equal': _f.id.tolist() == _tr.id.tolist(),
             'finite': bool(np.isfinite(_f.drop(columns='id').to_numpy(np.float64)).all()),
             'npz_ids_equal': _z['ids'].astype(str).tolist() == _tr.id.tolist(), 'npz_finite': bool(np.isfinite(_z['scores']).all()),
             'n_tok_sum': int(_f.n_tok.sum()), 'n_rows': _T['n_rows'], 'pack': _T['pack'], 'seq_batch': _T['seq_batch'],
             'seq_batch_reduced_to': _T.get('seq_batch_reduced_to'), 'state_dtype': _T['state_dtype'], 'chunks': len(_T['chunks']),
             'total_s': _T['total_s'], 'seg_seconds': _T['chunks'][0]['seg_seconds'] if _T['chunks'] else []}
    SUMMARY = {'run': RUN, 'check': CHECK, 'kernel_h': (time.time() - T0) / 3600}
    (OUTD / 'summary.json').write_text(json.dumps(SUMMARY, indent=1))
    print('H5 SUMMARY', json.dumps(SUMMARY), flush=True)
    assert CHECK['rows'] == 2699 and CHECK['cols_equal'] and CHECK['order_equal'] and CHECK['finite']
    assert CHECK['npz_ids_equal'] and CHECK['npz_finite'] and CHECK['pack'] is True and CHECK['state_dtype'] == 'f32'
    assert CHECK['seq_batch_reduced_to'] is None, 'seq-batch was reduced: not the call the test makes'
    print(f'== H5 TRPACK {TAG} DONE ==', flush=True)
except Exception as _e:
    print('H5 TRPACK FAIL (check):', repr(_e), flush=True)
    raise
