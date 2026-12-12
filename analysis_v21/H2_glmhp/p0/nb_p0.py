# v21-H2 P0 notebook cells. make_p0.py splits this file on '# %% CELL' lines and fills @@...@@ from Av734p20 (A, V46 copy)
# cell 31 (V1 payload + ntl-segrun pins) and per arm (@@ARM@@ iq3 | iq4, segment pattern / count, guard hours).
# %% CELL setup
# v21-H2 (ours): GLM-5.3 likelihood features of the 900 train texts V1 would read first (top GLM mass under the v11 prior),
# with A's V1 call (payload run_pipeline.py, ll_model prefix + user template, 160 tokens, --seq-batch 8, no --pack, state auto),
# under one quantization of GLM-5.3 per kernel. The two arms (iq3xxs 19 segments, iq4xs2 39 segments) differ only in ARM lines.
import base64, glob, hashlib, io, json, os, shutil, subprocess, sys, tarfile, time
from pathlib import Path
import numpy as np
import pandas as pd

T0 = time.time()
ARM = '@@ARM@@'                 # 'iq3' (A's segments, control) or 'iq4' (IQ4_XS segments)
SEG_PATTERN, SEG_N = '@@SEG_PATTERN@@', @@SEG_N@@
PATCH_I32 = @@PATCH_I32@@
GUARD_H = @@GUARD_H@@           # quota cap: run_pipeline --budget-s ends here (shrinks to the top texts, never below SHRINK_MIN)
SHRINK_MIN = 450
IDS = json.loads('@@IDS_JSON@@')
OUTD = Path('/kaggle/working/h2'); OUTD.mkdir(parents=True, exist_ok=True)
TMP = Path('/kaggle/temp/h2'); TMP.mkdir(parents=True, exist_ok=True)
DATA = next(r for r in ('/kaggle/input/competitions/name-that-llm', '/kaggle/input/name-that-llm')
            if (Path(r) / 'train.csv').is_file())


def _sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


try:
    assert ARM in ('iq3', 'iq4') and len(IDS) == 900 and len(set(IDS)) == 900
    V1_PAYLOAD = "@@V1_PAYLOAD@@"
    _raw = base64.b64decode(V1_PAYLOAD)
    assert hashlib.sha256(_raw).hexdigest() == "@@PAYLOAD_SHA@@"
    V1_DIR = Path('/kaggle/temp/v1'); V1_DIR.mkdir(parents=True, exist_ok=True)
    tarfile.open(fileobj=io.BytesIO(_raw), mode='r:gz').extractall(V1_DIR)
    MDL = json.loads((V1_DIR / 'll_model.json').read_text())
    assert MDL['format'] == 'ntl-v1-ll-model-1' and MDL['max_text_tokens'] == 160
    if PATCH_I32:   # v21-H2 iq46 (S1 decision): the iq4xs2 segments store ntl.layer_start/end as int32 (GGUF type 5);
        _rp = V1_DIR / 'run_pipeline.py'; _s = _rp.read_text()   # accept type 4 or 5 in the header reader, nothing else changes
        _old = "                assert t == 4, (key, t)\n                return struct.unpack('<I', f.read(4))[0]\n"
        _new = ("                assert t in (4, 5), (key, t)\n"
                "                return struct.unpack('<I' if t == 4 else '<i', f.read(4))[0]\n")
        assert _s.count(_old) == 1, 'H2: run_pipeline header reader not as expected'
        _rp.write_text(_s.replace(_old, _new)); print('H2 PATCH_I32: run_pipeline gguf_kv_u32 accepts int32', flush=True)
    sys.path.insert(0, str(V1_DIR)); import run_pipeline as RP

    _cands = sorted(glob.glob('/kaggle/input/**/ntl-bin/ntl-segrun', recursive=True))
    _ok = [p for p in _cands if _sha(p) == "@@BIN_SHA@@" and Path(p).with_name('lib').joinpath('libcublasLt.so.13').exists()]
    assert _ok, f'H2: no ntl-segrun with the expected sha256 and a lib/ folder among {_cands}'
    V1_BIN = Path('/kaggle/temp/v1-bin'); V1_BIN.mkdir(exist_ok=True)
    shutil.copy(_ok[0], V1_BIN / 'ntl-segrun'); os.chmod(V1_BIN / 'ntl-segrun', 0o755)
    V1_ENV = dict(os.environ, LD_LIBRARY_PATH=str(Path(_ok[0]).with_name('lib')) + ':' + os.environ.get('LD_LIBRARY_PATH', ''))

    seen = {}
    for p in sorted(glob.glob('/kaggle/input/**/' + SEG_PATTERN, recursive=True)):
        seen.setdefault(os.path.basename(p), p)
    assert len(seen) == SEG_N, f'H2: {len(seen)} segments, expected {SEG_N}'
    SEGS = Path('/kaggle/temp/v1-segs-glm53'); SEGS.mkdir(exist_ok=True)
    for b, p in seen.items():
        if not (SEGS / b).exists():
            (SEGS / b).symlink_to(p)
    print(f'H2 inputs OK: {ARM}, payload sha, binary sha + lib, {SEG_N} segments; {round(time.time() - T0)} s', flush=True)
except Exception as _e:
    print('H2 P0 FAIL (setup):', repr(_e), flush=True)
    raise
# %% CELL keys
# the card's first gate: every segment must carry ntl.layer_start / ntl.layer_end (what run_pipeline and ntl-segrun read),
# contiguous 0 .. 78; otherwise this arm cannot run in A's V1 stage and the card closes here
try:
    _segs = sorted(SEGS.glob('*.gguf'), key=lambda p: RP.seg_index(str(p))[0])
    KEYS = [(p.name, RP.gguf_kv_u32(str(p), 'ntl.layer_start'), RP.gguf_kv_u32(str(p), 'ntl.layer_end')) for p in _segs]
    FTYPE = [RP.gguf_kv_u32(str(p), 'general.file_type') for p in _segs]
    print('H2 KEYS', json.dumps({'arm': ARM, 'keys': KEYS, 'file_type': FTYPE}), flush=True)
    _miss = [k for k in KEYS if k[1] is None or k[2] is None]
    if _miss:
        print(f'H2 P0 NOKEYS: {len(_miss)}/{len(KEYS)} segments without ntl.layer_start/end, e.g. {_miss[:3]}', flush=True)
        raise RuntimeError('segments without ntl layer keys')
    _r = [(k[1], k[2]) for k in KEYS]
    assert _r[0][0] == 0 and _r[-1][1] == 78 and all(a[1] == b[0] for a, b in zip(_r, _r[1:])), _r
    _gpus = subprocess.run(['nvidia-smi', '-L'], capture_output=True, text=True).stdout
    print(_gpus, 'cpus', os.cpu_count(), '| /kaggle/temp free GiB', round(shutil.disk_usage('/kaggle/temp').free / 2**30, 1), flush=True)
    assert _gpus.count('GPU ') == 2, 'H2: expected 2 GPUs (T4 x2), as in the scoring run'
    print(f'H2 keys OK: layers {_r[0][0]}..{_r[-1][1]} in {len(_r)} segments, file_type {sorted(set(FTYPE))}', flush=True)
except Exception as _e:
    print('H2 P0 FAIL (keys):', repr(_e), flush=True)
    raise
# %% CELL run
# the 900 texts in priority order (GLM mass, highest first); A's V1 call for one model (v1_stage builds the same command),
# with --shrink-min so a slow arm keeps the top texts (the kept texts get exactly the scores they would have had)
try:
    _tr = pd.read_csv(os.path.join(DATA, 'train.csv'), dtype={'id': str}).set_index('id')
    _q = _tr.loc[IDS, ['text']].reset_index()
    _q['text'] = _q.text.fillna('').astype(str)
    QUERY = TMP / 'h2_query.csv'
    _q[['id', 'text']].to_csv(QUERY, index=False)
    _left = T0 + GUARD_H * 3600 - time.time()
    _cmd = [sys.executable, str(V1_DIR / 'run_pipeline.py'), '--bin', str(V1_BIN), '--segs', str(SEGS / '*.gguf'),
            '--csv', str(QUERY), '--out', str(OUTD), '--tag', 'glm53', '--work', str(TMP / 'state'), '--seq-batch', '8',
            '--state-dtype', 'auto', '--max-text-tokens', str(MDL['max_text_tokens']), '--prefix', MDL['prefix'],
            '--budget-s', f'{_left:.0f}', '--shrink-min', str(SHRINK_MIN)]
    if MDL.get('user_template'):
        _cmd += ['--user-template', MDL['user_template']]
    print('H2 RUN', ARM, 'budget_s', round(_left), '| cmd', ' '.join(_cmd[1:2] + _cmd[3:]), flush=True)
    _t = time.time()
    with open(OUTD / 'glm53_pipeline.txt', 'w') as _log:
        CODE = subprocess.call(_cmd, stdout=_log, stderr=subprocess.STDOUT, env=V1_ENV)
    RUN = {'arm': ARM, 'code': CODE, 'wall_s': time.time() - _t, 'budget_s': _left, 'kernel_h': (time.time() - T0) / 3600}
    shutil.rmtree(TMP / 'state', ignore_errors=True)
    print('H2 RUN', json.dumps(RUN), flush=True)
    print(''.join(open(OUTD / 'glm53_pipeline.txt').readlines()[-12:]), flush=True)
    assert CODE == 0, f'run_pipeline exit {CODE} (3 = not even {SHRINK_MIN} texts fit the guard)'
except Exception as _e:
    print('H2 P0 FAIL (run):', repr(_e), flush=True)
    raise
# %% CELL check
try:
    PUB_COLS = ['id', 'n_tok', 'lp_mean', 'lp_std', 'lp_q05', 'lp_q10', 'lp_q25', 'lp_q50', 'lp_q75', 'lp_q90', 'lp_min',
                'ent_mean', 'ent_std', 'fdg', 'surprise_mean', 'z_mean', 'logrank_mean', 'top1', 'top5', 'top20', 'rank_ge100',
                'lp_mean_first', 'lp_mean_second', 'bpc', 'tok_per_char']
    _f = pd.read_csv(OUTD / 'glm53_features.csv', dtype={'id': str})
    _z = np.load(OUTD / 'glm53_scores.npz', allow_pickle=True)
    _T = json.loads((OUTD / 'glm53_timing.json').read_text())
    _n = len(_f)
    CHECK = {'rows': _n, 'cols_equal': _f.columns.tolist() == PUB_COLS, 'prefix_of_ids': _f.id.tolist() == IDS[:_n],
             'finite': bool(np.isfinite(_f.drop(columns='id').to_numpy(np.float64)).all()),
             'npz_ids_equal': _z['ids'].astype(str).tolist() == _f.id.tolist(), 'npz_finite': bool(np.isfinite(_z['scores']).all()),
             'n_rows': _T['n_rows'], 'pack': _T.get('pack'), 'seq_batch_reduced_to': _T.get('seq_batch_reduced_to'),
             'state_dtype': _T['state_dtype'], 'chunks': len(_T['chunks']), 'shrinks': _T.get('shrinks'), 'total_s': _T['total_s'],
             'seg_seconds': _T['chunks'][0]['seg_seconds'] if _T['chunks'] else []}
    SUMMARY = {'run': RUN, 'check': CHECK, 'keys': KEYS, 'file_type': FTYPE, 'kernel_h': (time.time() - T0) / 3600}
    (OUTD / 'summary.json').write_text(json.dumps(SUMMARY, indent=1))
    print('H2 SUMMARY', json.dumps(SUMMARY), flush=True)
    assert _n >= SHRINK_MIN and CHECK['cols_equal'] and CHECK['prefix_of_ids'] and CHECK['finite']
    assert CHECK['npz_ids_equal'] and CHECK['npz_finite'] and not CHECK['pack']
    assert CHECK['seq_batch_reduced_to'] is None, 'seq-batch was reduced: not the call the test makes'
    print(f'== H2 P0 {ARM} DONE ({_n} texts) ==', flush=True)
except Exception as _e:
    print('H2 P0 FAIL (check):', repr(_e), flush=True)
    raise
