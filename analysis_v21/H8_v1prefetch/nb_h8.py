# v21-H8 probe notebook cells. make_h8.py splits this file on '# %% CELL' lines and fills @@...@@ from Av734p20 (A, V46
# copy) cell 31 (V1 payload + ntl-segrun pins) and probe_run.py. design.md (eba1c9d) 2 - 3.
# %% CELL setup
# v21-H8 (ours): V1 --prefetch probe. GLM-5.3-Flash and GLM-5.3 likelihood of N train texts with A's V1 call (payload
# run_pipeline.py unchanged), with --prefetch (as v1_stage passes it) and without, on the same node, timed per ntl-segrun call.
import base64, glob, hashlib, io, json, os, shutil, subprocess, sys, tarfile, time
from pathlib import Path
import numpy as np
import pandas as pd

T0 = time.time()
N_DRAW, N_TEXTS, SEED = 200, @@N_TEXTS@@, 0      # v19-H7's seed-0 draw of 200, first N
GUARD_H = @@GUARD_H@@          # no run starts after this; each run's --budget-s ends here
RUNS = [('flash', 'prefetch'), ('glm53', 'prefetch'), ('flash', 'none'), ('glm53', 'none')]   # prefetch first: conservative
OUTD = Path('/kaggle/working/h8'); OUTD.mkdir(parents=True, exist_ok=True)
TMP = Path('/kaggle/temp/h8'); TMP.mkdir(parents=True, exist_ok=True)
DATA = next(r for r in ('/kaggle/input/competitions/name-that-llm', '/kaggle/input/name-that-llm')
            if (Path(r) / 'train.csv').is_file())


def _sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


try:
    V1_PAYLOAD = "@@V1_PAYLOAD@@"
    _raw = base64.b64decode(V1_PAYLOAD)
    assert hashlib.sha256(_raw).hexdigest() == "@@PAYLOAD_SHA@@"
    V1_DIR = Path('/kaggle/temp/v1'); V1_DIR.mkdir(parents=True, exist_ok=True)
    tarfile.open(fileobj=io.BytesIO(_raw), mode='r:gz').extractall(V1_DIR)
    MDL = json.loads((V1_DIR / 'll_model.json').read_text())
    assert MDL['format'] == 'ntl-v1-ll-model-1' and MDL['max_text_tokens'] == 160

    _cands = sorted(glob.glob('/kaggle/input/**/ntl-bin/ntl-segrun', recursive=True))
    _ok = [p for p in _cands if _sha(p) == "@@BIN_SHA@@" and Path(p).with_name('lib').joinpath('libcublasLt.so.13').exists()]
    assert _ok, f'H8: no ntl-segrun with the expected sha256 and a lib/ folder among {_cands}'
    V1_BIN = Path('/kaggle/temp/v1-bin'); V1_BIN.mkdir(exist_ok=True)
    shutil.copy(_ok[0], V1_BIN / 'ntl-segrun'); os.chmod(V1_BIN / 'ntl-segrun', 0o755)
    V1_ENV = dict(os.environ, LD_LIBRARY_PATH=str(Path(_ok[0]).with_name('lib')) + ':' + os.environ.get('LD_LIBRARY_PATH', ''),
                  H8_V1_DIR=str(V1_DIR))

    def _segs(pattern, n, name):
        seen = {}
        for p in sorted(glob.glob('/kaggle/input/**/' + pattern, recursive=True)):
            seen.setdefault(os.path.basename(p), p)
        assert len(seen) == n, f'H8: {len(seen)} {name} segments, expected {n}'
        d = Path(f'/kaggle/temp/v1-segs-{name}'); d.mkdir(exist_ok=True)
        for b, p in seen.items():
            if not (d / b).exists():
                (d / b).symlink_to(p)
        return d
    SEGS = {'flash': _segs('flash_iq3xxs-seg*-of-06-*.gguf', 6, 'flash'),
            'glm53': _segs('glm53_iq3xxs-seg*-of-19-*.gguf', 19, 'glm53')}
    SEG_BYTES = {m: {p.name: os.path.getsize(os.path.realpath(p)) for p in sorted(d.glob('*.gguf'))} for m, d in SEGS.items()}
    GLM_FIRST = sorted(glob.glob(str(SEGS['glm53'] / '*.gguf')))[0]      # what v1_stage passes as --prefetch-after
    _gpus = subprocess.run(['nvidia-smi', '-L'], capture_output=True, text=True).stdout
    print(_gpus, flush=True)
    NODE = {'cpus': os.cpu_count(), 'temp_free_gib': round(shutil.disk_usage('/kaggle/temp').free / 2**30, 1),
            'ram_gib': round(os.sysconf('SC_PAGE_SIZE') * os.sysconf('SC_PHYS_PAGES') / 2**30, 1),
            'seg_gib': {m: round(sum(v.values()) / 2**30, 1) for m, v in SEG_BYTES.items()}}
    print('H8 node', json.dumps(NODE), flush=True)
    assert _gpus.count('GPU ') == 2, 'H8: expected 2 GPUs (T4 x2)'
    print('H8 checks OK: payload sha, binary sha + lib, 6 + 19 segments, 2 GPUs; setup', round(time.time() - T0), 's', flush=True)
except Exception as _e:
    print('H8 PROBE FAIL (setup):', repr(_e), flush=True)
    raise
# %% CELL probe_run
%%writefile /kaggle/temp/h8/probe_run.py
@@PROBE_RUN@@
# %% CELL runs
# N train texts (v19-H7 draw, first N), then the four runs; before each run try to drop the page cache (recorded)
try:
    _tr = pd.read_csv(os.path.join(DATA, 'train.csv'), dtype={'id': str})
    _idx = np.random.default_rng(SEED).choice(len(_tr), N_DRAW, replace=False)[:N_TEXTS]
    _q = _tr.iloc[_idx][['id', 'text']].copy()
    _q['text'] = _q.text.fillna('').astype(str)
    QUERY = TMP / 'h8_query.csv'
    _q.to_csv(QUERY, index=False)
    SAMPLE = {'n_texts': N_TEXTS, 'seed': SEED, 'ids_head': _q.id.head(5).tolist()}
    print('H8 sample', json.dumps(SAMPLE), flush=True)
    _guard = T0 + GUARD_H * 3600
    RUN_INFO = {}
    for _model, _mode in RUNS:
        _key = f'{_model}_{_mode}'
        _drop = subprocess.run('sync; echo 3 > /proc/sys/vm/drop_caches', shell=True, capture_output=True, text=True)
        _left = _guard - time.time()
        if _left < 300:
            RUN_INFO[_key] = {'skipped': f'guard: {_left:.0f} s left'}
            print('H8 RUN', _key, 'SKIPPED', RUN_INFO[_key], flush=True)
            continue
        _out = OUTD / _key; _work = TMP / f'work_{_key}'
        _cmd = [sys.executable, str(TMP / 'probe_run.py'), str(OUTD / f'{_key}_probe.json'),
                '--bin', str(V1_BIN), '--segs', str(SEGS[_model] / '*.gguf'), '--csv', str(QUERY), '--out', str(_out),
                '--tag', _model, '--work', str(_work), '--seq-batch', '8', '--state-dtype', 'auto',
                '--max-text-tokens', str(MDL['max_text_tokens']), '--prefix', MDL['prefix'], '--budget-s', f'{_left:.0f}']
        if MDL.get('user_template'):
            _cmd += ['--user-template', MDL['user_template']]
        if _mode == 'prefetch':                       # v1_stage: --prefetch, and for Flash --prefetch-after <GLM-5.3 first segment>
            _cmd.append('--prefetch')
            if _model == 'flash':
                _cmd += ['--prefetch-after', GLM_FIRST]
        _t = time.time()
        with open(OUTD / f'{_key}_pipeline.txt', 'w') as _log:
            _code = subprocess.call(_cmd, stdout=_log, stderr=subprocess.STDOUT, env=V1_ENV)
        RUN_INFO[_key] = {'code': _code, 'wall_s': time.time() - _t, 'started_h': (_t - T0) / 3600, 'budget_s': _left,
                          'drop_caches_rc': _drop.returncode, 'drop_caches_err': _drop.stderr.strip()[:200]}
        shutil.rmtree(_work, ignore_errors=True)
        print('H8 RUN', _key, json.dumps(RUN_INFO[_key]), flush=True)
        print(''.join(open(OUTD / f'{_key}_pipeline.txt').readlines()[-6:]), flush=True)
    print('H8 runs finished at', round((time.time() - T0) / 3600, 3), 'h', flush=True)
except Exception as _e:
    print('H8 PROBE FAIL (runs):', repr(_e), flush=True)
    raise
# %% CELL summary
# per run: total, tokenize, load / compute split, RAM; per model: bytes equal; the gate of design.md 3
def _run_summary(key):
    info = dict(RUN_INFO.get(key, {}))
    model = key.split('_')[0]
    pj, tj = OUTD / f'{key}_probe.json', OUTD / key / f'{model}_timing.json'
    if not pj.exists():
        return info
    P = json.loads(pj.read_text())
    runs = [c for c in P['calls'] if c['sub'] == 'run']
    tok_s = sum(c['dt'] for c in P['calls'] if c['sub'] == 'tokenize')
    load = [c.get('ready_s', float('nan')) for c in runs]
    S = np.array(P['gpu_samples']) if P['gpu_samples'] else np.zeros((0, 4))
    busy = []
    for c in runs:
        m = (S[:, 0] >= c['t0']) & (S[:, 0] <= c['t0'] + c['dt']) if len(S) else np.zeros(0, bool)
        if m.sum() >= 2:
            ts = np.unique(S[m, 0]); b = np.array([S[(S[:, 0] == t), 3].max() > 5 for t in ts])
            busy.append(float(b.mean() * c['dt']))
        else:
            busy.append(float('nan'))
    M = np.array(P.get('mem_samples') or [], dtype=np.float64).reshape(-1, 4)
    info.update(code_probe=P['code'], error=P['error'], tokenize_s=tok_s, n_seg_calls=len(runs), ready_seen=int(sum('ready_s' in c for c in runs)),
                seg_dt_s=[c['dt'] for c in runs], seg_load_s=load, seg_busy_s=busy,
                sum_load_s=float(np.nansum(load)), sum_dt_s=float(sum(c['dt'] for c in runs)), sum_busy_s=float(np.nansum(busy)),
                ram_used_max_gib=float(((M[:, 1] - M[:, 2]) / 2**20).max()) if len(M) else float('nan'),
                cached_max_gib=float((M[:, 3] / 2**20).max()) if len(M) else float('nan'), mem_samples=len(M))
    if tj.exists():
        T = json.loads(tj.read_text())
        info.update(n_texts=T['n_texts'], n_done=T.get('n_done'), n_rows=T['n_rows'], total_s=T['total_s'], state_dtype=T['state_dtype'],
                    seq_batch_reduced_to=T.get('seq_batch_reduced_to'), chunks=len(T['chunks']), prefetch_file_s=T.get('prefetch_s'))
        if T.get('prefetch_s'):
            info['prefetch_mb_s'] = {f: (SEG_BYTES[model].get(f, 0) / 1e6 / s if s else None)
                                     for f, s in T['prefetch_s'].items() if f in SEG_BYTES[model]}
    return info


def _bytes_equal(model):
    a, b = OUTD / f'{model}_none', OUTD / f'{model}_prefetch'
    fa, fb = a / f'{model}_scores.npz', b / f'{model}_scores.npz'
    if not (fa.exists() and fb.exists()):
        return {'missing': True, 'equal': False}
    A, B = np.load(fa, allow_pickle=True), np.load(fb, allow_pickle=True)
    out = {k: bool(A[k].shape == B[k].shape and np.array_equal(A[k], B[k])) for k in ('ids', 'offsets', 'tokens', 'scores', 'n_prefix')}
    if A['scores'].shape == B['scores'].shape:
        out['scores_max_abs'] = float(np.nanmax(np.abs(A['scores'].astype(np.float64) - B['scores'].astype(np.float64))))
    out['features_bytes_equal'] = (a / f'{model}_features.csv').read_bytes() == (b / f'{model}_features.csv').read_bytes()
    out['equal'] = all(out[k] for k in ('ids', 'offsets', 'tokens', 'scores', 'n_prefix', 'features_bytes_equal'))
    return out


try:
    R = {k: _run_summary(k) for k in (f'{m}_{p}' for m, p in RUNS)}
    EQ = {m: _bytes_equal(m) for m in ('flash', 'glm53')}
    have = all(R[k].get('code') == 0 and 'total_s' in R[k] for k in R)
    T_none = sum(R[f'{m}_none'].get('total_s', float('nan')) for m in ('flash', 'glm53'))
    T_pf = sum(R[f'{m}_prefetch'].get('total_s', float('nan')) for m in ('flash', 'glm53'))
    gain = (T_none - T_pf) / T_none if T_none == T_none and T_none > 0 else float('nan')
    ram = max(R['flash_prefetch'].get('ram_used_max_gib', float('nan')), R['glm53_prefetch'].get('ram_used_max_gib', float('nan')))
    GATE = {'a_bytes_equal': bool(EQ['flash']['equal'] and EQ['glm53']['equal']), 'b_time_gain': gain, 'b_ok': bool(gain >= 0.15),
            'c_ram_max_gib': ram, 'c_ok': bool(ram < 27.0), 'all_runs': bool(have), 'T_none_s': T_none, 'T_prefetch_s': T_pf}
    GATE['verdict'] = ('PASS' if GATE['a_bytes_equal'] and GATE['b_ok'] and GATE['c_ok'] else 'FAIL') if have else 'INCOMPLETE'
    SUMMARY = {'node': NODE, 'sample': SAMPLE, 'runs': R, 'bytes_equal': EQ, 'gate': GATE, 'kernel_h': (time.time() - T0) / 3600}
    (OUTD / 'summary.json').write_text(json.dumps(SUMMARY, indent=1))
    for k, v in R.items():
        print('H8 SUMMARY run', k, json.dumps({x: v.get(x) for x in ('code', 'n_texts', 'n_done', 'n_rows', 'total_s', 'tokenize_s', 'sum_load_s',
              'sum_dt_s', 'sum_busy_s', 'ram_used_max_gib', 'cached_max_gib', 'ready_seen', 'seq_batch_reduced_to', 'drop_caches_rc', 'skipped')}), flush=True)
    print('H8 SUMMARY bytes_equal', json.dumps(EQ), flush=True)
    print('H8 SUMMARY gate', json.dumps(GATE), flush=True)
    print('H8 SUMMARY kernel_h', round(SUMMARY['kernel_h'], 3), flush=True)
    print(f"== H8 PROBE DONE ({GATE['verdict']}) ==", flush=True)
except Exception as _e:
    print('H8 PROBE FAIL (summary):', repr(_e), flush=True)
    raise
