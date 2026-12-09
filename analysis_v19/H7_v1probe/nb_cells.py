# v19-H7 probe notebook cells. make_v1probe.py splits this file on the '# %% CELL' lines into notebook cells and
# fills @@V1_PAYLOAD@@ / @@PAYLOAD_SHA@@ / @@BIN_SHA@@ / @@PROBE_RUN@@ from A' (kernel_Apack cell 30) and probe_run.py.
# %% CELL setup
# v19-H7: V1 --pack speed probe (ours). GLM-5.3 and GLM-5.3-Flash likelihood of N train texts with the V1 payload's
# run_pipeline.py, without --pack (seq-batch 8, A) and with --pack (A'), timed per ntl-segrun call.
import base64, glob, hashlib, io, json, os, shutil, subprocess, sys, tarfile, time
from pathlib import Path
import numpy as np
import pandas as pd

T0 = time.time()
N_TEXTS, SEED = 200, 0
GUARD_H = 1.90            # no new run starts after this many hours; each run's --budget-s ends here (quota <= 2.0h)
RUNS = [('glm53', 'nopack'), ('glm53', 'pack'), ('flash', 'nopack'), ('flash', 'pack')]
OUTD = Path('/kaggle/working/h7'); OUTD.mkdir(parents=True, exist_ok=True)
TMP = Path('/kaggle/temp/h7'); TMP.mkdir(parents=True, exist_ok=True)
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

    _cands = sorted(glob.glob('/kaggle/input/**/ntl-bin/ntl-segrun', recursive=True))
    _ok = [p for p in _cands if _sha(p) == "@@BIN_SHA@@" and Path(p).with_name('lib').joinpath('libcublasLt.so.13').exists()]
    assert _ok, f'H7: no ntl-segrun with the expected sha256 and a lib/ folder among {_cands}'
    V1_BIN = Path('/kaggle/temp/v1-bin'); V1_BIN.mkdir(exist_ok=True)
    shutil.copy(_ok[0], V1_BIN / 'ntl-segrun'); os.chmod(V1_BIN / 'ntl-segrun', 0o755)
    V1_ENV = dict(os.environ, LD_LIBRARY_PATH=str(Path(_ok[0]).with_name('lib')) + ':' + os.environ.get('LD_LIBRARY_PATH', ''),
                  H7_V1_DIR=str(V1_DIR))

    def _segs(pattern, n, name):
        seen = {}
        for p in sorted(glob.glob('/kaggle/input/**/' + pattern, recursive=True)):
            seen.setdefault(os.path.basename(p), p)
        assert len(seen) == n, f'H7: {len(seen)} {name} segments, expected {n}'
        d = Path(f'/kaggle/temp/v1-segs-{name}'); d.mkdir(exist_ok=True)
        for b, p in seen.items():
            if not (d / b).exists():
                (d / b).symlink_to(p)
        return d
    SEGS = {'flash': _segs('flash_iq3xxs-seg*-of-06-*.gguf', 6, 'flash'),
            'glm53': _segs('glm53_iq3xxs-seg*-of-19-*.gguf', 19, 'glm53')}
    _gpus = subprocess.run(['nvidia-smi', '-L'], capture_output=True, text=True).stdout
    print(_gpus, flush=True)
    print(subprocess.run(['nvidia-smi', '--query-gpu=index,name,memory.total', '--format=csv'], capture_output=True, text=True).stdout, flush=True)
    print('cpus', os.cpu_count(), '| disk /kaggle/temp free GiB', round(shutil.disk_usage('/kaggle/temp').free / 2**30, 1),
          '| RAM GiB', round(os.sysconf('SC_PAGE_SIZE') * os.sysconf('SC_PHYS_PAGES') / 2**30, 1), flush=True)
    assert _gpus.count('GPU ') == 2, 'H7: expected 2 GPUs (T4 x2)'
    print('H7 checks OK: payload sha, binary sha + lib, 6 + 19 segments, 2 GPUs; setup', round(time.time() - T0), 's', flush=True)
except Exception as _e:
    print('H7 PROBE FAIL (setup):', repr(_e), flush=True)
    raise
# %% CELL probe_run
%%writefile /kaggle/temp/h7/probe_run.py
@@PROBE_RUN@@
# %% CELL runs
# N random train texts (seed fixed), in the drawn order; then the four runs, GLM-5.3 pair first
try:
    _tr = pd.read_csv(os.path.join(DATA, 'train.csv'), dtype={'id': str})
    _idx = np.random.default_rng(SEED).choice(len(_tr), N_TEXTS, replace=False)
    _q = _tr.iloc[_idx][['id', 'text']].copy()
    _q['text'] = _q.text.fillna('').astype(str)
    QUERY = TMP / 'h7_query.csv'
    _q.to_csv(QUERY, index=False)
    _plan_rows = np.minimum(_q.text.str.len().to_numpy() * MDL['tok_per_char'] * 1.05, MDL['max_text_tokens']) + MDL['prefix_rows']
    SAMPLE = {'n_texts': N_TEXTS, 'seed': SEED, 'plan_rows': float(_plan_rows.sum()), 'plan_rows_per_text': float(_plan_rows.mean()),
              'ids_head': _q.id.head(5).tolist()}
    print('H7 sample', json.dumps(SAMPLE), flush=True)
    _guard = T0 + GUARD_H * 3600
    RUN_INFO = {}
    for _model, _mode in RUNS:
        _key = f'{_model}_{_mode}'
        _left = _guard - time.time()
        if _left < 300:
            RUN_INFO[_key] = {'skipped': f'guard: {_left:.0f} s left'}
            print('H7 RUN', _key, 'SKIPPED', RUN_INFO[_key], flush=True)
            continue
        _out = OUTD / _key; _work = TMP / f'work_{_key}'
        _cmd = [sys.executable, str(TMP / 'probe_run.py'), str(OUTD / f'{_key}_probe.json'),
                '--bin', str(V1_BIN), '--segs', str(SEGS[_model] / '*.gguf'), '--csv', str(QUERY), '--out', str(_out),
                '--tag', _model, '--work', str(_work), '--seq-batch', '8', '--state-dtype', 'auto',
                '--max-text-tokens', str(MDL['max_text_tokens']), '--prefix', MDL['prefix'], '--budget-s', f'{_left:.0f}']
        if MDL.get('user_template'):
            _cmd += ['--user-template', MDL['user_template']]
        if _mode == 'pack':
            _cmd.append('--pack')
        _t = time.time()
        with open(OUTD / f'{_key}_pipeline.txt', 'w') as _log:
            _code = subprocess.call(_cmd, stdout=_log, stderr=subprocess.STDOUT, env=V1_ENV)
        RUN_INFO[_key] = {'code': _code, 'wall_s': time.time() - _t, 'started_h': (_t - T0) / 3600, 'budget_s': _left}
        shutil.rmtree(_work, ignore_errors=True)
        print('H7 RUN', _key, json.dumps(RUN_INFO[_key]), flush=True)
        print(''.join(open(OUTD / f'{_key}_pipeline.txt').readlines()[-6:]), flush=True)
    print('H7 runs finished at', round((time.time() - T0) / 3600, 3), 'h', flush=True)
except Exception as _e:
    print('H7 PROBE FAIL (runs):', repr(_e), flush=True)
    raise
# %% CELL summary
# per run: fixed cost, seconds per row, GPU memory; per model: pack ratio; the two runs' likelihood difference
def _run_summary(key):
    info = dict(RUN_INFO.get(key, {}))
    pj, tj = OUTD / f'{key}_probe.json', OUTD / key / f'{key.split("_")[0]}_timing.json'
    if not pj.exists():
        return info
    P = json.loads(pj.read_text())
    calls = P['calls']
    runs = [c for c in calls if c['sub'] == 'run']
    tok_s = sum(c['dt'] for c in calls if c['sub'] == 'tokenize')
    load = [c.get('ready_s', float('nan')) for c in runs]
    comp = [c['dt'] - c.get('ready_s', float('nan')) for c in runs]
    S = np.array(P['gpu_samples']) if P['gpu_samples'] else np.zeros((0, 4))
    util_comp = []
    for c in runs:   # second estimate of compute: share of 1-s samples with any GPU busy (> 5 %) inside the call
        m = (S[:, 0] >= c['t0']) & (S[:, 0] <= c['t0'] + c['dt']) if len(S) else np.zeros(0, bool)
        if m.sum() >= 2:
            ts = np.unique(S[m, 0])
            busy = np.array([S[(S[:, 0] == t), 3].max() > 5 for t in ts])
            util_comp.append(float(busy.mean() * c['dt']))
        else:
            util_comp.append(float('nan'))
    info.update(code_probe=P['code'], error=P['error'], wall_probe_s=P['t1'] - P['t0'], tokenize_s=tok_s,
                n_seg_calls=len(runs), seg_load_s=load, seg_compute_s=comp, seg_dt_s=[c['dt'] for c in runs],
                seg_compute_util_s=util_comp, seg_seq_batch=[c['seq_batch'] for c in runs],
                gpu_max_mib={int(g): float(S[S[:, 1] == g, 2].max()) for g in np.unique(S[:, 1])} if len(S) else {},
                ready_seen=int(sum('ready_s' in c for c in runs)))
    if tj.exists():
        T = json.loads(tj.read_text())
        rows = T['n_rows']
        info.update(n_texts=T['n_texts'], n_done=T.get('n_done'), n_rows=rows, total_s=T['total_s'], state_dtype=T['state_dtype'],
                    seq_batch_reduced_to=T.get('seq_batch_reduced_to'), chunks=len(T['chunks']),
                    sum_load_s=float(np.nansum(load)), sum_compute_s=float(np.nansum(comp)),
                    row_s_util=float(np.nansum(util_comp) / rows), fixed_s_util=float(T['total_s'] - np.nansum(util_comp)),
                    total_row_s=float(T['total_s'] / rows), real_over_plan_rows=float(rows / SAMPLE['plan_rows']))
        # main split from "context ready"; if the binary never printed it for some call, the GPU-busy split instead
        info['split'] = 'ready' if info['ready_seen'] == len(runs) and len(runs) else 'util'
        _c = np.nansum(comp) if info['split'] == 'ready' else np.nansum(util_comp)
        info.update(fixed_s=float(T['total_s'] - _c), row_s=float(_c / rows))
    return info


def _div(a, b):
    return float(a / b) if b else float('nan')


def _ll_diff(model):
    a, b = OUTD / f'{model}_nopack' / f'{model}_scores.npz', OUTD / f'{model}_pack' / f'{model}_scores.npz'
    if not (a.exists() and b.exists()):
        return {'missing': True}
    A, B = np.load(a, allow_pickle=True), np.load(b, allow_pickle=True)   # ids are an object array (run_pipeline.py)
    out = {'ids_equal': bool((A['ids'] == B['ids']).all()), 'offsets_equal': bool((A['offsets'] == B['offsets']).all()),
           'tokens_equal': bool(A['tokens'].shape == B['tokens'].shape and (A['tokens'] == B['tokens']).all())}
    if not (out['ids_equal'] and out['offsets_equal']):
        return out
    off = A['offsets']; sa, sb = A['scores'], B['scores']
    out['finite_nopack'] = bool(np.isfinite(sa).all()); out['finite_pack'] = bool(np.isfinite(sb).all())
    out['n_texts'], out['n_tokens'] = len(off) - 1, int(off[-1])
    for col, name in ((0, 'lp'), (1, 'ent')):
        d = np.abs(sa[:, col].astype(np.float64) - sb[:, col].astype(np.float64))
        out[f'{name}_max_abs'] = float(np.nanmax(d))
        for thr in (1e-3, 1e-2, 0.1, 0.5):
            bad = d > thr
            out[f'{name}_tok_gt_{thr:g}'] = int(bad.sum())
            out[f'{name}_txt_gt_{thr:g}'] = int(sum(bad[off[i]:off[i + 1]].any() for i in range(len(off) - 1)))
    fa = pd.read_csv(OUTD / f'{model}_nopack' / f'{model}_features.csv', dtype={'id': str}).set_index('id')
    fb = pd.read_csv(OUTD / f'{model}_pack' / f'{model}_features.csv', dtype={'id': str}).set_index('id').loc[fa.index]
    for c in ('lp_mean', 'fdg', 'ent_mean'):
        out[f'feat_{c}_max_abs'] = float((fa[c] - fb[c]).abs().max())
        out[f'feat_{c}_n_gt_1e-3'] = int(((fa[c] - fb[c]).abs() > 1e-3).sum())
    return out


try:
    SUMMARY = {'sample': SAMPLE, 'runs': {k: _run_summary(k) for k in (f'{m}_{p}' for m, p in RUNS)}}
    R = SUMMARY['runs']
    SUMMARY['ratio'] = {}
    for m in ('glm53', 'flash'):
        a, b = R[f'{m}_nopack'], R[f'{m}_pack']
        if 'row_s' in a and 'row_s' in b:
            SUMMARY['ratio'][m] = {'row': _div(a['row_s'], b['row_s']), 'row_util': _div(a['row_s_util'], b['row_s_util']),
                                   'total': _div(a['total_s'], b['total_s'])}
    if all(f'{m}_{p}' in R and 'row_s' in R[f'{m}_{p}'] for m in ('glm53', 'flash') for p in ('nopack', 'pack')):
        SUMMARY['ratio']['combined_row'] = _div(R['flash_nopack']['row_s'] + R['glm53_nopack']['row_s'],
                                                R['flash_pack']['row_s'] + R['glm53_pack']['row_s'])
    SUMMARY['ll_diff'] = {m: _ll_diff(m) for m in ('glm53', 'flash')}
    SUMMARY['kernel_h'] = (time.time() - T0) / 3600
    (OUTD / 'summary.json').write_text(json.dumps(SUMMARY, indent=1))
    for k, v in R.items():
        print('H7 SUMMARY run', k, json.dumps({x: v.get(x) for x in ('code', 'n_texts', 'n_rows', 'total_s', 'tokenize_s', 'sum_load_s',
              'sum_compute_s', 'fixed_s', 'row_s', 'row_s_util', 'split', 'gpu_max_mib', 'ready_seen', 'seq_batch_reduced_to', 'skipped')}), flush=True)
    print('H7 SUMMARY ratio', json.dumps(SUMMARY['ratio']), flush=True)
    print('H7 SUMMARY ll_diff', json.dumps(SUMMARY['ll_diff']), flush=True)
    print('H7 SUMMARY kernel_h', round(SUMMARY['kernel_h'], 3), flush=True)
    assert R['glm53_nopack'].get('code') == 0 and R['glm53_pack'].get('code') == 0, 'GLM-5.3 pair incomplete'
    print('== H7 PROBE DONE ==', flush=True)
except Exception as _e:
    print('H7 PROBE FAIL (summary):', repr(_e), flush=True)
    raise
