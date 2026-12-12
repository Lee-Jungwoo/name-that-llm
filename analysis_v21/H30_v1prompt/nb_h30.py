# v21-H30 P0 notebook cells. make_h30.py splits this file on '# %% CELL' lines and fills @@...@@ from Av734p20 (A, V46 copy)
# cell 31 (V1 payload + ntl-segrun pins) and the 300 texts / prompts (design 179ddba).
# %% CELL setup
# v21-H30 (ours): GLM-5.3-Flash likelihood features of 300 train texts (the top of the v21-H2 GLM-mass order) under three
# user turns in ONE run_pipeline call (same node, same segment loads): (1) A's own user turn (ll_model user_template),
# (2) the reconstructed prompt of the text's prompt_id + A's user turn, (3) a shuffled prompt (another prompt_id) + A's turn.
# A's V1 call otherwise (payload run_pipeline.py, ll_model prefix, 160 tokens, --seq-batch 8, no --pack, state auto).
import base64, glob, hashlib, io, json, os, shutil, subprocess, sys, tarfile, time
from pathlib import Path
import numpy as np
import pandas as pd

T0 = time.time()
GUARD_H = @@GUARD_H@@           # quota cap: run_pipeline --budget-s ends here (shrinks to the first texts, never below SHRINK_MIN)
SHRINK_MIN = 450                # 150 texts x 3 arms
ITEMS = json.loads(base64.b64decode('@@ITEMS_B64@@').decode())   # [{id, pid, p2, p3}] in priority order
ARMS = ('a1', 'a2', 'a3')
OUTD = Path('/kaggle/working/h30'); OUTD.mkdir(parents=True, exist_ok=True)
TMP = Path('/kaggle/temp/h30'); TMP.mkdir(parents=True, exist_ok=True)
DATA = next(r for r in ('/kaggle/input/competitions/name-that-llm', '/kaggle/input/name-that-llm')
            if (Path(r) / 'train.csv').is_file())


def _sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


try:
    assert len(ITEMS) == 300 and len({x['id'] for x in ITEMS}) == 300
    assert all(x['p3'] != x['p2'] for x in ITEMS)
    V1_PAYLOAD = "@@V1_PAYLOAD@@"
    _raw = base64.b64decode(V1_PAYLOAD)
    assert hashlib.sha256(_raw).hexdigest() == "@@PAYLOAD_SHA@@"
    V1_DIR = Path('/kaggle/temp/v1'); V1_DIR.mkdir(parents=True, exist_ok=True)
    tarfile.open(fileobj=io.BytesIO(_raw), mode='r:gz').extractall(V1_DIR)
    MDL = json.loads((V1_DIR / 'll_model.json').read_text())
    assert MDL['format'] == 'ntl-v1-ll-model-1' and MDL['max_text_tokens'] == 160
    assert '{user}' in MDL['prefix'] and MDL['user_template'] == "@@USER_TEMPLATE@@"
    # the one change (ours): per-text user turns from a JSON list when NTL_H30_USERS is set; tokens are still put
    # together and checked (first 3 texts against a whole-prefix tokenization) by A's own code
    _rp = V1_DIR / 'run_pipeline.py'; _s = _rp.read_text()
    _old = "    users = [a.user_template.format(n_words=len(t.split())) for t in texts]\n"
    _new = (_old + "    if os.environ.get('NTL_H30_USERS'):   # ours (v21-H30): per-text user turns, same order as the csv\n"
            "        users = json.load(open(os.environ['NTL_H30_USERS']))\n"
            "        assert len(users) == len(texts), (len(users), len(texts))\n")
    assert _s.count(_old) == 1, 'H30: run_pipeline users line not as expected'
    _rp.write_text(_s.replace(_old, _new)); print('H30 PATCH: run_pipeline takes per-text user turns from NTL_H30_USERS', flush=True)
    sys.path.insert(0, str(V1_DIR)); import run_pipeline as RP

    _cands = sorted(glob.glob('/kaggle/input/**/ntl-bin/ntl-segrun', recursive=True))
    _ok = [p for p in _cands if _sha(p) == "@@BIN_SHA@@" and Path(p).with_name('lib').joinpath('libcublasLt.so.13').exists()]
    assert _ok, f'H30: no ntl-segrun with the expected sha256 and a lib/ folder among {_cands}'
    V1_BIN = Path('/kaggle/temp/v1-bin'); V1_BIN.mkdir(exist_ok=True)
    shutil.copy(_ok[0], V1_BIN / 'ntl-segrun'); os.chmod(V1_BIN / 'ntl-segrun', 0o755)
    V1_ENV = dict(os.environ, LD_LIBRARY_PATH=str(Path(_ok[0]).with_name('lib')) + ':' + os.environ.get('LD_LIBRARY_PATH', ''))

    seen = {}
    for p in sorted(glob.glob('/kaggle/input/**/flash_iq3xxs-seg*-of-06-*.gguf', recursive=True)):
        seen.setdefault(os.path.basename(p), p)
    assert len(seen) == 6, f'H30: {len(seen)} Flash segments, expected 6'
    SEGS = Path('/kaggle/temp/v1-segs-flash'); SEGS.mkdir(exist_ok=True)
    for b, p in seen.items():
        if not (SEGS / b).exists():
            (SEGS / b).symlink_to(p)
    _segs = sorted(SEGS.glob('*.gguf'), key=lambda p: RP.seg_index(str(p))[0])
    KEYS = [(p.name, RP.gguf_kv_u32(str(p), 'ntl.layer_start'), RP.gguf_kv_u32(str(p), 'ntl.layer_end')) for p in _segs]
    _r = [(k[1], k[2]) for k in KEYS]
    assert _r[0][0] == 0 and all(a[1] == b[0] for a, b in zip(_r, _r[1:])), _r
    _gpus = subprocess.run(['nvidia-smi', '-L'], capture_output=True, text=True).stdout
    print(_gpus, 'cpus', os.cpu_count(), '| /kaggle/temp free GiB', round(shutil.disk_usage('/kaggle/temp').free / 2**30, 1), flush=True)
    assert _gpus.count('GPU ') == 2, 'H30: expected 2 GPUs (T4 x2), as in the scoring run'
    print(f'H30 inputs OK: payload sha, binary sha + lib, Flash layers {_r}; {round(time.time() - T0)} s', flush=True)
except Exception as _e:
    print('H30 P0 FAIL (setup):', repr(_e), flush=True)
    raise
# %% CELL run
# 900 lines: text 1 arms 1-3, text 2 arms 1-3, ... (a shrink keeps whole triples of the first texts)
try:
    _tr = pd.read_csv(os.path.join(DATA, 'train.csv'), dtype={'id': str}).set_index('id')
    _ids = [x['id'] for x in ITEMS]
    assert _tr.loc[_ids, 'prompt_id'].tolist() == [x['pid'] for x in ITEMS], 'H30: prompt_id mismatch'
    _txt = _tr.loc[_ids, 'text'].fillna('').astype(str).tolist()
    _q = pd.DataFrame({'id': [f'{i}|{a}' for i in _ids for a in ARMS], 'text': [t for t in _txt for _ in ARMS]})
    QUERY = TMP / 'h30_query.csv'
    _q.to_csv(QUERY, index=False)
    _back = pd.read_csv(QUERY)['text'].astype(str).tolist()   # exactly the texts run_pipeline will read
    USERS = []
    for k, x in enumerate(ITEMS):
        tail = MDL['user_template'].format(n_words=len(_back[3 * k].split()))   # arm 1 = A's own user turn
        assert _back[3 * k] == _back[3 * k + 1] == _back[3 * k + 2]
        USERS += [tail, x['p2'] + ' ' + tail, x['p3'] + ' ' + tail]
    UJ = TMP / 'h30_users.json'; UJ.write_text(json.dumps(USERS))
    (OUTD / 'users_head.json').write_text(json.dumps(USERS[:6], indent=1))
    _left = T0 + GUARD_H * 3600 - time.time()
    _cmd = [sys.executable, str(V1_DIR / 'run_pipeline.py'), '--bin', str(V1_BIN), '--segs', str(SEGS / '*.gguf'),
            '--csv', str(QUERY), '--out', str(OUTD), '--tag', 'flash', '--work', str(TMP / 'state'), '--seq-batch', '8',
            '--state-dtype', 'auto', '--max-text-tokens', str(MDL['max_text_tokens']), '--prefix', MDL['prefix'],
            '--user-template', MDL['user_template'], '--budget-s', f'{_left:.0f}', '--shrink-min', str(SHRINK_MIN)]
    print('H30 RUN budget_s', round(_left), '| cmd', ' '.join(_cmd[1:2] + _cmd[3:]), flush=True)
    _t = time.time()
    with open(OUTD / 'flash_pipeline.txt', 'w') as _log:
        CODE = subprocess.call(_cmd, stdout=_log, stderr=subprocess.STDOUT, env=dict(V1_ENV, NTL_H30_USERS=str(UJ)))
    RUN = {'code': CODE, 'wall_s': time.time() - _t, 'budget_s': _left, 'kernel_h': (time.time() - T0) / 3600}
    shutil.rmtree(TMP / 'state', ignore_errors=True)
    print('H30 RUN', json.dumps(RUN), flush=True)
    print(''.join(open(OUTD / 'flash_pipeline.txt').readlines()[-14:]), flush=True)
    assert CODE == 0, f'run_pipeline exit {CODE} (3 = not even {SHRINK_MIN} lines fit the guard)'
except Exception as _e:
    print('H30 P0 FAIL (run):', repr(_e), flush=True)
    raise
# %% CELL check
try:
    PUB_COLS = ['id', 'n_tok', 'lp_mean', 'lp_std', 'lp_q05', 'lp_q10', 'lp_q25', 'lp_q50', 'lp_q75', 'lp_q90', 'lp_min',
                'ent_mean', 'ent_std', 'fdg', 'surprise_mean', 'z_mean', 'logrank_mean', 'top1', 'top5', 'top20', 'rank_ge100',
                'lp_mean_first', 'lp_mean_second', 'bpc', 'tok_per_char']
    _f = pd.read_csv(OUTD / 'flash_features.csv', dtype={'id': str})
    _z = np.load(OUTD / 'flash_scores.npz', allow_pickle=True)
    _T = json.loads((OUTD / 'flash_timing.json').read_text())
    _n = len(_f); _qid = _q.id.tolist()
    _np = pd.Series(_z['n_prefix'], index=_z['ids'].astype(str))
    _arm = _np.index.str.split('|').str[1]
    _off = _z['offsets']; _ntok = pd.Series(np.diff(_off), index=_np.index)
    _tok = [_z['tokens'][_off[i]:_off[i + 1]] for i in range(len(_off) - 1)]
    _same_text_tok = all(np.array_equal(_tok[3 * k], _tok[3 * k + 1]) and np.array_equal(_tok[3 * k], _tok[3 * k + 2])
                         for k in range(_n // 3))
    CHECK = {'lines': _n, 'complete_triples': _n // 3, 'cols_equal': _f.columns.tolist() == PUB_COLS,
             'prefix_of_ids': _f.id.tolist() == _qid[:_n], 'finite': bool(np.isfinite(_f.drop(columns='id').to_numpy(np.float64)).all()),
             'npz_ids_equal': _z['ids'].astype(str).tolist() == _f.id.tolist(), 'npz_finite': bool(np.isfinite(_z['scores']).all()),
             'text_tokens_same_across_arms': bool(_same_text_tok),
             'n_prefix_mean': {a: float(_np[_arm == a].mean()) for a in ARMS},
             'n_text_tok_mean': {a: float(_ntok[_arm == a].mean()) for a in ARMS},
             'n_rows': _T['n_rows'], 'pack': _T.get('pack'), 'seq_batch_reduced_to': _T.get('seq_batch_reduced_to'),
             'state_dtype': _T['state_dtype'], 'chunks': len(_T['chunks']), 'shrinks': _T.get('shrinks'), 'total_s': _T['total_s'],
             'seg_seconds': _T['chunks'][0]['seg_seconds'] if _T['chunks'] else []}
    _pl = open(OUTD / 'flash_pipeline.txt').read()
    CHECK['user_prefix_line'] = [l for l in _pl.splitlines() if 'user-turn prefix' in l][:2]
    SUMMARY = {'run': RUN, 'check': CHECK, 'keys': KEYS, 'kernel_h': (time.time() - T0) / 3600}
    (OUTD / 'summary.json').write_text(json.dumps(SUMMARY, indent=1))
    print('H30 SUMMARY', json.dumps(SUMMARY), flush=True)
    assert _n >= SHRINK_MIN and CHECK['cols_equal'] and CHECK['prefix_of_ids'] and CHECK['finite']
    assert CHECK['npz_ids_equal'] and CHECK['npz_finite'] and not CHECK['pack'] and CHECK['text_tokens_same_across_arms']
    assert CHECK['seq_batch_reduced_to'] is None, 'seq-batch was reduced: not the call the test makes'
    assert CHECK['n_prefix_mean']['a2'] > CHECK['n_prefix_mean']['a1'], 'prompt arm has no longer prefix'
    print(f'== H30 P0 DONE ({_n // 3} texts x 3 arms) ==', flush=True)
except Exception as _e:
    print('H30 P0 FAIL (check):', repr(_e), flush=True)
    raise
