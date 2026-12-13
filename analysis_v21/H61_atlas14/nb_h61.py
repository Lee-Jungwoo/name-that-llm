# v21-H61 P0 notebook: siddhantrajhans ATLAS 14B (atl14_stage1, Apache-2.0) Gemini source 5..8 scores of train rows
# (Cq top-2 Gemini, low confidence first) + the author's 16-row gate (Gemini 4 · GPT 5 · Claude 5 sources).
# The author's atlas_member2.py runs unchanged (sha pinned), args = run_cell.py ATLAS2_ARGS '--emb_cpu --bs 8 --lchunk 16'.
import base64, glob, hashlib, json, os, subprocess, sys, time
import numpy as np, pandas as pd
T0 = time.time()
OUT = '/kaggle/working/h61'; TMP = '/kaggle/temp/h61'
os.makedirs(OUT, exist_ok=True); os.makedirs(TMP, exist_ok=True)
LOG = open(OUT + '/notebook.log', 'a')
SUM = {}


def P(*a):
    s = '[%7.0fs] ' % (time.time() - T0) + ' '.join(str(x) for x in a)
    print(s, flush=True); LOG.write(s + '\n'); LOG.flush()


def done(msg):
    SUM['wall_s'] = round(time.time() - T0, 1)
    json.dump(SUM, open(OUT + '/summary.json', 'w'), indent=1, default=str)
    P(msg)


GUARD_S = @@GUARD_S@@          # notebook hard stop (kill the scorer), s from T0
SHA = json.loads('@@SHA_JSON@@')
IDS = json.loads(base64.b64decode('@@IDS_B64@@').decode())
EXPECT_CFG = dict(hidden_size=5120, num_hidden_layers=40, num_key_value_heads=8, tie_word_embeddings=False)
NGPU_MIN = 2
GATE_TOL, GATE_TOL_AUTHOR = 0.01, 0.05   # centred max|Δ| (design.md 4)
SRC = {'gemini': [5, 6, 7, 8], 'gpt': [11, 12, 13, 14, 15], 'claude': [0, 1, 2, 3, 4]}
ARGS = '--emb_cpu --bs 8 --lchunk 16'.split()
try:
    def one(pat):
        g = sorted(glob.glob('/kaggle/input/**/' + pat, recursive=True))
        assert g, 'missing ' + pat
        return g[0]

    def sha(p):
        h = hashlib.sha256()
        with open(p, 'rb') as f:
            for b in iter(lambda: f.read(1 << 22), b''):
                h.update(b)
        return h.hexdigest()
    SCRIPT, STATE, REF = one('atlas_member2.py'), one('atl14_stage1.safetensors'), one('atl_ref16_14g.npz')
    TRAIN = one('name-that-llm/train.csv')
    for k, p in (('atlas_member2.py', SCRIPT), ('atl14_stage1.safetensors', STATE), ('atl_ref16_14g.npz', REF)):
        h = sha(p); assert h == SHA[k], (k, h); P('sha ok', k, h[:12], p)
    cands = [os.path.dirname(c) for c in glob.glob('/kaggle/input/**/config.json', recursive=True) if '/qwen-3/' in c.lower() and '/14b-base/' in c.lower()]
    assert len(cands) == 1, cands
    BASE = cands[0]
    cfg = json.load(open(BASE + '/config.json'))
    assert all(cfg.get(k) == v for k, v in EXPECT_CFG.items()), {k: cfg.get(k) for k in EXPECT_CFG}
    nst = len(glob.glob(BASE + '/*.safetensors')); P('base', BASE, 'safetensors', nst, {k: cfg.get(k) for k in EXPECT_CFG})
    import torch, transformers
    SUM['versions'] = dict(torch=torch.__version__, transformers=transformers.__version__, python=sys.version.split()[0])
    ng = torch.cuda.device_count(); SUM['gpus'] = [torch.cuda.get_device_name(i) for i in range(ng)]
    P('versions', SUM['versions'], 'gpus', SUM['gpus'])
    assert ng >= NGPU_MIN, 'need 2 GPUs'
    P(subprocess.run('free -g; df -h /kaggle/working /kaggle/temp | tail -2', shell=True, capture_output=True, text=True).stdout)
    tr = pd.read_csv(TRAIN, usecols=['id', 'text'], dtype={'id': str})
    ix = pd.Index(tr['id'])
    pr, pg = ix.get_indexer(IDS['ref']), ix.get_indexer(IDS['gem'])
    assert (pr >= 0).all() and (pg >= 0).all() and len(pr) == 16, 'ids missing'
    ref = np.load(REF, allow_pickle=True)
    assert [str(x) for x in ref['ids']] == IDS['ref']
    CSV = TMP + '/rows.csv'
    pd.concat([tr.iloc[pr], tr.iloc[pg]])[['id', 'text']].to_csv(CSV, index=False)
    np.save(TMP + '/rows_ref.npy', np.arange(16)); np.save(TMP + '/rows_gem.npy', 16 + np.arange(len(pg)))
    SUM.update(n_ref=len(pr), n_gem=len(pg))
    OUTS = {'ref_gemini': OUT + '/ref_gemini.npy', 'ref_gpt': OUT + '/ref_gpt.npy', 'ref_claude': OUT + '/ref_claude.npy', 'gem': OUT + '/gem.npy'}
    JOBS = [('ref', 'gemini', OUTS['ref_gemini']), ('ref', 'gpt', OUTS['ref_gpt']), ('ref', 'claude', OUTS['ref_claude']), ('gem', 'gemini', OUTS['gem'])]
    SCRIPT_RUN, STATE_RUN = SCRIPT, STATE
    budget = int(GUARD_S - (time.time() - T0) - 240)
    cmd = [sys.executable, '-u', SCRIPT_RUN, CSV, BASE, STATE_RUN, '--budget', str(budget)] + ARGS
    for r, f, o in JOBS:
        cmd += ['--job', f'{TMP}/rows_{r}.npy:' + ','.join(map(str, SRC[f])) + ':' + o]
    P('run', ' '.join(cmd))
    alog = open(OUT + '/atlas.log', 'w')
    env = dict(os.environ, PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True', TOKENIZERS_PARALLELISM='false')
    proc = subprocess.Popen(cmd, stdout=alog, stderr=subprocess.STDOUT, env=env)
    cen = lambda X: X - X.mean(1, keepdims=True)
    gate = None; killed = None
    while proc.poll() is None:
        time.sleep(15)
        if gate is None:
            try:
                V = {f: np.load(OUTS['ref_' + f]) for f in SRC}
            except Exception:
                V = None
            if V is not None and all(np.isfinite(v).all() for v in V.values()):
                gate = {f: dict(raw=float(np.abs(V[f] - ref[f]).max()), centred=float(np.abs(cen(V[f]) - cen(ref[f])).max())) for f in SRC}
                load_ok = gate['gpt']['centred'] < GATE_TOL and gate['claude']['centred'] < GATE_TOL
                g = gate['gemini']['centred']
                gate['verdict'] = 'PASS' if load_ok and g < GATE_TOL else ('AUTHOR_TOL' if load_ok and g < GATE_TOL_AUTHOR else 'FAIL')
                SUM['gate'] = gate; P('GATE', gate['verdict'], json.dumps({f: gate[f] for f in SRC}))
                if gate['verdict'] == 'FAIL':
                    proc.kill(); killed = 'gate'
        if time.time() - T0 > GUARD_S and proc.poll() is None:
            proc.kill(); killed = 'guard'
    rc = proc.wait(); alog.close()
    tail = open(OUT + '/atlas.log').read().splitlines()
    SUM.update(rc=rc, killed=killed, atlas_tail=tail[-12:])
    for k, o in OUTS.items():
        try:
            v = np.load(o); SUM['scored_' + k] = [int(np.isfinite(v[:, 0]).sum()), len(v)]
        except Exception as e:
            SUM['scored_' + k] = repr(e)
    for l in tail[-12:]:
        P('  ' + l)
    if killed == 'gate' or gate is None or gate['verdict'] == 'FAIL':
        done('H61 P0 FAIL gate %s rc %s' % (None if gate is None else gate.get('verdict'), rc))
    elif rc != 0 and killed != 'guard':
        done('H61 P0 FAIL scorer rc %s' % rc)
    else:
        done('== H61 P0 DONE gate %s rc %s gem %s' % (gate['verdict'], rc, SUM['scored_gem']))
except Exception as e:
    import traceback
    SUM['error'] = repr(e); P(traceback.format_exc())
    done('H61 P0 FAIL %r' % (e,))
