# v22-H7 notebook (one cell). make_h7.py fills the placeholders (design.md 2장, ff81248).
# Qwen3.8-2.4T-A95B 2-bit g64 layer store (rameshln/ntl-qwen24t-q2-store, Apache-2.0, instances p1-p3 = layers 0-24) streamed
# layer-major over all train passages (Qwen tokenizer, text only, 512 cut), stop after layer 20, token-mean pooled residual at
# L06/L12/L18/L20. Reader = our qwen_reader.py (sha256 pinned, embedded). Labels are not read.
# Outputs /kaggle/working/h7/{pooled.npz, report_*.json, reader_*.log, notebook.log, summary.json}.
import base64, glob, hashlib, json, os, resource, subprocess, sys, time
from pathlib import Path

T0 = time.time()
GUARD_S = @@GUARD_S@@
READER_DEADLINE_S = @@READER_DEADLINE_S@@
UPTO = 20
POOL = "6,12,18,20"
MAX_TEXT_TOKENS = 512
TOKENIZER_SHA256 = "0997f410c57a1f4e53b09e4be8f4a172d90edd9564368fb0847030937229b9f3"
CONFIG_SHA256 = "b7396b749964c6afb5387c58e6425db8628e85f8ae66739d284eb1c8f42c4d4e"
N_EXPECT = @@N_EXPECT@@
TOK_EXPECT = @@TOK_EXPECT@@
READER = base64.b64decode('@@READER_B64@@')
READER_SHA = '@@READER_SHA@@'
DRY = bool(os.environ.get('NTL_DRYRUN'))
ROOT_IN = Path(os.environ.get('NTL_KAGGLE_ROOT', '/kaggle'))
OUT = ROOT_IN / 'working/h7'; OUT.mkdir(parents=True, exist_ok=True)
TMP = ROOT_IN / 'temp/h7'; TMP.mkdir(parents=True, exist_ok=True)
LOG = open(OUT / 'notebook.log', 'a')


def say(*a):
    s = f'[{time.time() - T0:7.0f}s] ' + ' '.join(str(x) for x in a)
    print(s, flush=True); LOG.write(s + '\n'); LOG.flush()


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


summary = dict()
try:
    import numpy as np, pandas as pd
    inp = ROOT_IN / 'input'
    data = next(r for r in (inp / 'competitions/name-that-llm', inp / 'name-that-llm') if (r / 'train.csv').is_file())
    tr = pd.read_csv(data / 'train.csv', dtype={'id': str}, usecols=['id', 'text'])
    ids = tr.id.tolist()
    assert len(ids) == len(set(ids)), 'H7: ids'
    shards = sorted(glob.glob(str(inp / '**/ntl-qwen24t-q2-store/**/*.safetensors'), recursive=True))
    roots = sorted({os.path.dirname(p) for p in shards})
    cfgp = next(os.path.join(r, 'config.json') for r in roots if os.path.isfile(os.path.join(r, 'config.json')))
    tc = json.load(open(cfgp)); tc = tc.get('text_config', tc)
    names = {os.path.basename(p) for p in shards}
    have = [i for i in range(UPTO + 1) if f'dense_{i:03d}.safetensors' in names and f'layer_{i:03d}.safetensors' in names]
    summary.update(n_roots=len(roots), roots=roots, layers_present=len(have), arch=tc.get('model_type'))
    say('roots', len(roots), roots, 'layers 0..20 present', len(have), 'arch', tc.get('model_type'))
    assert have == list(range(UPTO + 1)) and 'top.safetensors' in names, 'H7: store layers 0..20 / top'
    if not DRY:
        summary['config_sha_ok'] = sha(cfgp) == CONFIG_SHA256
        assert summary['config_sha_ok'] and len(roots) == 3 and tc['hidden_size'] == 8192 and tc['num_hidden_layers'] == 92, 'H7: not the Qwen3.8-2.4T store'
    tokp = next(os.path.join(r, 'tokenizer.json') for r in roots if os.path.isfile(os.path.join(r, 'tokenizer.json')))
    summary['tokenizer_sha_ok'] = sha(tokp) == TOKENIZER_SHA256
    assert summary['tokenizer_sha_ok'], 'H7: tokenizer sha'
    say(subprocess.run('nvidia-smi --query-gpu=name,memory.total --format=csv,noheader; free -g | head -2; nproc; df -h /kaggle/working | tail -1',
                       shell=True, capture_output=True, text=True).stdout)
    from tokenizers import Tokenizer
    tk = Tokenizer.from_file(tokp)
    texts = [t if isinstance(t, str) else '' for t in tr.text]
    ans = [e.ids[:MAX_TEXT_TOKENS] for e in tk.encode_batch(texts, add_special_tokens=False)]
    n_tok = int(sum(len(a) for a in ans))
    summary.update(n_rows=len(ans), text_tokens=n_tok)
    say('rows', len(ans), 'tokens', n_tok, 'expected', N_EXPECT, TOK_EXPECT)
    assert len(ans) == N_EXPECT and n_tok == TOK_EXPECT, 'H7: token accounting differs from the server'
    assert all(len(a) > 0 for a in ans), 'H7: empty passage'
    if DRY and os.environ.get('NTL_MAX_ROWS'):
        k = int(os.environ['NTL_MAX_ROWS']); ans = ans[:k]; ids = ids[:k]
    toks = np.concatenate([np.asarray(a, np.int64) for a in ans])
    offs = np.concatenate(([0], np.cumsum([len(a) for a in ans])))
    np.savez(TMP / 'input.npz', tokens=toks, offsets=offs, ids=np.array(ids))
    rp = TMP / 'qwen_reader.py'; rp.write_bytes(READER)
    assert sha(rp) == READER_SHA, 'H7: reader sha'
    attempts = []
    for k, (sub, attn, odt, pin) in enumerate(((200_000, 4096, 'fp16', 1), (70_000, 2048, 'fp32', 0))):
        left = GUARD_S - (time.time() - T0)
        if left < 600:
            say('no time for attempt', k); break
        rep = OUT / f'report_{k}.json'
        cmd = [sys.executable, '-u', str(rp), '--input', str(TMP / 'input.npz'), '--out', str(OUT / 'pooled.npz'), '--report', str(rep),
               '--roots', *roots, '--upto', str(UPTO), '--pool', POOL, '--sub-tok', str(sub), '--attn-tok', str(attn),
               '--deadline-s', str(int(min(READER_DEADLINE_S, left - 180))), '--out-dtype', odt, '--pin', str(pin)]
        if DRY:
            cmd += ['--cpu-devices', '2', '--n-buf', '1']
        say('attempt', k, 'sub_tok', sub, 'attn_tok', attn, 'out', odt, 'pin', pin, 'left', int(left))
        t1 = time.time()
        with open(OUT / f'reader_{k}.log', 'w') as lf:
            p = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, cwd=str(TMP))
            try:
                rc = p.wait(timeout=left - 60)
            except subprocess.TimeoutExpired:
                p.kill(); rc = -9; say('GUARD: killed reader')
        wall = round(time.time() - t1, 1)
        tail = (OUT / f'reader_{k}.log').read_text().splitlines()
        oom = any('out of memory' in l.lower() for l in tail)
        r = json.loads(rep.read_text()) if rep.exists() else {}
        attempts.append(dict(k=k, sub_tok=sub, attn_tok=attn, out_dtype=odt, pin=pin, rc=rc, wall_s=wall, oom=oom, report={kk: v for kk, v in r.items() if kk != 'layers'},
                             ru_maxrss_gib=round(resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 2**20, 2)))
        say('attempt', k, 'rc', rc, 'wall', wall, 's oom', oom); [say('  ' + l[:400]) for l in tail[-14:]]
        if rc == 0:
            break                                   # attempt 1 (smaller slices, fp32 accumulation, no pinning) after any failure
    summary['attempts'] = attempts
    ok = bool(attempts) and attempts[-1]['rc'] == 0 and (OUT / 'pooled.npz').exists()
    if ok:
        z = np.load(OUT / 'pooled.npz')
        summary.update(T_pass=attempts[-1]['report'].get('T_pass'), wall_reader=attempts[-1]['wall_s'], out_rows=len(z['ids']),
                       pooled_layers=[k for k in z.files if k.startswith('L')],
                       pooled_finite=bool(all(np.isfinite(z[k].astype(np.float32)).all() for k in z.files if k.startswith('L'))))
    summary['wall_s'] = round(time.time() - T0, 1)
    json.dump(summary, open(OUT / 'summary.json', 'w'), indent=1, default=str)
    say('summary', json.dumps({k: v for k, v in summary.items() if k != 'attempts'}, default=str))
    if ok and summary['out_rows'] == len(ids):
        say('== H7 DONE', summary['out_rows'], 'rows T_pass', summary['T_pass'], 'layers', summary['pooled_layers'])
    else:
        say('H7 FAIL: attempts', [(a['rc'], a['oom']) for a in attempts])
except Exception as e:
    import traceback
    summary['error'] = repr(e)[:500]
    json.dump(summary, open(OUT / 'summary.json', 'w'), indent=1, default=str)
    say('H7 FAIL', repr(e)); traceback.print_exc()
