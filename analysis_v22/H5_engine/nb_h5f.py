# v22-H5 P0-1 notebook (one cell). make_h5f.py fills the placeholders (design.md 2장, 0670f03).
# GLM-5.3-Flash INT4 layer stream (rameshln/ntl-glm53-flash-int4-store, MIT, 3 instances) over train passages behind the
# GLM prefix (siddhantrajhans/name-that-llm-pipeline-code v1 glm_prefix_ids.txt, Apache-2.0), 512-token cut, the same token
# accounting as the V1 queue (sum(n + 1) <= 184,000). Reader = our flash_reader.py (sha256 pinned, embedded).
# Outputs /kaggle/working/h5f/{flash_int4_scores.npz, report.json, reader.log, notebook.log, summary.json}. No labels used.
import base64, glob, hashlib, json, os, resource, subprocess, sys, time
from pathlib import Path

T0 = time.time()
GUARD_S = @@GUARD_S@@
TOKEN_LIMIT = 184_000
MAX_TEXT_TOKENS = 512
TOKENIZER_SHA256 = "19e773648cb4e65de8660ea6365e10acca112d42a854923df93db4a6f333a82d"
IDS = json.loads(base64.b64decode('@@IDS_B64@@').decode())
N_EXPECT = @@N_EXPECT@@
READER = base64.b64decode('@@READER_B64@@')
READER_SHA = '@@READER_SHA@@'
ROOT_IN = Path(os.environ.get('NTL_KAGGLE_ROOT', '/kaggle'))
OUT = ROOT_IN / 'working/h5f'; OUT.mkdir(parents=True, exist_ok=True)
TMP = ROOT_IN / 'temp/h5f'; TMP.mkdir(parents=True, exist_ok=True)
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


summary = dict(n_ids=len(IDS))
try:
    import numpy as np, pandas as pd
    inp = ROOT_IN / 'input'
    data = next(r for r in (inp / 'competitions/name-that-llm', inp / 'name-that-llm') if (r / 'train.csv').is_file())
    tr = pd.read_csv(data / 'train.csv', dtype={'id': str}).set_index('id')
    assert len(IDS) == len(set(IDS)) and all(i in tr.index for i in IDS), 'H5F: ids'
    code = next(Path(p).parent for p in glob.glob(str(inp / '**/glm_prefix_ids.txt'), recursive=True))
    assert sha(code / 'glm_prefix_ids.txt') == '540e09876fc51cbb44c8a2812bb7f268b11eb5e00615b7ca48591b4c8ed67805', 'H5F: prefix sha'
    prefix = list(map(int, (code / 'glm_prefix_ids.txt').read_text().split()))
    assert len(prefix) == 29, 'H5F: prefix'
    shards = sorted(glob.glob(str(inp / '**/ntl-glm53-flash-int4-store/**/*.safetensors'), recursive=True))
    roots = sorted({os.path.dirname(p) for p in shards})
    cfgp = next(os.path.join(r, 'config.json') for r in roots if os.path.isfile(os.path.join(r, 'config.json')))
    tc = json.load(open(cfgp)); tc = tc.get('text_config', tc)
    layers = sorted(int(os.path.basename(p)[6:9]) for p in shards if os.path.basename(p).startswith('layer_'))
    summary.update(n_roots=len(roots), n_layers=len(layers), arch=tc.get('model_type'))
    say('roots', len(roots), roots, 'layers', len(layers), 'arch', tc.get('model_type'))
    assert layers == list(range(tc['num_hidden_layers'])) and sum(os.path.basename(p) == 'top.safetensors' for p in shards) == 1, 'H5F: store'
    if not os.environ.get('NTL_DRYRUN'):
        assert len(roots) == 3 and len(layers) == 45 and tc['hidden_size'] == 4096, 'H5F: not the 45-layer Flash store'
    tokp = next(os.path.join(r, 'tokenizer.json') for r in roots if os.path.isfile(os.path.join(r, 'tokenizer.json')))
    summary['tokenizer_sha_ok'] = sha(tokp) == TOKENIZER_SHA256
    assert summary['tokenizer_sha_ok'], 'H5F: Flash tokenizer differs from the GLM-5.3 tokenizer'
    say(subprocess.run('nvidia-smi --query-gpu=name,memory.total --format=csv,noheader; free -g | head -2; nproc',
                       shell=True, capture_output=True, text=True).stdout)
    from tokenizers import Tokenizer
    tk = Tokenizer.from_file(tokp)
    texts = [str(tr.text[i]) if isinstance(tr.text[i], str) else '' for i in IDS]
    enc = tk.encode_batch(texts, add_special_tokens=False)
    ans = [e.ids[:MAX_TEXT_TOKENS] for e in enc]
    pos = np.cumsum([len(a) + 1 for a in ans])
    n = int(np.count_nonzero(pos <= TOKEN_LIMIT))
    summary.update(n_rows=n, positions=int(pos[n - 1]), text_tokens=int(sum(len(a) for a in ans[:n])))
    say('rows', n, 'positions', int(pos[n - 1]), 'expected rows', N_EXPECT)
    assert n == N_EXPECT, 'H5F: token accounting differs from the server'
    assert all(len(a) > 0 for a in ans[:n]), 'H5F: empty passage'
    toks = np.concatenate([np.asarray(prefix + a, np.int64) for a in ans[:n]])
    offs = np.concatenate(([0], np.cumsum([len(prefix) + len(a) for a in ans[:n]])))
    np.savez(TMP / 'input.npz', tokens=toks, offsets=offs, plen=len(prefix), ids=np.array(IDS[:n]))
    rp = TMP / 'flash_reader.py'; rp.write_bytes(READER)
    assert sha(rp) == READER_SHA, 'H5F: reader sha'
    attempts = []
    for k, (res, bucket) in enumerate((('fp32', 4096), ('bf16', 2048))):
        left = GUARD_S - (time.time() - T0)
        if left < 600:
            say('no time for attempt', k); break
        rep = OUT / f'report_{k}.json'
        cmd = [sys.executable, '-u', str(rp), '--input', str(TMP / 'input.npz'), '--out', str(OUT / 'flash_int4_scores.npz'),
               '--report', str(rep), '--roots', *roots, '--res-dtype', res, '--bucket-tokens', str(bucket), '--deadline-s', str(int(left - 60))]
        if os.environ.get('NTL_FAKE_READER'):
            cmd[2] = os.environ['NTL_FAKE_READER']
        say('attempt', k, res, bucket, 'left', int(left))
        t1 = time.time()
        with open(OUT / f'reader_{k}.log', 'w') as lf:
            p = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, cwd=str(TMP))
            try:
                rc = p.wait(timeout=left)
            except subprocess.TimeoutExpired:
                p.kill(); rc = -9; say('GUARD: killed reader')
        wall = round(time.time() - t1, 1)
        tail = (OUT / f'reader_{k}.log').read_text().splitlines()
        oom = any('out of memory' in l.lower() for l in tail)
        r = json.loads(rep.read_text()) if rep.exists() else {}
        attempts.append(dict(k=k, res=res, bucket=bucket, rc=rc, wall_s=wall, oom=oom, report=r,
                             ru_maxrss_gib=round(resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 2**20, 2)))
        say('attempt', k, 'rc', rc, 'wall', wall, 's oom', oom); [say('  ' + l) for l in tail[-12:]]
        if rc == 0 or not oom:
            break
    summary['attempts'] = attempts
    ok = attempts and attempts[-1]['rc'] == 0 and (OUT / 'flash_int4_scores.npz').exists()
    if ok:
        z = np.load(OUT / 'flash_int4_scores.npz')
        summary.update(T_f=attempts[-1]['wall_s'], out_rows=len(z['offsets']) - 1, out_tokens=int(len(z['tokens'])),
                       mean_logp=float(z['scores'][:, 0].mean()))
    summary['wall_s'] = round(time.time() - T0, 1)
    json.dump(summary, open(OUT / 'summary.json', 'w'), indent=1, default=str)
    say('summary', json.dumps({k: v for k, v in summary.items() if k != 'attempts'}, default=str))
    if ok and summary['out_rows'] == n:
        say('== H5F P0-1 DONE', n, 'rows T_f', summary['T_f'])
    else:
        say('H5F P0-1 FAIL: attempts', [(a['rc'], a['oom']) for a in attempts])
except Exception as e:
    import traceback
    summary['error'] = repr(e)[:500]
    json.dump(summary, open(OUT / 'summary.json', 'w'), indent=1, default=str)
    say('H5F P0-1 FAIL', repr(e)); traceback.print_exc()
