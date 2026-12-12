# v21-H35 P0 notebook (one cell). make_h35.py fills the placeholders and writes kernel_p0/ntl-v21-h35-p0.ipynb (design.md).
# Reads train passages (ids in priority order: A_w top-3 holds kimi-k3, closest first; then the remaining true kimi-k3 rows)
# with siddhantrajhans' layer-streamed Kimi-K3 INT3 reader (kimi_stage.py, Apache-2.0, sha256 checked) over
# andy2709/kimi-k3-int3-t4 (8 instances, Kimi K3 License), behind kimi_prefix.txt, max 512 tokens, pooled layer 69.
# Outputs: /kaggle/working/h35/{out.tsv, pooled.npz, kimi_stage.log, summary.json}. No labels are used in the kernel.
import base64, glob, hashlib, json, os, shutil, subprocess, sys, time
from pathlib import Path

T0 = time.time()
GUARD_S = @@GUARD_S@@          # kill kimi_stage after this many seconds (GPU approval 1.5h incl. setup)
BUDGET_S = @@BUDGET_S@@        # kimi_stage --budget (starts a pass only if 1.1 x pass time is left)
CAP_TOK = 140000 - 2000        # kimi_stage packs passes by 70,000 tokens per GPU x 2; keep one pass
IDS = json.loads(base64.b64decode('@@IDS_B64@@').decode())
SHA = json.loads('@@SHA_JSON@@')
OUT = Path('/kaggle/working/h35'); OUT.mkdir(parents=True, exist_ok=True)
TMP = Path('/kaggle/temp/h35'); TMP.mkdir(parents=True, exist_ok=True)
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
    import pandas as pd
    data = next(r for r in ('/kaggle/input/competitions/name-that-llm', '/kaggle/input/name-that-llm') if (Path(r) / 'train.csv').is_file())
    tr = pd.read_csv(Path(data) / 'train.csv').set_index('id')
    assert len(IDS) == len(set(IDS)) and all(i in tr.index for i in IDS), 'H35: ids'
    # siddhant code: exact bytes we read on the server
    code = {}
    for fn, h in SHA.items():
        c = [p for p in glob.glob(f'/kaggle/input/**/{fn}', recursive=True) if sha(p) == h]
        assert c, f'H35: no {fn} with sha256 {h[:12]}'
        code[fn] = c[0]
    CD = TMP / 'code'; CD.mkdir(exist_ok=True)
    for fn, p in code.items():
        shutil.copy(p, CD / fn)
    shards = sorted(glob.glob('/kaggle/input/**/model-*-of-00094.safetensors', recursive=True))
    roots = sorted({os.path.dirname(p) for p in shards})
    summary.update(n_shards=len(shards), n_roots=len(roots))
    say('shards', len(shards), 'roots', len(roots), roots[:2])
    assert len(shards) == 94 and len({os.path.basename(p) for p in shards}) == 94, 'H35: need all 94 shards (8 instances attached?)'
    r0 = [r for r in roots if os.path.exists(os.path.join(r, 'config.json'))][0]
    say(subprocess.run('nvidia-smi --query-gpu=name,memory.total --format=csv,noheader; free -g | head -2; df -h /kaggle/temp | tail -1; nproc',
                       shell=True, capture_output=True, text=True).stdout)
    # token count with the reader's own tokenizer; keep the list to one pass (drop from the end = lowest priority)
    sys.path.insert(0, str(CD)); import kimi_reader as kr
    tok = kr.Tok(os.path.join(r0, 'tiktoken.model'))
    pre = tok.prefix(str(CD / 'kimi_prefix.txt'))
    summary.update(tokenizer=tok.kind, prefix_len=len(pre))
    lens = [1 + min(512, len(tok.encode(str(tr.text[i])))) for i in IDS]
    keep, used = [], 0
    for i, L in zip(IDS, lens):
        if used + L > CAP_TOK:
            break
        keep.append(i); used += L
    summary.update(n_keep=len(keep), tokens=used, tokens_all=sum(lens))
    say('tokenizer', tok.kind, 'prefix', len(pre), 'rows', len(keep), '/', len(IDS), 'tokens', used, '/', sum(lens))
    esc = lambda t: str(t).replace('\\', '\\\\').replace('\n', '\\n').replace('\t', '\\t').replace('\r', '\\r')
    with open(TMP / 'texts.tsv', 'w', encoding='utf-8') as f:
        for i in keep:
            f.write(f'{i}\t{esc(tr.text[i])}\n')
    cmd = [sys.executable, '-u', str(CD / 'kimi_stage.py'), str(TMP / 'texts.tsv'), str(OUT / 'out.tsv'), '--prefix', str(CD / 'kimi_prefix.txt'),
           '--max_tokens', '512', '--pool_layers', '69', '--full_rows', str(len(keep)), '--budget', str(BUDGET_S)]
    say('run', ' '.join(cmd[2:]))
    t1 = time.time()
    with open(OUT / 'kimi_stage.log', 'w') as lf:
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, cwd=str(CD))
        try:
            for line in p.stdout:
                lf.write(line); lf.flush()
                if time.time() - t1 > GUARD_S:
                    p.kill(); say('GUARD: killed kimi_stage'); break
            p.wait(timeout=60)
        except Exception as e:
            p.kill(); say('wait error', repr(e))
    summary['stage_rc'] = p.returncode
    summary['stage_s'] = round(time.time() - t1, 1)
    tail = open(OUT / 'kimi_stage.log').read().splitlines()
    say('kimi_stage rc', p.returncode, 'in', summary['stage_s'], 's; log tail:'); [say('  ' + l) for l in tail[-25:]]
    n_out = sum(1 for _ in open(OUT / 'out.tsv')) if (OUT / 'out.tsv').exists() else 0
    import numpy as np
    pz = OUT / 'pooled.npz'
    if pz.exists():
        Z = np.load(pz); summary['pooled'] = {k: list(Z[k].shape) for k in Z.files}
    summary.update(n_out=n_out, wall_s=round(time.time() - T0, 1))
    json.dump(summary, open(OUT / 'summary.json', 'w'), indent=1)
    say('summary', json.dumps(summary))
    if n_out >= 0.95 * len(keep) and pz.exists():
        say('== H35 P0 DONE', n_out, 'rows')
    else:
        say('H35 P0 FAIL: rows', n_out, 'of', len(keep))
except Exception as e:
    import traceback
    summary['error'] = repr(e)[:500]
    json.dump(summary, open(OUT / 'summary.json', 'w'), indent=1)
    say('H35 P0 FAIL', repr(e)); traceback.print_exc()
