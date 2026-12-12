"""v21-H30 CPU dry run of the built notebook, end to end through A's (patched) run_pipeline:
/kaggle -> a scratch root, a fake ntl-segrun (python; sha pin patched) that tokenizes with special-token splitting (so A's
piecewise user-turn token check runs for real) and writes context-dependent fake scores, fake Flash segment headers.
Runs the setup, run and check cells; then asserts the three arms got the intended user turns and different prefixes.
Use: dryrun_h30.py <notebook.ipynb> <scratch root> [guard_s for a forced shrink]"""
import hashlib, json, re, shutil, struct, sys
from pathlib import Path
import numpy as np, pandas as pd
nbp, root = Path(sys.argv[1]), Path(sys.argv[2])
ROOT = Path(__file__).resolve().parents[2]
if root.exists(): shutil.rmtree(root)
nb = json.loads(nbp.read_text()); cells = [c['source'] for c in nb['cells'] if c['cell_type'] == 'code']
inp = root / 'input'; (inp / 'competitions/name-that-llm').mkdir(parents=True)
(inp / 'competitions/name-that-llm/train.csv').symlink_to(ROOT / 'data/name-that-llm/train.csv')
b = inp / 'x/ntl-bin'; (b / 'lib').mkdir(parents=True); (b / 'lib/libcublasLt.so.13').write_text('')
FAKE = r'''#!@@PY@@
import re, struct, sys, zlib
import numpy as np
sys.path.insert(0, "@@V1@@"); import segio
a = sys.argv[1:]; cmd = a[0]; kw = {a[i]: a[i + 1] for i in range(1, len(a) - 1) if a[i].startswith('--') and not a[i + 1].startswith('--')}
SPECIAL = re.compile(r'(\[gMASK\]|<sop>|<\|[a-z]+\|>|<think>|</think>)')
def tok(s):
    out = []
    for piece in SPECIAL.split(s):
        if not piece: continue
        if SPECIAL.fullmatch(piece): out.append(100000 + zlib.crc32(piece.encode()) % 1000); continue
        out += [zlib.crc32(w.encode()) % 99991 for w in re.findall(r'\S+', piece)]
    return out
if cmd == 'tokenize':
    texts = []
    with open(kw['--texts'], 'rb') as f:
        assert f.read(4) == b'NTLT'; (n,) = struct.unpack('<I', f.read(4))
        for _ in range(n):
            (L,) = struct.unpack('<I', f.read(4)); texts.append(f.read(L).decode())
    pre = tok(kw['--prefix']); m = int(kw['--max-text-tokens'])
    segio.write_tokens(kw['--out'], [(pre + tok(t)[:m], len(pre)) for t in texts])
    print('tokenized', len(texts))
elif cmd == 'run':
    print('context ready', flush=True)
    seqs = segio.read_tokens(kw['--tokens'])
    if '_scores_' in kw['--out']:
        with open(kw['--out'], 'wb') as f:
            f.write(b'NTLP'); f.write(struct.pack('<II', len(seqs), 4))
            for ids, npre in seqs:
                ctx = zlib.crc32(np.asarray(ids[:npre]).tobytes())
                r = np.random.default_rng([ctx, zlib.crc32(np.asarray(ids[npre:]).tobytes())])
                ns = len(ids) - npre; lp = -r.gamma(2.0, 1.2, ns); h = r.uniform(0.5, 3, ns)
                s = np.column_stack([lp, h, h * h + r.uniform(0.1, 1, ns), r.integers(0, 200, ns)]).astype('<f4')
                f.write(struct.pack('<I', ns)); f.write(s.tobytes())
    else:
        open(kw['--out'], 'wb').write(b'state')
'''.replace('@@V1@@', str(root / 'temp/v1')).replace('@@PY@@', sys.executable)
(b / 'ntl-segrun').write_text(FAKE); (b / 'ntl-segrun').chmod(0o755)


def gguf(path, kv):
    out = b'GGUF' + struct.pack('<IQQ', 3, 0, len(kv))
    for k, v in kv:
        kb = k.encode(); out += struct.pack('<Q', len(kb)) + kb + struct.pack('<II', 4, v)
    path.write_bytes(out)


d = inp / 'segs'; d.mkdir(); edges = [0, 8, 16, 24, 32, 40, 47]
for i in range(6):
    gguf(d / f'flash_iq3xxs-seg{i:02d}-of-06-L{edges[i]}-{edges[i+1]}.gguf',
         [('general.file_type', 23), ('ntl.layer_start', edges[i]), ('ntl.layer_end', edges[i + 1]),
          ('glm5-next.embedding_length', 8), ('glm5-next.hyper_connection.count', 2)])
src = '\n'.join(cells).replace('/kaggle/', str(root) + '/')
src = re.sub(r'_sha\(p\) == "[0-9a-f]{64}"', '_sha(p) == "%s"' % hashlib.sha256(FAKE.encode()).hexdigest(), src)
src = src.replace("assert _gpus.count('GPU ') == 2", "assert True").replace("['nvidia-smi', '-L']", "['echo', 'GPU 0 fake; GPU 1 fake']")
if len(sys.argv) > 3:   # force a small budget to see the shrink keep the first lines
    src = re.sub(r'GUARD_H = [0-9.]+', f'GUARD_H = {float(sys.argv[3]) / 3600}', src)
g = {}
exec(compile(src, 'h30', 'exec'), g)
outd = root / 'working/h30'
U = json.loads((root / 'temp/h30/h30_users.json').read_text()); its = g['ITEMS']
tmpl = g['MDL']['user_template']
assert U[0].startswith('Write a single paragraph of about ') and U[0] == tmpl.format(n_words=int(re.search(r'about (\d+)', U[0]).group(1)))
assert U[1] == its[0]['p2'] + ' ' + U[0] and U[2] == its[0]['p3'] + ' ' + U[0]
z = np.load(outd / 'flash_scores.npz'); S = json.loads((outd / 'summary.json').read_text())
print('DRYRUN n_prefix mean by arm', S['check']['n_prefix_mean'], '| lines', S['check']['lines'], '| user line', S['check']['user_prefix_line'])
f = pd.read_csv(outd / 'flash_features.csv'); arm = f.id.str.split('|').str[1]
assert not np.allclose(f.loc[arm == 'a1', 'lp_mean'].to_numpy(), f.loc[arm == 'a2', 'lp_mean'].to_numpy()[:(arm == 'a1').sum()])
print('DRYRUN OK')
