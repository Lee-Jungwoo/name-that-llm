"""v21-H2 P0 CPU dry run of the built notebook: /kaggle -> a scratch root, fake ntl-segrun (sha pin patched), fake GGUF
segment headers (with / without ntl keys), fake run_pipeline outputs for the check cell. Runs setup, keys, check cells."""
import json, os, re, shutil, struct, sys, subprocess
from pathlib import Path
import numpy as np, pandas as pd
nbp, root, with_keys = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3] in ('1', '5')
KEY_T = 5 if sys.argv[3] == '5' else 4   # '5': ntl keys stored as int32, as in the real iq4xs2 segments
ROOT = Path(__file__).resolve().parents[3]
if root.exists(): shutil.rmtree(root)
nb = json.loads(nbp.read_text()); cells = [c['source'] for c in nb['cells'] if c['cell_type'] == 'code']
arm = re.search(r"ARM = '(\w+)'", cells[0]).group(1)
pat, n = re.search(r"SEG_PATTERN, SEG_N = '([^']+)', (\d+)", cells[0]).groups(); n = int(n)
inp = root / 'input'; (inp / 'competitions/name-that-llm').mkdir(parents=True)
(inp / 'competitions/name-that-llm/train.csv').symlink_to(ROOT / 'data/name-that-llm/train.csv')
b = inp / 'x/ntl-bin'; (b / 'lib').mkdir(parents=True); (b / 'ntl-segrun').write_text('#!/bin/sh\n'); (b / 'lib/libcublasLt.so.13').write_text('')
def gguf(path, kv):
    out = b'GGUF' + struct.pack('<IQQ', 3, 0, len(kv))
    for k, v in kv:
        t = KEY_T if k.startswith('ntl.') else 4
        kb = k.encode(); out += struct.pack('<Q', len(kb)) + kb + struct.pack('<II', t, v)
    path.write_bytes(out)
step = 78 // n; edges = [i * step for i in range(n)] + [78]
d = inp / 'segs'; d.mkdir()
for i in range(n):
    name = pat.replace('seg*', f'seg{i:02d}').replace('*', f'L{edges[i]}-{edges[i+1]}')
    kv = [('general.file_type', 23 if arm == 'iq4' else 18)] + ([('ntl.layer_start', edges[i]), ('ntl.layer_end', edges[i + 1])] if with_keys else [])
    gguf(d / name, kv)
src = '\n'.join(cells[:2]).replace('/kaggle/', str(root) + '/')
import hashlib
src = re.sub(r'_sha\(p\) == "[0-9a-f]{64}"', '_sha(p) == "%s"' % hashlib.sha256(b'#!/bin/sh\n').hexdigest(), src)
src = src.replace("assert _gpus.count('GPU ') == 2", "assert True").replace("['nvidia-smi', '-L']", "['echo', 'GPU 0 fake; GPU 1 fake']")
g = {}
try:
    exec(compile(src, 'setup+keys', 'exec'), g)
except Exception as e:
    print('DRYRUN setup/keys raised', repr(e)); sys.exit(0 if not with_keys else 1)
assert with_keys, 'keys cell passed without keys'
# fake run_pipeline outputs (shrunk to 700) for the check cell
outd = root / 'working/h2'; ids = g['IDS'][:700]
cols = ['id', 'n_tok', 'lp_mean', 'lp_std', 'lp_q05', 'lp_q10', 'lp_q25', 'lp_q50', 'lp_q75', 'lp_q90', 'lp_min', 'ent_mean', 'ent_std', 'fdg',
        'surprise_mean', 'z_mean', 'logrank_mean', 'top1', 'top5', 'top20', 'rank_ge100', 'lp_mean_first', 'lp_mean_second', 'bpc', 'tok_per_char']
f = pd.DataFrame(np.random.rand(700, len(cols) - 1), columns=cols[1:]); f.insert(0, 'id', ids); f.to_csv(outd / 'glm53_features.csv', index=False)
np.savez(outd / 'glm53_scores.npz', ids=np.array(ids), scores=np.random.rand(1000, 4).astype(np.float32))
(outd / 'glm53_timing.json').write_text(json.dumps({'n_rows': 1, 'pack': False, 'state_dtype': 'f32', 'chunks': [{'seg_seconds': [1.0]}],
                                                   'total_s': 1.0, 'shrinks': [{'after_segment': 3, 'from': 900, 'to': 700}]}))
g['RUN'] = {'arm': arm, 'code': 0}
exec(compile(cells[3].replace('/kaggle/', str(root) + '/'), 'check', 'exec'), g)
print('DRYRUN OK', arm, 'keys', with_keys)
