"""v22-H5 R80 CPU dry run of the P0-2 notebook (kernel_kimi3/*.ipynb; v21-H58 dryrun_h58.py with paths renamed), end to end:
/kaggle -> a scratch root; real competition train.csv; real siddhant code bytes (sha256 must match the notebook's pins);
8 instance dirs laid out from the real files.json lists (real config.json · tiktoken.model · tokenizer files, the 94 shards
as empty files with the real names); a stub `tiktoken` (whitespace split, server has no tiktoken) so kimi_reader.Tok loads;
kimi_stage.py is the real file on disk for the sha check, but the subprocess command is redirected to a fake that writes
out.tsv (3 cols per row, like the real one) + pooled.npz(rows, pool_69). Then judge_h35.read_kernel parses the output.
Use: out/venv_torch/venv/bin/python dryrun_h58.py <notebook.ipynb> <scratch root>"""
import json, os, shutil, sys
from pathlib import Path
import numpy as np

nbp, root = Path(sys.argv[1]), Path(sys.argv[2])
ROOT = Path(__file__).resolve().parents[2]
META = ROOT / 'out/v21/H35/ext/kimi_meta'
SIDD = ROOT / 'out/v21/H35/ext/sidd_code'
if root.exists(): shutil.rmtree(root)
inp = root / 'input'; (inp / 'competitions/name-that-llm').mkdir(parents=True)
(inp / 'competitions/name-that-llm/train.csv').symlink_to(ROOT / 'data/name-that-llm/train.csv')
cd = inp / 'datasets/siddhantrajhans/name-that-llm-pipeline-code'; cd.mkdir(parents=True)
for f in ('kimi_reader.py', 'kimi_stage.py', 'kimi_prefix.txt'):
    shutil.copy(SIDD / f, cd / f)
n_sh = 0
for p in sorted(os.listdir(META)):
    d = inp / f'models/andy2709/kimi-k3-int3-t4/pytorch/{p}/1'; d.mkdir(parents=True)
    for name, _ in json.load(open(META / p / 'files.json')):
        if name.endswith('.safetensors'):
            (d / name).write_bytes(b''); n_sh += 1
        elif (META / p / name).is_file():
            shutil.copy(META / p / name, d / name)
print('fake input: shards', n_sh)
stub = root / 'stub'; stub.mkdir()
(stub / 'tiktoken.py').write_text(
    "class Encoding:\n    def __init__(self, name, pat_str, mergeable_ranks, special_tokens):\n        self.r = mergeable_ranks\n"
    "    def encode_ordinary(self, t):\n        return [hash(w) % 160000 for w in t.split()]\n")
sys.path.insert(0, str(stub))
FAKE = root / 'fake_stage.py'
FAKE.write_text(r'''import sys, os, numpy as np
a = sys.argv[1:]; texts, out = a[0], a[1]; outd = os.path.dirname(out)
rows = [l.split('\t', 1)[0] for l in open(texts, encoding='utf-8')]
rng = np.random.default_rng(0)
with open(out, 'w') as f:
    for r in rows:
        n = 40; f.write(r + '\t' + ' '.join(f'{x:.5f}' for x in -rng.gamma(2, 1, n)) + '\t' + ' '.join(f'{x:.5f}' for x in -rng.gamma(2, 1, n)) + '\t' + ' '.join(f'{x:.5f}' for x in rng.uniform(0.1, 3, n)) + '\n')
np.savez(os.path.join(outd, 'pooled.npz'), rows=np.array(rows), pool_69=rng.normal(size=(len(rows), 16)).astype(np.float16))
print('fake kimi_stage rows', len(rows), 'args', a[2:])
''')
nb = json.loads(nbp.read_text()); src = ''.join(nb['cells'][0]['source'])
assert nb['metadata']['kaggle'] == {'accelerator': 'nvidiaTeslaT4', 'isInternetEnabled': False, 'language': 'python', 'sourceType': 'notebook', 'isGpuEnabled': True}
src = src.replace('/kaggle/', str(root) + '/')
src = src.replace("cmd = [sys.executable, '-u', str(CD / 'kimi_stage.py')", f"cmd = [sys.executable, '-u', {str(FAKE)!r}")
assert str(FAKE) in src
g = {'__name__': '__main__'}
exec(compile(src, 'h5k', 'exec'), g)
outd = root / 'working/h5k'
S = json.loads((outd / 'summary.json').read_text()); print('summary', S)
assert 'error' not in S and S['n_shards'] == 94 and S['n_roots'] == 8 and S['n_out'] == S['n_keep'] > 0 and S['n_ids'] == 1531, S
log = (outd / 'notebook.log').read_text(); assert '== H5K P0-2 DONE' in log, log[-500:]
sys.path.insert(0, str(ROOT / 'analysis_v21/H35_kimi'))
import judge_h35  # noqa: E402
ids = json.load(open(Path(__file__).resolve().parent / 'ids_kimi3.json'))['ids']
ids = ids[:S['n_keep']]
K, Pz = judge_h35.read_kernel(outd, ids)
assert np.isfinite(K).all() and np.isfinite(Pz).all(), 'read_kernel'
print('read_kernel', K.shape, Pz.shape, 'ids match', [str(r) for r in np.load(outd / 'pooled.npz')['rows']] == ids)
print('DRYRUN OK')
