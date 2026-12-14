"""v22-H5 R80 C2 dry run of the P0-1 notebook (kernel_flash/*.ipynb) on the server CPU (design 1.3):
fake /kaggle = <scratch>: real train.csv, real siddhant glm_prefix_ids.txt, a 3-instance store made from the C1 tiny random
GLM-5.3-Flash (8 layers split 3/3/2, real GLM tokenizer.json in p1). The reader is the real embedded flash_reader.py run
through a thin wrapper that maps token ids mod 320 (tiny vocab) and restores them in the output npz. NTL_DRYRUN skips the
45-layer assertion only. Then the output npz is checked like the judge will read it.

    out/venv_torch/venv/bin/python analysis_v22/H5_engine/dryrun_h5f.py <c1 scratch (has store/)> <scratch root>
"""
import json, os, shutil, subprocess, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]
c1, root = Path(sys.argv[1]), Path(sys.argv[2])
if root.exists(): shutil.rmtree(root)
inp = root / 'input'; (inp / 'competitions/name-that-llm').mkdir(parents=True)
(inp / 'competitions/name-that-llm/train.csv').symlink_to(ROOT / 'data/name-that-llm/train.csv')
cd = inp / 'datasets/siddhantrajhans/name-that-llm-pipeline-code'; cd.mkdir(parents=True)
shutil.copy(ROOT / 'out/v21/H35/ext/sidd_code/glm_prefix_ids.txt', cd / 'glm_prefix_ids.txt')
parts = {1: [0, 1, 2], 2: [3, 4, 5], 3: [6, 7]}
for p, ls in parts.items():
    d = inp / f'models/rameshln/ntl-glm53-flash-int4-store/pytorch/int4-g64-p{p}/1'; d.mkdir(parents=True)
    for i in ls:
        os.symlink(c1 / f'store/layer_{i:03d}.safetensors', d / f'layer_{i:03d}.safetensors')
    if p == 1:
        os.symlink(c1 / 'store/top.safetensors', d / 'top.safetensors'); shutil.copy(c1 / 'store/config.json', d / 'config.json')
        shutil.copy(ROOT / 'out/v21/H35/ext/sidd_code/glm53__tokenizer.json', d / 'tokenizer.json')
fake = root / 'fake_reader.py'
fake.write_text(f'''import sys, subprocess, numpy as np
a = sys.argv[1:]; i = a.index('--input'); o = a.index('--out')
z = np.load(a[i + 1]); np.savez(a[i + 1] + '.mod.npz', tokens=z['tokens'] % 320, offsets=z['offsets'], plen=z['plen'], ids=z['ids'])
b = list(a); b[i + 1] = a[i + 1] + '.mod.npz'
rc = subprocess.call([sys.executable, '{root}/temp/h5f/flash_reader.py'] + b)
if rc == 0:
    y = dict(np.load(a[o + 1])); p = int(z['plen']); off = z['offsets']
    y['tokens'] = np.concatenate([z['tokens'][off[j] + p:off[j + 1]] for j in range(len(off) - 1)]); np.savez(a[o + 1], **y)
sys.exit(rc)
''')
nb = json.loads((HERE / 'kernel_flash/ntl-v22-h5-flashint4.ipynb').read_text()); src = ''.join(nb['cells'][0]['source'])
assert nb['metadata']['kaggle']['accelerator'] == 'nvidiaTeslaT4'
os.environ.update(NTL_KAGGLE_ROOT=str(root), NTL_DRYRUN='1', NTL_FAKE_READER=str(fake), OMP_NUM_THREADS='1')
exec(compile(src, 'h5f', 'exec'), {'__name__': '__main__'})
outd = root / 'working/h5f'
S = json.loads((outd / 'summary.json').read_text())
assert 'error' not in S and S['tokenizer_sha_ok'] and S['out_rows'] == S['n_rows'] == json.load(open(HERE / 'ids_flash.json'))['n'], S
assert '== H5F P0-1 DONE' in (outd / 'notebook.log').read_text()
z = np.load(outd / 'flash_int4_scores.npz'); ids = json.load(open(HERE / 'ids_flash.json'))['ids']
assert [str(x) for x in z['ids']] == ids and z['scores'].shape == (len(z['tokens']), 4) and np.isfinite(z['scores']).all()
print('scores', z['scores'].shape, 'rows', len(z['offsets']) - 1, 'T_f', S['T_f'], 'report', json.dumps(S['attempts'][-1]['report'])[:300])
print('DRYRUN OK')
