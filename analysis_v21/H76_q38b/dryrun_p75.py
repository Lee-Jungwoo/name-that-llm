"""v21-H76 R80 CPU dry-run of the P75 probe notebook (design 783faa2 3장), no GPU.
Fake /kaggle tree: real competition train.csv, the real q38r-ds files (H37 판 5 = out/v21/H37/ds) except q38r_reader.py, which is a stub
that (1) runs the REAL reader's locate() on this tree, (2) needs `import bitsandbytes` (the real reader's NF4 load does), (3) writes the
real output format. lightningv08 qwen38-27b-nf4: seven sparse shards at the real sizes + tokenizer + index. bitsandbytes wheel: a fake
py3-none-any wheel (this server is aarch64), same bytes at the two attached paths as in A. Each arm runs in a throwaway venv so pip
never touches a shared Python.
  path 1 (as A: two copies)  -> a: pip ResolutionImpossible, reader fails on bitsandbytes -> b: reader env wheel, 1,014 scored
  path 2 (one copy)           -> a: installs, reader ok -> b skipped
    .venv/bin/python -I analysis_v21/H76_q38b/dryrun_p75.py <scratch> | tee analysis_v21/H76_q38b/logs/dryrun_p75.log
"""
import base64, hashlib, json, os, shutil, subprocess, sys, textwrap, zipfile
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]; HERE = ROOT / 'analysis_v21/H76_q38b'
SC = Path(sys.argv[1]).resolve(); NB = HERE / 'kernel_p75/ntl-v21-h76-q38rp75.ipynb'
ok = True


def check(name, cond, info=''):
    global ok; ok &= bool(cond); print(('PASS ' if cond else 'FAIL ') + name + (f'  [{info}]' if info else ''), flush=True)


def fake_wheel(path):
    files = {'bitsandbytes/__init__.py': "__version__ = '0.50.2'\n",
             'bitsandbytes-0.50.2.dist-info/METADATA': 'Metadata-Version: 2.1\nName: bitsandbytes\nVersion: 0.50.2\n',
             'bitsandbytes-0.50.2.dist-info/WHEEL': 'Wheel-Version: 1.0\nGenerator: h76\nRoot-Is-Purelib: true\nTag: py3-none-any\n'}
    rec = []
    for n, s in files.items():
        d = base64.urlsafe_b64encode(hashlib.sha256(s.encode()).digest()).rstrip(b'=').decode(); rec.append(f'{n},sha256={d},{len(s.encode())}')
    rec.append('bitsandbytes-0.50.2.dist-info/RECORD,,')
    with zipfile.ZipFile(path, 'w') as z:
        for n, s in files.items():
            z.writestr(n, s)
        z.writestr('bitsandbytes-0.50.2.dist-info/RECORD', '\n'.join(rec) + '\n')


STUB = r'''
import argparse, json, os, sys, time, importlib.util
import numpy as np, pandas as pd
ap = argparse.ArgumentParser(); ap.add_argument('--rows'); ap.add_argument('--out', required=True)
ap.add_argument('--deadline-epoch', type=float); ap.add_argument('--eos', type=int); a = ap.parse_args()
K = os.environ['H76_KAGGLE']
spec = importlib.util.spec_from_file_location('qr', os.environ['H76_REAL_READER']); Q = importlib.util.module_from_spec(spec); spec.loader.exec_module(Q)
loc = Q.locate(K + '/input'); print('[stub] real locate ok', loc['full'], len(loc['shards']), 'shards', flush=True)
assert a.eos == 248046 and a.deadline_epoch > time.time() + 2000, (a.eos, a.deadline_epoch)
import bitsandbytes   # the real reader's 4-bit load needs it (transformers raises ImportError without it)
print('[stub] bitsandbytes', bitsandbytes.__version__, bitsandbytes.__file__, flush=True)
rows = pd.read_csv(a.rows, dtype={'id': str}); tr = pd.read_csv(K + '/input/competitions/name-that-llm/train.csv', dtype={'id': str})
truth = dict(zip(tr.id, tr.model)); L = Q.LABELS
lp = np.full((len(rows), 18), np.log(0.5 / 17)); lp[np.arange(len(rows)), [L.index(truth[i]) for i in rows.id]] = np.log(0.5)
rec = dict(load_s=123.4, stage=dict(path='copy'), versions={}, score=dict(score_s=870.0, rows=len(rows), scored=len(rows), s_per_row=870.0 / len(rows), halvings=0, deadline_hit=False))
np.savez(a.out, ids=rows.id.astype(str).values.astype('U'), labels=np.array(L), lp=lp.astype(np.float32), scored=np.ones(len(rows), bool), rec=np.asarray(json.dumps(rec)))
print('== Q38R DONE (stub)', flush=True)
'''


def build(K, two_copies):
    if K.exists():
        shutil.rmtree(K)
    inp = K / 'input'
    comp = inp / 'competitions/name-that-llm'; comp.mkdir(parents=True); os.symlink(ROOT / 'data/name-that-llm/train.csv', comp / 'train.csv')
    ds = inp / 'datasets/blkbeansoymilk/ntl-v21-h37-q38r-ds'; ds.mkdir(parents=True)
    for f in (ROOT / 'out/v21/H37/ds').iterdir():
        if f.name not in ('q38r_reader.py', 'dataset-metadata.json'):
            os.symlink(f, ds / f.name)
    (ds / 'q38r_reader.py').write_text(STUB)
    lv = inp / 'datasets/lightningv08/ntl-olmo2-native24-final-inference-assets/name-that-llm-artifacts'
    nf = lv / 'qwen38-27b-nf4'; nf.mkdir(parents=True)
    sys.path.insert(0, str(ROOT / 'analysis_v21/H37_q38r')); import q38r_reader as Q
    for i, n in Q.GREG_BYTES.items():
        with open(nf / f'model-{i:05d}-of-00007.safetensors', 'wb') as f:
            f.truncate(n)
    (nf / 'model.safetensors.index.json').write_text('{"metadata": {}, "weight_map": {}}')
    for f in ('tokenizer.json', 'tokenizer_config.json', 'config.json'):
        shutil.copy(ROOT / 'out/v21/H37/dl/bundle/base' / f, nf / f)
    (lv / 'qwen38-offline-linux').mkdir(parents=True)
    w = 'bitsandbytes-0.50.2-py3-none-any.whl'
    fake_wheel(lv / 'qwen38-offline-linux' / w)
    if two_copies:
        nw = inp / 'datasets/dhruvtibarewal/nlm-offline-wheels'; nw.mkdir(parents=True); shutil.copy(lv / 'qwen38-offline-linux' / w, nw / w)
    (K / 'working').mkdir(parents=True); (K / 'temp').mkdir()


def venv(path):
    if path.exists():
        shutil.rmtree(path)
    subprocess.run([sys.executable, '-m', 'venv', str(path)], check=True)
    site = subprocess.run([str(path / 'bin/python'), '-c', 'import site; print(site.getsitepackages()[0])'], capture_output=True, text=True, check=True).stdout.strip()
    ours = subprocess.run([str(ROOT / '.venv/bin/python'), '-c', 'import site; print(site.getsitepackages()[0])'], capture_output=True, text=True, check=True).stdout.strip()
    Path(site, 'h76_ours.pth').write_text(ours + '\n')       # numpy · pandas from the repo venv, read-only; pip writes only into this venv
    return path / 'bin/python'


RUNNER = r'''
import json, os, sys
K, nb = sys.argv[1], sys.argv[2]
g = {'__name__': '__main__'}
for i, c in enumerate(json.loads(open(nb).read())['cells']):
    if c['cell_type'] == 'code':
        exec(compile(''.join(c['source']).replace('/kaggle', K), f'cell{i}', 'exec'), g)
'''


def run(tag, two_copies):
    K = SC / f'kaggle_{tag}'; build(K, two_copies); py = venv(SC / f'venv_{tag}')
    (SC / 'runner.py').write_text(RUNNER)
    env = dict(os.environ, H76_KAGGLE=str(K), H76_REAL_READER=str(ROOT / 'analysis_v21/H37_q38r/q38r_reader.py'), OMP_NUM_THREADS='1')
    env.pop('PYTHONPATH', None)
    r = subprocess.run([str(py), '-W', 'ignore', str(SC / 'runner.py'), str(K), str(NB)], capture_output=True, text=True, env=env, timeout=900)
    print(f'---- [{tag}] rc {r.returncode}'); print('\n'.join('  ' + l[:260] for l in (r.stdout + r.stderr[-2000:]).splitlines()[-40:]), flush=True)
    rep = json.loads((K / 'working/p75/report.json').read_text())
    keep = SC / f'report_{tag}.json'; keep.write_text(json.dumps(rep, indent=1)); return r, rep, py


def main():
    sha = hashlib.sha256(NB.read_bytes()).hexdigest(); print('notebook', NB.name, 'sha', sha[:12])
    r, rep, py = run('two', True)
    check('[two copies = A] notebook ends with END marker', r.returncode == 0 and '== H76 P75 END' in r.stdout)
    check('[two copies] rows 1,014 · probe 32', rep['rows'] == 1014 and rep['n_probe'] == 32)
    check('[two copies] a env: pip of A cell 9 leaves bitsandbytes not importable', rep['a_env']['bnb_import_rc'] != 0, rep['a_env']['err'][-120:])
    check('[two copies] a reader fails on bitsandbytes (real locate passed first)', rep['a']['rc'] != 0 and rep['a']['bnb_error']
          and any('real locate ok' in l for l in rep['a']['log_tail']), rep['a']['log_tail'][-1][:160])
    check('[two copies] b env: reader env imports the wheel from /kaggle/temp/q38r_bnb', rep['b_env']['bnb_import_rc'] == 0 and 'q38r_bnb' in rep['b_env']['bnb'], rep['b_env'])
    g = rep['b_gates']
    check('[two copies] b: gates 1-4 PASS on the stub (1,014 scored, acc32 1.0), gate 5 has no nvidia-smi here (FAIL expected)',
          g['1_rc0_all_scored_1014'] and g['2_load_s_le_600'] and g['3_s_row_le_0.95'] and g['4_acc32_ge_0.90'] and not g['5_gpu_peak_le_14336MiB']
          and rep['gates_on'] == 'b' and rep['b']['acc32'] == 1.0, g)
    check('[two copies] diagnosis = bitsandbytes', rep['h37_diagnosis'] == 'reader fails in A environment: bitsandbytes', rep['h37_diagnosis'])
    main_site = subprocess.run([str(py), '-c', 'import importlib.util as u; print(u.find_spec("bitsandbytes") is None)'], capture_output=True, text=True).stdout.strip()
    check('[two copies] main process still has no bitsandbytes after b (fix is reader-env only)', main_site == 'True', main_site)
    r, rep, py = run('one', False)
    check('[one copy] a env installs, a reader ok, b skipped, gates on a', r.returncode == 0 and rep['a_env']['bnb_import_rc'] == 0 and rep['a']['rc'] == 0
          and rep['gates_on'] == 'a' and 'b' not in rep and rep['h37_diagnosis'] == 'reader ok with A environment', (rep['a_env'].get('bnb'), rep['gates_on']))
    print('== DRYRUN P75', 'PASS' if ok else 'FAIL', '==')


if __name__ == '__main__':
    main()
