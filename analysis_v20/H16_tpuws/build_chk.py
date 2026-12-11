"""v20-H16: Kaggle CPU 커널(쿼터 0) ntl-v20-h16-chk — design 5장 (x) · (r).
 (x) torch 2.8.0 + torch_xla 2.8.0(= Kaggle TPU 이미지)을 깔고, cpu_test.py --xla(PJRT CPU 가상 장치 8, 칩 하나 일 = xla1, q14v5 = SPMD 메시 4 × 2,
     fp32)로 노트북 셀 전부 + A l24_predict 일치까지(run q8v5 · q14v5). 작은 모델 · 가짜 공개 어댑터는 커널 안에서 만듦(config 바이트는 붙인 진짜 공개 것).
 (r) realchk.py: 진짜 베이스 3개 + 공개 <cell>_f0로 업데이트 전 예측 vs 공개 OOF(fp32 코드 일치, bf16 여유).
    python3 analysis_v20/H16_tpuws/build_chk.py      (push: .venv/bin/kaggle kernels push -p analysis_v20/H16_tpuws/kernel_chk, expq)
"""
import json
from pathlib import Path
H = Path(__file__).resolve().parent; ROOT = H.parents[1]
A_NB = ROOT / 'analysis_v19/H3_pool20/kernel_Av20c/ntl-v19-h3-av20c.ipynb'
src = lambda f: (H / 'src' / f).read_text()
A = json.load(open(A_NB))
stub = dict(cells=[dict(cell_type='code', metadata={}, source=(A['cells'][i]['source'] if i in (23, 26) else []), outputs=[], execution_count=None) for i in range(27)],
            metadata={}, nbformat=4, nbformat_minor=5)   # only A cells 23 (l24_predict) and 26 (cell lines) are read by cpu_test.py
setup = r'''import subprocess, sys, os, time
t = time.time()
subprocess.run([sys.executable, '-m', 'pip', 'uninstall', '-y', '-q', 'torchaudio', 'torchvision'], capture_output=True)
for args in (['torch==2.8.0', '--index-url', 'https://download.pytorch.org/whl/cpu'], ['torch_xla==2.8.0'], ['transformers>=4.51,<5.13', 'safetensors', 'huggingface_hub', 'pyarrow']):
    r = subprocess.run([sys.executable, '-m', 'pip', 'install', '-q'] + args, capture_output=True, text=True); print(args[0], 'exit', r.returncode, r.stderr[-600:])
print('setup %.0f s' % (time.time() - t))
import glob, shutil
os.makedirs('/kaggle/temp/R/data', exist_ok=True); os.makedirs('/kaggle/temp/R/out/v20/H7/judge', exist_ok=True); os.makedirs('/kaggle/temp/R/out/v20/H2', exist_ok=True)
os.makedirs('/kaggle/temp/R/analysis_v19/H3_pool20/kernel_Av20c', exist_ok=True)
comp = next(p for p in ['/kaggle/input/competitions/name-that-llm', '/kaggle/input/name-that-llm'] if os.path.exists(p + '/train.csv'))
if not os.path.exists('/kaggle/temp/R/data/name-that-llm'): os.symlink(comp, '/kaggle/temp/R/data/name-that-llm')
ds = os.path.dirname(sorted(glob.glob('/kaggle/input/**/pub_oof_B0.npz', recursive=True))[0])
shutil.copy(ds + '/fold_B0.csv', '/kaggle/temp/R/out/v20/H7/judge/fold_B0.csv'); shutil.copy(ds + '/rows_nq8_p0.parquet', '/kaggle/temp/R/out/v20/H2/rows_nq8_p0.parquet')
for cell, d in (('q8v5', 'H14'), ('ll8v5', 'H15'), ('q14v5', 'H15')):
    h = os.path.dirname(sorted(glob.glob('/kaggle/input/**/%s_f0/adapter_config.json' % cell, recursive=True))[0])
    os.makedirs('/kaggle/temp/R/out/v20/%s/adapters_v5/%s_f0' % (d, cell), exist_ok=True); shutil.copy(h + '/adapter_config.json', '/kaggle/temp/R/out/v20/%s/adapters_v5/%s_f0/' % (d, cell))
os.makedirs('/kaggle/temp/tok', exist_ok=True)
cfgs = sorted(glob.glob('/kaggle/input/**/config.json', recursive=True))
for name, parts in (('qwen3', ('/qwen-3/', '/8b-base/')), ('llama31', ('/llama-3-1-8b-base/',)), ('qwen3_14', ('/qwen-3/', '/14b-base/'))):
    d = [os.path.dirname(c) for c in cfgs if all(p in c.lower() for p in parts)][0]; os.makedirs('/kaggle/temp/tok/' + name, exist_ok=True)
    for f in os.listdir(d):
        if 'token' in f or f in ('vocab.json', 'merges.txt', 'special_tokens_map.json'): shutil.copy(os.path.join(d, f), '/kaggle/temp/tok/%s/' % name)
    print(name, d, sorted(os.listdir('/kaggle/temp/tok/' + name)))
'''
run_x = r'''import subprocess, sys, os, time, json
t = time.time(); os.makedirs('/kaggle/temp/H', exist_ok=True); os.makedirs('/kaggle/temp/H/src', exist_ok=True)
for f in ('cl6_load.py', 'ntl_ws.py', 'main_prep.py', 'main_queue.py', 'main_results.py'): shutil.copy(f, '/kaggle/temp/H/src/' + f)
env = dict(os.environ, H16_ROOT='/kaggle/temp/R', H16_HERE='/kaggle/temp/H', PJRT_DEVICE='CPU')
r = subprocess.run([sys.executable, '-u', 'cpu_test.py', '--tok', '/kaggle/temp/tok', '--scratch', '/kaggle/temp/xla', '--xla', '--runs', 'q8v5,q14v5', '--time-limit-h', '5'],
                   env=env, capture_output=True, text=True)
out = r.stdout + r.stderr; open('/kaggle/working/xla_cpu_test.log', 'w').write(out)
keep = [l for l in out.splitlines() if 'UNEXPECTED' not in l and 'Loading weights' not in l and not l.startswith('Key ') and not l.startswith('---')]
print('\n'.join(keep[-80:])); print('xla cpu_test exit', r.returncode, '%.0f s' % (time.time() - t))
for f in ('main_pos.log', 'cpu_test_result.json'):
    if os.path.exists('/kaggle/temp/xla/' + f): shutil.copy('/kaggle/temp/xla/' + f, '/kaggle/working/xla_' + f)
os.makedirs('/kaggle/working/xla_work_logs', exist_ok=True); subprocess.run('cp /kaggle/temp/xla/work_pos/logs/*.log /kaggle/working/xla_work_logs/ 2>/dev/null', shell=True)
'''
run_r = r'''import subprocess, sys, os, time, glob
t = time.time(); ds = os.path.dirname(sorted(glob.glob('/kaggle/input/**/pub_oof_B0.npz', recursive=True))[0])
comp = next(p for p in ['/kaggle/input/competitions/name-that-llm', '/kaggle/input/name-that-llm'] if os.path.exists(p + '/train.csv'))
p = subprocess.Popen([sys.executable, '-u', 'realchk.py', '--data', comp, '--pub_oof', ds + '/pub_oof_B0.npz', '--fold_csv', ds + '/fold_B0.csv', '--out', '/kaggle/working/realchk',
                      '--n', '32', '--budget_min', '55'], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
with open('/kaggle/working/realchk.log', 'w') as fh:
    for line in p.stdout:
        fh.write(line); fh.flush()
        if 'UNEXPECTED' not in line and 'Loading' not in line and not line.startswith('Key '): print(line, end='', flush=True)
print('realchk exit', p.wait(), '%.0f s' % (time.time() - t))
'''
md = '# v20-H16 Kaggle CPU checks: (x) the TPU notebook code path on torch_xla PJRT CPU (8 virtual devices: one-device jobs + SPMD 4x2), tiny models, vs A l24_predict; (r) real bases + public f0 adapters loaded by our training code vs the public OOF.'
cell = lambda t, s: dict(cell_type=t, metadata={}, source=s.splitlines(True), **({'outputs': [], 'execution_count': None} if t == 'code' else {}))
wf = lambda name, text: cell('code', '%%%%writefile %s\n' % name + text)
cells = [cell('markdown', md), cell('code', setup),
         cell('code', 'import json\nopen("/kaggle/temp/R/analysis_v19/H3_pool20/kernel_Av20c/ntl-v19-h3-av20c.ipynb", "w").write(%r)\nprint("A stub ok")' % json.dumps(stub)),
         wf('cl6_load.py', src('cl6_load.py')), wf('ntl_ws.py', src('ntl_ws.py')), wf('main_prep.py', src('main_prep.py')), wf('main_queue.py', src('main_queue.py')),
         wf('main_results.py', src('main_results.py')), wf('cpu_test.py', (H / 'cpu_test.py').read_text()), wf('realchk.py', (H / 'realchk.py').read_text()),
         cell('code', 'import shutil\n' + run_x), cell('code', run_r),
         cell('code', "import json, os\nx = json.load(open('/kaggle/working/xla_cpu_test_result.json')) if os.path.exists('/kaggle/working/xla_cpu_test_result.json') else {}\n"
              "r = json.load(open('/kaggle/working/realchk/realchk.json')) if os.path.exists('/kaggle/working/realchk/realchk.json') else {}\n"
              "print('xla checks', json.dumps(x.get('checks', x))[:3000]); print('realchk', json.dumps(r)[:3000]); print('== H16CHK DONE')")]
nb = dict(cells=cells, metadata=dict(kernelspec=dict(display_name='Python 3', language='python', name='python3'), language_info=dict(name='python')), nbformat=4, nbformat_minor=5)
d = H / 'kernel_chk'; d.mkdir(exist_ok=True); slug = 'ntl-v20-h16-chk'
json.dump(nb, open(d / (slug + '.ipynb'), 'w'), indent=1)
meta = {"id": "blkbeansoymilk/" + slug, "title": slug, "code_file": slug + ".ipynb", "language": "python", "kernel_type": "notebook", "is_private": True,
        "enable_gpu": False, "enable_tpu": False, "enable_internet": True, "keywords": [], "dataset_sources": ["blkbeansoymilk/ntl-v20h16-data", "dhruvtibarewal/nlm-l24-adapters-v5"],
        "kernel_sources": [], "competition_sources": ["name-that-llm"],
        "model_sources": ["qwen-lm/qwen-3/Transformers/8b-base/1", "alexchilton/llama-3-1-8b-base/Transformers/default/1", "qwen-lm/qwen-3/Transformers/14b-base/1"]}
json.dump(meta, open(d / 'kernel-metadata.json', 'w'), indent=2)
print(d / (slug + '.ipynb'))
