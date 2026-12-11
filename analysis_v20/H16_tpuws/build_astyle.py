"""v20-H16 A 꼴 fp16 확인 커널 빌드: kernel_astyle/(노트북 + kernel-metadata.json) + astyle_h16.py. push 없음(S1, TPU 커널 COMPLETE 뒤).
    .venv/bin/python analysis_v20/H16_tpuws/build_astyle.py [--stop-h 1.5] [--runs q8v5,ll8v5,q14v5,q8v5x2,ll8v5x2,q14v5x2]
astyle_h16.py = astyle_head.py(경로 · 출력) + H15 probe_q14.py l24_probe 몸통(= H7 probe_v5 = A 셀 23 l24_predict 옮김, 마지막 고리 앞까지 바이트 그대로)
+ astyle_tail.py(고리: (행 묶음, 어댑터) 짝 = <cell>_fk × fold k 행). 셀 1 = A 셀 11 pipe.py 바이트 그대로. 입력: TPU 커널 출력(kernel_sources).
"""
import argparse, hashlib, json, re
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]; HERE = Path(__file__).resolve().parent
A_NB = ROOT / 'analysis_v19/H3_pool20/kernel_Av20c/ntl-v19-h3-av20c.ipynb'
A_SHA = '9f4574d043392b73064ec4c58cb3fe8c2af006a6425edad6c196131a18dc58bb'
SLUG = 'blkbeansoymilk/ntl-v20-h16-astyle'; TPU_SLUG = 'blkbeansoymilk/ntl-v20-h16-tpuws'
ap = argparse.ArgumentParser(); ap.add_argument('--stop-h', type=float, default=1.5); ap.add_argument('--runs', default='q8v5,ll8v5,q14v5,q8v5x2,ll8v5x2,q14v5x2'); a = ap.parse_args()
raw = A_NB.read_bytes(); assert hashlib.sha256(raw).hexdigest() == A_SHA
A = json.loads(raw); src = lambda i: ''.join(A['cells'][i]['source'])  # noqa: E731
pipe_src = src(11); assert pipe_src.startswith('%%writefile pipe.py\n')
c26 = src(26)
for cell, want in (('q8v5', '"keep": 24, "layers": LAYERS, "w": 2.0, "bs": 16, "max_len": 384, "twin": 0.35, "gauss": 0.44, "dp": True'),
                   ('ll8v5', '"keep": 24, "layers": LAYERS, "w": 1.0, "bs": 16, "max_len": 384, "twin": 0.35, "dp": True'),
                   ('q14v5', '"keep": 27, "layers": LAYERS, "w": 3.0, "bs": 8, "max_len": 384, "twin": 0.35, "gauss": 0.70')):
    ln = re.search(r'\{"name": "%s".*?\},' % cell, c26).group(0); assert want in ln, ln
p15 = (ROOT / 'analysis_v20/H15_q14wspc/probe_q14.py').read_text(); h7 = (ROOT / 'analysis_v20/H7_v5fold/probe_v5.py').read_text()
s0 = 'from transformers import AutoTokenizer, AutoModel\n@torch.no_grad()\ndef l24_probe'; s1 = '    last_unit = None\n'
body = p15[p15.index(s0):p15.index(s1)]; assert body == h7[h7.index(s0):h7.index(s1)], 'l24_probe body != H7'
code = (HERE / 'astyle_head.py').read_text() + '\n' + body + (HERE / 'astyle_tail.py').read_text()
(HERE / 'astyle_h16.py').write_text(code); compile(code, 'astyle_h16.py', 'exec')
cells = [
    "# v20-H16 (ours): A-style fp16 OOF of the TPU warm-start adapters (ntl-v20-h16-tpuws output), design analysis_v20/H16_tpuws/design.md 6. T0 = first cell; stop %.2fh\n"
    "import os, time, glob\nT0 = time.time()\n"
    "DATA = next(p for p in ['/kaggle/input/competitions/name-that-llm', '/kaggle/input/name-that-llm'] if os.path.exists(p + '/train.csv'))\n"
    "W = sorted(glob.glob('/kaggle/input/**/ntl_h16_weights', recursive=True)); print('DATA', DATA, '| weights', W)\n"
    "for w in W[:1]:\n    for r in sorted(os.listdir(w)): print(r, sorted(os.listdir(os.path.join(w, r))))\n" % a.stop_h,
    pipe_src,
    '%%writefile astyle_h16.py\n' + code,
    "import subprocess, sys\nos.makedirs('/kaggle/working/astyle', exist_ok=True)\n"
    "cmd = [sys.executable, '-u', 'astyle_h16.py', '--data', DATA, '--out', '/kaggle/working/astyle', '--t0', str(T0), '--stop_h', '%.2f', '--runs', '%s', '--weights', W[0]]\n"
    "with open('/kaggle/working/astyle/run.log', 'w') as fh:\n"
    "    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)\n"
    "    for line in proc.stdout:\n"
    "        fh.write(line); fh.flush()\n"
    "        if 'Warning' not in line and 'warn' not in line: print(line, end='', flush=True)\n"
    "    rc = proc.wait()\n"
    "print('astyle exit code', rc, 'wall', round(time.time() - T0), 's')\n"
    "for f in sorted(os.listdir('/kaggle/working/astyle')): print(f, os.path.getsize('/kaggle/working/astyle/' + f))\n"
    "for f in ('astyle_h16.py', 'pipe.py'):\n    os.remove(f)\n" % (a.stop_h, a.runs),
]
nb = {'cells': [{'cell_type': 'code', 'execution_count': None, 'metadata': {}, 'outputs': [], 'source': c.splitlines(keepends=True)} for c in cells],
      'metadata': {'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'}, 'language_info': {'name': 'python'}}, 'nbformat': 4, 'nbformat_minor': 4}
K = HERE / 'kernel_astyle'; K.mkdir(exist_ok=True); name = SLUG.split('/')[1]
(K / f'{name}.ipynb').write_text(json.dumps(nb, indent=1, ensure_ascii=False))
meta = {'id': SLUG, 'title': name, 'code_file': f'{name}.ipynb', 'language': 'python', 'kernel_type': 'notebook', 'is_private': True, 'enable_gpu': True, 'enable_tpu': False,
        'enable_internet': False, 'keywords': [], 'dataset_sources': ['dhruvtibarewal/nlm-l24-adapters-v5'], 'kernel_sources': [TPU_SLUG], 'competition_sources': ['name-that-llm'],
        'model_sources': ['qwen-lm/qwen-3/Transformers/8b-base/1', 'alexchilton/llama-3-1-8b-base/Transformers/default/1', 'qwen-lm/qwen-3/Transformers/14b-base/1'],
        'machine_shape': 'NvidiaTeslaT4'}
(K / 'kernel-metadata.json').write_text(json.dumps(meta, indent=2) + '\n')
am = json.loads((A_NB.parent / 'kernel-metadata.json').read_text()); assert set(meta['model_sources']) <= set(am['model_sources'])
print('kernel_astyle', hashlib.sha256((K / f'{name}.ipynb').read_bytes()).hexdigest()[:16], '| stop', a.stop_h, '| runs', a.runs, '| l24_probe body = H7: True')
