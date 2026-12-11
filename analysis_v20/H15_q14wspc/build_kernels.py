"""v20-H15 확인 커널 빌드: kernel_q14fp16chk/ (노트북 + kernel-metadata.json) + l24_diff.txt + build_record.json. push 없음(S1).

    .venv/bin/python analysis_v20/H15_q14wspc/build_kernels.py [--stop-h 0.45]

쓰는 때(design 5장): PC fp16 스트리밍이 OOM · 오류이거나 K0 (b)를 두 번 못 넘겼을 때만. 우리 어댑터는 S1이 데이터셋
`blkbeansoymilk/ntl-v20h15-q14ws`(폴더 q14v5ws_f0/: adapter_config.json · adapter_model.safetensors · heads.pt)로 올린 뒤 push.
셀 0: 시각 T0, 입력 경로.  셀 1: A 셀 11 `pipe.py` 바이트 그대로(%%writefile).  셀 2: %%writefile probe_q14.py.
셀 3: probe_q14.py 실행(stdout → 노트북 로그 + /kaggle/working/q14chk/run.log), 출력 목록.
"""
import argparse
import difflib
import hashlib
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
A_NB = ROOT / 'analysis_v19/H3_pool20/kernel_Av20c/ntl-v19-h3-av20c.ipynb'
A_SHA = '9f4574d043392b73064ec4c58cb3fe8c2af006a6425edad6c196131a18dc58bb'   # Av20c v1 (LB 0.729, git bbe99b0)
SLUG = 'blkbeansoymilk/ntl-v20-h15-q14chk'
OUR_DS = 'blkbeansoymilk/ntl-v20h15-q14ws'
KDIR = HERE / 'kernel_q14fp16chk'
ap = argparse.ArgumentParser()
ap.add_argument('--stop-h', type=float, default=0.45)   # 첫 셀 기준. 14B 27층 fp16 적재(두 벌 시도 → 한 벌 나눔) 약 5 ~ 8분 + 1,080행 × 0.2 ~ 0.3 s
a = ap.parse_args()

raw = A_NB.read_bytes()
assert hashlib.sha256(raw).hexdigest() == A_SHA, 'A 노트북 바이트가 기록과 다름'
A = json.loads(raw)
src = lambda i: ''.join(A['cells'][i]['source'])  # noqa: E731
pipe_src = src(11)
assert pipe_src.startswith('%%writefile pipe.py\n') and 'def spans_devices' in pipe_src
assert pipe_src[len('%%writefile pipe.py\n'):] == (HERE / 'pipe.py').read_text(), 'pipe.py 사본이 A 셀 11과 다름'
infer = src(23)
q14 = re.search(r'\{"name": "q14v5".*?\},', src(26)).group(0)
assert '"keep": 27, "layers": LAYERS, "w": 3.0, "bs": 8, "max_len": 384, "twin": 0.35, "gauss": 0.70' in q14, q14
assert 'LAYERS = [2, 4, 6, 8, 12, 16, 20, 24]' in src(26)

probe = (HERE / 'probe_q14.py').read_text()
a_fn = infer[infer.index('@torch.no_grad()\ndef l24_predict'):infer.index('def gpu_mem')]
b_fn = probe[probe.index('@torch.no_grad()\ndef l24_probe'):probe.index('try:\n    l24_probe(')]
h7 = (ROOT / 'analysis_v20/H7_v5fold/probe_v5.py').read_text()
h7_fn = h7[h7.index('@torch.no_grad()\ndef l24_probe'):h7.index('try:\n    l24_probe(')]
assert b_fn == h7_fn, 'l24_probe 몸통이 H7과 달라짐'
diff = list(difflib.unified_diff(a_fn.splitlines(), b_fn.splitlines(), 'A infer.py l24_predict', 'H15 probe_q14.py l24_probe', lineterm='', n=1))
(HERE / 'l24_diff.txt').write_text('\n'.join(diff) + '\n')

cells = [
    "# v20-H15 (ours): q14v5 fp16 A-style check (public q14v5_f0 + our q14v5ws_f0, B0 fold 0). T0 = first cell; stop %.2fh "
    "(design analysis_v20/H15_q14wspc/design.md 5장)\n"
    "import os, time, glob\nT0 = time.time()\n"
    "DATA = next(p for p in ['/kaggle/input/competitions/name-that-llm', '/kaggle/input/name-that-llm'] if os.path.exists(p + '/train.csv'))\n"
    "print('DATA', DATA, 'T0', T0)\n"
    "print('q14v5 heads', sorted(glob.glob('/kaggle/input/**/q14v5*_f0/heads.pt', recursive=True)))\n"
    "print('qwen3 14b-base configs', [c for c in glob.glob('/kaggle/input/**/config.json', recursive=True) if '/14b-base/' in c.lower()])\n" % a.stop_h,
    pipe_src,
    '%%writefile probe_q14.py\n' + probe,
    "import subprocess, sys\nos.makedirs('/kaggle/working/q14chk', exist_ok=True)\n"
    "cmd = [sys.executable, '-u', 'probe_q14.py', '--data', DATA, '--out', '/kaggle/working/q14chk', '--t0', str(T0), '--stop_h', '%.2f', '--fold', '0']\n"
    "with open('/kaggle/working/q14chk/run.log', 'w') as fh:\n"
    "    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)\n"
    "    for line in proc.stdout:\n"
    "        fh.write(line); fh.flush()\n"
    "        if 'Warning' not in line and 'warn' not in line: print(line, end='', flush=True)\n"
    "    rc = proc.wait()\n"
    "print('probe exit code', rc, 'wall', round(time.time() - T0), 's')\n"
    "for f in sorted(os.listdir('/kaggle/working/q14chk')): print(f, os.path.getsize('/kaggle/working/q14chk/' + f))\n"
    "for f in ('probe_q14.py', 'pipe.py'):\n    os.remove(f)\n" % a.stop_h,
]
nb = {'cells': [{'cell_type': 'code', 'execution_count': None, 'metadata': {}, 'outputs': [], 'source': c.splitlines(keepends=True)} for c in cells],
      'metadata': {'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'}, 'language_info': {'name': 'python'}},
      'nbformat': 4, 'nbformat_minor': 4}
KDIR.mkdir(exist_ok=True)
name = SLUG.split('/')[1]
(KDIR / f'{name}.ipynb').write_text(json.dumps(nb, indent=1, ensure_ascii=False))
meta = {'id': SLUG, 'title': name, 'code_file': f'{name}.ipynb', 'language': 'python', 'kernel_type': 'notebook', 'is_private': True,
        'enable_gpu': True, 'enable_tpu': False, 'enable_internet': False, 'keywords': [],
        'dataset_sources': ['dhruvtibarewal/nlm-l24-adapters-v5', OUR_DS], 'kernel_sources': [], 'competition_sources': ['name-that-llm'],
        'model_sources': ['qwen-lm/qwen-3/Transformers/14b-base/1'], 'machine_shape': 'NvidiaTeslaT4'}
(KDIR / 'kernel-metadata.json').write_text(json.dumps(meta, indent=2) + '\n')
am = json.loads((A_NB.parent / 'kernel-metadata.json').read_text())
for k in ('model_sources', 'competition_sources'):
    assert set(meta[k]) <= set(am[k]), (k, meta[k], am[k])
assert 'dhruvtibarewal/nlm-l24-adapters-v5' in am['dataset_sources']
assert 'docker_image' not in meta and 'docker_image_pinning_type' not in meta
assert pipe_src == ''.join(nb['cells'][1]['source'])
ipynb = (KDIR / f'{name}.ipynb').read_bytes()
rec = {'slug': SLUG, 'our_dataset_needed': OUR_DS, 'stop_h_from_first_cell': a.stop_h, 'a_ipynb_sha256': A_SHA,
       'pipe_cell_identical_to_A_cell11': True, 'l24_probe_body_identical_to_H7': True,
       'probe_sha256': hashlib.sha256(probe.encode()).hexdigest(), 'ipynb_bytes': len(ipynb), 'ipynb_sha256': hashlib.sha256(ipynb).hexdigest(),
       'q14v5_spec_A_cell26': q14, 'push': 'S1 only, after uploading OUR_DS; PC fp16 stream failed is the only trigger (design 5장)'}
(HERE / 'build_record.json').write_text(json.dumps(rec, indent=1, ensure_ascii=False) + '\n')
print(json.dumps(rec, indent=1, ensure_ascii=False))
print('== BUILD OK')
