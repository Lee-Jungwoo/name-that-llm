"""v20-H7 커널 빌드: kernel_v5fold/ (노트북 + kernel-metadata.json) + l24_diff.txt + build_record.json.

셀 0: 시각 T0, 데이터 경로.  셀 1: A 셀 11 `pipe.py` 바이트 그대로(%%writefile).  셀 2: %%writefile probe_v5.py.
셀 3: probe_v5.py 실행(stdout → 노트북 로그 + /kaggle/working/v5fold/run.log), 출력 목록.
"""
import difflib, hashlib, json, re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
A_NB = ROOT / 'analysis_v19/H3_pool20/kernel_Av20c/ntl-v19-h3-av20c.ipynb'
A_SHA = '9f4574d043392b73064ec4c58cb3fe8c2af006a6425edad6c196131a18dc58bb'   # Av20c v1 (LB 0.729, git bbe99b0)
SLUG = 'blkbeansoymilk/ntl-v20-h7-v5fold2'   # R45: v1 QUEUED 10분 → 새 슬러그(+ R30′ 로컬 복사)
STOP_H = 0.70   # 첫 셀 기준. 컨테이너 시작·끝 정리 약 2~3분을 더해 쿼터 0.75h 안(design 시간 장부)
KDIR = HERE / 'kernel_v5fold2'

raw = A_NB.read_bytes()
assert hashlib.sha256(raw).hexdigest() == A_SHA, 'A 노트북 바이트가 기록과 다름'
A = json.loads(raw)
src = lambda i: ''.join(A['cells'][i]['source'])
pipe_src = src(11)
assert pipe_src.startswith('%%writefile pipe.py\n') and 'def spans_devices' in pipe_src
infer = src(23)
assert infer.startswith('%%writefile infer.py\n')
q8 = re.search(r'\{"name": "q8v5".*?\},', src(26)).group(0)
assert '"keep": 24, "layers": LAYERS, "w": 2.0, "bs": 16, "max_len": 384' in q8 and '"dp": True' in q8, q8
assert 'LAYERS = [2, 4, 6, 8, 12, 16, 20, 24]' in src(26)

probe = (HERE / 'probe_v5.py').read_text()
# l24 diff: A l24_predict(정의 줄 ~ return) vs 우리 l24_probe
a_fn = infer[infer.index('@torch.no_grad()\ndef l24_predict'):infer.index('def gpu_mem')]
b_fn = probe[probe.index('@torch.no_grad()\ndef l24_probe'):probe.index('try:\n    l24_probe(')]
diff = list(difflib.unified_diff(a_fn.splitlines(), b_fn.splitlines(), 'A infer.py l24_predict', 'H7 probe_v5.py l24_probe', lineterm='', n=1))
(HERE / 'l24_diff.txt').write_text('\n'.join(diff) + '\n')
# 공백만 다른 줄(들여쓰기 한 칸)은 같은 줄로 셈
norm = lambda s: [l.strip() for l in s.splitlines() if l.strip()]
sm = difflib.SequenceMatcher(None, norm(a_fn), norm(b_fn), autojunk=False)
same = sum(b.size for b in sm.get_matching_blocks())
print(f'l24 lines A {len(norm(a_fn))} / H7 {len(norm(b_fn))}, same after strip {same}')

cells = [
    "# v20-H7 (ours): v5 adapter fold probe. T0 = first cell; stop %.2fh from here (design analysis_v20/H7_v5fold/design.md)\n"
    "import os, time, glob\nT0 = time.time()\n"
    "DATA = next(p for p in ['/kaggle/input/competitions/name-that-llm', '/kaggle/input/name-that-llm'] if os.path.exists(p + '/train.csv'))\n"
    "print('DATA', DATA, 'T0', T0)\n"
    "print('q8v5 fold heads', sorted(glob.glob('/kaggle/input/**/q8v5_f*/heads.pt', recursive=True)))\n"
    "print('qwen3 8b-base configs', [c for c in glob.glob('/kaggle/input/**/config.json', recursive=True) if '/8b-base/' in c.lower()])\n" % STOP_H,
    pipe_src,
    '%%writefile probe_v5.py\n' + probe,
    "import subprocess, sys\nos.makedirs('/kaggle/working/v5fold', exist_ok=True)\n"
    "cmd = [sys.executable, '-u', 'probe_v5.py', '--data', DATA, '--out', '/kaggle/working/v5fold', '--t0', str(T0), '--stop_h', '%.2f']\n"
    "with open('/kaggle/working/v5fold/run.log', 'w') as fh:\n"
    "    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)\n"
    "    for line in proc.stdout:\n"
    "        fh.write(line); fh.flush()\n"
    "        if 'Warning' not in line and 'warn' not in line: print(line, end='', flush=True)\n"
    "    rc = proc.wait()\n"
    "print('probe exit code', rc, 'wall', round(time.time() - T0), 's')\n"
    "for f in sorted(os.listdir('/kaggle/working/v5fold')): print(f, os.path.getsize('/kaggle/working/v5fold/' + f))\n"
    "for f in ('probe_v5.py', 'pipe.py'):\n    os.remove(f)\n" % STOP_H,
]
nb = {'cells': [{'cell_type': 'code', 'execution_count': None, 'metadata': {}, 'outputs': [], 'source': c.splitlines(keepends=True)} for c in cells],
      'metadata': {'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'}, 'language_info': {'name': 'python'}},
      'nbformat': 4, 'nbformat_minor': 4}
KDIR.mkdir(exist_ok=True)
name = SLUG.split('/')[1]
(KDIR / f'{name}.ipynb').write_text(json.dumps(nb, indent=1, ensure_ascii=False))
meta = {'id': SLUG, 'title': name, 'code_file': f'{name}.ipynb', 'language': 'python', 'kernel_type': 'notebook', 'is_private': True,
        'enable_gpu': True, 'enable_tpu': False, 'enable_internet': False, 'keywords': [],
        'dataset_sources': ['dhruvtibarewal/nlm-l24-adapters-v5'], 'kernel_sources': [], 'competition_sources': ['name-that-llm'],
        'model_sources': ['qwen-lm/qwen-3/Transformers/8b-base/1'], 'machine_shape': 'NvidiaTeslaT4'}
(KDIR / 'kernel-metadata.json').write_text(json.dumps(meta, indent=2) + '\n')
# 입력은 A 메타데이터의 부분집합이어야 함(새 외부 자료 0)
am = json.loads((A_NB.parent / 'kernel-metadata.json').read_text())
for k in ('dataset_sources', 'model_sources', 'competition_sources'):
    assert set(meta[k]) <= set(am[k]), k
assert 'docker_image' not in meta and 'docker_image_pinning_type' not in meta
assert pipe_src == ''.join(nb['cells'][1]['source'])
ipynb = (KDIR / f'{name}.ipynb').read_bytes()
rec = {'slug': SLUG, 'stop_h_from_first_cell': STOP_H, 'a_ipynb_sha256': A_SHA, 'pipe_cell_bytes': len(pipe_src.encode()),
       'pipe_cell_identical_to_A_cell11': True, 'probe_bytes': len(probe.encode()), 'probe_sha256': hashlib.sha256(probe.encode()).hexdigest(),
       'ipynb_bytes': len(ipynb), 'ipynb_sha256': hashlib.sha256(ipynb).hexdigest(), 'inputs': 3,
       'l24_lines_A': len(norm(a_fn)), 'l24_lines_H7': len(norm(b_fn)), 'l24_same_lines_after_strip': same, 'q8v5_spec_A_cell26': q8}
(HERE / 'build_record.json').write_text(json.dumps(rec, indent=1, ensure_ascii=False) + '\n')
print(json.dumps(rec, indent=1, ensure_ascii=False))
print('== BUILD OK')
