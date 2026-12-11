"""v20-H12: Kaggle CPU 커널(쿼터 0) ntl-v20-h12-xlacpu — torch_xla 2.8.0(= Kaggle TPU 이미지 torch 2.8.0)을 깔고 PJRT_DEVICE=CPU로
TPU2 노트북의 코드 길(ntl_dp.py backend xla: torch_xla.launch, xm.reduce_gradients, mesh_reduce, rendezvous, collective_broadcast,
torch_xla checkpoint + bf16 autocast → ntl_tpu.py stage 2 on XLA → A 꼴 내보내기 → 결과 셀)을 작은 Qwen3(26층, hidden 32, 진짜 Qwen3 토크나이저)로 끝까지 돌린다.
PJRT CPU는 프로세스 1개(world 1)라 rank 사이 all-reduce는 여기서 못 본다(그 짝 맞춤은 CPU gloo 시험 dp_equiv_test.py).
    python3 analysis_v20/H12_tpu2/build_xlacpu.py
"""
import json
from pathlib import Path
H = Path(__file__).resolve().parent
src = lambda f: (H / 'src' / f).read_text()
setup = r'''import subprocess, sys, os, time
t = time.time()
subprocess.run([sys.executable, '-m', 'pip', 'uninstall', '-y', '-q', 'torchaudio', 'torchvision'], capture_output=True)   # built for the image's torch 2.11: break transformers imports
for args in (['torch==2.8.0', '--index-url', 'https://download.pytorch.org/whl/cpu'], ['torch_xla==2.8.0'], ['transformers>=4.51,<5.13', 'safetensors', 'huggingface_hub', 'pyarrow']):
    r = subprocess.run([sys.executable, '-m', 'pip', 'install', '-q'] + args, capture_output=True, text=True); print(args[0], 'exit', r.returncode, r.stderr[-800:])
r = subprocess.run([sys.executable, '-c', 'import torch, torch_xla, transformers; import torch_xla.core.xla_model as xm; print("torch", torch.__version__, "torch_xla", torch_xla.__version__, "transformers", transformers.__version__, "launch", hasattr(torch_xla, "launch"), "collective_broadcast", hasattr(xm, "collective_broadcast"), "reduce_gradients", hasattr(xm, "reduce_gradients"), "mesh_reduce", hasattr(xm, "mesh_reduce"))'],
                   capture_output=True, text=True, env=dict(os.environ, PJRT_DEVICE='CPU')); print(r.stdout, r.stderr[-1500:])
print('setup %.0f s' % (time.time() - t))
'''
tiny = r'''import subprocess, sys
code = r"""
import torch
from huggingface_hub import hf_hub_download
from transformers import AutoTokenizer, Qwen3Config, Qwen3Model
d = '/kaggle/temp/tokq'
for f in ('tokenizer.json', 'tokenizer_config.json', 'vocab.json', 'merges.txt'): hf_hub_download('Qwen/Qwen3-8B-Base', f, local_dir=d)
tok = AutoTokenizer.from_pretrained(d); torch.manual_seed(0)
cfg = Qwen3Config(vocab_size=len(tok), hidden_size=32, intermediate_size=64, num_hidden_layers=26, num_attention_heads=2, num_key_value_heads=1,
                  head_dim=16, max_position_embeddings=512, tie_word_embeddings=False, architectures=['Qwen3Model'])
m = Qwen3Model(cfg)
with torch.no_grad(): m.norm.weight.copy_(torch.rand_like(m.norm.weight) + 0.5)
m.to(torch.bfloat16).save_pretrained('/kaggle/temp/tinyq', safe_serialization=True); tok.save_pretrained('/kaggle/temp/tinyq'); print('tiny model ok', len(tok))
"""
r = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True); print(r.stdout, r.stderr[-1500:])
'''
run = r'''import subprocess, sys, os, glob, json, time
env = dict(os.environ, H12_QUICK='1', H12_REQUIRE_XLA='1', H12_PJRT_DEVICE='CPU', PJRT_DEVICE='CPU', H12_DP_BACKEND='xla', H12_QUICK_RUNS='q8v5',
           H12_MODEL_PATH_qwen3_8b='/kaggle/temp/tinyq', H12_QUICK_TRAIN='50', H12_QUICK_POOL='10', H12_RAM_MIN_FREE_GB='1', H12_START_GAP_S='1',
           H12_TIME_LIMIT_H='2.5', H12_WORK='/kaggle/temp/ntl_h12_tpu')
t = time.time()
r = subprocess.run([sys.executable, '-u', 'main_all.py'], env=env, capture_output=True, text=True)
out = r.stdout + r.stderr; open('/kaggle/working/main_all.log', 'w').write(out)
print('\n'.join(out.splitlines()[-80:])); print('main_all exit', r.returncode, '%.0f s' % (time.time() - t))
os.makedirs('/kaggle/working/work_logs', exist_ok=True)
for f in glob.glob('/kaggle/temp/ntl_h12_tpu/logs/*.log') + glob.glob('/kaggle/temp/ntl_h12_tpu/runs/*.json'): subprocess.run(['cp', f, '/kaggle/working/work_logs/'])
A = sorted(os.path.basename(x) for x in glob.glob('/kaggle/working/ntl_h12_weights/q8v5/q8v5*'))
s1 = os.path.exists('/kaggle/temp/ntl_h12_tpu/runs/q8v5_s1_done.json'); oof = os.path.exists('/kaggle/working/ntl_h12_tpu/q8v5/oof.npz')
dp_lines = [l for l in out.splitlines() if l.startswith('[dp')]
checks = dict(exit0=r.returncode == 0, tiny_model=os.path.exists('/kaggle/temp/tinyq/config.json'), stage1_xla_done=s1, a_folders=A == ['q8v5'] + ['q8v5_f%d' % k for k in range(5)], oof=oof,
              dp_on_xla=any('xla:' in l.lower() or 'on xla' in l.lower() for l in dp_lines), no_traceback='Traceback' not in out)
rep = dict(checks=checks, A=A, dp=dp_lines[:12] + dp_lines[-6:]); json.dump(rep, open('/kaggle/working/xlacpu_report.json', 'w'), indent=1)
print(json.dumps(rep, indent=1)); print('== XLACPU PASS' if all(checks.values()) else '== XLACPU FAIL')
'''
md = '# v20-H12 Kaggle CPU check of the TPU2 torch_xla code path (PJRT_DEVICE=CPU, tiny Qwen3). Code as kernel ntl-v20-h12-tpu2.'
cell = lambda t, s: dict(cell_type=t, metadata={}, source=s.splitlines(True), **({'outputs': [], 'execution_count': None} if t == 'code' else {}))
allpy = src('main_prep.py') + '\n' + src('main_queue.py') + '\n' + src('main_results.py')
cells = [cell('markdown', md), cell('code', setup), cell('code', tiny), cell('code', '%%writefile cl6_load.py\n' + src('cl6_load.py')),
         cell('code', '%%writefile ntl_tpu.py\n' + src('ntl_tpu.py')), cell('code', '%%writefile ntl_dp.py\n' + src('ntl_dp.py')),
         cell('code', '%%writefile main_all.py\n' + allpy), cell('code', run)]
nb = dict(cells=cells, metadata=dict(kernelspec=dict(display_name='Python 3', language='python', name='python3'), language_info=dict(name='python')), nbformat=4, nbformat_minor=5)
d = H / 'kernel_xlacpu'; d.mkdir(exist_ok=True)
slug = 'ntl-v20-h12-xlacpu'
json.dump(nb, open(d / (slug + '.ipynb'), 'w'), indent=1)
meta = {"id": "blkbeansoymilk/" + slug, "title": slug, "code_file": slug + ".ipynb", "language": "python", "kernel_type": "notebook", "is_private": True,
        "enable_gpu": False, "enable_tpu": False, "enable_internet": True, "keywords": [], "dataset_sources": ["blkbeansoymilk/ntl-v20h12-data"],
        "kernel_sources": [], "competition_sources": ["name-that-llm"], "model_sources": []}
json.dump(meta, open(d / 'kernel-metadata.json', 'w'), indent=2)
print(d / (slug + '.ipynb'))
