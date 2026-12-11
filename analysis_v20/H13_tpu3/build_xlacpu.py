"""v20-H13: Kaggle CPU 커널(쿼터 0) ntl-v20-h13-xlacpu — torch_xla 2.8.0(= Kaggle TPU 이미지 torch 2.8.0)을 깔고 PJRT CPU 가상 장치 8개에서
TPU3 노트북의 코드 길(ntl_spmd.py backend spmd: xr.use_spmd, 메시 (4 데이터, 2 모델), 파라미터별 나누기 주석 → stage 1 → stage 2 6일 차례로
→ A 꼴 내보내기 → 결과 셀)을 작은 Qwen3(30층, hidden 32, 머리 4·kv 2, 진짜 Qwen3 토크나이저)로 끝까지 돌리고(bf16),
그다음 **나누기 일치**(design 9장): equiv_test.py --mode spmd = (a) SPMD 나눈 판 vs (b) 나누지 않은 판(torch CPU), fp32·dropout 0, max |Δ| ≤ 1e-2.
    python3 analysis_v20/H13_tpu3/build_xlacpu.py
"""
import json
from pathlib import Path
H = Path(__file__).resolve().parent
src = lambda f: (H / 'src' / f).read_text()
setup = r'''import subprocess, sys, os, time
t = time.time()
subprocess.run([sys.executable, '-m', 'pip', 'uninstall', '-y', '-q', 'torchaudio', 'torchvision'], capture_output=True)   # built for the image's torch: break transformers imports
for args in (['torch==2.8.0', '--index-url', 'https://download.pytorch.org/whl/cpu'], ['torch_xla==2.8.0'], ['transformers>=4.51,<5.13', 'safetensors', 'huggingface_hub', 'pyarrow']):
    r = subprocess.run([sys.executable, '-m', 'pip', 'install', '-q'] + args, capture_output=True, text=True); print(args[0], 'exit', r.returncode, r.stderr[-800:])
print('setup %.0f s' % (time.time() - t))
# which env gives 8 virtual CPU devices under SPMD? (CPU_NUM_DEVICES, else the XLA host-platform flag)
probe = r"""
import numpy as np, torch, torch_xla, torch_xla.core.xla_model as xm, torch_xla.runtime as xr
xr.use_spmd(); import torch_xla.distributed.spmd as xs
n = xr.global_runtime_device_count(); print('SPMD devices', n, 'torch', torch.__version__, 'torch_xla', torch_xla.__version__)
mesh = xs.Mesh(np.arange(n), (n // 2, 2), ('data', 'model'))
torch.manual_seed(0); a = torch.randn(16, 32); w = torch.randn(64, 32)
ad = a.to(xm.xla_device()); wd = torch.nn.Parameter(w.to(xm.xla_device())); xs.mark_sharding(wd, mesh, ('model', None)); xs.mark_sharding(ad, mesh, ('data', None))
y = (ad @ wd.t()).relu().sum(1); xm.mark_step(); print('sharding', torch_xla._XLAC._get_xla_sharding_spec(wd)); print('max diff vs cpu', float((y.cpu() - (a @ w.t()).relu().sum(1)).abs().max()))
"""
CHOSEN = None
for extra in (dict(CPU_NUM_DEVICES='8'), dict(XLA_FLAGS='--xla_force_host_platform_device_count=8'), dict(CPU_NUM_DEVICES='8', XLA_FLAGS='--xla_force_host_platform_device_count=8')):
    r = subprocess.run([sys.executable, '-c', probe], capture_output=True, text=True, env=dict(os.environ, PJRT_DEVICE='CPU', **extra))
    print(extra, 'exit', r.returncode, r.stdout, r.stderr[-1200:])
    if r.returncode == 0 and 'SPMD devices 8' in r.stdout: CHOSEN = extra; break
print('CHOSEN', CHOSEN)
import json; json.dump(CHOSEN, open('/kaggle/working/spmd_env.json', 'w'))
'''
tiny = r'''import subprocess, sys
code = r"""
import torch
from huggingface_hub import hf_hub_download
from transformers import AutoTokenizer, Qwen3Config, Qwen3Model
d = '/kaggle/temp/tokq'
for f in ('tokenizer.json', 'tokenizer_config.json', 'vocab.json', 'merges.txt'): hf_hub_download('Qwen/Qwen3-14B-Base', f, local_dir=d)
tok = AutoTokenizer.from_pretrained(d); torch.manual_seed(0)
cfg = Qwen3Config(vocab_size=len(tok), hidden_size=32, intermediate_size=64, num_hidden_layers=30, num_attention_heads=4, num_key_value_heads=2,
                  head_dim=8, max_position_embeddings=512, tie_word_embeddings=False, architectures=['Qwen3Model'])
m = Qwen3Model(cfg)
with torch.no_grad(): m.norm.weight.copy_(torch.rand_like(m.norm.weight) + 0.5)
m.to(torch.bfloat16).save_pretrained('/kaggle/temp/tinyq14', safe_serialization=True, max_shard_size='60KB'); tok.save_pretrained('/kaggle/temp/tinyq14'); print('tiny model ok', len(tok))
"""
r = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True); print(r.stdout, r.stderr[-1500:])
'''
run = r'''import subprocess, sys, os, glob, json, time
CH = json.load(open('/kaggle/working/spmd_env.json'))
checks = dict(spmd_8_devices=CH is not None); rep = dict(spmd_env=CH)
if CH:
    os.environ.update(CH)
    env = dict(os.environ, H12_QUICK='1', H12_REQUIRE_XLA='1', H12_PJRT_DEVICE='CPU', PJRT_DEVICE='CPU', H13_BACKEND='spmd', H13_TP='2',
               H12_MODEL_PATH_qwen3_14b='/kaggle/temp/tinyq14', H12_QUICK_TRAIN='50', H12_QUICK_POOL='20', H12_TIME_LIMIT_H='6.0', H12_WORK='/kaggle/temp/ntl_h13_tpu',
               H13_MAXTOK='128', H13_BUCKETS='64,128', H12_THREADS='4')
    t = time.time()
    r = subprocess.run([sys.executable, '-u', 'main_all.py'], env=env, capture_output=True, text=True)
    out = r.stdout + r.stderr; open('/kaggle/working/main_all.log', 'w').write(out)
    print('\n'.join(out.splitlines()[-60:])); print('main_all exit', r.returncode, '%.0f s' % (time.time() - t))
    os.makedirs('/kaggle/working/work_logs', exist_ok=True)
    for f in glob.glob('/kaggle/temp/ntl_h13_tpu/logs/*.log') + glob.glob('/kaggle/temp/ntl_h13_tpu/runs/*.json'): subprocess.run(['cp', f, '/kaggle/working/work_logs/'])
    A = {rn: sorted(os.path.basename(x) for x in glob.glob('/kaggle/working/ntl_h13_weights/%s/%s*' % (rn, rn)) if os.path.isdir(x)) for rn in ('q14v5', 'q14v5e2')}
    sp = [l for l in out.splitlines() if l.startswith('[sp')]
    checks.update(main_exit0=r.returncode == 0, mesh_4x2=any('devices 8, mesh 4x2' in l for l in sp), split_tensors=any(' tensors split' in l and ' 0 tensors split' not in l for l in sp),
                  a_folders=all(A[rn] == [rn] + ['%s_f%d' % (rn, k) for k in range(5)] for rn in A),
                  oof=all(os.path.exists('/kaggle/working/ntl_h13_tpu/%s/oof.npz' % rn) for rn in A), no_traceback='Traceback' not in out)
    rep.update(A=A, sp=sp[:14] + sp[-8:])
    # the split equivalence (design 9): fp32, dropout 0, SPMD mesh 4x2 vs not split, same seeds / rows
    t = time.time()
    r2 = subprocess.run([sys.executable, '-u', 'equiv_test.py', '--scratch', '/kaggle/temp/eq', '--work', '/kaggle/temp/ntl_h13_tpu', '--mode', 'spmd', '--src', '.'], capture_output=True, text=True,
                        env=dict(os.environ, PJRT_DEVICE='CPU'))
    o2 = r2.stdout + r2.stderr; open('/kaggle/working/equiv_spmd.log', 'w').write(o2); print(o2[-5000:]); print('equiv exit', r2.returncode, '%.0f s' % (time.time() - t))
    checks.update(split_equivalence='EQUIVALENCE (spmd) PASS' in o2)
    rep['equiv'] = [l for l in o2.splitlines() if 'max |dlogp|' in l or 'sensitivity' in l or 'EQUIVALENCE' in l]
rep['checks'] = checks; json.dump(rep, open('/kaggle/working/xlacpu_report.json', 'w'), indent=1)
print(json.dumps(rep, indent=1)); print('== XLACPU PASS' if all(checks.values()) else '== XLACPU FAIL')
'''
md = '# v20-H13 Kaggle CPU check of the TPU3 torch_xla SPMD code path (PJRT CPU, 8 virtual devices, mesh 4 data x 2 model, tiny Qwen3) + split equivalence. Code as kernel ntl-v20-h13-tpu3.'
cell = lambda t, s: dict(cell_type=t, metadata={}, source=s.splitlines(True), **({'outputs': [], 'execution_count': None} if t == 'code' else {}))
allpy = src('main_prep.py') + '\n' + src('main_queue.py') + '\n' + src('main_results.py')
cells = [cell('markdown', md), cell('code', setup), cell('code', tiny), cell('code', '%%writefile cl6_load.py\n' + src('cl6_load.py')),
         cell('code', '%%writefile ntl_spmd.py\n' + src('ntl_spmd.py')), cell('code', '%%writefile main_all.py\n' + allpy),
         cell('code', '%%writefile equiv_test.py\n' + (H / 'equiv_test.py').read_text()), cell('code', run)]
nb = dict(cells=cells, metadata=dict(kernelspec=dict(display_name='Python 3', language='python', name='python3'), language_info=dict(name='python')), nbformat=4, nbformat_minor=5)
d = H / 'kernel_xlacpu'; d.mkdir(exist_ok=True)
slug = 'ntl-v20-h13-xlacpu'
json.dump(nb, open(d / (slug + '.ipynb'), 'w'), indent=1)
meta = {"id": "blkbeansoymilk/" + slug, "title": slug, "code_file": slug + ".ipynb", "language": "python", "kernel_type": "notebook", "is_private": True,
        "enable_gpu": False, "enable_tpu": False, "enable_internet": True, "keywords": [], "dataset_sources": ["blkbeansoymilk/ntl-v20h12-data"],
        "kernel_sources": [], "competition_sources": ["name-that-llm"], "model_sources": []}
json.dump(meta, open(d / 'kernel-metadata.json', 'w'), indent=2)
print(d / (slug + '.ipynb'))
