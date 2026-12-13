"""v21-H57 R80 서버 CPU dry-run: 고친 H55 probe_l24.py(feats_q8 꼴 적재)를 가짜 작은 Qwen3로 끝까지 돌린다.
가짜 베이스 = Qwen3-8B-Base config(HF 캐시) 그대로에 폭만 줄임(hidden 64 · 28층 > keep 24 · 진짜 토크나이저), 무작위 가중치 fp16 저장.
가짜 어댑터 f0..f4 = 진짜 q8v7 어댑터와 같은 키 꼴(base_model.model.layers.N.<mlp|self_attn>.<proj>.lora_A/B.weight, r 16, alpha 32,
 0~27층 → keep 밖 24~27층은 건너뛰기 시험), heads.pt(norms 0..7 · plain · centered), meta.json(진짜 q8v7 cfg, labels 순서는 섞음 → perm 시험).
f1 = f0 복사 → 병합·되돌리기가 가중치를 되돌리면 LP[0] ≈ LP[1]. 진짜 train.csv 앞 48행, --device cpu, 4 쿼터.
    PYTHONPATH=out/v21/H57/pylib out/venv_torch/venv/bin/python analysis_v21/H57_q8v7fix/tiny_dryrun.py > analysis_v21/H57_q8v7fix/logs/tiny_dryrun.log 2>&1
"""
import json, os, shutil, subprocess, sys, glob, time
import numpy as np, torch
from safetensors.torch import save_file
from transformers import AutoConfig, AutoModel
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
W = os.path.join(ROOT, 'out/v21/H57/tiny'); shutil.rmtree(W, ignore_errors=True); os.makedirs(W)
SNAP = glob.glob(os.path.expanduser('~/.cache/huggingface/hub/models--Qwen--Qwen3-8B-Base/snapshots/*/'))[0]
REAL = json.load(open(os.path.join(ROOT, 'out/v21/H55/pc_in/q8v7_f0/meta.json')))
RCFG = json.load(open(os.path.join(ROOT, 'out/v21/H55/pc_in/q8v7_f0/adapter_config.json')))
torch.manual_seed(0); g = torch.Generator().manual_seed(1)

base = os.path.join(W, 'base'); os.makedirs(base)
for f in ('tokenizer.json', 'tokenizer_config.json', 'vocab.json', 'merges.txt'): shutil.copy(os.path.join(SNAP, f), base)
cfg = AutoConfig.from_pretrained(SNAP)
cfg.hidden_size, cfg.intermediate_size, cfg.num_hidden_layers, cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim = 64, 96, 28, 4, 2, 16
if getattr(cfg, 'layer_types', None) is not None: cfg.layer_types = cfg.layer_types[:28]
m = AutoModel.from_config(cfg).to(torch.float16)
m.save_pretrained(base); print('tiny base', base, sum(p.numel() for p in m.parameters()), 'params', cfg.model_type, flush=True)
shapes = {n: tuple(mod.weight.shape) for n, mod in m.named_modules() if n.split('.')[-1] in RCFG['target_modules']}
del m

hid, L = cfg.hidden_size, REAL['cfg']['layers']
labs = list(REAL['labels']); rng = np.random.RandomState(3); labs_p = [labs[i] for i in rng.permutation(len(labs))]
ads = []
for k in range(5):
    d = os.path.join(W, f'q8tiny_f{k}'); os.makedirs(d); ads.append(d)
    if k == 1:
        for f in os.listdir(ads[0]): shutil.copy(os.path.join(ads[0], f), d)
        continue
    sd = {}
    for n, (o, i) in shapes.items():
        sd[f'base_model.model.{n}.lora_A.weight'] = torch.randn(RCFG['r'], i, generator=g) * 0.05
        sd[f'base_model.model.{n}.lora_B.weight'] = torch.randn(o, RCFG['r'], generator=g) * 0.05
    save_file(sd, os.path.join(d, 'adapter_model.safetensors'))
    json.dump(RCFG, open(os.path.join(d, 'adapter_config.json'), 'w'))
    H = {}
    for i in range(len(L)): H[f'norms.{i}.weight'] = 1 + 0.1 * torch.randn(hid, generator=g); H[f'norms.{i}.bias'] = 0.1 * torch.randn(hid, generator=g)
    for p in ('plain', 'centered'): H[f'{p}.weight'] = torch.randn(18, hid * len(L), generator=g) * 0.1; H[f'{p}.bias'] = torch.randn(18, generator=g) * 0.1
    torch.save(H, os.path.join(d, 'heads.pt'))
    json.dump(dict(cfg=REAL['cfg'], labels=labs_p), open(os.path.join(d, 'meta.json'), 'w'))
print('fake adapters', len(shapes), 'lora modules each (layers 0..27; 24..27 beyond keep)', flush=True)

out = os.path.join(W, 'out'); PY = sys.executable
cmd = [PY, '-u', os.path.join(ROOT, 'analysis_v21/H55_foldoof/probe_l24.py'), '--data', os.path.join(ROOT, 'data/name-that-llm'), '--out', out,
       '--t0', str(time.time()), '--stop_h', '0.25', '--quarters', '4', '--n_rows', '48', '--model_path', base, '--adapters', ','.join(ads),
       '--name', 'q8tiny', '--bs', '4', '--device', 'cpu']
env = dict(os.environ, TOKENIZERS_PARALLELISM='false', OMP_NUM_THREADS='1', NTL_PIPE_WORKERS='1', CUDA_VISIBLE_DEVICES='')
r = subprocess.run(cmd, env=env, capture_output=True, text=True); print(r.stdout[-6000:], r.stderr[-3000:], flush=True)
r2 = subprocess.run(cmd[:-2] + ['--device', 'cpu', '--embed_cpu', '1'], env=env, capture_output=True, text=True)
refused = r2.returncode != 0 and 'v21-H57' in r2.stderr

d = np.load(os.path.join(out, 'q8tiny_lp.npz')); lp = d['lp']
chk = dict(rc=r.returncode, done_marker='== H55 PROBE DONE 20/20' in r.stdout, done=int(d['done'].sum()), finite=bool(np.isfinite(lp).all()),
           lp_shape=list(lp.shape), rowsum_prob=float(np.abs(np.exp(lp).sum(-1) - 1).max()),
           f0_f1_maxdiff=float(np.abs(lp[0] - lp[1]).max()), f0_f2_maxdiff=float(np.abs(lp[0] - lp[2]).max()),
           skipped_logged='lora keys skipped' in r.stdout and 'lora keys skipped 0)' not in r.stdout,
           loaded_cpu='loaded on cpu, layers 24' in r.stdout, embed_cpu_refused=refused)
ok = (chk['rc'] == 0 and chk['done_marker'] and chk['done'] == 20 and chk['finite'] and chk['rowsum_prob'] < 1e-4 and chk['f0_f1_maxdiff'] < 0.02
      and chk['f0_f2_maxdiff'] > 0.05 and chk['skipped_logged'] and chk['loaded_cpu'] and chk['embed_cpu_refused'])
print(json.dumps(chk)); print('== H57 TINY DRYRUN', 'PASS' if ok else 'FAIL'); sys.exit(0 if ok else 1)
