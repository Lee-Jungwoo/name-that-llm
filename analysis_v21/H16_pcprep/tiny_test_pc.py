# PC CPU 작은 시험: 26층 작은 Qwen3(무작위) + 가짜 LoRA(층 0 ~ 25, keep 24 위 포함) + heads.pt → feats_q8.py --device cpu
import json, os, sys, subprocess, numpy as np, torch, pandas as pd
from transformers import Qwen3Config, Qwen3ForCausalLM, AutoTokenizer
from safetensors.torch import save_file
R = sys.argv[1]; base = f'{R}/base'; ad = f'{R}/ad'; os.makedirs(base, exist_ok=True)
cfg = Qwen3Config(vocab_size=151936, hidden_size=32, intermediate_size=64, num_hidden_layers=26, num_attention_heads=4, num_key_value_heads=2, head_dim=8)
torch.manual_seed(0); Qwen3ForCausalLM(cfg).to(torch.bfloat16).save_pretrained(base)
AutoTokenizer.from_pretrained('/home/linux/jw/models/Qwen3-8B-Base').save_pretrained(base)
for n in ('t_f0', 't'):
    d = f'{ad}/{n}'; os.makedirs(d, exist_ok=True)
    json.dump({'lora_alpha': 32, 'r': 4}, open(f'{d}/adapter_config.json', 'w'))
    sd = {}
    for i in range(24):
        for pr, (o, k) in {'self_attn.q_proj': (32, 32), 'mlp.down_proj': (32, 64)}.items():
            sd[f'base_model.model.layers.{i}.{pr}.lora_A.weight'] = torch.randn(4, k) * 0.1
            sd[f'base_model.model.layers.{i}.{pr}.lora_B.weight'] = torch.randn(o, 4) * 0.1
    save_file(sd, f'{d}/adapter_model.safetensors')
    H = {f'norms.{i}.weight': torch.ones(32) for i in range(8)} | {f'norms.{i}.bias': torch.zeros(32) for i in range(8)}
    H |= {'plain.weight': torch.randn(18, 256), 'plain.bias': torch.zeros(18), 'centered.weight': torch.randn(18, 256), 'centered.bias': torch.zeros(18)}
    torch.save(H, f'{d}/heads.pt')
r = subprocess.run([sys.executable, sys.argv[2], '--base', base, '--adapters', ad, '--train', 'data/name-that-llm/train.csv',
                    '--out', f'{R}/out', '--names', 't_f0,t', '--limit', '24', '--device', 'cpu', '--bs', '4'], capture_output=True, text=True)
print(r.stdout[-1500:], r.stderr[-1500:] if r.returncode else '')
Z0 = np.load(f'{R}/out/Z_t_f0.npy'); Z1 = np.load(f'{R}/out/Z_t.npy'); info = json.load(open(f'{R}/out/feats_info.json'))
print('rc', r.returncode, Z0.shape, 'finite', np.isfinite(Z0).all(), 'adapters differ', float(np.abs(Z0.astype(float) - Z1.astype(float)).max()) > 0, json.dumps(info['info']))
# 병합 · 되돌리기 점검: 같은 어댑터 두 번이면 같은 특징이어야 함
r2 = subprocess.run([sys.executable, sys.argv[2], '--base', base, '--adapters', ad, '--train', 'data/name-that-llm/train.csv',
                     '--out', f'{R}/out2', '--names', 't_f0,t,t_f0', '--limit', '24', '--device', 'cpu', '--bs', '4'], capture_output=True, text=True)
print('rc2', r2.returncode, 'unmerge ok (f0 again == f0 first):', bool(np.array_equal(np.load(f'{R}/out2/Z_t_f0.npy'), Z0)))
