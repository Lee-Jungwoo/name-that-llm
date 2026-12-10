"""CPU smoke 재료: 작은 무작위 Qwen3(26층, hidden 32) + 가짜 q8v5_f0..f4(LoRA r 4 + heads.pt). 코드 길만 확인한다.

python smoke_make.py <out_dir> <tokenizer_dir>
"""
import json, os, shutil, sys
import torch
from safetensors.torch import save_file
from transformers import Qwen3Config, Qwen3Model

out, tokdir = sys.argv[1], sys.argv[2]
base = os.path.join(out, 'qwen-3', 'transformers', '8b-base', '1')
os.makedirs(base, exist_ok=True)
for f in ('tokenizer.json', 'tokenizer_config.json'):
    shutil.copy(os.path.join(tokdir, f), base)
cfg = Qwen3Config(vocab_size=151936, hidden_size=32, intermediate_size=64, num_hidden_layers=26, num_attention_heads=2,
                  num_key_value_heads=1, head_dim=16, max_position_embeddings=1024)
torch.manual_seed(0)
Qwen3Model(cfg).save_pretrained(base)
H, L = 32, 8
for k in range(5):
    d = os.path.join(out, 'nlm-l24-adapters-v5', f'q8v5_f{k}')
    os.makedirs(d, exist_ok=True)
    json.dump({'r': 4, 'lora_alpha': 8}, open(os.path.join(d, 'adapter_config.json'), 'w'))
    g = torch.Generator().manual_seed(100 + k)
    sd = {}
    for li in range(24):
        for mod, (o, i) in {'self_attn.q_proj': (32, 32), 'mlp.down_proj': (32, 64)}.items():
            sd[f'base_model.model.layers.{li}.{mod}.lora_A.weight'] = torch.randn(4, i, generator=g) * 0.05
            sd[f'base_model.model.layers.{li}.{mod}.lora_B.weight'] = torch.randn(o, 4, generator=g) * 0.05
    save_file(sd, os.path.join(d, 'adapter_model.safetensors'))
    heads = {}
    for i in range(L):
        heads[f'norms.{i}.weight'] = torch.ones(H); heads[f'norms.{i}.bias'] = torch.zeros(H)
    for p in ('plain', 'centered'):
        heads[f'{p}.weight'] = torch.randn(18, H * L, generator=g) * 0.1; heads[f'{p}.bias'] = torch.zeros(18)
    torch.save(heads, os.path.join(d, 'heads.pt'))
print('smoke assets ok', out)
