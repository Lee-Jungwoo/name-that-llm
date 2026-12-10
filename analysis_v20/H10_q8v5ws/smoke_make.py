"""CPU smoke 재료(v20-H10): 작은 무작위 Qwen3(30층, hidden 32, 샤드 여러 개로 저장 → stage_base 샤드 고르기 확인)
+ 가짜 q8v5_f0(공개 파일과 같은 키 꼴: base_model.model.layers.N.<mod>.lora_{A,B}.weight, 7 모듈 × 24층, r 16, α 32, fp32;
heads.pt OrderedDict norms.0..7·plain·centered fp32; adapter_config.json). 코드 길만 확인한다.

    out/venv_torch/venv/bin/python analysis_v20/H10_q8v5ws/smoke_make.py <out_dir> <tokenizer_dir>
"""
import json, os, shutil, sys
from collections import OrderedDict
import torch
from safetensors.torch import save_file
from transformers import Qwen3Config, Qwen3ForCausalLM

out, tokdir = sys.argv[1], sys.argv[2]
base = os.path.join(out, 'qwen-3', 'transformers', '8b-base', '1')
os.makedirs(base, exist_ok=True)
for f in ('tokenizer.json', 'tokenizer_config.json'):
    shutil.copy(os.path.join(tokdir, f), base)
cfg = Qwen3Config(vocab_size=248320, hidden_size=32, intermediate_size=64, num_hidden_layers=30, num_attention_heads=2,
                  num_key_value_heads=1, head_dim=16, max_position_embeddings=1024, tie_word_embeddings=False)
torch.manual_seed(0)
Qwen3ForCausalLM(cfg).save_pretrained(base, max_shard_size='3MB')   # 원 체크포인트처럼 model. 접두 + lm_head, 샤드 여러 개
d = os.path.join(out, 'nlm-l24-adapters-v5', 'q8v5_f0')
os.makedirs(d, exist_ok=True)
json.dump({'peft_type': 'LORA', 'r': 16, 'lora_alpha': 32, 'lora_dropout': 0.05,
           'target_modules': ['gate_proj', 'v_proj', 'q_proj', 'k_proj', 'o_proj', 'down_proj', 'up_proj']},
          open(os.path.join(d, 'adapter_config.json'), 'w'), indent=2)
g = torch.Generator().manual_seed(100)
dims = {'self_attn.q_proj': (32, 32), 'self_attn.k_proj': (16, 32), 'self_attn.v_proj': (16, 32), 'self_attn.o_proj': (32, 32),
        'mlp.gate_proj': (64, 32), 'mlp.up_proj': (64, 32), 'mlp.down_proj': (32, 64)}
sd = {}
for li in range(24):
    for mod in sorted(dims):
        o, i = dims[mod]
        sd[f'base_model.model.layers.{li}.{mod}.lora_A.weight'] = torch.randn(16, i, generator=g) * 0.05
        sd[f'base_model.model.layers.{li}.{mod}.lora_B.weight'] = torch.randn(o, 16, generator=g) * 0.05
save_file(sd, os.path.join(d, 'adapter_model.safetensors'), metadata={'format': 'pt'})
H, L = 32, 8
heads = OrderedDict()
for i in range(L):
    heads[f'norms.{i}.weight'] = torch.ones(H); heads[f'norms.{i}.bias'] = torch.zeros(H)
for p in ('plain', 'centered'):
    heads[f'{p}.weight'] = torch.randn(18, H * L, generator=g) * 0.1; heads[f'{p}.bias'] = torch.zeros(18)
torch.save(heads, os.path.join(d, 'heads.pt'))
print('smoke assets ok', out, sorted(os.listdir(base)))
