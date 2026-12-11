"""CPU smoke 재료(v20-H15): 작은 무작위 Qwen3(30층, hidden 64, 샤드 여러 개, 키 접두 model.) + 가짜 q14v5_f0 · q14v5_f1
(공개 파일과 같은 키 꼴: base_model.model.layers.N.<mod>.lora_{A,B}.weight, 7 모듈 × **27층**(A keep 27과 같음), r 16, α 32, fp32;
heads.pt OrderedDict norms.0..7 · plain · centered fp32; adapter_config.json). 코드 길만 확인합니다.

    out/venv_torch/venv/bin/python analysis_v20/H15_q14wspc/smoke_make.py <out_dir> <tokenizer_dir>
"""
import json, os, shutil, sys
from collections import OrderedDict
import torch
from safetensors.torch import save_file
from transformers import Qwen3Config, Qwen3ForCausalLM

out, tokdir = sys.argv[1:3]
base = os.path.join(out, 'Qwen3-14B-Base')
os.makedirs(base, exist_ok=True)
for f in ('tokenizer.json', 'tokenizer_config.json'):
    shutil.copy(os.path.join(tokdir, f), base)
H, I = 64, 128
cfg = Qwen3Config(vocab_size=151936, hidden_size=H, intermediate_size=I, num_hidden_layers=30, num_attention_heads=4,
                  num_key_value_heads=2, head_dim=16, max_position_embeddings=1024, tie_word_embeddings=False)
torch.manual_seed(0)
m = Qwen3ForCausalLM(cfg)
with torch.no_grad():   # 무작위 init의 작은 값 대신 조금 큰 값(층 사이 차이가 보이게)
    for n, p in m.named_parameters():
        if p.dim() == 2 and 'embed' not in n and 'lm_head' not in n:
            p.normal_(0, 0.08)
m.save_pretrained(base, max_shard_size='4MB')   # 원 체크포인트처럼 model. 접두 + lm_head, 샤드 여러 개
dims = {'self_attn.q_proj': (64, 64), 'self_attn.k_proj': (32, 64), 'self_attn.v_proj': (32, 64), 'self_attn.o_proj': (64, 64),
        'mlp.gate_proj': (I, H), 'mlp.up_proj': (I, H), 'mlp.down_proj': (H, I)}
for name, seed in (('q14v5_f0', 100), ('q14v5_f1', 200)):
    d = os.path.join(out, 'adapters_v5', name)
    os.makedirs(d, exist_ok=True)
    json.dump({'peft_type': 'LORA', 'r': 16, 'lora_alpha': 32, 'lora_dropout': 0.05, 'base_model_name_or_path': 'Qwen/Qwen3-14B-Base',
               'target_modules': ['o_proj', 'up_proj', 'down_proj', 'gate_proj', 'k_proj', 'q_proj', 'v_proj']},
              open(os.path.join(d, 'adapter_config.json'), 'w'), indent=2)
    g = torch.Generator().manual_seed(seed)
    sd = {}
    for li in range(27):
        for mod in sorted(dims):
            o, i = dims[mod]
            sd[f'base_model.model.layers.{li}.{mod}.lora_A.weight'] = torch.randn(16, i, generator=g) * 0.05
            sd[f'base_model.model.layers.{li}.{mod}.lora_B.weight'] = torch.randn(o, 16, generator=g) * 0.05
    save_file(sd, os.path.join(d, 'adapter_model.safetensors'), metadata={'format': 'pt'})
    heads = OrderedDict()
    for i in range(8):
        heads[f'norms.{i}.weight'] = torch.ones(H) + 0.1 * torch.randn(H, generator=g)
        heads[f'norms.{i}.bias'] = 0.1 * torch.randn(H, generator=g)
    for p in ('plain', 'centered'):
        heads[f'{p}.weight'] = torch.randn(18, H * 8, generator=g) * 0.2
        heads[f'{p}.bias'] = torch.zeros(18)
    torch.save(heads, os.path.join(d, 'heads.pt'))
print('smoke assets ok', out, sorted(os.listdir(base))[:6])
