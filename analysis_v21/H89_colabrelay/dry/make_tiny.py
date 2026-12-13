import json, sys, torch
from transformers import LlamaConfig, LlamaForCausalLM, AutoTokenizer
d = sys.argv[1]; c = json.load(open(f'{d}/config.json'))
c.update(hidden_size=64, intermediate_size=128, num_attention_heads=4, num_key_value_heads=2, head_dim=16, num_hidden_layers=3)
cfg = LlamaConfig(**{k: v for k, v in c.items() if k not in ('architectures', 'transformers_version', 'torch_dtype', 'unsloth_fixed')})
torch.manual_seed(0); m = LlamaForCausalLM(cfg); m.save_pretrained(d, max_shard_size='5MB')
t = AutoTokenizer.from_pretrained(d); print('pad', t.pad_token, t.pad_token_id, 'bos', t.bos_token, t('hello world')['input_ids'])
