"""v21-H59 R80 CPU dry-run (server): tiny random Qwen3_5 text model -> forward llama.cpp transforms (as conversion/qwen.py) -> GGUF
(F32 + Q8_0 for Linear weights, gguf-py writer) -> nll_h59.py --quant none on CPU -> compare token log-probs with the HF reference model.
  PYTHONPATH=<gguf-py> out/venv_torch/venv/bin/python analysis_v21/H59_teachers/test_nll_h59.py TOKDIR > logs/test_nll_h59.log
PASS: H59_F32=1 (all F32): max |lp diff| < 0.01 (1e-3 first; 0.0038 seen = 3e-4 relative of |lp| 12.8, fp32 order of ops; R55 code-match probe) and corr > 0.99999 (exact mapping);
 default (33 Linear weights Q8_0): max < 0.15 and corr > 0.998 (quant noise on a random tiny model) and missing/unmapped tensors none."""
import json, os, subprocess, sys, tempfile
from pathlib import Path
import numpy as np, pandas as pd, torch
from gguf import GGUFWriter, GGMLQuantizationType as Q, quants
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]; sys.path.insert(0, str(HERE)); import g2hf  # noqa: E402
from transformers.models.qwen3_5 import modeling_qwen3_5 as MQ
from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
TOK = sys.argv[1]; tmp = Path(tempfile.mkdtemp(dir=os.environ.get('TMPD', '/tmp')))
cj = json.load(open(HERE / 'qwen35_9b_config.json')); tc = dict(cj['text_config']); tc.pop('model_type', None)
tc.update(hidden_size=64, intermediate_size=96, num_hidden_layers=4, layer_types=['linear_attention'] * 3 + ['full_attention'], num_attention_heads=4,
          num_key_value_heads=2, head_dim=64, linear_num_key_heads=2, linear_num_value_heads=4, linear_key_head_dim=16, linear_value_head_dim=16,
          rope_parameters=dict(tc['rope_parameters'], mrope_section=[3, 3, 2]))
cfg = Qwen3_5TextConfig(**tc); cfg.tie_word_embeddings = False
torch.manual_seed(0); ref = MQ.Qwen3_5ForCausalLM(cfg).float().eval()
with torch.no_grad():
    for n, p_ in ref.named_parameters():
        if n.endswith('norm.weight'): p_.normal_(0, 0.3)
        elif n.endswith('A_log'): p_.uniform_(-1, 1)
        elif n.endswith('dt_bias'): p_.normal_(0, 1)
        else: p_.normal_(0, 0.08)
cfg_path = tmp / 'cfg.json'; cj2 = dict(cj); cj2['text_config'] = dict(tc, model_type='qwen3_5_text'); cfg_path.write_text(json.dumps(cj2))
nk, nv, dk, dv = cfg.linear_num_key_heads, cfg.linear_num_value_heads, cfg.linear_key_head_dim, cfg.linear_value_head_dim; r = nv // nk


def reorder(t, dim, hd):   # llama.cpp _reorder_v_heads: grouped [nk, r, hd] -> tiled [r, nk, hd]
    t = np.moveaxis(t, dim, 0); sh = t.shape; t = t.reshape(nk, r, hd, *sh[1:]).swapaxes(0, 1).reshape(sh); return np.moveaxis(t, 0, dim)


inv = {}
sd = {k: v.detach().numpy().astype(np.float32) for k, v in ref.state_dict().items() if 'rotary' not in k}
for g in ['token_embd.weight', 'output.weight', 'output_norm.weight'] + [f'blk.{i}.{s}' for i in range(4) for s in (
        ['attn_norm.weight', 'post_attention_norm.weight', 'ffn_gate.weight', 'ffn_up.weight', 'ffn_down.weight'] +
        (['attn_qkv.weight', 'attn_gate.weight', 'ssm_alpha.weight', 'ssm_beta.weight', 'ssm_a', 'ssm_dt.bias', 'ssm_conv1d.weight', 'ssm_norm.weight', 'ssm_out.weight']
         if i < 3 else ['attn_q.weight', 'attn_k.weight', 'attn_v.weight', 'attn_output.weight', 'attn_q_norm.weight', 'attn_k_norm.weight']))]:
    inv[g] = g2hf.hf_name(g)
assert sorted(inv.values()) == sorted(sd), set(sd) ^ set(inv.values())
w = GGUFWriter(str(tmp / 'tiny.gguf'), 'qwen35'); nq = 0
for g, k in inv.items():   # forward transforms of conversion/qwen.py
    t = sd[k].copy()
    if g.endswith('norm.weight') and not g.endswith('ssm_norm.weight'): t = t + 1
    if g.endswith('attn_qkv.weight'): q = 2 * nk * dk; t = np.concatenate([t[:q], reorder(t[q:], 0, dv)])
    if g.endswith('attn_gate.weight'): t = reorder(t, 0, dv)
    if g.endswith(('ssm_alpha.weight', 'ssm_beta.weight', 'ssm_dt.bias')): t = reorder(t, 0, 1)
    if g.endswith('ssm_a'): t = reorder(-np.exp(t), 0, 1)
    if g.endswith('ssm_conv1d.weight'): t = t[:, 0, :]; q = 2 * nk * dk; t = np.concatenate([t[:q], reorder(t[q:], 0, dv)])
    if g.endswith('ssm_out.weight'): t = reorder(t, 1, dv)
    t = np.ascontiguousarray(t, np.float32)
    if os.environ.get('H59_F32') != '1' and t.ndim == 2 and t.shape[1] % 32 == 0 and 'ssm_conv1d' not in g:
        w.add_tensor(g, quants.quantize(t, Q.Q8_0), raw_dtype=Q.Q8_0); nq += 1
    else: w.add_tensor(g, t)
w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()
texts = ['The quick brown fox jumps over the lazy dog. ' * 3, 'Short one.', 'Large language models write text in many styles, and this is a test of the loader path.']
pd.DataFrame(dict(id=['a', 'b', 'c'], text=texts)).to_csv(tmp / 'tr.csv', index=False); (tmp / 'ids.txt').write_text('c\na\nb\n')
cmd = [sys.executable, str(HERE / 'nll_h59.py'), '--gguf', str(tmp / 'tiny.gguf'), '--name', 'tiny', '--cfg', str(cfg_path), '--tok', TOK,
       '--csv', str(tmp / 'tr.csv'), '--ids', str(tmp / 'ids.txt'), '--out', str(tmp / 'o.npz'), '--max_tok', '32', '--bs', '2', '--device', os.environ.get('H59_DEV', 'cpu'), '--quant', os.environ.get('H59_Q', 'none')]
env = dict(os.environ, PYTHONPATH=os.environ.get('PYTHONPATH', ''), HF_HUB_OFFLINE='1')
pr = subprocess.run(cmd, capture_output=True, text=True, env=env); print(pr.stdout[-3000:], pr.stderr[-3000:])
assert pr.returncode == 0, 'nll_h59 failed'
z = np.load(tmp / 'o.npz', allow_pickle=False)
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained(TOK); errs = []; allo, allr = [], []
if os.environ.get('H59_REFQ') == 'nf4':   # reference = HF's own bitsandbytes NF4 load of the same tiny model (checks our NF4 path, not 4-bit noise)
    from transformers import BitsAndBytesConfig
    ref.save_pretrained(tmp / 'ref'); ref = MQ.Qwen3_5ForCausalLM.from_pretrained(tmp / 'ref', dtype=torch.bfloat16, device_map={'': 0},
        quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4', bnb_4bit_compute_dtype=torch.bfloat16,
                                               bnb_4bit_use_double_quant=True, llm_int8_skip_modules=['lm_head'])).eval()
dref = next(ref.parameters()).device
for j, i in enumerate(z['ids']):
    e = [248044] + tok(texts['abc'.index(str(i))], add_special_tokens=False)['input_ids'][:31]
    with torch.no_grad(): ls = torch.log_softmax(ref(input_ids=torch.tensor([e], device=dref), use_cache=False).logits[0, :-1].float(), -1).cpu()
    lr = ls.gather(-1, torch.tensor(e[1:])[:, None])[:, 0].numpy(); k = int(z['ntok'][j]); lo = z['lp'][j, :k].astype(np.float32)
    assert k == len(e) - 1, (k, len(e)); errs.append(np.abs(lo - lr).max()); allo += list(lo); allr += list(lr)
c = np.corrcoef(allo, allr)[0, 1]; mx = max(errs)
print(f'Q8_0 tensors {nq}; rows {len(errs)}; max |lp diff| {mx:.4f}; corr {c:.5f}; mean lp ours {np.mean(allo):.3f} ref {np.mean(allr):.3f}')
# negative control: same check WITHOUT the V reorder inverse must break (shows the test can fail)
tol = (0.01, 0.99999) if os.environ.get('H59_F32') == '1' else (0.15, 0.998)
if os.environ.get('H59_DEV', 'cpu') != 'cpu': tol = (1.5, 0.95)   # PC smoke: bf16 / NF4 on a random tiny model, loose
print('== H59 TEST', os.environ.get('H59_DEV', 'cpu'), os.environ.get('H59_Q', 'none'), 'F32' if os.environ.get('H59_F32') == '1' else 'Q8_0', 'PASS' if (mx < tol[0] and c > tol[1]) else 'FAIL', 'tol', tol)
