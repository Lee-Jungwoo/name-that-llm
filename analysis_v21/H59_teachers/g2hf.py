"""v21-H59 GGUF(qwen35, llama.cpp convert as of 2026-03..09) -> HF Qwen3_5ForCausalLM text keys: inverse of llama.cpp conversion/qwen.py
(Qwen3NextModel.modify_tensors: norm.weight +1 except linear_attn.norm, A_log -> -exp, conv1d squeeze, dt_bias -> ssm_dt.bias;
 _LinearAttentionVReorderBase: V heads grouped-by-K -> tiled, on qkv V rows, z rows, a/b rows, A_log/dt_bias, conv1d V channels, out_proj cols).
Used by r76_tensors.py (server check vs HF base safetensors) and nll_h59.py (PC). numpy in, numpy out (float32).
cfg: dict nk (linear_num_key_heads 16), nv (32), dk (128), dv (128)."""
import numpy as np

CFG = dict(nk=16, nv=32, dk=128, dv=128)


def unreorder(t, dim, nk, r, hd):
    """inverse of llama.cpp _reorder_v_heads: tiled [r, nk, hd] -> grouped [nk, r, hd] along dim."""
    t = np.moveaxis(t, dim, 0); sh = t.shape
    t = t.reshape(r, nk, hd, *sh[1:]).swapaxes(0, 1).reshape(sh)
    return np.ascontiguousarray(np.moveaxis(t, 0, dim))


def hf_name(g):
    """GGUF tensor name -> HF key (Qwen3_5ForCausalLM), or None to skip."""
    if g == 'token_embd.weight': return 'model.embed_tokens.weight'
    if g == 'output.weight': return 'lm_head.weight'
    if g == 'output_norm.weight': return 'model.norm.weight'
    p = g.split('.'); i = int(p[1]); rest = '.'.join(p[2:]); L = f'model.layers.{i}.'
    m = {'attn_norm.weight': 'input_layernorm.weight', 'post_attention_norm.weight': 'post_attention_layernorm.weight',
         'ffn_gate.weight': 'mlp.gate_proj.weight', 'ffn_up.weight': 'mlp.up_proj.weight', 'ffn_down.weight': 'mlp.down_proj.weight',
         'attn_q.weight': 'self_attn.q_proj.weight', 'attn_k.weight': 'self_attn.k_proj.weight', 'attn_v.weight': 'self_attn.v_proj.weight',
         'attn_output.weight': 'self_attn.o_proj.weight', 'attn_q_norm.weight': 'self_attn.q_norm.weight', 'attn_k_norm.weight': 'self_attn.k_norm.weight',
         'attn_qkv.weight': 'linear_attn.in_proj_qkv.weight', 'attn_gate.weight': 'linear_attn.in_proj_z.weight',
         'ssm_alpha.weight': 'linear_attn.in_proj_a.weight', 'ssm_beta.weight': 'linear_attn.in_proj_b.weight', 'ssm_a': 'linear_attn.A_log',
         'ssm_dt.bias': 'linear_attn.dt_bias', 'ssm_conv1d.weight': 'linear_attn.conv1d.weight', 'ssm_norm.weight': 'linear_attn.norm.weight',
         'ssm_out.weight': 'linear_attn.out_proj.weight'}
    return L + m[rest] if rest in m else None


def to_hf(g, t, cfg=CFG, rows=None):
    """t: dequantized numpy array in torch layout (ne reversed). rows: (a, b) if t holds only rows a:b of a weight (r76 partial reads;
    only allowed where the transform is row-local or rows lie in one part). Returns HF-layout float32."""
    nk, nv, dk, dv = cfg['nk'], cfg['nv'], cfg['dk'], cfg['dv']; r = nv // nk; t = t.astype(np.float32)
    if g.endswith('norm.weight') and not g.endswith('ssm_norm.weight'): return t - 1.0
    if g.endswith('attn_qkv.weight'):
        if rows is None:
            q = 2 * nk * dk; return np.concatenate([t[:q], unreorder(t[q:], 0, nk, r, dv)])
        a, b = rows; assert a >= 2 * nk * dk and b - a == nv * dv, 'qkv partial must be the whole V block'
        return unreorder(t, 0, nk, r, dv)
    if g.endswith('attn_gate.weight'): return unreorder(t, 0, nk, r, dv)
    if g.endswith(('ssm_alpha.weight', 'ssm_beta.weight', 'ssm_dt.bias')): return unreorder(t, 0, nk, r, 1)
    if g.endswith('ssm_a'): return unreorder(np.log(-t), 0, nk, r, 1)
    if g.endswith('ssm_conv1d.weight'):   # gguf torch layout (C, K) -> HF (C, 1, K)
        q = 2 * nk * dk; t = np.concatenate([t[:q], unreorder(t[q:], 0, nk, r, dv)]); return t[:, None, :]
    if g.endswith('ssm_out.weight'): return unreorder(t, 1, nk, r, dv)
    return t
