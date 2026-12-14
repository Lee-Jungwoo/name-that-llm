"""v22-H7 R80 C1 (design 3장, ff81248): qwen_reader vs transformers Qwen3_5MoeTextModel on a small random config.

Experts are 2-bit g64 quantised (quant2, fast_min form) and the HF model gets the dequantised values; dense tensors are rounded
to bf16 for both. The same weights are written in the rameshln store layout (dense_XXX / layer_XXX / top, three part folders).
PASS: pooled-mean |Δ| / |HF| max <= 1e-4 and per-token residual relative error max <= 1e-3 at every layer, for two batch sizes;
the mutation (high bits first) must FAIL.

    out/venv_torch/venv/bin/python analysis_v22/H7_qwen24t/check_c1.py | tee analysis_v22/H7_qwen24t/logs/check_c1.log
"""
import json, os, sys, shutil
from pathlib import Path
import numpy as np, torch
from safetensors.torch import save_file

HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
import qwen_reader as R  # noqa: E402
from transformers import Qwen3_5MoeTextConfig
from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import Qwen3_5MoeTextModel

SCR = Path(os.environ.get('H7_SCRATCH', '/tmp/claude-1001/s/990478321794/scratchpad/q24'))


def tiny_cfg(vocab):
    return dict(model_type='qwen3_5_moe_text', architectures=['Qwen3_5MoeForCausalLM'], hidden_size=128, num_hidden_layers=8,
                num_attention_heads=4, num_key_value_heads=2, head_dim=32, linear_num_key_heads=2, linear_num_value_heads=4,
                linear_key_head_dim=16, linear_value_head_dim=16, linear_conv_kernel_dim=4, num_experts=16, num_experts_per_tok=4,
                moe_intermediate_size=128, shared_expert_intermediate_size=64, vocab_size=vocab, rms_norm_eps=1e-6,
                full_attention_interval=4, attn_output_gate=True, hidden_act='silu', tie_word_embeddings=False,
                rope_parameters=dict(rope_type='default', rope_theta=10000000, partial_rotary_factor=0.25),
                layer_types=['full_attention' if (i + 1) % 4 == 0 else 'linear_attention' for i in range(8)])


def build(vocab, seed=0):
    torch.manual_seed(seed)
    c = tiny_cfg(vocab); hc = Qwen3_5MoeTextConfig(**{k: v for k, v in c.items() if k not in ('model_type', 'architectures')})
    hc._attn_implementation = 'eager'
    m = Qwen3_5MoeTextModel(hc).float().eval()
    with torch.no_grad():
        for n, p in m.named_parameters():
            if 'A_log' in n:
                p.copy_(torch.log(torch.empty_like(p).uniform_(1, 16)))
            elif 'dt_bias' in n:
                p.normal_(0, 1.0)
            elif 'norm' in n or 'layernorm' in n:
                p.normal_(0, 0.2)
            elif 'conv1d' in n:
                p.normal_(0, 0.3)
            elif 'embed' in n:
                p.normal_(0, 1.0)
            else:
                p.normal_(0, 0.06)
            p.copy_(p.bfloat16().float())
        st = {}
        for i, L in enumerate(m.layers):
            ex = L.mlp.experts; mi = c['moe_intermediate_size']
            for e in range(c['num_experts']):
                gu = ex.gate_up_proj[e]; dn = ex.down_proj[e]
                for nm, w in (('gate_proj', gu[:mi]), ('up_proj', gu[mi:]), ('down_proj', dn)):
                    q, s, mm = R.quant2(w); st[i, e, nm] = (q, s, mm)
                    wd = R.dequant2(q, s, mm, torch.float32)
                    w.copy_(wd)
    return c, m, st


def write_store(root, c, m, st, parts=((0, 1, 2), (3, 4, 5), (6, 7)), extra=None):
    if root.exists():
        shutil.rmtree(root)
    sd = m.state_dict(); dirs = []
    for k, layers in enumerate(parts):
        d = root / f'p{k + 1}'; d.mkdir(parents=True); dirs.append(d)
        for i in layers:
            pre = f'layers.{i}.'
            dense = {n[len(pre):]: t.bfloat16().contiguous() for n, t in sd.items() if n.startswith(pre) and '.experts.' not in n}
            save_file(dense, str(d / f'dense_{i:03d}.safetensors'))
            ex = {}
            for e in range(c['num_experts']):
                for nm in ('gate_proj', 'up_proj', 'down_proj'):
                    q, s, mm = st[i, e, nm]
                    ex[f'experts.{e}.{nm}.q'] = q; ex[f'experts.{e}.{nm}.s'] = s; ex[f'experts.{e}.{nm}.m'] = mm
            save_file(ex, str(d / f'layer_{i:03d}.safetensors'))
    top = {'model.embed_tokens.weight': sd['embed_tokens.weight'].bfloat16().contiguous(),
           'lm_head.weight': torch.randn(c['vocab_size'], c['hidden_size']).bfloat16(), 'model.norm.weight': sd['norm.weight'].bfloat16()}
    save_file(top, str(dirs[0] / 'top.safetensors'))
    json.dump(c, open(dirs[0] / 'config.json', 'w'))
    json.dump(dict(arch='qwen3_5_moe_text', num_layers=c['num_hidden_layers'], qfmt='q2', g=64), open(dirs[0] / 'ntl_store.json', 'w'))
    for name, src in (extra or {}).items():
        shutil.copy(src, dirs[0] / name)
    return [str(d) for d in dirs]


def hf_layers(m, rows):
    outs = {i: [] for i in range(len(m.layers))}; cur = {}
    hooks = [L.register_forward_hook(lambda mod, a, o, i=i: cur.__setitem__(i, (o[0] if isinstance(o, tuple) else o)[0].detach()))
             for i, L in enumerate(m.layers)]
    with torch.no_grad():
        for r in rows:
            m(input_ids=torch.as_tensor(r)[None]); [outs[i].append(cur[i].clone()) for i in outs]
    [h.remove() for h in hooks]
    return outs


def compare(c, m, st, roots, rows, attn_tok, sub_tok, tag):
    toks = np.concatenate(rows); offs = np.concatenate(([0], np.cumsum([len(r) for r in rows])))
    P, rep = R.run(roots, toks, offs, 7, list(range(8)), ['cpu', 'cpu'], torch.float32, torch.float32, attn_tok, sub_tok, 4, 0, 1,
                   log=lambda s: None)
    ref = hf_layers(m, rows); worst = 0.0
    for i in range(8):
        hp = torch.stack([o.mean(0) for o in ref[i]])
        e = ((P[i] - hp).abs().max() / hp.abs().max()).item(); worst = max(worst, e)
    print(f'{tag}: attn_tok {attn_tok} sub_tok {sub_tok}: pooled max rel err {worst:.2e} '
          f"(rows {len(rows)}, tokens {len(toks)}, nonfinite {[d['nonfinite'] for L in rep['layers'] for d in L['dev']][-2:]})")
    return worst


def token_check(c, m, roots, rows):
    """Per-token residual relative error: reader with every row its own pool point (pool after each layer, one row at a time)."""
    worst = 0.0; ref = hf_layers(m, rows)
    for j, r in enumerate(rows[:4]):
        sub = [r[:k] for k in range(1, len(r) + 1, max(1, len(r) // 6))]
        toks = np.concatenate(sub); offs = np.concatenate(([0], np.cumsum([len(x) for x in sub])))
        P, _ = R.run(roots, toks, offs, 7, list(range(8)), ['cpu'], torch.float32, torch.float32, 4096, 10_000, 4, 0, 1, log=lambda s: None)
        for i in range(8):
            for k, x in enumerate(sub):                    # mean over a prefix == mean of HF tokens over the prefix (causal)
                hp = ref[i][j][:len(x)].mean(0)
                worst = max(worst, ((P[i][k] - hp).abs().max() / hp.abs().max()).item())
    print(f'prefix-mean (token-level) max rel err {worst:.2e}')
    return worst


def main():
    c, m, st = build(vocab=1000)
    roots = write_store(SCR / 'c1', c, m, st)
    rs = np.random.RandomState(1)
    lens = [1, 2, 5, 63, 64, 65, 100, 128, 129, 150, 17, 40]
    rows = [rs.randint(0, 1000, size=n) for n in lens]
    e1 = compare(c, m, st, roots, rows, 16, 50, 'C1a')
    e2 = compare(c, m, st, roots, rows, 4096, 100_000, 'C1b')
    e3 = token_check(c, m, roots, rows[6:])
    ok = max(e1, e2) <= 1e-4 and e3 <= 1e-3
    # mutation: high bits first must be caught
    orig = R.dequant2

    def hi_first(q, s, mm, dtype):
        o = q.shape[0]; cc = torch.stack([q >> 6, (q >> 4) & 3, (q >> 2) & 3, q & 3], -1).reshape(o, -1, 64)
        return (cc.to(dtype) * s.to(dtype).unsqueeze(-1) + mm.to(dtype).unsqueeze(-1)).reshape(o, -1)
    R.dequant2 = hi_first
    em = compare(c, m, st, roots, rows, 4096, 100_000, 'mutation hi-first')
    R.dequant2 = orig
    caught = em > 1e-2
    print(f'mutation caught: {caught}')
    res = dict(C1a=e1, C1b=e2, prefix_token=e3, mutation=em, mutation_caught=caught, PASS=bool(ok and caught))
    json.dump(res, open(HERE / 'logs/check_c1.json', 'w'), indent=1)
    print('C1', 'PASS' if res['PASS'] else 'FAIL', json.dumps(res))


if __name__ == '__main__':
    main()
