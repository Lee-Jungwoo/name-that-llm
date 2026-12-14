# v22-H5: layer-streamed PyTorch reader for GLM-5.3-Flash (glm5_next) from the public int4 g64 layer store
# rameshln/ntl-glm53-flash-int4-store (MIT; one safetensors file per decoder layer, routed experts as asymmetric int4 in
# groups of 64 along the input dimension, keys ::q / ::scale / ::zp, router and HC base/scale fp32, the rest fp16;
# top.safetensors = embeddings, final norm, LM head in bf16).
# Store reading (Store, Prefetch, dequant4, MoE accumulation) follows Siddhant Rajhans' glm_reader.py
# (name-that-llm-pipeline-code v1, Apache-2.0). The layer math follows transformers' modeling_glm5_next.py (Apache-2.0):
#   * mHC: hc_mult residual streams; per block pre/post/comb from an unweighted RMS norm of the flattened streams, a
#     linear map and Sinkhorn (hc_sinkhorn_iters); collapse with pre, expand with post, mix with comb^T.
#   * KDA linear attention (34 layers): q/k/v projections, causal depthwise conv (kernel 4) + SiLU, l2-normed q/k,
#     forget gate lower_bound * sigmoid(exp(A_log) * (f_b(f_a x) + dt_bias)), beta = sigmoid(b_proj x), chunked delta rule
#     (same recurrence as chunk_kimi_delta_attention, factorised in chunks of 16 so the decay never forms a 6-D tensor),
#     gated RMS norm per head, o_proj.
#   * DSA (11 layers): MLA with q LoRA and no rotary part (qk_rope_head_dim 0), scale qk_head_dim^-0.5. The indexer keeps
#     index_topk / index_kpool pools a query; with prefix + passage below index_topk every causal key is kept (all pools
#     plus the visible tail), so attention is dense causal and the indexer weights are not read.
#   * MoE: sigmoid router + score-correction bias for the choice, top-8 renormalised x routed_scaling_factor, SwiGLU with
#     gate <= swiglu_limit and |up| <= swiglu_limit (experts, shared expert and dense MLP), one shared expert.
#   * Final: mean of the streams, RMS norm, LM head.
# Every passage runs behind a fixed prefix whose per-layer state (KDA recurrent state + conv tail, DSA K/V) is computed once.
# Output per scored token: log p, entropy, E_p[log p^2], rank (tokens with a strictly higher log p), like ntl-segrun.
import os, json, struct, math, time, threading, queue, argparse
from concurrent.futures import ThreadPoolExecutor
import numpy as np, torch, torch.nn.functional as F

GDT = {"BF16": torch.bfloat16, "F16": torch.float16, "F32": torch.float32, "U8": torch.uint8,
       "I8": torch.int8, "I32": torch.int32, "I64": torch.int64}
PFX = "model."


class FCfg:
    def __init__(self, c):
        c = c.get("text_config", c)
        self.H = c["hidden_size"]; self.L = c["num_hidden_layers"]; self.E = c["n_routed_experts"]
        self.topk = c["num_experts_per_tok"]; self.mi = c["moe_intermediate_size"]; self.inter = c["intermediate_size"]
        self.nh = c["num_attention_heads"]; self.qlr = c["q_lora_rank"]; self.kvlr = c["kv_lora_rank"]
        self.nope = c["qk_nope_head_dim"]; self.vhd = c["v_head_dim"]; self.eps = c["rms_norm_eps"]
        self.rsf = c["routed_scaling_factor"]; self.renorm = c["norm_topk_prob"]; self.vocab = c["vocab_size"]
        assert c.get("qk_rope_head_dim", 0) == 0, "this reader is NoPE MLA only"
        assert c.get("n_group", 1) == 1 and c.get("topk_group", 1) == 1, "grouped routing not implemented"
        assert c.get("scoring_func", "sigmoid") == "sigmoid"
        assert c.get("n_shared_experts", 1) == 1
        lin = c.get("linear_attn_config") or {}
        self.lnh = c.get("linear_num_heads", lin.get("num_heads"))
        self.lhd = c.get("linear_head_dim", lin.get("head_dim"))
        self.ck = c.get("linear_conv_kernel_dim", lin.get("short_conv_kernel_size"))
        self.lb = c.get("linear_lower_bound", lin.get("gate_lower_bound", -5.0))
        assert self.lb is not None, "the unbounded softplus gate is not implemented"
        self.hc = c["hc_mult"]; self.hc_eps = c["hc_eps"]; self.hc_it = c["hc_sinkhorn_iters"]
        self.swl = c.get("swiglu_limit")
        self.index_topk = c.get("index_topk", 1 << 30); self.kpool = c.get("index_kpool", 1)
        self.layer_types = list(c["layer_types"]); self.mlp_types = list(c["mlp_layer_types"])
        assert len(self.layer_types) >= self.L and len(self.mlp_types) >= self.L

    def is_kda(self, i):
        return self.layer_types[i] == "linear_attention"

    def is_moe(self, i):
        return self.mlp_types[i] == "sparse"


class Store:
    def __init__(self, roots, threads=32, piece_mb=8):
        self.loc = {}
        for r in roots:
            for f in sorted(os.listdir(r)):
                if not f.endswith(".safetensors"):
                    continue
                p = os.path.join(r, f)
                with open(p, "rb") as fh:
                    n = struct.unpack("<Q", fh.read(8))[0]
                    if not 2 <= n <= 100_000_000:
                        raise ValueError(f"Unexpected safetensors header length for {f}")
                    h = json.loads(fh.read(n)); size = os.fstat(fh.fileno()).st_size
                stem = f[: -len(".safetensors")]
                for k, v in h.items():
                    if k == "__metadata__":
                        continue
                    a, b = v["data_offsets"]; key = self.key(stem, k)
                    if key in self.loc:
                        raise ValueError(f"Duplicate tensor {key}")
                    need = math.prod(v["shape"]) * torch.empty((), dtype=GDT[v["dtype"]]).element_size()
                    if a < 0 or b - a != need or 8 + n + b > size:
                        raise ValueError(f"Bad tensor bounds for {key}")
                    self.loc[key] = (p, v["dtype"], v["shape"], 8 + n + a, b - a)
        self.fds = {}; self.pool = ThreadPoolExecutor(threads); self.piece = piece_mb << 20
        self.lock = threading.Lock(); self.bytes = 0; self.secs = 0.0

    @staticmethod
    def key(stem, k):
        if stem.startswith("layer_"):
            return f"{PFX}layers.{int(stem[6:])}.{k}"
        if stem == "top":
            return k if k.startswith("lm_head") else PFX + k
        return k

    def _fd(self, p):
        with self.lock:
            if p not in self.fds:
                self.fds[p] = os.open(p, os.O_RDONLY)
            return self.fds[p]

    def get_many(self, items):
        t0 = time.time(); jobs = []; outs = {}
        for it in items:
            name, rows = (it, None) if isinstance(it, str) else it
            p, dt, shape, off, nb = self.loc[name]; shape = list(shape)
            if rows is not None:
                per = nb // shape[0]; off += rows[0] * per; nb = (rows[1] - rows[0]) * per; shape[0] = rows[1] - rows[0]
            buf = np.empty(nb, np.uint8); outs[name] = (buf, dt, shape)
            fd = self._fd(p); mv = memoryview(buf)
            jobs += [(fd, mv, a, min(nb, a + self.piece), off, p) for a in range(0, nb, self.piece)]

        def job(j):
            fd, mv, a, b, off, p = j; got = a
            while got < b:
                if hasattr(os, "preadv"):
                    k = os.preadv(fd, [mv[got:b]], off + got)
                else:
                    data = os.pread(fd, b - got, off + got); k = len(data); mv[got:got + k] = data
                if k <= 0:
                    raise IOError("short read %s at %d" % (p, off + got))
                got += k

        list(self.pool.map(job, jobs))
        self.secs += time.time() - t0; self.bytes += sum(o[0].nbytes for o in outs.values())
        return {nm: torch.from_numpy(b).view(GDT[dt]).reshape(sh) for nm, (b, dt, sh) in outs.items()}

    def close(self):
        self.pool.shutdown(wait=True, cancel_futures=True)
        with self.lock:
            for fd in self.fds.values():
                os.close(fd)
            self.fds.clear()

    def names(self, prefix):
        return sorted(k for k in self.loc if k.startswith(prefix))


class Prefetch:
    def __init__(self, store, plan, depth=3):
        self.q = queue.Queue(maxsize=depth); self.store = store; self.plan = plan; self.wait = 0.0
        self.th = threading.Thread(target=self._run, daemon=True); self.th.start()

    def _run(self):
        try:
            for key, names in self.plan:
                self.q.put((key, self.store.get_many(names)))
        except Exception as e:
            self.q.put(("ERROR", e))

    def get(self, key):
        t0 = time.time(); k, d = self.q.get(); self.wait += time.time() - t0
        if k == "ERROR":
            raise d
        assert k == key, (k, key)
        return d


def lp(i):
    return f"{PFX}layers.{i}."


EXP = ("gate_up_proj::q", "gate_up_proj::scale", "gate_up_proj::zp", "down_proj::q", "down_proj::scale", "down_proj::zp")


def layer_plan(store, cfg, i, chunk):
    pre = lp(i)
    dense = [n for n in store.names(pre) if ".mlp.experts." not in n and ".indexer." not in n]
    plan = [(("dense", i), dense)]
    if cfg.is_moe(i):
        ex = pre + "mlp.experts."
        for e0 in range(0, cfg.E, chunk):
            plan.append((("exp", i, e0), [(ex + s, (e0, min(cfg.E, e0 + chunk))) for s in EXP]))
    return plan


LO_FIRST = True


def dequant4(q, s, z, dtype=torch.float16, lo_first=None):
    lo_first = LO_FIRST if lo_first is None else lo_first
    lo = q & 15; hi = q >> 4
    c = torch.stack([lo, hi] if lo_first else [hi, lo], -1).reshape(*q.shape[:-1], q.shape[-1] * 2)
    G = c.shape[-1] // s.shape[-1]
    w = (c.reshape(*c.shape[:-1], s.shape[-1], G).to(dtype) - z.to(dtype).unsqueeze(-1)) * s.to(dtype).unsqueeze(-1)
    return w.reshape(c.shape)


def quant4(w, group=64):
    """Inverse of dequant4 (asymmetric round-to-nearest, lo nibble first): for the CPU check only."""
    *lead, n = w.shape; g = w.float().reshape(*lead, n // group, group)
    mn, mx = g.amin(-1), g.amax(-1); s = ((mx - mn) / 15).clamp(min=1e-8); z = (-mn / s).round().clamp(0, 15)
    c = (g / s.unsqueeze(-1) + z.unsqueeze(-1)).round().clamp(0, 15).to(torch.uint8).reshape(*lead, n)
    q = c[..., 0::2] | (c[..., 1::2] << 4)
    return q, s.to(torch.float16), z.to(torch.uint8)


def rms(x, w, eps, out):
    x = x.float(); x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)
    return (x * w.float()).to(out)


def lin(x, w):
    return x @ w.t()


def swiglu(g, u, lim, out):
    g = g.float(); u = u.float()
    if lim is not None:
        g = g.clamp(max=lim); u = u.clamp(min=-lim, max=lim)
    return (F.silu(g) * u).to(out)


def mlp_tok(x, wg, wu, wd, lim, chunk=8192):
    out = torch.empty(x.shape[0], wd.shape[0], dtype=x.dtype, device=x.device)
    for a in range(0, x.shape[0], chunk):
        xb = x[a:a + chunk]
        out[a:a + chunk] = lin(swiglu(lin(xb, wg), lin(xb, wu), lim, x.dtype), wd)
    return out


# ---------------------------------------------------------------- mHC
def hc_weights(hs, W, key, cfg):
    """hs [c, hc, H] (any float dtype) -> post [c, hc], comb [c, hc, hc] (fp32), collapsed [c, H] (fp32)."""
    hc = cfg.hc; c = hs.shape[0]
    flat = hs.reshape(c, -1).float()
    flat = flat * torch.rsqrt(flat.pow(2).mean(-1, keepdim=True) + cfg.eps)
    mix = flat @ W[key + ".fn"].float().t()
    base = W[key + ".base"].float(); sc = W[key + ".scale"].float()
    pre_w, post_w, comb_w = mix.split([hc, hc, hc * hc], -1)
    pre = torch.sigmoid(pre_w * sc[0] + base[:hc]) + cfg.hc_eps
    post = 2 * torch.sigmoid(post_w * sc[1] + base[hc:2 * hc])
    comb = torch.softmax(comb_w.view(c, hc, hc) * sc[2] + base[2 * hc:].view(hc, hc), -1) + cfg.hc_eps
    comb = comb / (comb.sum(-2, keepdim=True) + cfg.hc_eps)
    for _ in range(cfg.hc_it - 1):
        comb = comb / (comb.sum(-1, keepdim=True) + cfg.hc_eps)
        comb = comb / (comb.sum(-2, keepdim=True) + cfg.hc_eps)
    col = (pre.unsqueeze(-1) * hs.float()).sum(1)
    return post, comb, col


def hc_mix(hs, out, post, comb):
    """new[o] = post[o] * out + sum_i comb[i, o] * hs[i] (fp32 math, written back in hs dtype)."""
    new = torch.einsum("cio,cid->cod", comb, hs.float()) + post.unsqueeze(-1) * out.float().unsqueeze(1)
    return new.to(hs.dtype)


# ---------------------------------------------------------------- KDA
def l2n(x, eps=1e-6):
    return x / torch.sqrt((x * x).sum(-1, keepdim=True) + eps)


def kda_chunk(q, k, v, g, beta, S0=None, C=16):
    """Chunked KDA (Kimi delta attention) = transformers chunk_kimi_delta_attention with use_qk_l2norm_in_kernel.
    q, k [B, L, h, dk], v [B, L, h, dv], g [B, L, h, dk] (log decay a token, <= 0), beta [B, L, h] -> out [B, L, h, dv] fp32,
    final state [B, h, dk, dv]. Within a chunk the decay exp(g_i - g_j) is factorised against the chunk's first position
    (|cumulative g| <= 5 * C = 80 for C 16, inside fp32 range)."""
    B, L, h, dk = k.shape; dv = v.shape[-1]
    q, k, v, g = (x.transpose(1, 2).float() for x in (q, k, v, g)); beta = beta.transpose(1, 2).float()
    q = l2n(q) * dk ** -0.5; k = l2n(k)
    pad = (C - L % C) % C
    if pad:
        q, k, v, g = (F.pad(x, (0, 0, 0, pad)) for x in (q, k, v, g)); beta = F.pad(beta, (0, pad))
    N = (L + pad) // C
    q, k, v, g = (x.reshape(B, h, N, C, x.shape[-1]) for x in (q, k, v, g)); beta = beta.reshape(B, h, N, C)
    g = g.cumsum(-2)
    g0 = g[..., :1, :]
    kb = k * beta.unsqueeze(-1); vb = v * beta.unsqueeze(-1)
    k_up = k * torch.exp(g0 - g)                               # k_j e^{g0 - g_j}
    lower = torch.tril(torch.ones(C, C, dtype=torch.bool, device=k.device), -1)
    A = -(kb * torch.exp(g - g0)) @ k_up.transpose(-1, -2)     # A[i, j] = -sum_d kb_i k_j e^{g_i - g_j}
    A = A.masked_fill(~lower, 0.0)
    for i in range(1, C):
        row = A[..., i, :i].clone(); sub = A[..., :i, :i].clone()
        A[..., i, :i] = row + (row.unsqueeze(-1) * sub).sum(-2)
    A = A + torch.eye(C, dtype=A.dtype, device=A.device)
    val = A @ vb
    kcd = A @ (kb * g.exp())
    incl = torch.tril(torch.ones(C, C, dtype=torch.bool, device=k.device))
    intra = ((q * torch.exp(g - g0)) @ k_up.transpose(-1, -2)).masked_fill(~incl, 0.0)
    S = torch.zeros(B, h, dk, dv, dtype=torch.float32, device=k.device) if S0 is None else S0.float().expand(B, h, dk, dv).clone()
    out = torch.empty(B, h, N, C, dv, dtype=torch.float32, device=k.device)
    qg = q * g.exp()
    for n in range(N):
        gn = g[:, :, n]
        vn = val[:, :, n] - kcd[:, :, n] @ S
        out[:, :, n] = qg[:, :, n] @ S + intra[:, :, n] @ vn
        S = S * gn[:, :, -1].exp().unsqueeze(-1) + (k[:, :, n] * (gn[:, :, -1:] - gn).exp()).transpose(-1, -2) @ vn
    out = out.reshape(B, h, N * C, dv)[:, :, :L].transpose(1, 2)
    return out, S


def kda_block(x, W, cfg, pre, state=None, want_state=False):
    """x [B, L, H] (compute dtype). state = (S [1, h, dk, dv], conv tail [C3, ck - 1] fp32) of the prefix or None."""
    sa = pre + "self_attn."; B, L, _ = x.shape; h, d = cfg.lnh, cfg.lhd
    mixed = torch.cat([lin(x, W[sa + "q_proj.weight"]), lin(x, W[sa + "k_proj.weight"]), lin(x, W[sa + "v_proj.weight"])], -1)
    mixed = mixed.float().transpose(1, 2)                      # [B, 3 h d, L]
    K = cfg.ck
    tail = torch.zeros(mixed.shape[1], K - 1, dtype=torch.float32, device=x.device) if state is None else state[1]
    xc = torch.cat([tail.unsqueeze(0).expand(B, -1, -1), mixed], -1)
    new_tail = xc[0, :, -(K - 1):].clone() if want_state else None
    cw = W[sa + "conv1d.weight"].float()                       # [C3, 1, K]
    conv = F.silu(F.conv1d(xc, cw, groups=xc.shape[1]))        # [B, C3, L]
    del xc, mixed
    qq, kk, vv = conv.transpose(1, 2).split(h * d, -1)
    qq, kk, vv = (t.reshape(B, L, h, d) for t in (qq, kk, vv))
    fg = sa + "forget_gate."
    gg = lin(lin(x, W[fg + "f_a_proj.weight"]), W[fg + "f_b_proj.weight"]).float() + W[fg + "dt_bias"].float()
    gg = cfg.lb * torch.sigmoid(torch.exp(W[fg + "A_log"].float()).view(1, 1, h, 1) * gg.view(B, L, h, d))
    beta = torch.sigmoid(lin(x, W[sa + "b_proj.weight"]).float())
    o, S = kda_chunk(qq, kk, vv, gg, beta, None if state is None else state[0])
    del qq, kk, vv, gg, conv
    gate = lin(lin(x, W[sa + "g_a_proj.weight"]), W[sa + "g_b_proj.weight"]).float().view(B, L, h, d)
    o = o * torch.rsqrt(o.pow(2).mean(-1, keepdim=True) + cfg.eps) * W[sa + "o_norm.weight"].float() * torch.sigmoid(gate)
    o = lin(o.to(x.dtype).reshape(B, L, h * d), W[sa + "o_proj.weight"])
    return o, ((S[:1], new_tail) if want_state else None)


# ---------------------------------------------------------------- DSA (dense, NoPE MLA)
def mla_block(x, W, cfg, pre, cache=None):
    B, L, _ = x.shape; nh = cfg.nh; sa = pre + "self_attn."
    qa = rms(lin(x, W[sa + "q_a_proj.weight"]), W[sa + "q_a_layernorm.weight"], cfg.eps, x.dtype)
    q = lin(qa, W[sa + "q_b_proj.weight"]).reshape(B, L, nh, cfg.nope)
    ckv = lin(x, W[sa + "kv_a_proj_with_mqa.weight"])
    kv = lin(rms(ckv[..., :cfg.kvlr], W[sa + "kv_a_layernorm.weight"], cfg.eps, x.dtype), W[sa + "kv_b_proj.weight"])
    kv = kv.reshape(B, L, nh, cfg.nope + cfg.vhd)
    k, v = kv[..., :cfg.nope], kv[..., cfg.nope:]
    newc = {"k": k[0], "v": v[0]}
    P = 0
    if cache is not None:
        P = cache["k"].shape[0]
        k = torch.cat([cache["k"].unsqueeze(0).expand(B, -1, -1, -1), k], 1)
        v = torch.cat([cache["v"].unsqueeze(0).expand(B, -1, -1, -1), v], 1)
    if P + L > cfg.index_topk:
        raise ValueError("DSA would drop keys past index_topk")
    mask = torch.arange(P + L, device=x.device).unsqueeze(0) <= torch.arange(L, device=x.device).unsqueeze(1) + P
    o = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), attn_mask=mask,
                                       scale=cfg.nope ** -0.5)
    o = o.transpose(1, 2).reshape(B, L, nh * cfg.vhd)
    return lin(o, W[sa + "o_proj.weight"]), newc


# ---------------------------------------------------------------- MoE
def route(x, W, cfg, pre):
    scores = (x.float() @ W[pre + "mlp.gate.weight"].float().t()).sigmoid()
    idx = torch.topk(scores + W[pre + "mlp.gate.e_score_correction_bias"].float().unsqueeze(0), cfg.topk, dim=-1, sorted=False).indices
    wts = scores.gather(1, idx)
    if cfg.renorm:
        wts = wts / (wts.sum(-1, keepdim=True) + 1e-20)
    return idx, wts * cfg.rsf


class MoEAcc:
    def __init__(self, x, W, cfg, pre):
        self.cfg = cfg; self.pre = pre; self.x = x
        self.idx, self.wts = route(x, W, cfg, pre)
        fe = self.idx.reshape(-1); self.order = torch.argsort(fe); self.tok = self.order // cfg.topk
        self.w = self.wts.reshape(-1)[self.order].float()
        cnt = torch.bincount(fe, minlength=cfg.E); self.start = [0] + torch.cumsum(cnt, 0).tolist()
        self.y = torch.zeros(x.shape[0], x.shape[1], dtype=torch.float32, device=x.device)

    def used(self):
        u = torch.zeros(self.cfg.E, dtype=torch.bool, device=self.x.device); u[self.idx.reshape(-1)] = True
        return u

    def feed(self, e0, Wg, Wu, Wd):
        for j in range(Wg.shape[0]):
            a, b = self.start[e0 + j], self.start[e0 + j + 1]
            if a == b:
                continue
            rows = self.tok[a:b]; xb = self.x[rows]
            o = lin(swiglu(lin(xb, Wg[j]), lin(xb, Wu[j]), self.cfg.swl, xb.dtype), Wd[j])
            self.y.index_add_(0, rows, o.float() * self.w[a:b].unsqueeze(1))

    def finish(self, W):
        sh = self.pre + "mlp.shared_experts."
        s = mlp_tok(self.x, W[sh + "gate_proj.weight"], W[sh + "up_proj.weight"], W[sh + "down_proj.weight"], self.cfg.swl)
        y = self.y; self.y = None
        return y + s.float()


def to_dev(d, dev, half):
    out = {}
    for k, v in d.items():
        v = v.to(dev)
        out[k] = v.to(half) if v.dtype in (torch.bfloat16, torch.float16) else v
    return out


def expert_mats(d, cfg, i, s0, sub, dv, dtype):
    ex = lp(i) + "mlp.experts."
    g = lambda nm: d[ex + nm][s0:s0 + sub].to(dv)
    gu = dequant4(g("gate_up_proj::q"), g("gate_up_proj::scale"), g("gate_up_proj::zp"), dtype)
    dn = dequant4(g("down_proj::q"), g("down_proj::scale"), g("down_proj::zp"), dtype)
    return gu[:, :cfg.mi], gu[:, cfg.mi:], dn


# ---------------------------------------------------------------- per-device state
class FState:
    def __init__(self, cfg, prefix_ids, seqs, dev, dtype, res_dtype, bucket_tokens=4096, tok_chunk=4096):
        self.cfg = cfg; self.dev = torch.device(dev); self.dtype = dtype; self.res = res_dtype
        self.P = len(prefix_ids); self.prefix_ids = prefix_ids; self.seqs = seqs; self.tok_chunk = tok_chunk
        self.lens = [len(s) for s in seqs]
        self.off = np.concatenate([[0], np.cumsum(self.lens)]).astype(np.int64); self.n = int(self.off[-1])
        order = np.argsort(self.lens, kind="stable")[::-1]; self.bidx = []; cur = []
        for j in order:
            if cur and (len(cur) + 1) * self.lens[cur[0]] > bucket_tokens:
                self.bidx.append(cur); cur = []
            cur.append(int(j))
        if cur:
            self.bidx.append(cur)
        pos = []
        for bk in self.bidx:
            Lm = self.lens[bk[0]]; p = torch.full((len(bk), Lm), -1, dtype=torch.long)
            for r, j in enumerate(bk):
                p[r, :self.lens[j]] = torch.arange(self.off[j], self.off[j + 1])
            pos.append(p.to(self.dev))
        self.bidx = pos
        self.a_max = self.m_max = torch.zeros((), device=self.dev)

    def embed(self, emb):
        allids = torch.tensor([t for s in self.seqs for t in s], dtype=torch.long)
        e = emb[allids].to(self.dev)
        self.h = e.unsqueeze(1).expand(-1, self.cfg.hc, -1).to(self.res).contiguous(); del e
        self.hp = (emb[torch.tensor(self.prefix_ids, dtype=torch.long)].to(self.dev).float().unsqueeze(1)
                   .expand(-1, self.cfg.hc, -1).contiguous()) if self.P else None

    def _pre(self, W, key, wnorm):
        """hc weights for all tokens; returns normalised block input [n, H] (compute dtype), post [n, hc], comb [n, hc, hc]."""
        n = self.n; c = self.cfg
        x = torch.empty(n, c.H, dtype=self.dtype, device=self.dev)
        post = torch.empty(n, c.hc, dtype=torch.float32, device=self.dev); comb = torch.empty(n, c.hc, c.hc, dtype=torch.float32, device=self.dev)
        for a in range(0, n, self.tok_chunk):
            b = min(n, a + self.tok_chunk)
            pst, cmb, col = hc_weights(self.h[a:b], W, key, c)
            post[a:b] = pst; comb[a:b] = cmb; x[a:b] = rms(col, wnorm, c.eps, self.dtype)
        return x, post, comb

    def _mix(self, out, post, comb):
        for a in range(0, self.n, self.tok_chunk):
            b = min(self.n, a + self.tok_chunk)
            self.h[a:b] = hc_mix(self.h[a:b], out[a:b], post[a:b], comb[a:b])

    def _pre_p(self, W, key, wnorm):
        pst, cmb, col = hc_weights(self.hp, W, key, self.cfg)
        return rms(col, wnorm, self.cfg.eps, self.dtype), pst, cmb

    def attn(self, i, W):
        pre = lp(i); w_in = W[pre + "input_layernorm.weight"]; kda = self.cfg.is_kda(i)
        cache = None
        if self.P:
            xp, pst, cmb = self._pre_p(W, pre + "attn_hc", w_in)
            if kda:
                ap, cache = kda_block(xp.unsqueeze(0), W, self.cfg, pre, None, want_state=True)
            else:
                ap, cache = mla_block(xp.unsqueeze(0), W, self.cfg, pre, None)
            self.hp = hc_mix(self.hp, ap[0], pst, cmb)
        x, post, comb = self._pre(W, pre + "attn_hc", w_in)
        out = torch.empty(self.n, self.cfg.H, dtype=self.dtype, device=self.dev)
        for pos in self.bidx:
            xb = x[pos.clamp(min=0)]
            if kda:
                ob = kda_block(xb, W, self.cfg, pre, cache)[0]
            else:
                ob = mla_block(xb, W, self.cfg, pre, cache)[0]
            m = pos >= 0; out[pos[m]] = ob[m]
        del x
        self.a_max = out.abs().max()
        self._mix(out, post, comb)

    def mlp_begin(self, i, W):
        pre = lp(i); w = W[pre + "post_attention_layernorm.weight"]
        self.x2, self.p2, self.c2 = self._pre(W, pre + "ffn_hc", w)
        self.x2p, self.p2p, self.c2p = self._pre_p(W, pre + "ffn_hc", w) if self.P else (None, None, None)
        if not self.cfg.is_moe(i):
            return None
        self.accs = [MoEAcc(self.x2, W, self.cfg, pre)] + ([MoEAcc(self.x2p, W, self.cfg, pre)] if self.P else [])
        u = self.accs[0].used()
        for acc in self.accs[1:]:
            u |= acc.used()
        return u.cpu().numpy()

    def feed(self, e0, Wg, Wu, Wd):
        for acc in self.accs:
            acc.feed(e0, Wg, Wu, Wd)

    def mlp_end(self, i, W):
        pre = lp(i)
        if self.cfg.is_moe(i):
            m = self.accs[0].finish(W); mp = self.accs[1].finish(W) if self.P else None; self.accs = None
        else:
            dm = pre + "mlp."; ws = (W[dm + "gate_proj.weight"], W[dm + "up_proj.weight"], W[dm + "down_proj.weight"])
            m = mlp_tok(self.x2, *ws, self.cfg.swl); mp = mlp_tok(self.x2p, *ws, self.cfg.swl) if self.P else None
        self.m_max = m.abs().max()
        self._mix(m, self.p2, self.c2)
        if self.P:
            self.hp = hc_mix(self.hp, mp, self.p2p, self.c2p)
        self.x2 = self.x2p = self.p2 = self.c2 = self.p2p = self.c2p = None

    def final(self, Wf, lm_chunk=1024):
        hn = torch.empty(self.n, self.cfg.H, dtype=self.dtype, device=self.dev); wn = Wf[PFX + "norm.weight"]
        for a in range(0, self.n, self.tok_chunk):
            b = min(self.n, a + self.tok_chunk)
            hn[a:b] = rms(self.h[a:b].float().mean(1), wn, self.cfg.eps, self.dtype)
        self.h = None
        lm = Wf["lm_head.weight"]
        tgt = torch.full((self.n,), -1, dtype=torch.long)
        for j, s in enumerate(self.seqs):
            tgt[self.off[j]:self.off[j + 1] - 1] = torch.tensor(s[1:], dtype=torch.long)
        tgt = tgt.to(self.dev)
        out = {k: torch.empty(self.n, dtype=torch.float32, device=self.dev) for k in ("logp", "ent", "m2", "rank")}
        for a in range(0, self.n, lm_chunk):
            b = min(self.n, a + lm_chunk)
            lpr = (hn[a:b] @ lm.t()).float().log_softmax(-1)
            t = tgt[a:b].clamp(min=0); lt = lpr.gather(1, t.unsqueeze(1))
            out["logp"][a:b] = lt.squeeze(1)
            pl = lpr.exp() * lpr
            out["ent"][a:b] = -pl.sum(-1); out["m2"][a:b] = (pl * lpr).sum(-1); del pl
            out["rank"][a:b] = (lpr > lt).sum(-1).float(); del lpr
        out = {k: v.cpu().numpy() for k, v in out.items()}
        return [np.stack([out[k][self.off[j]:self.off[j + 1] - 1] for k in ("logp", "ent", "m2", "rank")], 1)
                for j in range(len(self.seqs))]


def run_groups(store, cfg, prefix_ids, groups, chunk=16, sub=4, log=print, dtype=torch.float16, res_dtype=torch.float32,
               bucket_tokens=4096, stats_every=1, deadline=None):
    plan = [(("emb",), [PFX + "embed_tokens.weight"])]
    for i in range(cfg.L):
        plan += layer_plan(store, cfg, i, chunk)
    plan.append((("final",), [PFX + "norm.weight", "lm_head.weight"]))
    missing = [it if isinstance(it, str) else it[0] for _, items in plan for it in items
               if (it if isinstance(it, str) else it[0]) not in store.loc]
    assert not missing, ("missing tensors", missing[:8])
    pf = Prefetch(store, plan)
    sts = [FState(cfg, prefix_ids, seqs, dev, dtype, res_dtype, bucket_tokens) for dev, seqs in groups]
    devs = []
    for st in sts:
        if st.dev not in devs:
            devs.append(st.dev)
    emb = pf.get(("emb",))[PFX + "embed_tokens.weight"]
    for st in sts:
        st.embed(emb)
    del emb
    t_start = time.time(); T = {"deq": 0.0, "skip": 0}; per_layer = []
    for i in range(cfg.L):
        t0 = time.time()
        if deadline is not None and time.time() > deadline:
            raise TimeoutError(f"deadline before layer {i}")
        Wh = pf.get(("dense", i)); Wd = {d: to_dev(Wh, d, dtype) for d in devs}; del Wh
        for st in sts:
            st.attn(i, Wd[st.dev])
        useds = [st.mlp_begin(i, Wd[st.dev]) for st in sts]
        if cfg.is_moe(i):
            used = np.any(np.stack(useds), 0); T["skip"] += int((~used).sum())
            for e0 in range(0, cfg.E, chunk):
                ne = min(cfg.E, e0 + chunk) - e0; d = pf.get(("exp", i, e0))
                for s0 in range(0, ne, sub):
                    lo, hi = e0 + s0, min(e0 + ne, e0 + s0 + sub)
                    need = [dv for dv in devs if any(st.dev == dv and u[lo:hi].any() for st, u in zip(sts, useds))]
                    if not need:
                        continue
                    td = time.time(); Wx = {dv: expert_mats(d, cfg, i, s0, sub, dv, dtype) for dv in need}; T["deq"] += time.time() - td
                    for st, u in zip(sts, useds):
                        if u[lo:hi].any():
                            st.feed(lo, *Wx[st.dev])
                    del Wx
                del d
        for st in sts:
            st.mlp_end(i, Wd[st.dev])
        del Wd
        dt_l = time.time() - t0; per_layer.append(round(dt_l, 2))
        if stats_every and i % stats_every == 0:
            hm = max(st.h.abs().max().item() for st in sts); am = max(st.a_max.item() for st in sts); mm = max(st.m_max.item() for st in sts)
            mem = [round(torch.cuda.max_memory_allocated(d) / 2**30, 2) for d in devs if d.type == "cuda"]
            log("layer %2d %s/%s  %.1fs  |h| max %.3g |a| max %.3g |m| max %.3g  wait %.0fs deq %.0fs read %.2f GB/s  t %.0fs  vram %s"
                % (i, "kda" if cfg.is_kda(i) else "dsa", "moe" if cfg.is_moe(i) else "dense", dt_l, hm, am, mm, pf.wait, T["deq"],
                   store.bytes / max(store.secs, 1e-9) / 1e9, time.time() - t_start, mem))
    Wfh = pf.get(("final",)); out = []
    for st in sts:
        Wf = to_dev(Wfh, st.dev, dtype); out.append(st.final(Wf)); del Wf
    times = dict(T, total=time.time() - t_start, wait=pf.wait, read_gb=store.bytes / 1e9, per_layer=per_layer)
    return out, times


def balanced_splits(lengths, devices):
    jobs = [[] for _ in devices]; load = np.zeros(len(devices), np.int64)
    for j in np.argsort(-np.asarray(lengths), kind="stable"):
        d = int(load.argmin()); load[d] += int(lengths[j]); jobs[d].append(int(j))
    return [(device, rows) for device, rows in zip(devices, jobs) if rows]


def score(store, cfg, rows, plen, devices, dtype, res_dtype, bucket_tokens, log=print, deadline=None):
    """rows: list of int arrays (prefix + passage), common prefix of plen tokens. -> list of [n_text, 4] float32."""
    pre = [int(t) for t in rows[0][:plen]]
    seqs = []
    for r in rows:
        r = [int(t) for t in r]
        if r[:plen] != pre or not 0 < len(r) - plen:
            raise ValueError("The fixed prefix differs or a passage is empty")
        if min(r) < 0 or max(r) >= cfg.vocab:
            raise ValueError("Out-of-range token")
        seqs.append(r[plen - 1:])
    sizes = [len(s) for s in seqs]
    splits = balanced_splits(sizes, devices)
    log(f"Flash tokens by device including the last prefix token {[sum(sizes[j] for j in rows_) for _, rows_ in splits]}")
    parts = [(device, [seqs[j] for j in rows_]) for device, rows_ in splits]
    with torch.no_grad():
        res, times = run_groups(store, cfg, pre[:-1], parts, log=log, dtype=dtype, res_dtype=res_dtype,
                                bucket_tokens=bucket_tokens, deadline=deadline)
    blocks = [None] * len(seqs)
    for (_, rows_), packet in zip(splits, res, strict=True):
        for k, j in enumerate(rows_):
            arr = packet[k]
            if arr.shape != (sizes[j] - 1, 4) or not np.isfinite(arr).all():
                raise ValueError("Invalid token statistics")
            blocks[j] = arr.astype(np.float32, copy=False)
    return blocks, times


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="npz: tokens (concatenated rows), offsets, plen, ids")
    ap.add_argument("--out", required=True)
    ap.add_argument("--report", required=True)
    ap.add_argument("--roots", nargs="+", required=True)
    ap.add_argument("--res-dtype", default="fp32", choices=["fp32", "bf16"])
    ap.add_argument("--bucket-tokens", type=int, default=4096)
    ap.add_argument("--deadline-s", type=float, default=0)
    a = ap.parse_args()
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    t0 = time.time()
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    torch.set_num_threads(1)
    ndev = torch.cuda.device_count(); devs = [f"cuda:{d}" for d in range(ndev)] or ["cpu"]
    conf = next(os.path.join(r, "config.json") for r in a.roots if os.path.isfile(os.path.join(r, "config.json")))
    cfg = FCfg(json.load(open(conf)))
    z = np.load(a.input, allow_pickle=False)
    tok, off, plen = z["tokens"], z["offsets"], int(z["plen"]); ids = [str(x) for x in z["ids"]]
    rows = [tok[off[j]:off[j + 1]] for j in range(len(off) - 1)]
    rep = {"status": "started", "devices": devs, "rows": len(rows), "positions": int(sum(len(r) - plen + 1 for r in rows)),
           "res_dtype": a.res_dtype, "bucket_tokens": a.bucket_tokens}
    json.dump(rep, open(a.report, "w"), indent=1)
    store = Store(list(a.roots), threads=32, piece_mb=8)
    rep["open_s"] = round(time.time() - t0, 1)
    try:
        blocks, times = score(store, cfg, rows, plen, devs, torch.float16 if devs[0] != "cpu" else torch.float32,
                              torch.float32 if a.res_dtype == "fp32" else torch.bfloat16, a.bucket_tokens,
                              log=lambda s: print(s, flush=True), deadline=(t0 + a.deadline_s) if a.deadline_s else None)
        rep.update(status="done", read_gb=round(store.bytes / 1e9, 1), times=times)
    except Exception as e:
        rep.update(status="error", error=repr(e)[:600])
        json.dump(rep, open(a.report, "w"), indent=1, default=str)
        raise
    finally:
        store.close()
        rep["vram_peak_gib"] = [round(torch.cuda.max_memory_allocated(d) / 2**30, 2) for d in range(ndev)]
    offs = np.concatenate(([0], np.cumsum([len(b) for b in blocks])))
    tmp = a.out + ".tmp.npz"
    np.savez(tmp, scores=np.concatenate(blocks), offsets=offs, tokens=np.concatenate([r[plen:] for r in rows]), ids=np.array(ids))
    os.replace(tmp, a.out)
    rep["wall_s"] = round(time.time() - t0, 1)
    json.dump(rep, open(a.report, "w"), indent=1, default=str)
    print(f"FLASH_READER_DONE {len(blocks)} rows {rep['positions']} positions in {rep['wall_s']} s, {rep['read_gb']} GB", flush=True)


if __name__ == "__main__":
    main()
