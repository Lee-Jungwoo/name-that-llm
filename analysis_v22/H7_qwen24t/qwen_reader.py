# v22-H7: layer-major streamed reader for the first layers of Qwen3.8-2.4T-A95B (qwen3_5_moe_text) from the public 2-bit g64
# layer store rameshln/ntl-qwen24t-q2-store (Apache-2.0; per decoder layer dense_XXX.safetensors = official bf16 dense tensors,
# layer_XXX.safetensors = routed experts experts.{e}.{gate,up,down}_proj.{q,s,m}: q uint8 [out, in/4] holding four 2-bit codes,
# low bits first (column 4j in bits 0-1 of byte j; checked against the FP8 original, corr 0.9448), s/m fp16 [out, in/64],
# w = s * q + m per group of 64 input columns; top.safetensors = embed_tokens, lm_head, norm).
# Layer math follows transformers' modeling_qwen3_5_moe.py (Apache-2.0), torch fallback paths:
#   * zero-centred RMSNorm (x * rsqrt(mean x^2 + eps) * (1 + w), in fp32);
#   * linear_attention (Gated DeltaNet): in_proj_qkv -> causal depthwise conv (k 4) + SiLU -> q/k/v, beta = sigmoid(in_proj_b),
#     g = -exp(A_log) * softplus(in_proj_a + dt_bias), torch_chunk_gated_delta_rule with l2-normed q/k (chunk 64, fp32),
#     gated RMSNorm (weight w, gate silu(in_proj_z)), out_proj;
#   * full_attention: q_proj -> (q, gate) per head, q_norm/k_norm (zero-centred), partial rotary (first 64 of 256 dims,
#     theta from config; text-only positions make the 3-axis mrope equal to plain rope), causal SDPA with GQA,
#     output * sigmoid(gate), o_proj;
#   * MoE: softmax router, top-10 renormalised, SwiGLU experts, shared expert scaled by sigmoid(shared_expert_gate).
# Every passage is causal and right-padded inside a batch, so pads never touch real tokens and no mask is needed.
# The reader stops after the last requested layer and writes the per-row token mean of the residual stream at chosen layers.
import os, json, struct, math, time, threading, queue, argparse, resource
from concurrent.futures import ThreadPoolExecutor
import numpy as np, torch, torch.nn.functional as F

STD = {"BF16": torch.bfloat16, "F16": torch.float16, "F32": torch.float32, "U8": torch.uint8}
NPD = {"BF16": np.uint16, "F16": np.float16, "F32": np.float32, "U8": np.uint8}
ESZ = {"BF16": 2, "F16": 2, "F32": 4, "U8": 1}


class Cfg:
    def __init__(self, c):
        c = c.get("text_config", c)
        self.H = c["hidden_size"]; self.L = c["num_hidden_layers"]; self.E = c["num_experts"]; self.topk = c["num_experts_per_tok"]
        self.mi = c["moe_intermediate_size"]; self.smi = c["shared_expert_intermediate_size"]; self.eps = c["rms_norm_eps"]
        self.nh = c["num_attention_heads"]; self.nkv = c["num_key_value_heads"]; self.hd = c.get("head_dim") or self.H // self.nh
        rp = c.get("rope_parameters") or {}
        self.theta = rp.get("rope_theta", c.get("rope_theta", 10000.0))
        self.rot = int(self.hd * rp.get("partial_rotary_factor", c.get("partial_rotary_factor", 1.0)))
        assert rp.get("rope_type", "default") == "default"
        self.lkh = c["linear_num_key_heads"]; self.lvh = c["linear_num_value_heads"]
        self.lkd = c["linear_key_head_dim"]; self.lvd = c["linear_value_head_dim"]; self.ck = c["linear_conv_kernel_dim"]
        self.types = list(c.get("layer_types") or ["full_attention" if (i + 1) % c["full_attention_interval"] == 0 else "linear_attention"
                                                   for i in range(self.L)])
        assert c.get("hidden_act", "silu") == "silu" and c.get("attn_output_gate", True)
        assert c.get("norm_topk_prob", True)


def header(p):
    with open(p, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        assert 2 <= n <= 100_000_000, p
        h = json.loads(f.read(n)); size = os.fstat(f.fileno()).st_size
    h.pop("__metadata__", None)
    for k, v in h.items():
        a, b = v["data_offsets"]
        assert b - a == math.prod(v["shape"]) * ESZ[v["dtype"]] and 8 + n + b <= size, (p, k)
    return 8 + n, h, size


def pread_into(fd, mv, off, nb, pool, piece=16 << 20):
    def job(a):
        b = min(nb, a + piece); got = a
        while got < b:
            k = os.preadv(fd, [mv[got:b]], off + got)
            if k <= 0:
                raise IOError("short read at %d" % (off + got))
            got += k
    list(pool.map(job, range(0, nb, piece)))


class LayerSource:
    """Finds dense_XXX / layer_XXX / top in the store roots and streams whole layer files into reusable host buffers."""

    def __init__(self, roots, threads=16):
        self.files = {}
        for r in roots:
            for f in os.listdir(r):
                if f.endswith(".safetensors"):
                    assert f not in self.files, f"duplicate {f}"
                    self.files[f] = os.path.join(r, f)
        self.pool = ThreadPoolExecutor(threads)
        self.read_s = {}; self.bytes = 0

    def path(self, stem):
        return self.files[stem + ".safetensors"]

    def layer_bytes(self, i):
        return sum(os.path.getsize(self.path(f"{s}_{i:03d}")) + 64 for s in ("dense", "layer"))

    def read_layer(self, i, buf):
        """Reads dense_i and layer_i into buf (np.uint8); returns {name: (byte offset in buf, dtype, shape)}."""
        t0 = time.time(); out = {}; pos = 0
        for s in ("dense", "layer"):
            p = self.path(f"{s}_{i:03d}"); base, h, size = header(p); nb = size - base
            fd = os.open(p, os.O_RDONLY)
            try:
                pread_into(fd, memoryview(buf)[pos:pos + nb], base, nb, self.pool)
            finally:
                os.close(fd)
            for k, v in h.items():
                out[k] = (pos + v["data_offsets"][0], v["dtype"], v["shape"])
            pos = (pos + nb + 63) // 64 * 64; self.bytes += nb
        self.read_s[i] = time.time() - t0
        return out

    def embed_rows(self, ids):
        """Rows of model.embed_tokens.weight for the given unique token ids (bf16 tensor [len(ids), H])."""
        p = self.path("top"); base, h, _ = header(p); v = h["model.embed_tokens.weight"]
        H = v["shape"][1]; row = H * ESZ[v["dtype"]]; off0 = base + v["data_offsets"][0]
        out = np.empty((len(ids), row), np.uint8); fd = os.open(p, os.O_RDONLY)
        try:
            def job(j):
                k = os.preadv(fd, [memoryview(out[j])], off0 + int(ids[j]) * row)
                assert k == row
            list(self.pool.map(job, range(len(ids))))
        finally:
            os.close(fd)
        return torch.from_numpy(out.view(np.uint16)).view(torch.bfloat16).reshape(len(ids), H)

    def close(self):
        self.pool.shutdown(wait=True)


def tview(buf_t, ent):
    off, dt, shape = ent; n = math.prod(shape) * ESZ[dt]
    return buf_t[off:off + n].view(STD[dt]).reshape(shape)


def rms_zc(x, w, eps):
    x32 = x.float()
    return x32 * torch.rsqrt(x32.pow(2).mean(-1, keepdim=True) + eps) * (1.0 + w.float())


def dequant2(q, s, m, dtype):
    """q uint8 [out, in/4] (four 2-bit codes, low bits first), s/m [out, in/64] -> w [out, in]."""
    o = q.shape[0]
    c = torch.stack([q & 3, (q >> 2) & 3, (q >> 4) & 3, q >> 6], -1).reshape(o, -1, 64)
    return (c.to(dtype) * s.to(dtype).unsqueeze(-1) + m.to(dtype).unsqueeze(-1)).reshape(o, -1)


def quant2(w, group=64):
    """fast_min-style inverse of dequant2 (min/max uniform 4 levels): for the CPU check only."""
    o, n = w.shape; g = w.float().reshape(o, n // group, group)
    mn, mx = g.amin(-1), g.amax(-1); s = ((mx - mn) / 3).clamp(min=1e-8)
    s16, m16 = s.half(), mn.half()
    c = ((g - m16.float().unsqueeze(-1)) / s16.float().unsqueeze(-1)).round().clamp(0, 3).to(torch.uint8).reshape(o, n)
    q = c[:, 0::4] | (c[:, 1::4] << 2) | (c[:, 2::4] << 4) | (c[:, 3::4] << 6)
    return q.contiguous(), s16, m16


def l2norm(x, eps=1e-6):
    return x * torch.rsqrt((x * x).sum(dim=-1, keepdim=True) + eps)


def chunk_gated_delta_rule(query, key, value, g, beta, chunk_size=64):
    """transformers torch_chunk_gated_delta_rule (use_qk_l2norm_in_kernel=True, no initial state), same operations."""
    initial_dtype = query.dtype
    B, T, nk, kd = key.shape; nv, vd = value.shape[-2:]
    if nk != nv:
        query = query.repeat_interleave(nv // nk, dim=2); key = key.repeat_interleave(nv // nk, dim=2)
    query, key, value, beta, decay = [x.transpose(1, 2).to(torch.float32, memory_format=torch.contiguous_format)
                                      for x in (query, key, value, beta, g)]
    query = l2norm(query); key = l2norm(key)
    query = query * (query.shape[-1] ** -0.5)
    pad = (chunk_size - T % chunk_size) % chunk_size
    query, key, value = (F.pad(x, (0, 0, 0, pad)) for x in (query, key, value))
    beta, decay = (F.pad(x, (0, pad)) for x in (beta, decay))
    nc = (T + pad) // chunk_size
    v_beta = value * beta.unsqueeze(-1); k_beta = key * beta.unsqueeze(-1)
    query, key, k_beta, v_beta = [x.reshape(x.shape[0], x.shape[1], -1, chunk_size, x.shape[-1]) for x in (query, key, k_beta, v_beta)]
    decay = decay.reshape(decay.shape[0], decay.shape[1], -1, chunk_size)
    upper = torch.ones(chunk_size, chunk_size, dtype=torch.bool, device=query.device).triu(1)
    cum = decay.cumsum(dim=3)
    pw = (cum.unsqueeze(4) - cum.unsqueeze(3)).masked_fill(upper, float("-inf")).exp()
    ut = (k_beta @ key.transpose(-1, -2)) * pw
    intra = (query @ key.transpose(-1, -2)) * pw
    dkb = k_beta * cum.exp().unsqueeze(-1)
    new_values = torch.linalg.solve_triangular(ut, v_beta, upper=False, unitriangular=True)
    k_cumdecay = torch.linalg.solve_triangular(ut, dkb, upper=False, unitriangular=True)
    del ut, dkb, v_beta, k_beta, pw
    state = torch.zeros(B, nv, kd, vd, dtype=new_values.dtype, device=new_values.device)
    out = torch.zeros_like(new_values)
    query = query * cum.exp().unsqueeze(-1)
    key = key * (cum[..., -1:] - cum).exp().unsqueeze(-1)
    cdec = cum[..., -1].exp()[..., None, None]
    for i in range(nc):
        v_new = new_values[:, :, i] - k_cumdecay[:, :, i] @ state
        out[:, :, i] = query[:, :, i] @ state + intra[:, :, i] @ v_new
        state = state * cdec[:, :, i] + key[:, :, i].transpose(-1, -2) @ v_new
    out = out.reshape(B, nv, -1, vd)[:, :, :T]
    return out.transpose(1, 2).to(initial_dtype, memory_format=torch.contiguous_format)


def rotate_half(x):
    h = x.shape[-1] // 2
    return torch.cat((-x[..., h:], x[..., :h]), dim=-1)


class Worker:
    """One device: a share of the rows, residual stream packed [tokens, H]."""

    def __init__(self, cfg, dev, rows_tok, emb_of, rdt, cdt, attn_tok, sub_tok, group, odt=torch.float32):
        self.cfg = cfg; self.dev = torch.device(dev); self.rdt = rdt; self.cdt = cdt; self.odt = odt
        self.attn_tok = attn_tok; self.sub_tok = sub_tok; self.group = group
        self.lens = np.array([len(t) for t in rows_tok]); self.offs = np.concatenate(([0], np.cumsum(self.lens)))
        self.N = int(self.offs[-1])
        self.res = emb_of(np.concatenate(rows_tok)).to(self.dev, rdt)
        assert self.res.shape == (self.N, cfg.H)
        order = np.argsort(-self.lens, kind="stable"); self.batches = []; cur = []
        for r in order:                                     # length-sorted batches, padded tokens <= attn_tok
            if cur and (len(cur) + 1) * self.lens[cur[0]] > attn_tok:
                self.batches.append(cur); cur = []
            cur.append(int(r))
        if cur:
            self.batches.append(cur)
        self.pos_cache = {}; self.t = {}; self.h2d_bytes = 0; self.fp32_redo = 0
        if self.dev.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.dev)

    def sync(self):
        if self.dev.type == "cuda":
            torch.cuda.synchronize(self.dev)

    def W(self, ent):
        x = tview(self.buf_t, ent).to(self.dev)
        return x.to(self.cdt) if x.dtype in (torch.bfloat16, torch.float16, torch.float32) else x

    # ---- token mixers -------------------------------------------------------------------------------------------------------
    def linear_attn(self, w, x):
        c = self.cfg; B, T, _ = x.shape; kdim = c.lkh * c.lkd; vdim = c.lvh * c.lvd
        qkv = x @ w["linear_attn.in_proj_qkv.weight"].T
        z = (x @ w["linear_attn.in_proj_z.weight"].T).reshape(B, T, -1, c.lvd)
        b = x @ w["linear_attn.in_proj_b.weight"].T; a = x @ w["linear_attn.in_proj_a.weight"].T
        cw = w["linear_attn.conv1d.weight"]                       # [conv_dim, 1, k]
        qkv = F.silu(F.conv1d(qkv.transpose(1, 2), cw, None, padding=cw.shape[-1] - 1, groups=cw.shape[0])[:, :, :T]).transpose(1, 2)
        q, k, v = torch.split(qkv, [kdim, kdim, vdim], dim=-1)
        q = q.reshape(B, T, -1, c.lkd); k = k.reshape(B, T, -1, c.lkd); v = v.reshape(B, T, -1, c.lvd)
        beta = b.sigmoid()
        g = -w["linear_attn.A_log"].float().exp() * F.softplus(a.float() + w["linear_attn.dt_bias"].float())
        o = chunk_gated_delta_rule(q, k, v, g, beta)
        o = o.reshape(-1, c.lvd); z = z.reshape(-1, c.lvd)
        o32 = o.float(); o32 = o32 * torch.rsqrt(o32.pow(2).mean(-1, keepdim=True) + c.eps)
        o = (w["linear_attn.norm.weight"].float() * o32.to(o.dtype).float() * F.silu(z.float())).to(x.dtype)
        return o.reshape(B, T, -1) @ w["linear_attn.out_proj.weight"].T

    def rope(self, T):
        if T not in self.pos_cache:
            c = self.cfg
            inv = 1.0 / (c.theta ** (torch.arange(0, c.rot, 2, dtype=torch.float32, device=self.dev) / c.rot))
            fr = torch.arange(T, dtype=torch.float32, device=self.dev)[:, None] * inv[None]
            emb = torch.cat((fr, fr), -1)
            self.pos_cache[T] = (emb.cos().to(self.cdt), emb.sin().to(self.cdt))
        return self.pos_cache[T]

    def full_attn(self, w, x):
        c = self.cfg; B, T, _ = x.shape
        qg = (x @ w["self_attn.q_proj.weight"].T).view(B, T, c.nh, 2 * c.hd)
        q, gate = qg[..., :c.hd], qg[..., c.hd:].reshape(B, T, -1)
        q = rms_zc(q, w["self_attn.q_norm.weight"], c.eps).to(x.dtype).transpose(1, 2)
        k = rms_zc((x @ w["self_attn.k_proj.weight"].T).view(B, T, c.nkv, c.hd), w["self_attn.k_norm.weight"], c.eps).to(x.dtype).transpose(1, 2)
        v = (x @ w["self_attn.v_proj.weight"].T).view(B, T, c.nkv, c.hd).transpose(1, 2)
        cos, sin = self.rope(T); r = c.rot
        q = torch.cat((q[..., :r] * cos + rotate_half(q[..., :r]) * sin, q[..., r:]), -1)
        k = torch.cat((k[..., :r] * cos + rotate_half(k[..., :r]) * sin, k[..., r:]), -1)
        rep = c.nh // c.nkv
        k = k[:, :, None].expand(B, c.nkv, rep, T, c.hd).reshape(B, c.nh, T, c.hd)
        v = v[:, :, None].expand(B, c.nkv, rep, T, c.hd).reshape(B, c.nh, T, c.hd)
        o = F.scaled_dot_product_attention(q, k, v, is_causal=True, scale=c.hd ** -0.5)
        o = o.transpose(1, 2).reshape(B, T, -1) * torch.sigmoid(gate)
        return o @ w["self_attn.o_proj.weight"].T

    # ---- one decoder layer ----------------------------------------------------------------------------------------------------
    def layer(self, li, ents, buf_t):
        c = self.cfg; self.buf_t = buf_t; t0 = time.time()
        dense = {k: self.W(v) for k, v in ents.items() if not k.startswith("experts.")}
        lin = c.types[li] == "linear_attention"
        for bt in self.batches:                             # token mixer, residual += mixer(norm(residual))
            T = int(self.lens[bt[0]]); B = len(bt)
            idx = torch.cat([torch.arange(self.offs[r], self.offs[r] + self.lens[r]) for r in bt])
            pad = torch.cat([torch.arange(T * j, T * j + self.lens[r]) for j, r in enumerate(bt)])
            idx = idx.to(self.dev); pad = pad.to(self.dev)
            x = torch.zeros(B * T, c.H, dtype=self.cdt, device=self.dev)
            x[pad] = rms_zc(self.res[idx], dense["input_layernorm.weight"], c.eps).to(self.cdt)
            x = x.view(B, T, c.H)
            o = self.linear_attn(dense, x) if lin else self.full_attn(dense, x)
            o = o.reshape(B * T, c.H)[pad]
            self.res[idx] = (self.res[idx].float() + o.float()).to(self.rdt)
            del x, o
        self.sync(); t1 = time.time()
        Wg = dense["mlp.gate.weight"]; CH = 16384; odt = self.odt
        for s0 in range(0, self.N, self.sub_tok):          # MoE on token slices, experts streamed in groups
            s1 = min(self.N, s0 + self.sub_tok); n = s1 - s0
            hs = torch.empty(n, c.H, dtype=self.cdt, device=self.dev); out = torch.empty(n, c.H, dtype=odt, device=self.dev)
            tv = torch.empty(n, c.topk, dtype=torch.float32, device=self.dev); ti = torch.empty(n, c.topk, dtype=torch.long, device=self.dev)
            for c0 in range(0, n, CH):                      # norm, router, shared expert in small chunks
                c1 = min(n, c0 + CH)
                h = rms_zc(self.res[s0 + c0:s0 + c1], dense["post_attention_layernorm.weight"], c.eps).to(self.cdt); hs[c0:c1] = h
                probs = torch.softmax((h @ Wg.T).float(), dim=-1)
                v, i = torch.topk(probs, c.topk, dim=-1); tv[c0:c1] = v / v.sum(-1, keepdim=True); ti[c0:c1] = i
                sh = (F.silu(h @ dense["mlp.shared_expert.gate_proj.weight"].T) * (h @ dense["mlp.shared_expert.up_proj.weight"].T)) \
                    @ dense["mlp.shared_expert.down_proj.weight"].T
                out[c0:c1] = (torch.sigmoid((h @ dense["mlp.shared_expert_gate.weight"].T).float()) * sh.float()).to(odt)
                del h, probs, sh
            fe = ti.reshape(-1); order = torch.argsort(fe, stable=True)
            tok = (order // c.topk); wts = tv.reshape(-1)[order].float()
            cnt = torch.bincount(fe, minlength=c.E).cpu().numpy(); st = np.concatenate(([0], np.cumsum(cnt)))
            del fe, order, tv, ti
            for g0 in range(0, c.E, self.group):
                es = [e for e in range(g0, min(c.E, g0 + self.group)) if cnt[e] > 0]
                packs = {}
                for e in es:                                # host -> device, packed 2-bit
                    for p in ("gate_proj", "up_proj", "down_proj"):
                        for f in ("q", "s", "m"):
                            t = tview(buf_t, ents[f"experts.{e}.{p}.{f}"]).to(self.dev, non_blocking=True)
                            packs[e, p, f] = t; self.h2d_bytes += t.numel() * t.element_size()
                for e in es:
                    wgt, wup, wdn = (dequant2(packs[e, p, "q"], packs[e, p, "s"], packs[e, p, "m"], self.cdt)
                                     for p in ("gate_proj", "up_proj", "down_proj"))
                    for a in range(int(st[e]), int(st[e + 1]), 8192):          # tokens of a hot expert in chunks
                        b = min(int(st[e + 1]), a + 8192); tk = tok[a:b]; xe = hs[tk]
                        ye = (F.silu(xe @ wgt.T) * (xe @ wup.T)) @ wdn.T
                        if self.cdt != torch.float32 and not bool(torch.isfinite(ye).all()):   # fp16 overflow: redo in fp32
                            x32 = xe.float(); ye = (F.silu(x32 @ wgt.float().T) * (x32 @ wup.float().T)) @ wdn.float().T
                            self.fp32_redo += 1
                        out.index_add_(0, tk, (ye.float() * wts[a:b, None]).to(odt))
                    del wgt, wup, wdn
                del packs
            for c0 in range(0, n, CH):
                c1 = min(n, c0 + CH)
                self.res[s0 + c0:s0 + c1] = (self.res[s0 + c0:s0 + c1].float() + out[c0:c1].float()).to(self.rdt)
            del hs, out, tok, wts
        self.sync(); t2 = time.time()
        self.t[li] = dict(attn_s=round(t1 - t0, 2), moe_s=round(t2 - t1, 2), nonfinite=sum(int((~torch.isfinite(self.res[j:j + 16384])).sum()) for j in range(0, self.N, 16384)),
                          fp32_redo=self.fp32_redo)
        self.buf_t = None

    def pooled(self):
        out = torch.empty(len(self.lens), self.cfg.H, dtype=torch.float32)
        for i in range(len(self.lens)):
            out[i] = self.res[self.offs[i]:self.offs[i + 1]].float().mean(0).cpu()
        return out

    def vram_peak_gib(self):
        return round(torch.cuda.max_memory_allocated(self.dev) / 2**30, 2) if self.dev.type == "cuda" else 0.0


def pin_host(buf):
    """Page-lock a numpy buffer for all CUDA contexts (cudaHostRegisterPortable); False if it fails."""
    try:
        r = torch.cuda.cudart().cudaHostRegister(buf.ctypes.data, buf.nbytes, 1)
        return int(getattr(r, "value", r)) == 0
    except Exception:  # noqa: BLE001
        return False


def run(roots, tokens, offsets, upto, pool_layers, devices, rdt, cdt, attn_tok, sub_tok, group, deadline_s, n_buf, log=print,
        odt=torch.float32, pin=False):
    """tokens/offsets: concatenated token ids of the rows; returns (pooled {layer: [n_rows, H] fp32}, report dict)."""
    T0 = time.time()
    cfgp = next(os.path.join(r, "config.json") for r in roots if os.path.isfile(os.path.join(r, "config.json")))
    cfg = Cfg(json.load(open(cfgp))); src = LayerSource(roots)
    rows = [tokens[offsets[i]:offsets[i + 1]] for i in range(len(offsets) - 1)]
    n = len(rows); lens = np.array([len(r) for r in rows])
    share = [[] for _ in devices]; load = np.zeros(len(devices))
    for r in np.argsort(-lens, kind="stable"):                # balance tokens across devices
        d = int(load.argmin()); share[d].append(int(r)); load[d] += lens[r]
    uniq = np.unique(tokens); emb = src.embed_rows(uniq); pos = {int(t): j for j, t in enumerate(uniq)}
    emb_of = lambda toks: emb[torch.as_tensor([pos[int(t)] for t in toks])]
    workers = [Worker(cfg, d, [rows[r] for r in sh], emb_of, rdt, cdt, attn_tok, sub_tok, group, odt) for d, sh in zip(devices, share)]
    del emb
    t_setup = time.time() - T0
    log(f"setup {t_setup:.1f}s rows {n} tokens {int(lens.sum())} share {[len(s) for s in share]} tokens/dev {load.tolist()}")
    bufsz = max(src.layer_bytes(i) for i in range(upto + 1))
    bufs = [np.empty(bufsz, np.uint8) for _ in range(n_buf)]
    pinned = [pin_host(b) for b in bufs] if pin and devices[0].startswith("cuda") else [False] * n_buf
    log(f"host buffers {n_buf} x {bufsz / 2**30:.2f} GiB pinned {pinned}")
    free = queue.Queue(); [free.put(j) for j in range(n_buf)]; ready = queue.Queue(maxsize=n_buf)

    def prefetch():
        try:
            for li in range(upto + 1):
                j = free.get()
                if j is None:
                    return
                ready.put((li, j, src.read_layer(li, bufs[j])))
        except Exception as e:
            ready.put(("ERROR", None, e))

    th = threading.Thread(target=prefetch, daemon=True); th.start()
    pooled = {}; layers = []; tpass = time.time(); stopped = None
    for li in range(upto + 1):
        tw = time.time(); k, j, ents = ready.get(); wait = time.time() - tw
        if k == "ERROR":
            raise ents
        assert k == li
        buf_t = torch.from_numpy(bufs[j]); errs = []

        def go(w):
            try:
                w.layer(li, ents, buf_t)
            except Exception as e:  # noqa: BLE001
                errs.append(e)

        ths = [threading.Thread(target=go, args=(w,)) for w in workers]
        [t.start() for t in ths]; [t.join() for t in ths]
        if errs:
            free.put(None); raise errs[0]
        free.put(j)
        if li in pool_layers:
            parts = [w.pooled() for w in workers]; P = torch.empty(n, cfg.H)
            for sh, p in zip(share, parts):
                P[torch.as_tensor(sh)] = p
            pooled[li] = P
        wall = time.time() - tw
        layers.append(dict(layer=li, type=cfg.types[li], read_s=round(src.read_s[li], 2), wait_s=round(wait, 2), wall_s=round(wall, 2),
                           dev=[w.t[li] for w in workers]))
        log(f"L{li:02d} {cfg.types[li][:4]} read {src.read_s[li]:.1f}s wait {wait:.1f}s wall {wall:.1f}s "
            f"dev {[w.t[li] for w in workers]} elapsed {time.time() - tpass:.0f}s")
        if deadline_s and time.time() - tpass > deadline_s and li < upto:
            stopped = li; log(f"GUARD stop after L{li}"); break
    free.put(None); src.close()
    rep = dict(rows=n, tokens=int(lens.sum()), tokens_per_dev=load.tolist(), upto=upto, done_upto=layers[-1]["layer"], guard_stop=stopped,
               t_setup=round(t_setup, 2), t_layers=round(time.time() - tpass, 2), T_pass=round(time.time() - T0, 2), layers=layers,
               read_bytes=src.bytes, read_gbps=round(src.bytes / 1e9 / max(1e-9, sum(src.read_s.values())), 3),
               h2d_gb=[round(w.h2d_bytes / 1e9, 2) for w in workers], vram_peak_gib=[w.vram_peak_gib() for w in workers],
               ram_peak_gib=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20, 2), n_buf=n_buf, bufsz=bufsz,
               attn_tok=attn_tok, sub_tok=sub_tok, group=group, rdt=str(rdt), cdt=str(cdt), odt=str(odt), pinned=pinned,
               fp32_redo=[w.fp32_redo for w in workers], devices=[str(d) for d in devices])
    return pooled, rep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True); ap.add_argument("--out", required=True); ap.add_argument("--report", required=True)
    ap.add_argument("--roots", nargs="+", required=True); ap.add_argument("--upto", type=int, default=20)
    ap.add_argument("--pool", default="6,12,18,20"); ap.add_argument("--res-dtype", default="bf16")
    ap.add_argument("--attn-tok", type=int, default=4096); ap.add_argument("--sub-tok", type=int, default=100_000)
    ap.add_argument("--group", type=int, default=32); ap.add_argument("--deadline-s", type=int, default=0)
    ap.add_argument("--n-buf", type=int, default=0); ap.add_argument("--cpu-devices", type=int, default=0)
    ap.add_argument("--out-dtype", default="fp32"); ap.add_argument("--pin", type=int, default=0)
    a = ap.parse_args()
    z = np.load(a.input); toks, offs, ids = z["tokens"], z["offsets"], z["ids"]
    if a.cpu_devices or not torch.cuda.is_available():
        devices = ["cpu"] * max(1, a.cpu_devices); cdt = torch.float32; rdt = torch.float32
    else:
        devices = [f"cuda:{i}" for i in range(torch.cuda.device_count())]; cdt = torch.float16
        rdt = {"bf16": torch.bfloat16, "fp32": torch.float32}[a.res_dtype]
    n_buf = a.n_buf
    if not n_buf:                                           # two buffers if RAM allows (overlap), else one
        avail = int(next(l for l in open("/proc/meminfo") if l.startswith("MemAvailable")).split()[1]) * 1024
        roots_cfg = Cfg(json.load(open(next(os.path.join(r, "config.json") for r in a.roots if os.path.isfile(os.path.join(r, "config.json"))))))
        src = LayerSource(a.roots, threads=1); need = max(src.layer_bytes(i) for i in range(a.upto + 1)); src.close()
        n_buf = 2 if avail > 2 * need + (6 << 30) else 1
        print(f"MemAvailable {avail / 2**30:.1f} GiB, layer buffer {need / 2**30:.2f} GiB -> n_buf {n_buf}", flush=True)
    pools = sorted({int(x) for x in a.pool.split(",")})
    odt = {"fp32": torch.float32, "fp16": torch.float16}[a.out_dtype] if cdt != torch.float32 else torch.float32
    P, rep = run(a.roots, toks, offs, a.upto, pools, devices, rdt, cdt, a.attn_tok, a.sub_tok, a.group, a.deadline_s, n_buf,
                 log=lambda s: print(s, flush=True), odt=odt, pin=bool(a.pin))
    np.savez(a.out, ids=ids, **{f"L{li:02d}": P[li].numpy().astype(np.float16) for li in P})
    json.dump(rep, open(a.report, "w"), indent=1)
    print("READER DONE", json.dumps({k: v for k, v in rep.items() if k != "layers"}), flush=True)


if __name__ == "__main__":
    main()
