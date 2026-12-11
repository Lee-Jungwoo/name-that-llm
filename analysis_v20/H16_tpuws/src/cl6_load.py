# cl6 classifier: a cut base (layers 0..END-1), LoRA on layers 0..START-1, layers START..END-1 trained fully, final norm OFF,
# masked mean at 8 depths (BOS excluded), a LayerNorm per depth, concatenated -> plain head + centred head.
# LoRA / pooling / heads follow the LoRA24 recipe (elevenp1gff/name-that-llm-research, train/lora24.py, MIT).
# Works on TPU (training) and on GPU/CPU (inference): build(...) + logp(...).
# v20-H11 (ours): + final_norm switch (A q8v5 keeps the final norm), START == END allowed (LoRA on every kept layer, no fully trained
# layer), first token always excluded (A l24_predict: mask[:, 0] = 0), export_a(): PEFT adapter + heads.pt + meta.json in A's l24 format.
# v20-H12 (ours): + load_state() (the stage-1 weights of the data-parallel run, loaded by every stage-2 job).
# v20-H13 (ours): enable_checkpointing(amp=...) (fp32 XLA equivalence test: no bf16 autocast in the recompute).
# v20-H16 (ours): read_public / load_public / export_public_form (warm start from the public v5 adapters, export in their exact file set).
import os, glob, math, shutil, functools, torch, torch.nn as nn, torch.nn.functional as F

TARGETS = ('q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj')

def load_base(model_path, END, dtype=torch.float32, attn='eager'):
    from transformers import AutoModel, AutoModelForCausalLM, AutoConfig
    cfg = AutoConfig.from_pretrained(model_path, trust_remote_code=True); tc = cfg.text_config if hasattr(cfg, 'text_config') else cfg
    tc.num_hidden_layers = END; tc.use_cache = False
    if getattr(tc, 'layer_types', None) is not None: tc.layer_types = tc.layer_types[:END]
    errs = []
    for loader in ('auto', 'causal'):
        try:
            kw = dict(config=cfg, torch_dtype=dtype, low_cpu_mem_usage=True, trust_remote_code=True, attn_implementation=attn)
            m = AutoModel.from_pretrained(model_path, **kw) if loader == 'auto' else AutoModelForCausalLM.from_pretrained(model_path, **kw).model
            return m.eval()
        except Exception as e: errs.append('%s: %s' % (loader, str(e)[:300]))
    raise RuntimeError(' | '.join(errs))

def layer_list(model, END):
    c = [(name, mod) for name, mod in model.named_modules() if isinstance(mod, nn.ModuleList) and len(mod) == END]
    c = [x for x in c if ('layers' in x[0] or 'blocks' in x[0] or x[0].split('.')[-1] == 'h')] or c
    assert c, 'no list of %d decoder layers found' % END
    return c[0][1]

def drop_final_norm(model):
    """the recipe: no final norm (the pooled depths get their own LayerNorms)"""
    for a in ('norm', 'ln_f', 'final_layernorm', 'final_layer_norm'):
        if isinstance(getattr(model, a, None), nn.Module): setattr(model, a, nn.Identity()); return a
    raise RuntimeError('final norm not found: cannot switch it off')

def save_cut(model_path, END, out_dir, tok=None, dtype=torch.bfloat16):
    """layers 0..END-1 (+ embeddings, final norm) saved as a normal HF model: load_base(out_dir, END) works on it"""
    m = load_base(model_path, END, dtype=dtype)
    shutil.rmtree(out_dir, ignore_errors=True); m.save_pretrained(out_dir, safe_serialization=True, max_shard_size='2GB')
    if tok is not None: tok.save_pretrained(out_dir)
    for f in glob.glob(os.path.join(model_path, '*.py')): shutil.copy(f, out_dir)
    del m

class LoRALinear(nn.Module):
    """y = W x + b + dropout(x) A^T B^T * alpha/r, W/b frozen; A, B fp32, cast to the activation dtype (lora24.py)"""
    def __init__(s, base, r, alpha, dropout):
        super().__init__(); s.base = base
        for p in s.base.parameters(): p.requires_grad_(False)
        s.r = int(r); s.scale = float(alpha) / float(r); s.p = float(dropout)
        s.lora_A = nn.Parameter(torch.empty(s.r, base.in_features, dtype=torch.float32))
        s.lora_B = nn.Parameter(torch.zeros(base.out_features, s.r, dtype=torch.float32))
        nn.init.kaiming_uniform_(s.lora_A, a=math.sqrt(5))
    def forward(s, x):
        out = s.base(x)
        if s.p > 0: x = F.dropout(x, s.p, s.training)
        dt = x.dtype
        return out + ((x @ s.lora_A.to(dt).t()) @ s.lora_B.to(dt).t()) * s.scale

def inject_lora(model, END, START, r, alpha, dropout):
    """LoRA on q,k,v,o,gate,up,down of layers 0..START-1; a missing projection is an error (never skipped silently)"""
    L = layer_list(model, END); n = 0
    for i in range(START):
        for name in TARGETS:
            holder = next((h for h in (getattr(L[i], 'self_attn', None), getattr(L[i], 'mlp', None)) if h is not None and isinstance(getattr(h, name, None), nn.Linear)), None)
            if holder is None: raise RuntimeError('layer %d: %s is not an nn.Linear in self_attn / mlp' % (i, name))
            setattr(holder, name, LoRALinear(getattr(holder, name), r, alpha, dropout)); n += 1
    return n

class Net(nn.Module):
    def __init__(s, trunk, depths, D, NC, drop_first):
        super().__init__(); s.trunk = trunk; s.depths = [int(d) for d in depths]; s.drop_first = bool(drop_first)
        s.norms = nn.ModuleList([nn.LayerNorm(D) for _ in s.depths])
        s.plain = nn.Linear(D * len(s.depths), NC); s.centred = nn.Linear(D * len(s.depths), NC)
    def hidden(s, ids, am):
        hs = s.trunk(input_ids=ids, attention_mask=am, output_hidden_states=True, use_cache=False).hidden_states
        if len(hs) <= max(s.depths): raise RuntimeError('%d hidden states, depth %d needed' % (len(hs), max(s.depths)))
        return hs
    def pool(s, hs, am):
        m = am.unsqueeze(-1).float()
        if s.drop_first: m = torch.cat([torch.zeros_like(m[:, :1]), m[:, 1:]], 1)      # token 0 = BOS (attention sink), not content
        den = m.sum(1).clamp(min=1.0)
        return torch.cat([nm((hs[d].float() * m).sum(1) / den) for d, nm in zip(s.depths, s.norms)], -1)

def make_net(model, START, END, depths, D, NC, r, alpha, ldrop, drop_first, final_norm=False):
    """freeze everything, final norm off (unless final_norm), LoRA below START, layers START..END-1 fully trained (fp32), heads fp32"""
    if not final_norm: drop_final_norm(model)
    for p in model.parameters(): p.requires_grad_(False)
    n_lora = inject_lora(model, END, START, r, alpha, ldrop)
    L = layer_list(model, END)
    for j in range(START, END):
        L[j].float()
        for p in L[j].parameters(): p.requires_grad_(True)
    net = Net(model, depths, D, NC, drop_first)                     # never net.float(): the frozen trunk stays in its dtype
    for mod in (net.norms, net.plain, net.centred): mod.float()
    return net, n_lora

def param_groups(net, START, END):
    """three groups: LoRA factors, the fully trained layers, the heads (+ their LayerNorms)"""
    L = layer_list(net.trunk, END); top = {id(p) for j in range(START, END) for p in L[j].parameters()}
    lora = [p for n_, p in net.trunk.named_parameters() if '.lora_' in n_ and p.requires_grad]
    topp = [p for p in net.trunk.parameters() if id(p) in top]
    head = list(net.norms.parameters()) + list(net.plain.parameters()) + list(net.centred.parameters())
    n_all = sum(1 for p in net.parameters() if p.requires_grad)
    assert len(lora) + len(topp) + len(head) == n_all, 'a trainable parameter is in no optimiser group'
    return lora, topp, head

def enable_checkpointing(model, END, use_xla, amp=True):
    """activation checkpointing per decoder layer, wrapped around .forward so the hidden states captured by the
    model's output hooks are the checkpoint OUTPUTS (they carry gradients). Active only while gradients are on."""
    fn, which = None, None
    if use_xla:
        try:
            from torch_xla.utils.checkpoint import checkpoint as fn; which = 'torch_xla.utils.checkpoint'
        except Exception: fn = None
    if fn is None:
        from torch.utils.checkpoint import checkpoint as fn; which = 'torch.utils.checkpoint'
    # preserve_rng_state=False: no get/set of the XLA RNG seed around every layer (it breaks and recompiles the step graph);
    # the LoRA dropout mask of the recompute then differs from the forward one (a little gradient noise)
    fn = functools.partial(fn, use_reentrant=True, preserve_rng_state=False); which += ' (reentrant, preserve_rng_state=False)'
    emb = model.get_input_embeddings()
    emb.register_forward_hook(lambda m_, i_, o_: o_.requires_grad_(True) if torch.is_grad_enabled() else o_)   # the reentrant checkpoint needs an input with grad
    import contextlib
    def ac():       # the recompute in the backward pass runs under the same bf16 autocast as the forward pass (explicitly, not inherited)
        return torch.autocast('xla', dtype=torch.bfloat16) if (use_xla and amp) else contextlib.nullcontext()
    for lay in layer_list(model, END):
        orig = lay.forward
        def fwd(hidden_states, *args, _orig=orig, **kwargs):
            if not (torch.is_grad_enabled() and hidden_states.requires_grad): return _orig(hidden_states, *args, **kwargs)
            def run(h):
                with ac(): return _orig(h, *args, **kwargs)
            return fn(run, hidden_states)
        lay.forward = fwd
    return which

def state_of(net, START, END):
    """trained weights only: top layers fp16, LoRA factors fp32, LayerNorms + heads fp32"""
    L = layer_list(net.trunk, END); sd = {}
    for j in range(START, END):
        for k, v in L[j].state_dict().items(): sd['top%d.%s' % (j, k)] = v.detach().to('cpu', torch.float16)
    for n_, mod in net.trunk.named_modules():
        if isinstance(mod, LoRALinear):
            sd['lora.%s.A' % n_] = mod.lora_A.detach().to('cpu', torch.float32); sd['lora.%s.B' % n_] = mod.lora_B.detach().to('cpu', torch.float32)
    for pre, mod in (('norms', net.norms), ('plain', net.plain), ('centred', net.centred)):
        for k, v in mod.state_dict().items(): sd['%s.%s' % (pre, k)] = v.detach().to('cpu', torch.float32)
    return sd

def build(base_dir, ckpt_path, info, device='cpu', dtype=torch.float32, attn='eager'):
    """inference: base cut + one saved checkpoint -> Net (eval)"""
    START, END = int(info['START']), int(info['END'])
    model = load_base(base_dir, END, dtype=dtype, attn=attn)
    net, _ = make_net(model, START, END, info['DEPTHS'], int(info['D']), int(info['NC']), int(info['LORA_R']), float(info['LORA_ALPHA']), 0.0, bool(info['DROP_FIRST']),
                      final_norm=bool(info.get('FINAL_NORM', False)))
    sd = torch.load(ckpt_path, map_location='cpu'); L = layer_list(model, END); used = set()
    for j in range(START, END):
        pre = 'top%d.' % j; L[j].load_state_dict({k[len(pre):]: v for k, v in sd.items() if k.startswith(pre)}, strict=True); used |= {k for k in sd if k.startswith(pre)}
    for n_, mod in model.named_modules():
        if isinstance(mod, LoRALinear):
            with torch.no_grad(): mod.lora_A.copy_(sd['lora.%s.A' % n_]); mod.lora_B.copy_(sd['lora.%s.B' % n_])
            used |= {'lora.%s.A' % n_, 'lora.%s.B' % n_}
    for pre, mod in (('norms', net.norms), ('plain', net.plain), ('centred', net.centred)):
        mod.load_state_dict({k[len(pre) + 1:]: v for k, v in sd.items() if k.startswith(pre + '.')}, strict=True); used |= {k for k in sd if k.startswith(pre + '.')}
    left = set(sd) - used
    if left: raise RuntimeError('%d saved tensors not used, e.g. %s' % (len(left), sorted(left)[:3]))
    if dtype != torch.float32:
        for j in range(START, END): L[j].to(dtype)
    return net.to(device).eval()

@torch.no_grad()
def logp(net, ids, am):
    """plain-head log-probs; ids: tokenizer(add_special_tokens=True, max_length=MAXTOK-1) + EOS appended"""
    z = net.pool(net.hidden(ids, am), am)
    return net.plain(z).float().log_softmax(-1)

# ---- v20-H11: export in A's l24 format (Av20c infer.py l24_predict: PEFT LoRA deltas merged into the base, heads.pt, meta.json labels) ----
def export_a(net, out_dir, labels, r, alpha, base_name, extra=None):
    """adapter_config.json + adapter_model.safetensors (base_model.model.<module>.lora_{A,B}.weight, fp32) + heads.pt + meta.json.
    Only LoRA factors and heads are written: A's loader reads nothing else, so a fully trained layer cannot be exported."""
    import json
    from safetensors.torch import save_file
    os.makedirs(out_dir, exist_ok=True); sd = {}; mods = set()
    for n_, mod in net.trunk.named_modules():
        if isinstance(mod, LoRALinear):
            sd['base_model.model.%s.lora_A.weight' % n_] = mod.lora_A.detach().to('cpu', torch.float32).contiguous()
            sd['base_model.model.%s.lora_B.weight' % n_] = mod.lora_B.detach().to('cpu', torch.float32).contiguous()
            mods.add(n_.split('.')[-1])
    if any(p.requires_grad for n_, p in net.trunk.named_parameters() if '.lora_' not in n_):
        raise RuntimeError('a fully trained trunk weight exists: A format holds LoRA + heads only')
    save_file(sd, os.path.join(out_dir, 'adapter_model.safetensors'))
    cfg = dict(peft_type='LORA', base_model_name_or_path=base_name, auto_mapping=dict(base_model_class=type(net.trunk).__name__, parent_library=type(net.trunk).__module__),
               r=int(r), lora_alpha=float(alpha), lora_dropout=0.05, bias='none', fan_in_fan_out=False, inference_mode=True, init_lora_weights=True,
               target_modules=sorted(mods), modules_to_save=None, layers_to_transform=None, layers_pattern=None, use_rslora=False, use_dora=False,
               task_type=None, revision=None)
    json.dump(cfg, open(os.path.join(out_dir, 'adapter_config.json'), 'w'), indent=1)
    H = {}
    for i, nm in enumerate(net.norms):
        H['norms.%d.weight' % i] = nm.weight.detach().to('cpu', torch.float32).clone(); H['norms.%d.bias' % i] = nm.bias.detach().to('cpu', torch.float32).clone()
    for src, dst in (('plain', 'plain'), ('centred', 'centered')):
        m_ = getattr(net, src); H['%s.weight' % dst] = m_.weight.detach().to('cpu', torch.float32).clone(); H['%s.bias' % dst] = m_.bias.detach().to('cpu', torch.float32).clone()
    torch.save(H, os.path.join(out_dir, 'heads.pt'))
    meta = dict(labels=list(labels), depths=list(net.depths), drop_first=net.drop_first)
    if extra: meta.update(extra)
    json.dump(meta, open(os.path.join(out_dir, 'meta.json'), 'w'), indent=1)
    return len(sd) // 2

# ---- v20-H12: load a state_of() dict (stage 1 shared by data parallel) into a freshly built net (LoRA + heads; no fully trained layer) ----
def load_state(net, sd, START, END):
    L = layer_list(net.trunk, END); used = set()
    for j in range(START, END):
        pre = 'top%d.' % j; L[j].load_state_dict({k[len(pre):]: v for k, v in sd.items() if k.startswith(pre)}, strict=True); used |= {k for k in sd if k.startswith(pre)}
    n = 0
    for n_, mod in net.trunk.named_modules():
        if isinstance(mod, LoRALinear):
            with torch.no_grad(): mod.lora_A.copy_(sd['lora.%s.A' % n_]); mod.lora_B.copy_(sd['lora.%s.B' % n_])
            used |= {'lora.%s.A' % n_, 'lora.%s.B' % n_}; n += 1
    for pre, mod in (('norms', net.norms), ('plain', net.plain), ('centred', net.centred)):
        mod.load_state_dict({k[len(pre) + 1:]: v for k, v in sd.items() if k.startswith(pre + '.')}, strict=True); used |= {k for k in sd if k.startswith(pre + '.')}
    left = set(sd) - used
    if left: raise RuntimeError('%d saved tensors not used, e.g. %s' % (len(left), sorted(left)[:3]))
    return n

# ---- v20-H16 (ours): warm start from a public A-format adapter folder (dhruvtibarewal/nlm-l24-adapters-v5) and export in the SAME file set ----
def _pub_key(n_):
    return 'base_model.model.%s' % n_

def read_public(adapter_dir):
    """the public folder on the CPU: LoRA state (key order kept), heads (key order kept), config bytes"""
    from safetensors.torch import load_file
    sd = load_file(os.path.join(adapter_dir, 'adapter_model.safetensors'))
    H = torch.load(os.path.join(adapter_dir, 'heads.pt'), map_location='cpu')
    cfg = open(os.path.join(adapter_dir, 'adapter_config.json'), 'rb').read()
    return sd, H, cfg

def load_public(net, sd, H, START, END):
    """public LoRA A/B (fp32) into every LoRALinear of the trunk + LayerNorms / plain / centred from heads.pt (centered -> centred).
    Every LoRALinear must find its two keys; public keys of layers >= END (q14v5: 24..26) are left out (they never reach a used depth)."""
    used = set(); n = 0
    for n_, mod in net.trunk.named_modules():
        if isinstance(mod, LoRALinear):
            ka, kb = _pub_key(n_) + '.lora_A.weight', _pub_key(n_) + '.lora_B.weight'
            if ka not in sd: raise KeyError('public adapter has no %s' % ka)
            assert tuple(sd[ka].shape) == tuple(mod.lora_A.shape) and tuple(sd[kb].shape) == tuple(mod.lora_B.shape), (n_, sd[ka].shape, mod.lora_A.shape)
            with torch.no_grad(): mod.lora_A.copy_(sd[ka].float()); mod.lora_B.copy_(sd[kb].float())
            used |= {ka, kb}; n += 1
    left = sorted(set(sd) - used)
    import re as _re
    bad = [k for k in left if int(_re.search(r'layers\.(\d+)\.', k).group(1)) < END]
    if bad: raise RuntimeError('%d public LoRA tensors below layer %d not loaded, e.g. %s' % (len(bad), END, bad[:3]))
    with torch.no_grad():
        for i, nm in enumerate(net.norms): nm.weight.copy_(H['norms.%d.weight' % i].float()); nm.bias.copy_(H['norms.%d.bias' % i].float())
        for src, dst in (('plain', 'plain'), ('centered', 'centred')):
            getattr(net, dst).weight.copy_(H['%s.weight' % src].float()); getattr(net, dst).bias.copy_(H['%s.bias' % src].float())
    hk = {'norms.%d.%s' % (i, w) for i in range(len(net.norms)) for w in ('weight', 'bias')} | {'%s.%s' % (p, w) for p in ('plain', 'centered') for w in ('weight', 'bias')}
    assert set(H) == hk, ('heads.pt keys', sorted(set(H) ^ hk)[:4])
    return n, len(left)

def export_public_form(net, out_dir, pub_sd, pub_H, pub_cfg_bytes, extra_meta=None):
    """the public file set: adapter_config.json (public bytes), adapter_model.safetensors (public key order, dtypes, shapes; our values for the
    trained modules, the public bytes for the rest = q14v5 layers 24..26), heads.pt (public key order / dtypes). No meta.json (A LABELS order).
    extra_meta -> a SEPARATE file h16_meta.json (A's loader only reads meta.json for labels)."""
    import json
    from safetensors.torch import save_file
    os.makedirs(out_dir, exist_ok=True); ours = {}
    for n_, mod in net.trunk.named_modules():
        if isinstance(mod, LoRALinear):
            ours[_pub_key(n_) + '.lora_A.weight'] = mod.lora_A.detach().to('cpu', torch.float32)
            ours[_pub_key(n_) + '.lora_B.weight'] = mod.lora_B.detach().to('cpu', torch.float32)
    out = {}
    for k, v in pub_sd.items():
        t = ours.get(k, v)
        assert tuple(t.shape) == tuple(v.shape), k
        out[k] = t.to(v.dtype).contiguous()
    assert len(set(ours) - set(pub_sd)) == 0, 'trained modules missing in the public key set'
    save_file(out, os.path.join(out_dir, 'adapter_model.safetensors'), metadata={'format': 'pt'})
    open(os.path.join(out_dir, 'adapter_config.json'), 'wb').write(pub_cfg_bytes)
    cur = {}
    for i, nm in enumerate(net.norms):
        cur['norms.%d.weight' % i] = nm.weight.detach().to('cpu', torch.float32).clone(); cur['norms.%d.bias' % i] = nm.bias.detach().to('cpu', torch.float32).clone()
    for src, dst in (('plain', 'plain'), ('centred', 'centered')):
        m_ = getattr(net, src); cur['%s.weight' % dst] = m_.weight.detach().to('cpu', torch.float32).clone(); cur['%s.bias' % dst] = m_.bias.detach().to('cpu', torch.float32).clone()
    from collections import OrderedDict
    Ho = OrderedDict((k, cur[k].to(pub_H[k].dtype)) for k in pub_H)
    torch.save(Ho, os.path.join(out_dir, 'heads.pt'))
    if extra_meta: json.dump(extra_meta, open(os.path.join(out_dir, 'h16_meta.json'), 'w'), indent=1, default=float)
    return len(ours) // 2, len(pub_sd) // 2 - len(ours) // 2
