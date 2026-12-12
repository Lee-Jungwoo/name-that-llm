"""v21-H37 (ours): siddhantrajhans' late Qwen3.8-27B reader "q38r" (Apache-2.0) on 2x T4, without their unpublished base copy.

Their code (pipeline-code/infer_lora5.py, run_member): AutoModel(Qwen3.8-27B text) in NF4 (double quant, fp16 compute),
PEFT LoRA r16 alpha 32 on q/k/v/o, gate/up/down and the linear-attention in_proj_qkv/in_proj_z/out_proj of all 64 layers,
a head on six depths (outputs of decoder layers l-1 for l in 16 26 35 45 54 63: masked mean without the first token,
LayerNorm each, softmax(lw)-weighted sum, Linear 5120 -> 18), log_softmax; text = tokens (max 383, no special tokens) + eos.
Ours: the NF4 base is our byte bundle of the public shards (nischaydnk, same NF4 settings) loaded the way v19-H2 d27b does
on T4 (text-only seq-cls checkpoint, FusedRMSNormGated off, triangular gated delta rule); the LoRA runs as float32 forward
hooks (output + 2.0 * (x A^T) B^T) whose weights can be swapped (stage1 <-> full) without reloading the base.

    python q38r_reader.py --p0 --out p0.json                         # the P0 gates (design b9721e0 4장)
    python q38r_reader.py --rows rows.csv --out lp.npz --deadline-epoch T [--eos ID]   # score rows with the full model
"""
import argparse, glob, json, os, shutil, struct, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd

T0 = time.time()
LABELS = ['claude-fable-5', 'claude-opus-4-6', 'claude-opus-4-8', 'claude-opus-5', 'claude-sonnet-5', 'gemini-3.1-pro-preview',
          'gemini-3.6-flash', 'gemini-3.7-flash', 'gemini-3.8-flash', 'glm-5.3', 'glm-5.3-flash', 'gpt-5.5', 'gpt-5.6-luna',
          'gpt-5.6-sol', 'gpt-5.6-terra', 'gpt-6-astra', 'kimi-k3', 'qwen3.8-max']
KEEP, MAX_LEN, SCALE = 64, 384, 2.0
POOL_LAYERS = sorted(set([max(1, round(KEEP * f)) for f in (0.25, 0.4, 0.55, 0.7, 0.85)] + [KEEP - 1]))   # [16, 26, 35, 45, 54, 63]
FULL_SHA = 'ec82e95e88ae8eabc6739ae4c744e10f1d5e49065bb82a9f8b337b563220a0f5'
SHARD_BYTES = {1: 3967729345, 2: 3973498935, 3: 3992447327, 4: 3177373561}   # nischaydnk bundle (P0 path only)
# v21-H37 덧붙임 4: build base = lightningv08 name-that-llm-artifacts/qwen38-27b-nf4 = greghavens/Qwen3.8-27B-bnb-4bit rev 26157380225e
GREG_BYTES = {1: 2542796928, 2: 3967729339, 3: 3973498949, 4: 3992447326, 5: 4000148996, 6: 98537568, 7: 849400424}
EXTRA_OK = ('lm_head.', 'model.visual.', 'mtp.')     # in the greghavens shards, not in the text-only seq-cls model
REC = dict(script='q38r_reader', pool_layers=POOL_LAYERS)


def log(*a):
    print(f"[q38r {time.strftime('%H:%M:%S')} | {(time.time() - T0) / 60:5.1f} min]", *a, flush=True)


def find1(root, name):
    hits = sorted(glob.glob(f'{root}/**/{name}', recursive=True))
    assert hits, f'{name} not found under {root}'
    return Path(hits[0])


def locate(input_root='/kaggle/input'):
    full = find1(input_root, 'q38r__full.pt')
    idx = sorted(glob.glob(f'{input_root}/**/qwen38-27b-nf4/model.safetensors.index.json', recursive=True))
    assert idx, 'lightningv08 qwen38-27b-nf4 (greghavens NF4) is not attached'
    lv = Path(idx[0]).parent
    loc = dict(full=full, stage1=full.parent / 'q38r__stage1.pt', args=full.parent / 'q38r__args.json',
               l63=full.parent / 'check_l63_mean.npy', oof_s1=full.parent / 'oof__q38r4__stage1_on_train.npz',
               shards=[lv / f'model-{i:05d}-of-00007.safetensors' for i in range(1, 8)], config=full.parent / 'bundle_config.json', tokdir=lv,
               wheels=sorted(glob.glob(f'{input_root}/**/qwen38-offline-linux/*.whl', recursive=True)))
    a = json.loads(loc['args'].read_text())
    assert a == {'keep': 64, 'r': 16, 'max_len': 384, 'quant': 'nf4', 'stage': 1}, a
    if GREG_BYTES:
        for i, p in enumerate(loc['shards'], 1):
            assert p.stat().st_size == GREG_BYTES[i], (p, p.stat().st_size)
    assert loc['config'].is_file()
    for f in ('tokenizer.json', 'tokenizer_config.json'):
        assert (lv / f).is_file(), f
    return loc


def shard_header(path):
    with open(path, 'rb') as f:
        return json.loads(f.read(struct.unpack('<Q', f.read(8))[0]))


def stage_shards(shards, local_dir, reserve_gb=3.0, threads=4):
    """d27b (v19-H2) R30': copy to local disk when there is room, else parallel pre-read into the page cache."""
    t = time.time(); total = sum(p.stat().st_size for p in shards); local_dir.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(local_dir).free; rec = dict(total_gb=round(total / 1e9, 3), free_gb=round(free / 1e9, 3))
    if free >= total + reserve_gb * 1e9:
        def cp(p):
            dst = local_dir / p.name
            if dst.exists() and dst.stat().st_size == p.stat().st_size:
                return 0
            return subprocess.run(['dd', f'if={p}', f'of={dst}', 'bs=64M', 'status=none']).returncode
        with ThreadPoolExecutor(threads) as ex:
            rcs = list(ex.map(cp, shards))
        out = [local_dir / p.name for p in shards]
        if set(rcs) == {0} and all(o.stat().st_size == p.stat().st_size for o, p in zip(out, shards)):
            rec.update(path='copy', s=round(time.time() - t, 1)); log('copied NF4 shards', rec); return out, rec
        for o in out:
            o.unlink(missing_ok=True)

    def read(job):
        path, off, n = job; done = 0
        with open(path, 'rb', buffering=0) as f:
            f.seek(off)
            while done < n:
                b = f.read(min(16 << 20, n - done))
                if not b:
                    break
                done += len(b)
        return done
    part = 256 << 20
    jobs = [(p, off, min(part, p.stat().st_size - off)) for p in shards for off in range(0, p.stat().st_size, part)]
    with ThreadPoolExecutor(8) as ex:
        got = sum(ex.map(read, jobs))
    rec.update(path='preread', s=round(time.time() - t, 1), read_gb=round(got / 1e9, 3)); log('pre-read NF4 shards', rec)
    return list(shards), rec


def stage_base(loc, temp, local, reserve_gb=3.0):
    """덧붙임 4: language_model tensors only. Byte copy to local disk (q38r_split.write_half, the PC-tested path) when there is room,
    else symlink the attached shards (the extra visual · mtp · lm_head tensors load as unexpected keys and are dropped)."""
    import q38r_split as S
    t = time.time(); folder = Path(temp) / 'q38r_base'
    if folder.exists():
        shutil.rmtree(folder)
    folder.mkdir(parents=True); ld = Path(local); ld.mkdir(parents=True, exist_ok=True)
    lm = {}
    for path in loc['shards']:
        h, _ = S.header(path)
        lm.update({k: (path, v['data_offsets'][1] - v['data_offsets'][0]) for k, v in h.items() if k.startswith('model.language_model.')})
    need = sum(n for _, n in lm.values()); free = shutil.disk_usage(ld).free
    rec = dict(lm_gb=round(need / 1e9, 3), free_gb=round(free / 1e9, 3), n_lm=len(lm)); staged = []
    if free >= need + reserve_gb * 1e9:
        try:
            wm = S.write_half(loc['shards'], ld, 0, KEEP, embed=True); staged = sorted(ld.glob('half-*.safetensors'))
            assert set(wm) == set(lm), 'copied keys differ'
            rec['path'] = 'copy'
        except Exception as e:
            rec['copy_error'] = repr(e)[:200]
            for f in ld.glob('half-*.safetensors'):
                f.unlink()
            staged = []
    if not staged:
        wm = {k: p.name for k, (p, _) in lm.items()}; staged = []; rec['path'] = 'symlink'
        for path in loc['shards']:
            (folder / path.name).symlink_to(path)
    else:
        for f in staged:
            (folder / f.name).symlink_to(f)
    (folder / 'model.safetensors.index.json').write_text(json.dumps({'metadata': {}, 'weight_map': wm}))
    (folder / 'config.json').write_bytes(loc['config'].read_bytes())
    rec['s'] = round(time.time() - t, 1); log('staged base', rec)
    return folder, staged, rec


def setup_transformers(loc, temp):
    """The image's transformers when it has qwen3_5 (Kaggle 12-12: 5.20.2), else the qwen38-offline-linux wheels (A input)."""
    try:
        import transformers.models.qwen3_5.modeling_qwen3_5  # noqa: F401
        REC['transformers_from'] = 'image'
    except Exception:
        py38 = Path(temp) / 'q38r_py38'
        if not (py38 / 'transformers').is_dir():
            subprocess.run([sys.executable, '-m', 'pip', 'install', '--no-index', '--no-deps', '--disable-pip-version-check', '--quiet',
                            '--target', str(py38), *loc['wheels']], check=True)
        sys.path.insert(0, str(py38)); REC['transformers_from'] = 'wheels'
    import torch, transformers
    REC['versions'] = dict(torch=torch.__version__, transformers=transformers.__version__)


def triangular_chunk_gated_delta_rule(query, key, value, g, beta, chunk_size=64, initial_state=None, output_final_state=False,
                                      use_qk_l2norm_in_kernel=False, **kwargs):
    """v19-H2 d27b (from tarunnn123's public notebook, Apache-2.0): T4-safe gated delta rule, float32."""
    import torch
    import torch.nn.functional as F
    from transformers.models.qwen3_5.modeling_qwen3_5 import l2norm
    initial_dtype = query.dtype
    if use_qk_l2norm_in_kernel:
        query = l2norm(query, dim=-1, eps=1e-6); key = l2norm(key, dim=-1, eps=1e-6)
    query, key, value, beta, g = [x.transpose(1, 2).contiguous().to(torch.float32) for x in (query, key, value, beta, g)]
    batch_size, num_heads, sequence_length, k_head_dim = key.shape
    v_head_dim = value.shape[-1]
    pad_size = (chunk_size - sequence_length % chunk_size) % chunk_size
    query = F.pad(query, (0, 0, 0, pad_size)); key = F.pad(key, (0, 0, 0, pad_size)); value = F.pad(value, (0, 0, 0, pad_size))
    beta = F.pad(beta, (0, pad_size)); g = F.pad(g, (0, pad_size))
    total_sequence_length = sequence_length + pad_size
    query = query * (1 / (query.shape[-1] ** 0.5))
    v_beta = value * beta.unsqueeze(-1); k_beta = key * beta.unsqueeze(-1)
    query, key, value, k_beta, v_beta = [x.reshape(x.shape[0], x.shape[1], -1, chunk_size, x.shape[-1]) for x in (query, key, value, k_beta, v_beta)]
    g = g.reshape(g.shape[0], g.shape[1], -1, chunk_size)
    mask = torch.triu(torch.ones(chunk_size, chunk_size, dtype=torch.bool, device=query.device), diagonal=0)
    g = g.cumsum(dim=-1)
    decay_mask = ((g.unsqueeze(-1) - g.unsqueeze(-2)).tril().exp().float()).tril()
    attn = -((k_beta @ key.transpose(-1, -2)) * decay_mask).masked_fill(mask, 0)
    with torch.autocast(device_type=query.device.type, enabled=False):
        identity = torch.eye(chunk_size, dtype=torch.float32, device=attn.device)
        coefficient = identity - attn.float()
        attn = torch.linalg.solve_triangular(coefficient, identity.expand_as(coefficient), upper=False, unitriangular=True)
    value = attn @ v_beta
    k_cumdecay = attn @ (k_beta * g.exp().unsqueeze(-1))
    last_recurrent_state = (torch.zeros(batch_size, num_heads, k_head_dim, v_head_dim, dtype=value.dtype, device=value.device)
                            if initial_state is None else initial_state.to(value))
    core_attn_out = torch.zeros_like(value)
    mask = torch.triu(torch.ones(chunk_size, chunk_size, dtype=torch.bool, device=query.device), diagonal=1)
    for i in range(0, total_sequence_length // chunk_size):
        q_i, k_i, v_i = query[:, :, i], key[:, :, i], value[:, :, i]
        attn = q_i @ k_i.transpose(-1, -2) * decay_mask[:, :, i]
        v_new = v_i - (k_cumdecay[:, :, i]) @ last_recurrent_state
        attn_inter = (q_i * g[:, :, i, :, None].exp()) @ last_recurrent_state
        core_attn_out[:, :, i] = attn_inter + attn @ v_new
        last_recurrent_state = (last_recurrent_state * g[:, :, i, -1, None, None].exp()
                                + (k_i * (g[:, :, i, -1, None] - g[:, :, i]).exp()[..., None]).transpose(-1, -2) @ v_new)
    if not output_final_state:
        last_recurrent_state = None
    core_attn_out = core_attn_out.reshape(core_attn_out.shape[0], core_attn_out.shape[1], -1, core_attn_out.shape[-1])[:, :, :sequence_length]
    return core_attn_out.transpose(1, 2).contiguous().to(initial_dtype), last_recurrent_state


def load_backbone(folder, n_layers=64, split=30, quantized=True, device_map=True, dtype=None):
    """d27b: text-only seq-cls checkpoint -> the language model (Qwen3_5TextModel) on two GPUs."""
    import torch
    from transformers import AutoConfig, AutoModelForSequenceClassification
    from transformers.models.qwen3_5 import modeling_qwen3_5 as qwen
    cfg = AutoConfig.from_pretrained(folder, local_files_only=True)
    parent = AutoModelForSequenceClassification._model_mapping[type(cfg)]

    class TextOnly(parent):
        def __init__(self, config):
            super().__init__(config)
            del self.model.visual
    kw = {}
    if device_map:
        dm = {'model.language_model.embed_tokens': 0, 'model.language_model.rotary_emb': 0, 'model.language_model.norm': 1, 'score': 1}
        dm.update({f'model.language_model.layers.{i}': int(i >= split) for i in range(n_layers)}); kw['device_map'] = dm
    qwen.FusedRMSNormGated = None
    model, info = TextOnly.from_pretrained(folder, config=cfg, local_files_only=True, dtype=dtype or torch.float16, attn_implementation='sdpa',
                                           output_loading_info=True, **kw)
    if quantized:
        assert model.is_loaded_in_4bit, 'the base did not load in 4 bits'
    miss = set(info.get('missing_keys') or []) - {'score.weight'}
    unexp = [k for k in (info.get('unexpected_keys') or []) if not k.startswith(EXTRA_OK)]
    assert not miss and not unexp and not any(info.get(k) for k in ('mismatched_keys', 'error_msgs')), str(info)[:1000]
    model.eval().requires_grad_(False)
    for layer in model.model.language_model.layers:
        if hasattr(layer, 'linear_attn'):
            layer.linear_attn.causal_conv1d_fn = None
            layer.linear_attn.chunk_gated_delta_rule = triangular_chunk_gated_delta_rule
    return model


class Q38R:
    """The q38r classifier on a loaded backbone; LoRA + head weights swappable (load_state)."""

    def __init__(self, model, tok, eos_id):
        import torch
        self.torch, self.tok, self.eos = torch, tok, int(eos_id)
        self.lm = model.model.language_model
        self.dec = self.lm.layers
        assert len(self.dec) == KEEP, len(self.dec)
        self.lora, self.enabled, self.pooled, self.cur = {}, True, {}, {}
        self.hooked = set()
        for l in POOL_LAYERS:
            self.dec[l - 1].register_forward_hook(self._pool_hook(l))
        self.hdev = next(self.dec[KEEP - 1].parameters()).device

    def _pool_hook(self, l):
        def hook(mod, a, out):
            h = out[0] if isinstance(out, (tuple, list)) else out
            m = self.cur['m'].to(h.device)
            self.pooled[l] = (h.float() * m).sum(1) / m.sum(1).clamp(min=1)
            self.cur.setdefault('raw', {})[l] = h.float().mean(1)        # plain mean over all positions (check_l63 variant)
        return hook

    def _lora_hook(self, name):
        F = self.torch.nn.functional
        def hook(mod, args, out):
            w = self.lora.get(name)
            if not self.enabled or w is None:
                return out
            a, b = w
            return (out.float() + SCALE * F.linear(F.linear(args[0].float(), a), b)).to(out.dtype)
        return hook

    def load_state(self, path):
        torch = self.torch
        sd = torch.load(path, map_location='cpu', weights_only=True)
        hid = self.lm.config.hidden_size
        assert len(sd) == 815 and sd['head.weight'].shape == (18, hid) and sd['lw'].shape == (len(POOL_LAYERS),), (len(sd),)
        pre, n = 'bb.base_model.model.', 0
        self.lora = {}
        for k in sorted(k for k in sd if k.endswith('.lora_A.default.weight')):
            assert k.startswith(pre), k
            name = k[len(pre):-len('.lora_A.default.weight')]        # layers.N.<block>.<proj>
            mod = self.lm.get_submodule(name)
            a = sd[k].float(); b = sd[k.replace('.lora_A.', '.lora_B.')].float()
            assert a.shape == (16, mod.in_features) and b.shape == (mod.out_features, 16), (name, a.shape, b.shape)
            dev = mod.weight.device
            self.lora[name] = (a.to(dev), b.to(dev))
            if name not in self.hooked:
                mod.register_forward_hook(self._lora_hook(name)); self.hooked.add(name)
            n += 1
        assert n == 400, n
        self.lw = sd['lw'].float().to(self.hdev)
        self.norms = [(sd[f'norms.{i}.weight'].float().to(self.hdev), sd[f'norms.{i}.bias'].float().to(self.hdev)) for i in range(len(POOL_LAYERS))]
        self.head = (sd['head.weight'].float().to(self.hdev), sd['head.bias'].float().to(self.hdev))
        return n

    def tokenize(self, texts):
        enc = self.tok([str(t) for t in texts], truncation=True, max_length=MAX_LEN - 1, add_special_tokens=False)['input_ids']
        return [e + [self.eos] for e in enc]

    def forward(self, batch):
        torch = self.torch; F = torch.nn.functional
        L = max(len(e) for e in batch)
        pad = self.tok.pad_token_id if self.tok.pad_token_id is not None else self.eos
        ids = torch.full((len(batch), L), pad, dtype=torch.long); mask = torch.zeros((len(batch), L), dtype=torch.long)
        for r, e in enumerate(batch):
            ids[r, :len(e)] = torch.tensor(e); mask[r, :len(e)] = 1
        mp = mask.clone(); mp[:, 0] = 0
        self.cur = {'m': mp.unsqueeze(-1).float()}; self.pooled = {}
        dev0 = next(self.lm.embed_tokens.parameters()).device
        with torch.inference_mode():
            self.lm(input_ids=ids.to(dev0), attention_mask=mask.to(dev0), use_cache=False)
            w = torch.softmax(self.lw, 0); z = 0
            for i, l in enumerate(POOL_LAYERS):
                z = z + w[i] * F.layer_norm(self.pooled[l].to(self.hdev), (self.pooled[l].shape[-1],), *self.norms[i], eps=1e-5)
            return torch.log_softmax(F.linear(z, *self.head), -1).float().cpu().numpy()

    def score(self, texts, bs=16, deadline=None, what='rows'):
        """infer_lora5 order (shortest first, batches of bs, halve on OOM); rows not reached by the deadline stay unscored."""
        torch = self.torch
        enc = self.tokenize(texts); order = np.argsort([len(e) for e in enc], kind='stable')
        out = np.zeros((len(enc), 18), np.float32); scored = np.zeros(len(enc), bool)
        i, t, shown, st = 0, time.time(), time.time(), dict(halvings=0, deadline_hit=False)
        while i < len(order):
            if deadline is not None and time.time() > deadline:
                st['deadline_hit'] = True; log(f'{what}: deadline, {len(order) - i} rows unscored'); break
            idx = order[i:i + bs]
            try:
                out[idx] = self.forward([enc[j] for j in idx])
            except torch.OutOfMemoryError:
                if bs == 1:
                    raise
                torch.cuda.empty_cache(); bs = max(1, bs // 2); st['halvings'] += 1; log(f'{what}: OOM, batch {bs}'); continue
            scored[idx] = True; i += len(idx)
            if time.time() - shown > 60 or i == len(order):
                log(f'{what}: {i}/{len(order)} | {(time.time() - t) / i:.3f} s/row'); shown = time.time()
        bad = scored & ~np.isfinite(out).all(1); scored &= ~bad; out[bad] = 0
        st.update(score_s=round(time.time() - t, 1), rows=len(enc), scored=int(scored.sum()), nonfinite=int(bad.sum()),
                  s_per_row=(time.time() - t) / max(1, int(scored.sum())), mean_tokens=float(np.mean([len(e) for e in enc])) if enc else 0.0)
        return out, scored, st


def load_all(loc, temp, local):
    """setup + stage + base + tokenizer; returns (model, tok, staged, t_load)."""
    t = time.time()
    setup_transformers(loc, temp)
    folder, staged, REC['stage'] = stage_base(loc, temp, local)
    from transformers import AutoTokenizer
    model = load_backbone(folder)
    tok = AutoTokenizer.from_pretrained(loc['tokdir'], local_files_only=True)
    import torch
    REC['gpu_alloc_after_load_gib'] = [round(torch.cuda.memory_allocated(d) / 2 ** 30, 2) for d in range(torch.cuda.device_count())]
    return model, tok, staged, time.time() - t


def base_compare(loc, input_root, layers=(0, 3, 31, 62, 63)):
    """v21-H37 덧붙임 2 (info only, not a gate): are lightningv08 qwen38-27b-nf4 (greghavens, Apache-2.0) packed NF4 tensors
    byte-equal to our bundle's (nischaydnk)? Sampled language_model keys of a few layers + embed/norm; raw bytes, no torch."""
    import hashlib
    idx = sorted(glob.glob(f'{input_root}/**/qwen38-27b-nf4/model.safetensors.index.json', recursive=True))
    if not idx:
        return dict(found=False)
    lv = Path(idx[0]).parent; wm = json.loads(Path(idx[0]).read_text())['weight_map']
    def where(paths):
        out = {}
        for path in paths:
            h = shard_header(path); off = 8 + struct.unpack('<Q', open(path, 'rb').read(8))[0]
            for k, v in h.items():
                if k != '__metadata__':
                    out[k] = (path, off + v['data_offsets'][0], v['data_offsets'][1] - v['data_offsets'][0], v['dtype'], v['shape'])
        return out
    ours = where(loc['shards']); theirs = where(sorted({lv / f for f in wm.values()}))
    keep = lambda k: k.startswith('model.language_model.') and (not '.layers.' in k or int(k.split('.layers.')[1].split('.')[0]) in layers)
    keys = sorted(k for k in theirs if keep(k)); res = dict(found=True, dir=str(lv), n_lm_theirs=sum(k.startswith('model.language_model.') for k in theirs),
                                                            n_lm_ours=sum(k.startswith('model.language_model.') for k in ours))
    def digest(t):
        h = hashlib.sha256()
        with open(t[0], 'rb') as f:
            f.seek(t[1]); n = t[2]
            while n:
                b = f.read(min(n, 1 << 24)); h.update(b); n -= len(b)
        return h.hexdigest()
    eq, diff, miss = 0, [], []
    for k in keys:
        if k not in ours:
            miss.append(k); continue
        a, b = ours[k], theirs[k]
        if a[2:] == b[2:] and digest(a) == digest(b):
            eq += 1
        else:
            diff.append(dict(key=k, ours=list(a[3:]) + [a[2]], theirs=list(b[3:]) + [b[2]]))
    res.update(n_compared=len(keys), n_equal=eq, n_missing_in_ours=len(miss), missing=miss[:10], diff=diff[:10], n_diff=len(diff),
               verdict='byte-equal' if keys and eq == len(keys) else 'different')
    return res


def p0(a):
    """design b9721e0 4장: R (stage1 reproduction, eos choice), C (check_l63), P (full probe), T (1,000-row timing)."""
    import torch
    loc = locate(a.input_root); REC['inputs'] = {k: str(v) for k, v in loc.items() if k not in ('shards', 'wheels')}
    try:
        _t = time.time(); REC['B76'] = base_compare(loc, a.input_root); REC['B76']['s'] = round(time.time() - _t, 1)
    except Exception as e:
        REC['B76'] = dict(error=repr(e)[:300])
    log('B76 base compare (info only)', {k: v for k, v in REC['B76'].items() if k not in ('diff', 'missing')})
    comp = Path(sorted(glob.glob(f'{a.input_root}/**/train.csv', recursive=True), key=len)[0]).parent
    tr = pd.read_csv(comp / 'train.csv'); probe = tr.sample(32, random_state=1)
    rest = tr.drop(probe.index); timing = rest.sample(1000, random_state=2)
    model, tok, staged, load_s = load_all(loc, a.temp, a.local); REC['load_s'] = round(load_s, 1)
    log('base loaded', REC['load_s'], 's', REC['gpu_alloc_after_load_gib'], REC.get('versions'))
    pub = np.load(loc['oof_s1'], allow_pickle=False); pl = [str(x) for x in pub['labels']]; assert pl == LABELS, pl
    ppos = {s: i for i, s in enumerate(pub['ids'].astype(str))}; PUB = pub['lp'][[ppos[s] for s in probe.id.astype(str)]].astype(np.float64)
    cands = {'im_end': tok.eos_token_id, 'endoftext_248044': 248044}
    R = {}
    rd = Q38R(model, tok, cands['im_end']); rd.load_state(loc['stage1'])
    for name, eid in cands.items():
        rd.eos = int(eid); lp, sc, st = rd.score(probe.text.fillna('').tolist(), bs=16, what=f'R stage1 eos={name}')
        R[name] = dict(eos_id=int(eid), agree=round(float((lp.argmax(1) == PUB.argmax(1)).mean()), 4),
                       med_maxabs=round(float(np.median(np.abs(lp - PUB).max(1))), 4), max_maxabs=round(float(np.abs(lp - PUB).max()), 4),
                       acc=round(float((np.array(LABELS)[lp.argmax(1)] == probe.model.values).mean()), 4), s=st['score_s'])
        log('R', name, R[name])
    best = max(R, key=lambda k: (R[k]['agree'], -R[k]['med_maxabs'])); rd.eos = R[best]['eos_id']
    REC['R'] = dict(cands=R, chosen=best, eos_id=rd.eos, pass_=R[best]['agree'] >= 0.90)
    # C: check_l63_mean (4, 5120) vs layer-63 pooled of candidate rows under LoRA off / stage1 / full
    ref = np.load(loc['l63'], allow_pickle=False).astype(np.float64); C = {}
    rows_c = {'train_head4': tr.head(4).text.fillna('').tolist(), 'probe_first4': probe.head(4).text.fillna('').tolist()}
    def l63(texts):
        enc = rd.tokenize(texts); out_m, out_r = [], []
        for e in enc:
            rd.forward([e]); out_m.append(rd.pooled[63].cpu().numpy()[0]); out_r.append(rd.cur['raw'][63].cpu().numpy()[0])
        return np.array(out_m), np.array(out_r)
    def cos(A, B):
        A = A / np.linalg.norm(A, axis=1, keepdims=True); B = B / np.linalg.norm(B, axis=1, keepdims=True); return A @ B.T
    for state in ('stage1', 'off', 'full'):
        if state == 'off':
            rd.enabled = False
        elif state == 'full':
            rd.enabled = True; rd.load_state(loc['full'])
        for rn, tx in rows_c.items():
            pm, pr = l63(tx)
            for kind, P in (('masked', pm), ('plain', pr)):
                M = cos(P, ref); C[f'{state}|{rn}|{kind}'] = dict(diag=np.round(np.diag(M), 4).tolist(), best_per_ref=np.round(M.max(0), 4).tolist())
    best_c = max(max(v['best_per_ref']) for v in C.values()); worst_of_best = max(min(v['best_per_ref']) for v in C.values())
    REC['C'] = dict(table=C, best_cos=round(best_c, 4), best_min_over_refs=round(worst_of_best, 4),
                    verdict='PASS' if worst_of_best >= 0.99 else ('unknown-inputs' if best_c < 0.9 else 'FAIL'))
    log('C', REC['C']['verdict'], REC['C']['best_cos'], REC['C']['best_min_over_refs'])
    # P: full probe accuracy (their gate)
    lp, sc, st = rd.score(probe.text.fillna('').tolist(), bs=16, what='P full probe')
    REC['P'] = dict(acc=round(float((np.array(LABELS)[lp.argmax(1)] == probe.model.values).mean()), 4), mean_top=round(float(np.exp(lp).max(1).mean()), 4))
    REC['P']['pass_'] = REC['P']['acc'] >= 0.5; log('P', REC['P'])
    # T: 1,000 rows timing with the full model
    for d in range(torch.cuda.device_count()):
        torch.cuda.reset_peak_memory_stats(d)
    lp, sc, st = rd.score(timing.text.fillna('').tolist(), bs=16, what='T full 1000')
    REC['T'] = dict(st, load_s=REC['load_s'], est_1000_s=round(REC['load_s'] + 1000 * st['s_per_row'], 1),
                    peak_gib=[round(torch.cuda.max_memory_allocated(d) / 2 ** 30, 2) for d in range(torch.cuda.device_count())])
    REC['T']['pass_'] = REC['T']['est_1000_s'] <= 1584; log('T', REC['T'])
    np.savez(Path(a.out).with_suffix('.npz'), ids=timing.id.astype(str).values.astype('U'), lp=lp, scored=sc)
    REC['P0_PASS'] = bool(REC['R']['pass_'] and REC['P']['pass_'] and REC['C']['verdict'] != 'FAIL' and REC['T']['pass_'])
    for p in staged:
        if str(p).startswith(str(Path(a.local))):
            Path(p).unlink(missing_ok=True)
    REC['total_s'] = round(time.time() - T0, 1)
    Path(a.out).write_text(json.dumps(REC, indent=1, default=str))
    print('== Q38R P0', 'PASS' if REC['P0_PASS'] else 'FAIL', '==', flush=True)


def run_rows(a):
    loc = locate(a.input_root)
    rows = pd.read_csv(a.rows, dtype={'id': str})
    model, tok, staged, load_s = load_all(loc, a.temp, a.local); REC['load_s'] = round(load_s, 1)
    try:
        rd = Q38R(model, tok, a.eos if a.eos is not None else tok.eos_token_id); rd.load_state(loc['full'])
        lp, sc, st = rd.score(rows.text.fillna('').tolist(), bs=16, deadline=a.deadline_epoch, what='q38r')
        REC['score'] = st
    finally:
        for p in staged:
            if str(p).startswith(str(Path(a.local))):
                Path(p).unlink(missing_ok=True)
    REC['total_s'] = round(time.time() - T0, 1)
    np.savez(a.out, ids=rows.id.astype(str).values.astype('U'), labels=np.array(LABELS), lp=lp, scored=sc, rec=np.asarray(json.dumps(REC, default=str)))
    print('== Q38R DONE', json.dumps({k: REC[k] for k in ('load_s', 'total_s')}), json.dumps(st), '==', flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--p0', action='store_true'); ap.add_argument('--rows'); ap.add_argument('--out', required=True)
    ap.add_argument('--deadline-epoch', type=float, default=None); ap.add_argument('--eos', type=int, default=None)
    ap.add_argument('--input-root', default='/kaggle/input'); ap.add_argument('--temp', default='/kaggle/temp')
    ap.add_argument('--local', default='/kaggle/tmp/q38r_nf4')
    a = ap.parse_args()
    p0(a) if a.p0 else run_rows(a)
