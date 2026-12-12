"""v21-H37 PC path (Kaggle GPU quota out until 12-19, S1 07:2x): q38r P0 correctness gates R · C · P on ONE 12 GB GPU by running the
27B NF4 backbone in two 32-layer halves. Gate T (2xT4 timing) is not measured here.

  half A = layers 0..31 (+ embed, norm), half B = layers 32..63 renamed to 0..31 (+ embed, norm). Halves are written by copying the
  safetensors byte ranges with renamed keys (no torch, no dequantization), so every packed NF4 byte is the bundle's own.
  Pass A runs input_ids through half A and keeps the output of layer 31 (pre-norm residual stream) and the pooled layers 16 · 26;
  pass B feeds that as inputs_embeds (same attention mask) through half B and pools 35 · 45 · 54 · 63. Head as in q38r_reader.

  make halves:  python -I q38r_split.py make --bundle <dir with model-0000k-of-00004 + base/> --out <dir>
  P0 (R·C·P):   python -u q38r_split.py p0 --halves <dir> --code <dir with q38r__*.pt, check_l63_mean.npy, oof npz> --train <train.csv> --out p0_pc.json
"""
import argparse, glob, json, struct, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
import q38r_reader as Q  # noqa: E402

PARTS = ((0, 32), (32, 64))      # layers [lo, hi) per part; ~0.25 GB NF4 per layer + embed 2.5 GB in part 0 only


def header(path):
    with open(path, 'rb') as f:
        n = struct.unpack('<Q', f.read(8))[0]; return json.loads(f.read(n)), 8 + n


def rename(key, lo, hi):
    """model.language_model.layers.N.* -> layers.(N - lo) if lo <= N < hi; None if the layer is outside; other keys kept."""
    tag = '.layers.'
    if tag not in key:
        return key
    pre, rest = key.split(tag, 1); n, tail = rest.split('.', 1); n = int(n)
    return f'{pre}{tag}{n - lo}.{tail}' if lo <= n < hi else None


def write_half(srcs, dst, lo, hi, embed=True):
    """Copy byte ranges of the kept language-model tensors (visual · mtp · lm_head · score dropped; embed only if asked) into one
    safetensors file per source shard; returns the weight map."""
    wm = {}
    lmk = lambda k: k.startswith('model.language_model.') and (embed or 'embed_tokens' not in k)
    for i, src in enumerate(srcs):
        h, base = header(src); meta = h.pop('__metadata__', None)
        keep = sorted(((rename(k, lo, hi), k) for k in h if lmk(k) and rename(k, lo, hi) is not None), key=lambda t: h[t[1]]['data_offsets'][0])
        if not keep:
            continue
        nh, off = {}, 0
        for nk, k in keep:
            a, b = h[k]['data_offsets']; nh[nk] = dict(dtype=h[k]['dtype'], shape=h[k]['shape'], data_offsets=[off, off + b - a]); off += b - a
        if meta is not None:
            nh['__metadata__'] = meta
        hb = json.dumps(nh, separators=(',', ':')).encode(); hb += b' ' * ((8 - len(hb) % 8) % 8)
        out = dst / f'half-{i + 1:05d}.safetensors'
        with open(src, 'rb') as f, open(out, 'wb') as g:
            g.write(struct.pack('<Q', len(hb))); g.write(hb)
            for nk, k in keep:
                a, b = h[k]['data_offsets']; f.seek(base + a); n = b - a
                while n:
                    buf = f.read(min(n, 64 << 20)); g.write(buf); n -= len(buf)
        wm.update(dict.fromkeys((nk for nk, _ in keep), out.name))
    return wm


def make_halves(shards, config_path, out, parts=PARTS):
    """config_path: a seq-cls config of the 64-layer model (the bundle's base/config.json; its quantization_config is used)."""
    out = Path(out); cfg = json.loads(Path(config_path).read_text()); tc = cfg['text_config']
    assert tc['num_hidden_layers'] == parts[-1][1] and parts[0][0] == 0, tc['num_hidden_layers']
    for j, (lo, hi) in enumerate(parts):
        d = out / f'part{j}'; d.mkdir(parents=True, exist_ok=True)
        wm = write_half([Path(s) for s in shards], d, lo, hi, embed=(j == 0))
        n = hi - lo
        assert all(sum(f'.layers.{i}.' in k for k in wm) > 0 for i in range(n)) and not any(f'.layers.{n}.' in k for k in wm)
        (d / 'model.safetensors.index.json').write_text(json.dumps({'metadata': {}, 'weight_map': wm}))
        c = json.loads(json.dumps(cfg)); c['text_config'].update(num_hidden_layers=n, layer_types=tc['layer_types'][lo:hi])
        if j:
            c['text_config'].update(vocab_size=16, pad_token_id=None)     # no embedding in later parts (inputs_embeds path)
        (d / 'config.json').write_text(json.dumps(c, indent=1))
        print('part', j, (lo, hi), 'tensors', len(wm), 'GB', round(sum(p.stat().st_size for p in d.glob('*.safetensors')) / 1e9, 2), flush=True)
    return out


def load_half(folder, quantized=True, dtype=None, device_map=None):
    import torch
    from transformers import AutoConfig, AutoModelForSequenceClassification
    from transformers.models.qwen3_5 import modeling_qwen3_5 as qwen
    cfg = AutoConfig.from_pretrained(folder, local_files_only=True)
    parent = AutoModelForSequenceClassification._model_mapping[type(cfg)]

    class TextOnly(parent):
        def __init__(self, config):
            super().__init__(config); del self.model.visual
    qwen.FusedRMSNormGated = None
    kw = dict(device_map=device_map) if device_map is not None else {}
    model, info = TextOnly.from_pretrained(folder, config=cfg, local_files_only=True, dtype=dtype or torch.float16, attn_implementation='sdpa',
                                           output_loading_info=True, **kw)
    if quantized:
        assert model.is_loaded_in_4bit
    miss = set(info.get('missing_keys') or []) - {'score.weight', 'model.language_model.embed_tokens.weight'}
    assert not miss and not any(info.get(k) for k in ('unexpected_keys', 'mismatched_keys', 'error_msgs')), str(info)[:1000]
    model.eval().requires_grad_(False)
    for layer in model.model.language_model.layers:
        if hasattr(layer, 'linear_attn'):
            layer.linear_attn.causal_conv1d_fn = None
            layer.linear_attn.chunk_gated_delta_rule = Q.triangular_chunk_gated_delta_rule
    return model


class Half:
    """One half of the q38r reader: pooling hooks for its layers, LoRA for its layers (renamed), boundary capture."""

    def __init__(self, model, offset, n):
        import torch
        self.torch, self.offset, self.n = torch, offset, n
        self.lm = model.model.language_model; self.dec = self.lm.layers; assert len(self.dec) == n
        self.lora, self.enabled, self.pooled, self.cur, self.hooked = {}, True, {}, {}, set()
        self.mine = [l for l in Q.POOL_LAYERS if offset < l <= offset + n]
        for l in self.mine:
            self.dec[l - 1 - offset].register_forward_hook(self._pool_hook(l))
        self.dec[n - 1].register_forward_hook(self._edge_hook)
        self.dev = next(self.dec[0].parameters()).device

    def _pool_hook(self, l):
        def hook(mod, a, out):
            h = out[0] if isinstance(out, (tuple, list)) else out
            m = self.cur['m'].to(h.device)
            self.pooled[l] = ((h.float() * m).sum(1) / m.sum(1).clamp(min=1)).cpu()
            self.cur.setdefault('raw', {})[l] = h.float().mean(1).cpu()
        return hook

    def _edge_hook(self, mod, a, out):
        self.cur['edge'] = (out[0] if isinstance(out, (tuple, list)) else out).detach().cpu()

    _lora_hook = Q.Q38R._lora_hook

    def load_lora(self, sd):
        pre, n = 'bb.base_model.model.', 0; self.lora = {}
        for k in sorted(k for k in sd if k.endswith('.lora_A.default.weight')):
            name = k[len(pre):-len('.lora_A.default.weight')]; layer = int(name.split('.')[1])
            if not self.offset <= layer < self.offset + self.n:
                continue
            local = f'layers.{layer - self.offset}.' + name.split('.', 2)[2]
            mod = self.lm.get_submodule(local); dev = mod.weight.device
            a = sd[k].float(); b = sd[k.replace('.lora_A.', '.lora_B.')].float()
            assert a.shape == (16, mod.in_features) and b.shape == (mod.out_features, 16), (local, a.shape, b.shape)
            self.lora[local] = (a.to(dev), b.to(dev))
            if local not in self.hooked:
                mod.register_forward_hook(self._lora_hook(local)); self.hooked.add(local)
            n += 1
        return n

    def run(self, ids=None, mask=None, embeds=None):
        torch = self.torch
        mp = mask.clone(); mp[:, 0] = 0
        self.cur = {'m': mp.unsqueeze(-1).float()}; self.pooled = {}
        with torch.inference_mode():
            if embeds is None:
                self.lm(input_ids=ids.to(self.dev), attention_mask=mask.to(self.dev), use_cache=False)
            else:
                self.lm(inputs_embeds=embeds.to(self.dev), attention_mask=mask.to(self.dev), use_cache=False)
        return dict(pooled=dict(self.pooled), raw=dict(self.cur.get('raw', {})), edge=self.cur['edge'])


def batches(tok, texts, eos, bs):
    enc = [e + [eos] for e in tok([str(t) for t in texts], truncation=True, max_length=Q.MAX_LEN - 1, add_special_tokens=False)['input_ids']]
    pad = tok.pad_token_id if tok.pad_token_id is not None else eos
    order = np.argsort([len(e) for e in enc], kind='stable'); out = []
    import torch
    for i in range(0, len(order), bs):
        idx = order[i:i + bs]; L = max(len(enc[j]) for j in idx)
        ids = torch.full((len(idx), L), pad, dtype=torch.long); mask = torch.zeros((len(idx), L), dtype=torch.long)
        for r, j in enumerate(idx):
            ids[r, :len(enc[j])] = torch.tensor(enc[j]); mask[r, :len(enc[j])] = 1
        out.append((idx, ids, mask))
    return out


def head(sd, pooled):
    import torch
    F = torch.nn.functional; w = torch.softmax(sd['lw'].float(), 0); z = 0
    for i, l in enumerate(Q.POOL_LAYERS):
        p = pooled[l].float(); z = z + w[i] * F.layer_norm(p, (p.shape[-1],), sd[f'norms.{i}.weight'].float(), sd[f'norms.{i}.bias'].float(), eps=1e-5)
    return torch.log_softmax(F.linear(z, sd['head.weight'].float(), sd['head.bias'].float()), -1).numpy()


def run_parts(loaders, tok, jobs, states, bs=4, log=print, parts=PARTS):
    """loaders[j]() loads part j. jobs: name -> (texts, eos, state or None for LoRA off).
    Returns name -> dict(lp (n,18), pooled{l: (n,H)}, raw{l: (n,H)})."""
    import torch, gc
    res, keep, TIM = {}, {}, {}
    nl = sum(sum(1 for k in states[s] if k.endswith('.lora_A.default.weight') and parts[j][0] <= int(k.split('.layers.')[1].split('.')[0]) < parts[j][1])
             for s in list(states)[:1] for j in range(len(parts))) if states else 0
    assert not states or nl == 400, nl
    for j, ((lo, hi), loader) in enumerate(zip(parts, loaders)):
        offset = lo; t = time.time(); model = loader(); hf = Half(model, lo, hi - lo)
        log(f'part {j} {lo}-{hi} loaded {time.time() - t:.0f}s, gpu GiB', round(torch.cuda.memory_allocated() / 2 ** 30, 2) if torch.cuda.is_available() else 0)
        cur_state = object()
        for name, (texts, eos, state) in jobs.items():
            if state is not cur_state:
                hf.enabled = state is not None
                if state is not None:
                    hf.load_lora(states[state])
                cur_state = state
            bl = batches(tok, texts, eos, bs); n = len(texts)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            tj = time.time()
            for bi, (idx, ids, mask) in enumerate(bl):
                emb = None if offset == 0 else keep[(name, bi)]
                o = hf.run(ids=ids, mask=mask, embeds=emb)
                r = res.setdefault(name, dict(pooled={}, raw={}))
                for l in o['pooled']:
                    r['pooled'].setdefault(l, torch.zeros(n, o['pooled'][l].shape[-1]))[idx] = o['pooled'][l]
                    r['raw'].setdefault(l, torch.zeros(n, o['raw'][l].shape[-1]))[idx] = o['raw'][l]
                keep[(name, bi)] = o['edge']
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            TIM.setdefault(name, []).append(round(time.time() - tj, 2))
            log(f'part {j} {name}: {n} rows {time.time() - tj:.1f}s')
        TIM.setdefault('_load', []).append(round(time.time() - t, 1))
        if torch.cuda.is_available():
            TIM.setdefault('_peak_gib', []).append(round(torch.cuda.max_memory_allocated() / 2 ** 30, 2)); torch.cuda.reset_peak_memory_stats()
        del hf, model; gc.collect(); torch.cuda.empty_cache() if torch.cuda.is_available() else None
    for name, (texts, eos, state) in jobs.items():
        if state is not None:
            res[name]['lp'] = head(states[state], res[name]['pooled'])
    res['_time'] = TIM
    return res


def p0_pc(a):
    import torch
    code = Path(a.code); halves = Path(a.halves)
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.tokenizer, local_files_only=True)
    states = {k: torch.load(code / f'q38r__{k}.pt', map_location='cpu', weights_only=True) for k in ('stage1', 'full')}
    tr = pd.read_csv(a.train); probe = tr.sample(32, random_state=1)
    cands = {'im_end_248046': 248046, 'endoftext_248044': 248044}        # explicit ids: the base's tokenizer eos may differ
    assert tok.convert_ids_to_tokens(248046) == '<|im_end|>' and tok.convert_ids_to_tokens(248044) == '<|endoftext|>'
    rows_c = {'train_head4': tr.head(4).text.fillna('').tolist(), 'probe_first4': probe.head(4).text.fillna('').tolist()}
    jobs = {}
    for en, eid in cands.items():
        jobs[f'R|{en}'] = (probe.text.fillna('').tolist(), eid, 'stage1')
        jobs[f'P|{en}'] = (probe.text.fillna('').tolist(), eid, 'full')
        for st in ('stage1', 'full', None):
            for rn, tx in rows_c.items():
                jobs[f'C|{en}|{st or "off"}|{rn}'] = (tx, eid, st)
    if a.timing:
        tim = tr.drop(probe.index).sample(a.timing, random_state=2).text.fillna('').tolist()
        jobs['T|off'] = (tim, 248046, None); jobs['T|full'] = (tim, 248046, 'full')
    jobs = dict(sorted(jobs.items(), key=lambda kv: str(kv[1][2])))     # group by LoRA state
    t0 = time.time()
    dm = {'': 0} if torch.cuda.is_available() else None; dt = None if not a.smoke else torch.float32
    loaders = [(lambda j=j: load_half(halves / f'part{j}', device_map=dm, quantized=not a.smoke, dtype=dt)) for j in range(len(PARTS))]
    res = run_parts(loaders, tok, jobs, states, bs=a.bs, log=lambda *x: print(f'[{time.time() - t0:7.1f}s]', *x, flush=True))
    pub = np.load(code / 'oof__q38r4__stage1_on_train.npz', allow_pickle=False); assert [str(x) for x in pub['labels']] == Q.LABELS
    ppos = {s: i for i, s in enumerate(pub['ids'].astype(str))}; PUB = pub['lp'][[ppos[s] for s in probe.id.astype(str)]].astype(np.float64)
    REC = dict(script='q38r_split', where='PC one GPU', parts=PARTS, tokenizer_eos=tok.eos_token_id, gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu')
    R = {}
    for en, eid in cands.items():
        lp = res[f'R|{en}']['lp']
        R[en] = dict(eos_id=int(eid), agree=round(float((lp.argmax(1) == PUB.argmax(1)).mean()), 4), med_maxabs=round(float(np.median(np.abs(lp - PUB).max(1))), 4),
                     max_maxabs=round(float(np.abs(lp - PUB).max()), 4), acc=round(float((np.array(Q.LABELS)[lp.argmax(1)] == probe.model.values).mean()), 4))
    best = max(R, key=lambda k: (R[k]['agree'], -R[k]['med_maxabs']))
    REC['R'] = dict(cands=R, chosen=best, eos_id=R[best]['eos_id'], pass_=R[best]['agree'] >= 0.90)
    ref = np.load(code / 'check_l63_mean.npy', allow_pickle=False).astype(np.float64); C = {}
    def cos(A, B):
        A = A / np.linalg.norm(A, axis=1, keepdims=True); B = B / np.linalg.norm(B, axis=1, keepdims=True); return A @ B.T
    for st in ('stage1', 'off', 'full'):
        for rn in rows_c:
            r = res[f'C|{best}|{st}|{rn}']
            for kind, P in (('masked', r['pooled'][63].numpy()), ('plain', r['raw'][63].numpy())):
                M = cos(P.astype(np.float64), ref); C[f'{st}|{rn}|{kind}'] = dict(diag=np.round(np.diag(M), 4).tolist(), best_per_ref=np.round(M.max(0), 4).tolist())
    best_c = max(max(v['best_per_ref']) for v in C.values()); worst_of_best = max(min(v['best_per_ref']) for v in C.values())
    REC['C'] = dict(table=C, best_cos=round(best_c, 4), best_min_over_refs=round(worst_of_best, 4),
                    verdict='PASS' if worst_of_best >= 0.99 else ('unknown-inputs' if best_c < 0.9 else 'FAIL'))
    lp = res[f'P|{best}']['lp']
    REC['P'] = dict(acc=round(float((np.array(Q.LABELS)[lp.argmax(1)] == probe.model.values).mean()), 4), mean_top=round(float(np.exp(lp).max(1).mean()), 4))
    REC['P']['pass_'] = REC['P']['acc'] >= 0.5
    tm = res['_time']; REC['time_raw'] = tm
    if a.timing:
        s_off, s_full = sum(tm['T|off']) / a.timing, sum(tm['T|full']) / a.timing
        ratio = s_full / s_off; t4_row = s_full                       # design 덧붙임 3: T4x2 runs the layers in turn, so s/row = one T4's
        REC['T'] = dict(rows=a.timing, gpu_s_per_row_off=round(s_off, 4), gpu_s_per_row_full=round(s_full, 4), lora_ratio=round(ratio, 3),
                        parts_load_s=tm['_load'], peak_gib=tm.get('_peak_gib'), t4_s_per_row_est=round(t4_row, 4), t4_load_s_assumed=600,
                        t4_est_1000_s=round(600 + 1000 * t4_row, 1))
        REC['T']['pass_'] = REC['T']['t4_est_1000_s'] <= 1584
    else:
        REC['T'] = 'not measured'
    REC['RCP_PASS'] = bool(REC['R']['pass_'] and REC['P']['pass_'] and REC['C']['verdict'] != 'FAIL')
    REC['total_s'] = round(time.time() - t0, 1)
    Path(a.out).write_text(json.dumps(REC, indent=1, default=str))
    print(json.dumps({k: REC[k] for k in ('R', 'P')}, default=str)[:1500]); print('C', REC['C']['verdict'], REC['C']['best_cos'], REC['C']['best_min_over_refs'])
    print('== Q38R PC RCP', 'PASS' if REC['RCP_PASS'] else 'FAIL', '==', flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); sp = ap.add_subparsers(dest='cmd', required=True)
    m = sp.add_parser('make'); m.add_argument('--base', required=True, help='dir with model-0000k-of-0000n.safetensors (NF4)')
    m.add_argument('--glob', default='model-*-of-*.safetensors')
    m.add_argument('--config', required=True, help='64-layer seq-cls config.json (bundle base/config.json)'); m.add_argument('--out', required=True)
    p = sp.add_parser('p0'); p.add_argument('--halves', required=True); p.add_argument('--code', required=True); p.add_argument('--train', required=True)
    p.add_argument('--tokenizer', required=True); p.add_argument('--out', default='p0_pc.json'); p.add_argument('--bs', type=int, default=4)
    p.add_argument('--timing', type=int, default=0, help='rows for the LoRA off / full timing jobs (0 = none)')
    p.add_argument('--smoke', action='store_true', help='CPU smoke on a tiny unquantized model (test only)')
    a = ap.parse_args()
    if a.cmd == 'make':
        make_halves(sorted(Path(a.base).glob(a.glob)), a.config, a.out)
    else:
        p0_pc(a)
