"""v21-H21 (PC GPU): A 셀 24 l24_predict featurize를 12GB 카드에서 — fp16 층 묶음 둘(층 0..S-1 · S..K-1)로 나눠 셈 (design.md 1장).
묶음 하나만 GPU에 두고, 행 묶음마다 A 묶음 hs[S]를 CPU에 두었다가 B 묶음에 inputs_embeds로 넣음. 수식 · dtype · 배치 · LoRA 병합 순서는 A 그대로.
usage: python feats_q14.py --base DIR --adapters DIR --train CSV --out DIR --names q14v5_f0:all,...,q14v5:all [--fold_npz NPZ] [--bs 8]
       --selftest : 한 번 forward(전 층 GPU) 대 나눔 forward를 --limit 행에서 비교(작은 모델용, design S0)."""
import argparse, json, os, re, time, gc
import numpy as np, pandas as pd, torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import load_file
from transformers import AutoConfig, AutoModel, AutoTokenizer

ap = argparse.ArgumentParser()
ap.add_argument('--base', required=True); ap.add_argument('--adapters', required=True); ap.add_argument('--train', required=True); ap.add_argument('--out', required=True)
ap.add_argument('--names', required=True); ap.add_argument('--fold_npz', default=''); ap.add_argument('--bs', type=int, default=8)
ap.add_argument('--keep', type=int, default=24); ap.add_argument('--split', type=int, default=12); ap.add_argument('--chunk_rows', type=int, default=896)
ap.add_argument('--limit', type=int, default=0); ap.add_argument('--device', default='cuda:0'); ap.add_argument('--selftest', action='store_true')
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False   # A 셀 24(infer.py 64행)와 같음
torch.set_grad_enabled(False)
L, MAXLEN, K, S = [2, 4, 6, 8, 12, 16, 20, 24], 384, a.keep, a.split
LA_, LB_ = [l for l in L if l <= S], [l - S for l in L if l > S]   # A 묶음 hs 번호 · B 묶음 hs 번호(B의 hs[0] = A의 hs[S])
assert max(L) <= K and S in L
dev = torch.device(a.device); T0 = time.time()
def log(*x): print(f'[{time.time() - T0:6.0f}s]', *x, flush=True)
CUDA = dev.type == 'cuda'
def gpu(): return f'{torch.cuda.memory_allocated() / 2**30:.2f}/{torch.cuda.max_memory_allocated() / 2**30:.2f} GiB' if CUDA else 'cpu'

texts = pd.read_csv(a.train).text.fillna('').astype(str).tolist()
if a.limit: texts = texts[:a.limit]
tok = AutoTokenizer.from_pretrained(a.base)
if tok.pad_token is None: tok.pad_token = tok.eos_token
enc = tok(texts, truncation=True, max_length=MAXLEN)['input_ids']   # q14v5: eos_id 없음
N = len(texts)

def mkcfg(n):
    cfg = AutoConfig.from_pretrained(a.base); tc = cfg.text_config if hasattr(cfg, 'text_config') else cfg
    lt = getattr(tc, 'layer_types', None)
    assert lt is None or all(t == 'full_attention' for t in lt[:K]), 'sliding 층 있음 — 나눔 가정 깨짐'
    tc.num_hidden_layers = n; tc.use_cache = False
    if lt is not None: tc.layer_types = lt[:n]
    return cfg

def batch_tensors(b):
    width = max(len(enc[j]) for j in b)
    ids = torch.full((len(b), width), tok.pad_token_id); att = torch.zeros((len(b), width), dtype=torch.long)
    for r, j in enumerate(b):
        ids[r, :len(enc[j])] = torch.tensor(enc[j]); att[r, :len(enc[j])] = 1
    return ids, att

def pool(hs, idx, att, check):
    if check and not all(torch.isfinite(hs[l]).all() for l in idx): return None
    mask = att.unsqueeze(-1).float(); mask[:, 0] = 0; mk = mask.to(dev)
    return [((hs[l].float() * mk).sum(1) / mk.sum(1)).cpu() for l in idx]   # A와 같은 식(GPU에서 fp32 합)

def adapter_sd(name):
    ad = os.path.join(a.adapters, name)
    adp = os.path.join(ad, 'adapter') if os.path.exists(os.path.join(ad, 'adapter', 'adapter_config.json')) else ad
    acfg = json.load(open(os.path.join(adp, 'adapter_config.json'))); scale = acfg['lora_alpha'] / acfg['r']
    sd = load_file(os.path.join(adp, 'adapter_model.safetensors'))
    H = torch.load(os.path.join(ad, 'heads.pt'), map_location='cpu') if os.path.exists(os.path.join(ad, 'heads.pt')) else dict(load_file(os.path.join(ad, 'heads.safetensors')))
    if os.path.exists(os.path.join(ad, 'meta.json')): raise SystemExit('meta.json 있음 — A 머리 순서 바꾸기 필요(이 판은 없음 가정)')
    return sd, scale, H

def norms_of(H):
    hid = H['norms.0.weight'].shape[0]; ns = [torch.nn.LayerNorm(hid) for _ in L]
    for i, nm in enumerate(ns): nm.load_state_dict({'weight': H[f'norms.{i}.weight'], 'bias': H[f'norms.{i}.bias']})
    return ns, hid

def finish(parts, ns): return torch.cat([nm(p) for p, nm in zip(parts, ns)], -1).numpy()

# ---------------- S0: 한 번 forward 기준(작은 모델만) ----------------
REF = None
if a.selftest:
    name0 = a.names.split(',')[0].split(':')[0]
    m = AutoModel.from_pretrained(a.base, config=mkcfg(K), dtype=torch.float16, device_map={'': a.device}).eval(); m.requires_grad_(False)
    m.norm = torch.nn.Identity()   # q14v5(keep 27)처럼 hs[K]가 final norm 전 값이 되게
    mods = dict(m.named_modules()); sd, scale, H = adapter_sd(name0); ns, hid = norms_of(H); dl = []
    for k, v in sd.items():
        if '.lora_A.' not in k: continue
        nm_ = k.replace('base_model.model.', '', 1).split('.lora_A.')[0]
        if int(re.search(r'layers\.(\d+)\.', nm_).group(1)) >= K: continue
        W = mods[nm_].weight; B = sd[k.replace('.lora_A.', '.lora_B.')]
        W += ((B.to(W.device, torch.float32) @ v.to(W.device, torch.float32)) * scale).to(W.dtype); dl.append((W, B, v))
    order = np.argsort([len(x) for x in enc]); REF = np.zeros((N, hid * len(L)), np.float32)
    for i in range(0, N, a.bs):
        b = order[i:i + a.bs]; ids, att = batch_tensors(b)
        hs = m(input_ids=ids.to(dev), attention_mask=att.to(dev), output_hidden_states=True, use_cache=False).hidden_states
        REF[b] = finish(pool(hs, L, att, False), ns)
    log('selftest ref', name0, len(dl), 'lora modules', gpu())
    del m, mods, hs, dl, W; gc.collect(); torch.cuda.empty_cache()

# ---------------- 두 묶음 짓기 ----------------
G = {}
mA = AutoModel.from_pretrained(a.base, config=mkcfg(S), dtype=torch.float16, device_map={'': a.device}).eval(); mA.requires_grad_(False)
EMB = mA.embed_tokens.weight.detach().to('cpu'); mA.embed_tokens = None; mA.norm = torch.nn.Identity()
gc.collect(); torch.cuda.empty_cache(); mA.to('cpu'); torch.cuda.empty_cache(); G['A'] = mA
log('group A loaded (layers 0..%d), emb' % (S - 1), tuple(EMB.shape), gpu())
mB = AutoModel.from_pretrained(a.base, config=mkcfg(K - S), dtype=torch.float16, device_map={'': a.device}).eval(); mB.requires_grad_(False)
mB.embed_tokens = None; mB.norm = torch.nn.Identity(); gc.collect(); torch.cuda.empty_cache()
idxf = os.path.join(a.base, 'model.safetensors.index.json')
wmap = json.load(open(idxf))['weight_map'] if os.path.exists(idxf) else {k: 'model.safetensors' for k in safe_open(os.path.join(a.base, 'model.safetensors'), 'pt').keys()}
pB = dict(mB.named_parameters()); done = set()
for fn in sorted(set(wmap.values())):
    ks = [k for k, f in wmap.items() if f == fn and (mm := re.match(r'(?:model\.)?layers\.(\d+)\.(.+)$', k)) and S <= int(mm.group(1)) < K]
    if not ks: continue
    with safe_open(os.path.join(a.base, fn), 'pt', device='cpu') as h:
        for k in ks:
            mm = re.match(r'(?:model\.)?layers\.(\d+)\.(.+)$', k); tgt = f'layers.{int(mm.group(1)) - S}.{mm.group(2)}'
            p = pB[tgt]; t = h.get_tensor(k); assert tuple(t.shape) == tuple(p.shape), (k, t.shape, p.shape)
            p.data.copy_(t.to(p.dtype)); done.add(tgt)
need = {n for n in pB if n.startswith('layers.')}
assert done == need, f'B 묶음 무게 {len(done)}/{len(need)}'
G['B'] = mB; cur = ['B']
log('group B loaded (layers %d..%d) from shards, %d tensors' % (S, K - 1, len(done)), gpu())
MODS = {g: dict(G[g].named_modules()) for g in G}

# ---------------- 어댑터 상태(병합은 GPU에서, A 순서 그대로) ----------------
merged = {'A': None, 'B': None}; active = [None]; DELTAS = {}; SWAPS = [0]
def apply(g, name, sign):
    sd, scale = DELTAS[name]
    for k, v in sd.items():
        if '.lora_A.' not in k: continue
        nm_ = k.replace('base_model.model.', '', 1).split('.lora_A.')[0]
        mm = re.match(r'(?:model\.)?layers\.(\d+)\.(.+)$', nm_); i = int(mm.group(1))
        if i >= K or (i < S) != (g == 'A'): continue
        W = MODS[g][f'layers.{i - (0 if g == "A" else S)}.{mm.group(2)}'].weight; B = sd[k.replace('.lora_A.', '.lora_B.')]
        d = ((B.to(W.device, torch.float32) @ v.to(W.device, torch.float32)) * scale).to(W.dtype)
        if sign > 0: W += d
        else: W -= d
def on_gpu(g):
    if cur[0] != g:
        G[cur[0]].to('cpu'); torch.cuda.empty_cache(); G[g].to(dev); cur[0] = g; SWAPS[0] += 1
    if merged[g] != active[0]:
        if merged[g] is not None: apply(g, merged[g], -1)
        if active[0] is not None: apply(g, active[0], +1)
        merged[g] = active[0]

def passA(b, dt, check):
    ids, att = batch_tensors(b); x = F.embedding(ids, EMB).to(dev)
    if dt != torch.float16: x = x.to(dt)
    hs = G['A'](inputs_embeds=x, attention_mask=att.to(dev), output_hidden_states=True, use_cache=False).hidden_states
    p = pool(hs, LA_, att, check)
    return None if p is None else (p, hs[S].to('cpu'), att)
def passB(h, att, check):
    hs = G['B'](inputs_embeds=h.to(dev), attention_mask=att.to(dev), output_hidden_states=True, use_cache=False).hidden_states
    return pool(hs, LB_, att, check)

fz = np.load(a.fold_npz, allow_pickle=True) if a.fold_npz else None
info = {}; Zst = None
for spec in a.names.split(','):
    name, mode = spec.split(':')
    sd, scale, H = adapter_sd(name); ns, hid = norms_of(H); DELTAS[name] = (sd, scale)
    nlo = sum('.lora_A.' in k for k in sd); nin = sum('.lora_A.' in k and int(re.search(r'layers\.(\d+)\.', k).group(1)) < K for k in sd)
    if mode == 'all': rows = np.arange(N)
    else:
        kk = list(fz['pair_fold_to_adapter'].astype(int)).index(int(name.rsplit('_f', 1)[1]))
        rows = np.flatnonzero(fz['fold'].astype(int)[:N] == kk)
    o = rows[np.argsort([len(enc[j]) for j in rows])] if mode != 'all' else np.argsort([len(x) for x in enc])   # all = A featurize 순서 그대로
    bl = [o[i:i + a.bs] for i in range(0, len(o), a.bs)]
    prev = active[0]; active[0] = name   # 묶음이 GPU에 올 때 prev 되돌리고 name 병합(A: +d_k … -d_k, +d_k+1)
    Z = np.zeros((N, hid * len(L)), np.float32); redo = 0; t = time.time(); cb_n = max(1, a.chunk_rows // a.bs)
    for c0 in range(0, len(bl), cb_n):
        cb = bl[c0:c0 + cb_n]; st = {}; rd = []
        on_gpu('A')
        for i, b in enumerate(cb):
            r = passA(b, torch.float16, True)
            if r is None: rd.append(i)
            else: st[i] = r
        on_gpu('B')
        for i in sorted(st):
            pA, h, att = st.pop(i); r = passB(h, att, True)
            if r is None: rd.append(i)
            else: Z[cb[i]] = finish(pA + r, ns)
        for i in sorted(rd):   # A: 그 배치를 모델 전체 bf16으로 다시(뒤 fp16로 되돌림)
            on_gpu('A'); G['A'].to(torch.bfloat16); pA, h, att = passA(cb[i], torch.bfloat16, False); G['A'].to(torch.float16)
            on_gpu('B'); G['B'].to(torch.bfloat16); pB_ = passB(h, att, False); G['B'].to(torch.float16)
            Z[cb[i]] = finish(pA + pB_, ns); redo += 1
        del st; gc.collect()
        log(f'  {name} chunk {c0 // cb_n + 1}/{(len(bl) + cb_n - 1) // cb_n} rows {sum(len(x) for x in bl[:c0 + cb_n])}/{len(rows)} redo {redo} swaps {SWAPS[0]} {gpu()}')
    np.save(os.path.join(a.out, f'Z_{name}.npy'), Z)
    np.savez(os.path.join(a.out, f'heads_{name}.npz'), **{k: v.float().numpy() for k, v in H.items() if k.startswith(('plain', 'centered'))})
    info[name] = dict(mode=mode, rows=int(len(rows)), lora_keys=nlo, lora_used=nin, redo=redo, seconds=round(time.time() - t, 1), finite=bool(np.isfinite(Z).all()),
                      s_per_row=round((time.time() - t) / max(1, len(rows)), 4))
    log(name, json.dumps(info[name]))
    if a.selftest: Zst = Z
active[0] = None
for g in ('B', 'A'): on_gpu(g)   # 마지막 어댑터 되돌림(A와 같음)
res = dict(info=info, n=N, bs=a.bs, keep=K, split=S, swaps=SWAPS[0], torch=torch.__version__, gpu=torch.cuda.get_device_name(0) if CUDA else 'cpu', peak_gib=round(torch.cuda.max_memory_allocated() / 2**30, 2) if CUDA else 0)
if a.selftest:
    d = np.abs(Zst - REF); res['selftest'] = dict(max_abs=float(d.max()), mean_abs=float(d.mean()), ref_max=float(np.abs(REF).max()), rows=N, pass_=bool(d.max() <= 1e-4))
    log('== SELFTEST', 'PASS' if res['selftest']['pass_'] else 'FAIL', json.dumps(res['selftest']))
json.dump(res, open(os.path.join(a.out, 'selftest.json' if a.selftest else 'feats_info.json'), 'w'), indent=1)
log('== FEATS DONE', json.dumps({k: v['seconds'] for k, v in info.items()}))
