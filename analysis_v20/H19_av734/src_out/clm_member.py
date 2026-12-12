"""ours (C17_7): class-tagged LM reader for the four GPT classes (C17_2: Qwen3-4B-Base + LoRA r16, trained with the four tags
"Model: <class>\n"). Every text is read under each tag; the per-token log-probs of the text tokens give 54 tag-difference
features and a multinomial logistic head gives p(gpt-5.5, gpt-5.6-luna, gpt-5.6-sol, gpt-5.6-terra).
The full answer is read with the four trained tags. The original 288-token head and a full-passage head share these token likelihoods. The released LoRA is merged
into the fp16 base weights. Before the real rows it reads the reference rows (official train texts) and stops with exit code
5 if their token ids, features or head output drift from the stored values.
Writes NPZ (no pickle): ids, ok, ntok, mean_lp (n, 4), feats (n, 54), p (n, 4) [+ off, lp with --save_lp] and <out>.json.
usage: python clm_member.py --base DIR --assets DIR --train_csv CSV (--texts CSV | --smoke) --out NPZ [--deadline UNIX]"""
import os
os.environ['HF_HUB_OFFLINE'] = '1'; os.environ['TRANSFORMERS_OFFLINE'] = '1'; os.environ['TOKENIZERS_PARALLELISM'] = 'false'
import argparse, hashlib, itertools, json, re, sys, time
import numpy as np, pandas as pd, torch
import transformers
from safetensors.torch import load_file
from transformers import AutoModelForCausalLM, AutoTokenizer

G = ['gpt-5.5', 'gpt-5.6-luna', 'gpt-5.6-sol', 'gpt-5.6-terra']
MAXT, CH, MIN_TOK = 288, 512, 16
T0 = time.time()
def log(*x): print(f'[clm {time.time() - T0:6.0f}s]', *x, flush=True)


def feats(lp):
    """lp (4, T) -> 54 tag-difference features."""
    D = lp - lp.mean(0, keepdims=True); T = D.shape[1]; f = []
    best = D.argmax(0)
    for c in range(4):
        d = D[c]
        f += [d.mean(), d.std(), *np.percentile(d, [10, 25, 50, 75, 90]), d[:16].mean(), d[:32].mean(), d[:64].mean(), d[T // 2:].mean(), (best == c).mean()]
    for a_, b_ in itertools.combinations(range(4), 2):
        e = lp[a_] - lp[b_]; f.append(e.mean() / (e.std() / np.sqrt(T) + 1e-6))
    return f


def head_proba(X, H):
    z = ((X - np.asarray(H['mean'])) / np.asarray(H['scale'])) @ np.asarray(H['coef']).T + np.asarray(H['intercept'])
    z = z - z.max(1, keepdims=True); e = np.exp(z); return e / e.sum(1, keepdims=True)


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 22), b''): h.update(b)
    return h.hexdigest()


def load_model(base, dtype, device):
    v = tuple(int(x) for x in re.findall(r'\d+', transformers.__version__)[:2])
    kw = {('dtype' if v >= (4, 56) else 'torch_dtype'): dtype, 'attn_implementation': 'sdpa', 'local_files_only': True, 'device_map': {'': device}}
    m = AutoModelForCausalLM.from_pretrained(base, **kw)
    m.eval(); m.config.use_cache = False
    return m


def merge_lora(model, path, scale):
    """W <- W + scale * B @ A for every adapted projection (computed in fp32, stored in the model's dtype)."""
    sd = load_file(path); mods = dict(model.named_modules()); names = sorted({k.rsplit('.', 1)[0] for k in sd})
    with torch.no_grad():
        for n in names:
            lin = mods[n]; dev = lin.weight.device
            A, B = sd[n + '.lora_A'].to(dev, torch.float32), sd[n + '.lora_B'].to(dev, torch.float32)
            assert A.shape == (A.shape[0], lin.in_features) and B.shape == (lin.out_features, A.shape[0]), n
            w = lin.weight.data.float(); w.add_(B @ A, alpha=scale); lin.weight.data.copy_(w.to(lin.weight.dtype)); del w
    return len(names)


def token_lp(model, items, pad, device):
    """items = [(ids, n_prefix)] -> list of float32 arrays: log-prob of every text token (as C17_2 clm.token_lp)."""
    L = max(len(ids) for ids, _ in items); n = len(items)
    x = torch.full((n, L), pad, dtype=torch.long); att = torch.zeros((n, L), dtype=torch.long); lab = torch.full((n, L), -100, dtype=torch.long)
    for r, (ids, h) in enumerate(items):
        x[r, :len(ids)] = torch.tensor(ids); att[r, :len(ids)] = 1; lab[r, h:len(ids)] = torch.tensor(ids[h:])
    x, att, lab = x.to(device), att.to(device), lab.to(device)
    with torch.no_grad():
        h = model.model(input_ids=x, attention_mask=att, use_cache=False).last_hidden_state[:, :-1]
        tgt = lab[:, 1:]; m = tgt != -100; rows = m.nonzero(as_tuple=False)[:, 0]
        hs, tg = h[m], tgt[m]; wt = model.lm_head.weight; parts = []
        for a in range(0, len(tg), CH):
            parts.append(torch.log_softmax((hs[a:a + CH] @ wt.t()).float(), -1).gather(-1, tg[a:a + CH, None])[:, 0])
        v = torch.cat(parts).cpu().numpy(); rows = rows.cpu().numpy()
    return [v[rows == r] for r in range(n)]


def lp_split(model, items, pad, device):
    """token_lp; a batch that runs out of GPU memory is read again in two halves."""
    try:
        return token_lp(model, items, pad, device)
    except torch.cuda.OutOfMemoryError:
        if len(items) == 1: raise
        torch.cuda.empty_cache(); h = len(items) // 2
        return lp_split(model, items[:h], pad, device) + lp_split(model, items[h:], pad, device)


def read(model, tok_ids, enc, pad, device, bs, deadline=None):
    """tok_ids: list of text token-id lists. Returns lp list (4, T) or None per text (None = not finished or non-finite)."""
    n = len(tok_ids); out = [[None] * 4 for _ in range(n)]
    jobs = sorted([(i, c) for i in range(n) for c in range(4) if len(tok_ids[i]) >= MIN_TOK], key=lambda j: (-len(tok_ids[j[0]]), j[0], j[1]))
    done = 0; nxt = .25
    for b in range(0, len(jobs), bs):
        if deadline and time.time() > deadline:
            log(f'deadline: stopped after {b} of {len(jobs)} sequences'); break
        jb = jobs[b:b + bs]; vs = lp_split(model, [enc(tok_ids[i], c) for i, c in jb], pad, device)
        for (i, c), v in zip(jb, vs):
            assert len(v) == len(tok_ids[i]); out[i][c] = v
        done += len(jb)
        if done / max(1, len(jobs)) >= nxt: log(f'{done}/{len(jobs)} sequences'); nxt += .25
    res = []
    for i in range(n):
        if any(v is None for v in out[i]): res.append(None); continue
        lp = np.stack(out[i]).astype(np.float64); res.append(lp if np.isfinite(lp).all() else None)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--base', required=True); ap.add_argument('--assets', required=True); ap.add_argument('--train_csv', required=True)
    ap.add_argument('--texts', default=''); ap.add_argument('--smoke', action='store_true'); ap.add_argument('--out', required=True)
    ap.add_argument('--deadline', type=float, default=0.); ap.add_argument('--bs', type=int, default=8)
    ap.add_argument('--device', default='cuda:0'); ap.add_argument('--dtype', default='fp16', choices=['fp16', 'bf16', 'fp32'])
    ap.add_argument('--threads', type=int, default=0); ap.add_argument('--save_lp', action='store_true'); ap.add_argument('--no_ref', action='store_true')
    a = ap.parse_args()
    if a.threads: torch.set_num_threads(a.threads)
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False   # fp32 accumulation on every card (T4 and the local one alike)
    info = {'status': 'started', 'torch': torch.__version__, 'transformers': transformers.__version__, 'dtype': a.dtype, 'device': a.device}
    def save_info(**kw):
        info.update(kw); json.dump(info, open(a.out[:-4] + '.json', 'w'), indent=1)
    H = json.load(open(os.path.join(a.assets, 'ntl_classlm_head.json')))
    assert H['format'] == 'ntl-classlm-head-1' and H['classes'] == G and H['prefix'] == 'Model: {c}\n' and H['max_text_tokens'] == MAXT
    ad = os.path.join(a.assets, 'ntl_classlm_adapter.safetensors')
    tok = AutoTokenizer.from_pretrained(a.base, local_files_only=True); pad = tok.pad_token_id or 0
    head = {c: tok(H['prefix'].format(c=c), add_special_tokens=False).input_ids for c in G}
    assert [head[c] for c in G] == H['prefix_ids'], 'prefix token ids differ'
    enc = lambda ids, c: (head[G[c]] + ids, len(head[G[c]]))
    text_ids = lambda texts: [tok(str(t), add_special_tokens=False).input_ids for t in texts]
    R = json.load(open(os.path.join(a.assets, 'ntl_classlm_reference.json')))
    tr = pd.read_csv(a.train_csv, dtype={'id': str}).set_index('id')
    ref_ids = [ids[:MAXT] for ids in text_ids(tr.loc[R['ids'], 'text'].tolist())]
    if ref_ids != R['tok_ids']:
        save_info(status='ref_tokens_differ'); log('reference token ids differ'); sys.exit(5)
    dt = {'fp16': torch.float16, 'bf16': torch.bfloat16, 'fp32': torch.float32}[a.dtype]
    t = time.time(); model = load_model(a.base, dt, a.device); n_lora = merge_lora(model, ad, H['lora_scale'])
    assert n_lora == H['lora_modules'], (n_lora, H['lora_modules'])
    info['load_s'] = time.time() - t; log(f'model {a.dtype} on {a.device} + {n_lora} LoRA projections merged in {info["load_s"]:.0f}s')
    if not a.no_ref:
        t = time.time(); lr = read(model, ref_ids, enc, pad, a.device, a.bs)
        bad = [i for i, v in enumerate(lr) if v is None]
        if bad: save_info(status='ref_not_finite', ref_bad=bad); log('reference rows not finite', bad); sys.exit(5)
        Xr = np.array([feats(v) for v in lr]); Pr = head_proba(Xr, H)
        dz = np.abs((Xr - np.asarray(R['feats'])) / np.asarray(H['scale'])); dp = np.abs(Pr - np.asarray(R['p']))
        info['ref'] = {'rows': len(lr), 'max_abs_dfeat_z': float(dz.max()), 'mean_abs_dfeat_z': float(dz.mean()), 'max_abs_dp': float(dp.max()),
                       'argmax_equal': int((Pr.argmax(1) == np.asarray(R['p']).argmax(1)).sum()), 'tol_p': R['tol_p'], 's': time.time() - t}
        log('reference check', json.dumps(info['ref']))
        if dp.max() > R['tol_p'] or info['ref']['argmax_equal'] < len(lr):
            save_info(status='ref_mismatch'); log('reference rows drift beyond tolerance'); sys.exit(5)
    if a.smoke:   # second, timed pass over the reference rows: the card's reading speed (kernels warm now)
        if a.device.startswith('cuda'): torch.cuda.synchronize()
        t = time.time(); read(model, ref_ids, enc, pad, a.device, a.bs)
        if a.device.startswith('cuda'): torch.cuda.synchronize()
        el = time.time() - t; ntk = float(np.mean([len(x) for x in ref_ids]))
        info['speed'] = {'s_per_seq': el / (4 * len(ref_ids)), 's_per_text_4tags': el / len(ref_ids), 'mean_tokens': ntk, 'bs': a.bs,
                         'gpu': torch.cuda.get_device_name(0) if a.device.startswith('cuda') else 'cpu'}
        log('speed', json.dumps(info['speed']))
        save_info(status='smoke_ok'); log('smoke ok'); return
    d = pd.read_csv(a.texts, dtype={'id': str}); d['text'] = d.text.fillna('').astype(str)
    T = text_ids(d.text); nt = np.array([len(x) for x in T])
    if a.device.startswith('cuda'): torch.cuda.synchronize()
    t = time.time(); lps = read(model, T, enc, pad, a.device, a.bs, a.deadline or None)
    if a.device.startswith('cuda'): torch.cuda.synchronize()
    el = time.time() - t; ok = np.array([v is not None for v in lps])
    X = np.full((len(d), 54), np.nan); M = np.full((len(d), 4), np.nan); P = np.full((len(d), 4), np.nan)
    if ok.any():
        X[ok] = np.array([feats(v) for v in lps if v is not None]); M[ok] = np.array([v.mean(1) for v in lps if v is not None]); P[ok] = head_proba(X[ok], H)
    # Reuse the token likelihoods from the full causal-model pass.
    P_prefix = P.copy()
    long_rows = np.flatnonzero(ok & (nt > MAXT))
    if len(long_rows):
        X_prefix = np.array([feats(lps[i][:, :MAXT]) for i in long_rows])
        P_prefix[long_rows] = head_proba(X_prefix, H)
    arr = dict(ids=d.id.to_numpy().astype('U'), ok=ok, ntok=nt, mean_lp=M, feats=X, p=P_prefix, p_full=P)
    if a.save_lp:
        kept = [v if v is not None else np.zeros((4, 0)) for v in lps]
        arr['off'] = np.concatenate([[0], np.cumsum([v.shape[1] for v in kept])]); arr['lp'] = np.concatenate(kept, 1).astype(np.float32)
    tmp = a.out[:-4] + '.tmp.npz'; np.savez(tmp, **arr); os.replace(tmp, a.out)
    save_info(status='done', texts=len(d), ok=int(ok.sum()), short=int((nt < MIN_TOK).sum()), seconds=el, s_per_text_4tags=el / max(1, len(d)),
              mean_tokens=float(nt.mean()) if len(nt) else 0., bs=a.bs,
              gpu=torch.cuda.get_device_name(0) if a.device.startswith('cuda') else 'cpu',
              peak_gb=torch.cuda.max_memory_allocated() / 2**30 if a.device.startswith('cuda') else None)
    log(json.dumps({k: v for k, v in info.items() if k != 'ref'}))


if __name__ == '__main__':
    main()
