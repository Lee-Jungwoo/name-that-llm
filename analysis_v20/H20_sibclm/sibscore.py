"""v20-H20: 학습한 sibling LM으로 글을 클래스 태그마다 읽어 특징을 냄.
읽기 길은 sanpier clm_member.py(0.734 노트북 셀 34, Apache 2.0)의 load_model · merge_lora · token_lp · lp_split · read · feats와 같은 꼴이고,
클래스 목록 · prefix · 최대 토큰은 우리 meta.json에서 읽습니다(4클래스면 특징 54 = 12 × 4 + 쌍 6).
출력 NPZ(no pickle): ids, ok, ntok, mean_lp (n, k), sum_lp (n, k), feats (n, 12k + C(k,2)) + <out>.json
usage: python sibscore.py --base DIR --adapter_dir DIR --texts CSV --out NPZ [--device cuda:0] [--deadline UNIX]
"""
import os
os.environ['HF_HUB_OFFLINE'] = '1'; os.environ['TRANSFORMERS_OFFLINE'] = '1'; os.environ['TOKENIZERS_PARALLELISM'] = 'false'
import argparse, itertools, json, re, time
import numpy as np, pandas as pd, torch
import transformers
from safetensors.torch import load_file
from transformers import AutoModelForCausalLM, AutoTokenizer

CH = 512
T0 = time.time()
def log(*x): print(f'[sibscore {time.time() - T0:6.0f}s]', *x, flush=True)


def feats(lp):
    """lp (k, T) -> 12k + C(k,2) tag-difference features (clm_member.feats, k general)."""
    k = lp.shape[0]; D = lp - lp.mean(0, keepdims=True); T = D.shape[1]; f = []
    best = D.argmax(0)
    for c in range(k):
        d = D[c]
        f += [d.mean(), d.std(), *np.percentile(d, [10, 25, 50, 75, 90]), d[:16].mean(), d[:32].mean(), d[:64].mean(), d[T // 2:].mean(), (best == c).mean()]
    for a_, b_ in itertools.combinations(range(k), 2):
        e = lp[a_] - lp[b_]; f.append(e.mean() / (e.std() / np.sqrt(T) + 1e-6))
    return f


def load_model(base, dtype, device):
    v = tuple(int(x) for x in re.findall(r'\d+', transformers.__version__)[:2])
    kw = {('dtype' if v >= (4, 56) else 'torch_dtype'): dtype, 'attn_implementation': 'sdpa', 'local_files_only': True}
    m = AutoModelForCausalLM.from_pretrained(base, **kw).to(device)   # device_map 없이(accelerate 없어도 됨)
    m.eval(); m.config.use_cache = False
    return m


def merge_lora(model, path, scale):
    sd = load_file(path); mods = dict(model.named_modules()); names = sorted({k.rsplit('.', 1)[0] for k in sd})
    with torch.no_grad():
        for n in names:
            lin = mods[n]; dev = lin.weight.device
            A, B = sd[n + '.lora_A'].to(dev, torch.float32), sd[n + '.lora_B'].to(dev, torch.float32)
            assert A.shape == (A.shape[0], lin.in_features) and B.shape == (lin.out_features, A.shape[0]), n
            w = lin.weight.data.float(); w.add_(B @ A, alpha=scale); lin.weight.data.copy_(w.to(lin.weight.dtype)); del w
    return len(names)


def token_lp(model, items, pad, device):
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
    try:
        return token_lp(model, items, pad, device)
    except torch.cuda.OutOfMemoryError:
        if len(items) == 1: raise
        torch.cuda.empty_cache(); h = len(items) // 2
        return lp_split(model, items[:h], pad, device) + lp_split(model, items[h:], pad, device)


def read(model, tok_ids, enc, pad, device, bs, k, min_tok, deadline=None):
    n = len(tok_ids); out = [[None] * k for _ in range(n)]
    jobs = sorted([(i, c) for i in range(n) for c in range(k) if len(tok_ids[i]) >= min_tok], key=lambda j: (-len(tok_ids[j[0]]), j[0], j[1]))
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
    ap.add_argument('--base', required=True); ap.add_argument('--adapter_dir', required=True); ap.add_argument('--texts', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--deadline', type=float, default=0.); ap.add_argument('--bs', type=int, default=8); ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--dtype', default='fp16', choices=['fp16', 'fp32']); ap.add_argument('--threads', type=int, default=0)
    a = ap.parse_args()
    if a.threads: torch.set_num_threads(a.threads)
    if a.device.startswith('cuda'): torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    M = json.load(open(os.path.join(a.adapter_dir, 'meta.json'))); G = M['classes']; k = len(G)
    tok = AutoTokenizer.from_pretrained(a.base, local_files_only=True); pad = tok.pad_token_id or 0
    head = {c: tok(M['prefix'].format(c=c), add_special_tokens=False).input_ids for c in G}
    enc = lambda ids, c: (head[G[c]] + ids, len(head[G[c]]))
    dt = {'fp16': torch.float16, 'fp32': torch.float32}[a.dtype] if a.device.startswith('cuda') else torch.float32   # CPU(smoke)는 fp32
    t = time.time(); model = load_model(a.base, dt, a.device); n_lora = merge_lora(model, os.path.join(a.adapter_dir, 'adapter.safetensors'), M['lora_scale'])
    assert n_lora == M['lora_modules'], (n_lora, M['lora_modules'])
    log(f'model {a.dtype} on {a.device} + {n_lora} LoRA projections merged in {time.time() - t:.0f}s')
    d = pd.read_csv(a.texts, dtype={'id': str}); d['text'] = d.text.fillna('').astype(str)
    T = [tok(s, add_special_tokens=False).input_ids[:M['max_text_tokens']] for s in d.text]; nt = np.array([len(x) for x in T])
    t = time.time(); lps = read(model, T, enc, pad, a.device, a.bs, k, M['min_text_tokens'], a.deadline or None)
    el = time.time() - t; ok = np.array([v is not None for v in lps])
    nf = 12 * k + k * (k - 1) // 2
    X = np.full((len(d), nf), np.nan); Mn = np.full((len(d), k), np.nan); Sm = np.full((len(d), k), np.nan)
    if ok.any():
        X[ok] = np.array([feats(v) for v in lps if v is not None]); Mn[ok] = np.array([v.mean(1) for v in lps if v is not None]); Sm[ok] = np.array([v.sum(1) for v in lps if v is not None])
    tmp = a.out[:-4] + '.tmp.npz'; np.savez(tmp, ids=d.id.to_numpy().astype('U'), ok=ok, ntok=nt, mean_lp=Mn, sum_lp=Sm, feats=X, classes=np.array(G)); os.replace(tmp, a.out)
    info = dict(status='done', texts=len(d), ok=int(ok.sum()), seconds=el, s_per_text=el / max(1, len(d)), device=a.device,
                gpu=torch.cuda.get_device_name(0) if a.device.startswith('cuda') else 'cpu')
    json.dump(info, open(a.out[:-4] + '.json', 'w'), indent=1); log(json.dumps(info))


if __name__ == '__main__':
    main()
