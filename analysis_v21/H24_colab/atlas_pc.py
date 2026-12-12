#!/usr/bin/env python3
"""v21-H24 ATLAS 8B fp16 PC(3060 12GB)판: atlas_member2_q.py와 같은 점수(source s 통과의 tokens 2..T 평균 log-prob)를
층 두 묶음(A = 0..S-1, B = S..35)을 GPU에 번갈아 올려 셈(H21 feats_q14.py 방식). fp16 그대로, 임베딩 CPU, lm_head GPU.
한 chunk(기본 64행)의 모든 (행, source) 통과를 A로 돌려 중간 hidden을 CPU에 두고, B로 바꿔 끝까지 → 교체 2번/chunk.
  python atlas_pc.py <csv> <base> <state> --job rows.npy:s1,..:out.npy [--job ...] [--budget s] [--chunk 96] [--bs 8] [--split 18]"""
import argparse, os, sys, time
os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')
import numpy as np, pandas as pd, torch
from torch import nn
from torch.nn import functional as F
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from atlas_member2_q import SourceLinear, Route  # noqa: E402
P = lambda *a: print(time.strftime('%H:%M:%S'), *a, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('csv'); ap.add_argument('base'); ap.add_argument('state')
    ap.add_argument('--job', action='append', required=True)
    ap.add_argument('--budget', type=float, default=0)
    ap.add_argument('--chunk', type=int, default=64)
    ap.add_argument('--max_len', type=int, default=512)
    ap.add_argument('--bs', type=int, default=8)
    ap.add_argument('--rank', type=int, default=16); ap.add_argument('--alpha', type=int, default=32)
    ap.add_argument('--split', type=int, default=18)
    ap.add_argument('--lchunk', type=int, default=16)
    a = ap.parse_args(); t0 = time.time(); dev = torch.device('cuda:0'); dt = torch.float16
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from safetensors.torch import load_file
    texts = pd.read_csv(a.csv)['text'].astype(str).tolist()
    jobs = [(np.load(r).astype(int), [int(x) for x in s.split(',')], o) for r, s, o in (j.split(':') for j in a.job)]
    tok = AutoTokenizer.from_pretrained(a.base); tok.padding_side = 'right'
    if tok.pad_token_id is None: tok.pad_token = tok.eos_token
    lm = AutoModelForCausalLM.from_pretrained(a.base, dtype=dt, attn_implementation='sdpa', low_cpu_mem_usage=True)
    lm.requires_grad_(False); lm.config.use_cache = False; lm.eval()
    assert not lm.config.tie_word_embeddings
    route = Route()
    sd = load_file(a.state); n_src = sd['control'].shape[0]
    for name, m in [(n, m) for n, m in lm.named_modules() if n.split('.')[-1] in ('q_proj', 'k_proj', 'v_proj', 'o_proj') and isinstance(m, nn.Linear)]:
        parent, leaf = name.rsplit('.', 1); setattr(lm.get_submodule(parent), leaf, SourceLinear(m, n_src, a.rank, a.alpha, route))
    mods = dict(lm.named_modules()); n_ab = 0
    with torch.no_grad():
        for k, v in sd.items():
            if k == 'control': continue
            mname, pname = k[3:].rsplit('.', 1); p = getattr(mods[mname], pname); assert p.shape == v.shape, k; p.copy_(v); n_ab += 1
    assert n_ab == 2 * sum(isinstance(m, SourceLinear) for m in mods.values()), n_ab
    control = sd['control'].to(dev)
    M = lm.model; W = M.embed_tokens.weight.detach(); M.embed_tokens = None
    L = list(M.layers); S = a.split
    grp = {'A': nn.ModuleList(L[:S]), 'B': nn.ModuleList(L[S:])}; norm = M.norm.to(dev); M.rotary_emb.to(dev)
    head = lm.lm_head.to(dev)
    cur = [None]; swaps = [0]

    def on(g):
        if cur[0] == g: return
        if cur[0] is not None: grp[cur[0]].to('cpu'); torch.cuda.empty_cache()
        grp[g].to(dev); cur[0] = g; swaps[0] += 1
        M.layers = grp[g]; M.norm = norm if g == 'B' else nn.Identity()
    P(f'loaded: {n_ab} LoRA tensors, {n_src} sources; split {S}/{len(L) - S}; load {time.time() - t0:.0f} s')
    stop = False; npass = 0; ts = time.time()
    for rows, srcs, op in jobs:
        out = np.full((len(rows), len(srcs)), np.nan, np.float32); np.save(op, out)
        enc = tok([texts[i] for i in rows], truncation=True, max_length=a.max_len)['input_ids']
        for c0 in range(0, len(rows), a.chunk):
            if a.budget and time.time() - t0 > a.budget: stop = True; break
            ch = np.arange(c0, min(len(rows), c0 + a.chunk)); ch = ch[np.argsort([len(enc[i]) for i in ch])]
            bat = []
            for b0 in range(0, len(ch), a.bs):
                idx = ch[b0:b0 + a.bs]; pk = tok.pad({'input_ids': [enc[i] for i in idx]}, padding=True, return_tensors='pt')
                bat.append((idx, pk['input_ids'], pk['attention_mask']))
            mid = {}
            with torch.no_grad():
                on('A')
                for bi, (idx, ids, m) in enumerate(bat):
                    n = len(idx); e = F.embedding(ids, W).to(dev); am = torch.cat([m.new_ones(n, 1), m], 1).to(dev)
                    for j, s in enumerate(srcs):
                        route.set(s, n, [dev]); x = torch.cat([control[s][None].expand(n, -1, -1).to(e.dtype), e], 1)
                        mid[bi, j] = M(inputs_embeds=x, attention_mask=am, use_cache=False).last_hidden_state.to('cpu')
                on('B')
                for bi, (idx, ids, m) in enumerate(bat):
                    n = len(idx); am = torch.cat([m.new_ones(n, 1), m], 1).to(dev)
                    v = m[:, 1:].float().to(dev); tgt = ids[:, 1:].contiguous().to(dev)
                    for j, s in enumerate(srcs):
                        route.set(s, n, [dev])
                        hid = M(inputs_embeds=mid.pop((bi, j)).to(dev), attention_mask=am, use_cache=False).last_hidden_state[:, 1:-1]
                        lp = []
                        for c in range(0, hid.shape[1], a.lchunk):
                            lg = head(hid[:, c:c + a.lchunk]).float()
                            lp.append(-F.cross_entropy(lg.reshape(-1, lg.shape[-1]), tgt[:, c:c + a.lchunk].reshape(-1), reduction='none').reshape(lg.shape[:2]))
                        lp = torch.cat(lp, 1); out[idx, j] = ((lp * v).sum(1) / v.sum(1).clamp_min(1)).cpu().numpy(); npass += n
            np.save(op, out)
            P(f"{op.split('/')[-1]}: {min(len(rows), c0 + a.chunk)}/{len(rows)} rows | {npass} passes, {(time.time() - ts) / max(npass, 1):.3f} s a pass | swaps {swaps[0]} | {(time.time() - t0) / 60:.1f} min | peak {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB")
        if stop:
            P(f"budget reached: {op.split('/')[-1]} has {int(np.isfinite(out[:, 0]).sum())}/{len(rows)} rows"); break
    P(f'ATLAS_PC_DONE in {(time.time() - t0) / 60:.1f} min ({npass} passes)')


if __name__ == '__main__':
    main()
