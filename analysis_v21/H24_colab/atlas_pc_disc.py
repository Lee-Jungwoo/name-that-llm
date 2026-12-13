#!/usr/bin/env python3
"""v21-H24 카드 R2C-03d PC(S1 10:3x): 판별 목적판 — Claude 5 source의 글 평균 우도를 로짓(÷ τ)으로 한 5-way CE로 Δb 학습(MLE판 dev 0.84 → 0.68 뒤).
(아래는 MLE판 atlas_pc_train.py 설명; 바뀐 곳: A 캐시가 글마다 5 source 경로, 학습 한 step = 글 1개 × 5 source B 통과, loss = CE(lp/τ, 라벨))
3060 12GB판 ATLAS Claude 이어 학습. atlas_pc.py처럼 층 0 ~ 17(A) / 18 ~ 35(B)를 번갈아 올림.
학습 몫 = Claude source 0 ~ 4 전용 덧 Δb를 **B 묶음(층 18 ~ 35) v_proj · o_proj에만**(Δcontrol 없음) → A 묶음 출력은 학습과 무관하게 고정이라
학습 글의 A 출력(라벨 source 경로)을 한 번 계산해 CPU에 두고, B만 GPU에 올려 학습(교체 2번). lm_head GPU, 목적 = 라벨 source 토큰 평균 NLL.
Colab l(atlas_train_c.py: v/o 전 층 + Δcontrol, seed 0, lr 1e-4)과 다른 점: B 묶음만 · Δcontrol 없음 · seed 1 · lr 2e-4 · 학습 글 더 많음.
  python atlas_pc_train.py --base M --state S --train_csv T --h46 H --rows R --ref REF --ref_rows RR --out O --train_min 30 [--n_cache 3000]"""
import argparse, json, os, sys, time
os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')
import numpy as np, pandas as pd, torch
from torch import nn
from torch.nn import functional as F
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from atlas_member2_q import SourceLinear, Route  # noqa: E402
P = lambda *a: print(time.strftime('%H:%M:%S'), *a, flush=True)
NC = 5; CL = ['claude-fable-5', 'claude-opus-4-6', 'claude-opus-4-8', 'claude-opus-5', 'claude-sonnet-5']


def main():
    ap = argparse.ArgumentParser()
    for k in ('base', 'state', 'train_csv', 'h46', 'rows', 'ref', 'ref_rows', 'out'): ap.add_argument('--' + k, required=True)
    ap.add_argument('--train_min', type=float, default=30); ap.add_argument('--n_cache', type=int, default=1000); ap.add_argument('--tau', type=float, default=0.03)
    ap.add_argument('--lr', type=float, default=1e-4); ap.add_argument('--bs', type=int, default=1); ap.add_argument('--tlen', type=int, default=256)
    ap.add_argument('--split', type=int, default=18); ap.add_argument('--seed', type=int, default=1); ap.add_argument('--n_dev', type=int, default=10)
    a = ap.parse_args(); t0 = time.time(); dev = torch.device('cuda:0'); dt = torch.float16; os.makedirs(a.out, exist_ok=True)
    torch.manual_seed(a.seed); rs = np.random.RandomState(a.seed)
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from safetensors.torch import load_file
    tok = AutoTokenizer.from_pretrained(a.base); tok.padding_side = 'right'
    if tok.pad_token_id is None: tok.pad_token = tok.eos_token
    lm = AutoModelForCausalLM.from_pretrained(a.base, dtype=dt, attn_implementation='sdpa', low_cpu_mem_usage=True)
    lm.requires_grad_(False); lm.config.use_cache = False; lm.eval()
    route = Route(); sd = load_file(a.state); n_src = sd['control'].shape[0]
    for name, m in [(n, m) for n, m in lm.named_modules() if n.split('.')[-1] in ('q_proj', 'k_proj', 'v_proj', 'o_proj') and isinstance(m, nn.Linear)]:
        parent, leaf = name.rsplit('.', 1); setattr(lm.get_submodule(parent), leaf, SourceLinear(m, n_src, 16, 32, route))
    mods = dict(lm.named_modules()); n_ab = 0
    with torch.no_grad():
        for k, v in sd.items():
            if k == 'control': continue
            mname, pname = k[3:].rsplit('.', 1); p = getattr(mods[mname], pname); assert p.shape == v.shape; p.copy_(v); n_ab += 1
    S = a.split; train_p = []
    for n, m in mods.items():
        if isinstance(m, SourceLinear):
            m.db = None
            li = int(n.split('layers.')[1].split('.')[0])
            if li >= S and (n.endswith('v_proj') or n.endswith('o_proj')):
                m.db = nn.Parameter(torch.zeros(NC, m.b.shape[1], m.b.shape[2], dtype=torch.float32)); train_p.append(m.db)

    def fwd(self, x):
        y = self.base(x); h = F.linear(x.float(), self.a); lab = self.route.lab[self.b.device]
        bsel = self.b.index_select(0, lab)
        if self.db is not None and bool((lab < NC).any()):
            bsel = bsel + self.db.index_select(0, lab.clamp(max=NC - 1)) * (lab < NC).float()[:, None, None]
        return y + (torch.bmm(h, bsel.transpose(1, 2)) * self.scaling).to(y.dtype)
    SourceLinear.forward = fwd
    control = sd['control'].to(dev)
    M = lm.model; W = M.embed_tokens.weight.detach(); M.embed_tokens = None
    L = list(M.layers); grp = {'A': nn.ModuleList(L[:S]), 'B': nn.ModuleList(L[S:])}; norm = M.norm.to(dev); M.rotary_emb.to(dev); head = lm.lm_head.to(dev)
    cur = [None]; swaps = [0]

    def on(g):
        if cur[0] == g: return
        if cur[0] is not None: grp[cur[0]].to('cpu'); torch.cuda.empty_cache()
        grp[g].to(dev); cur[0] = g; swaps[0] += 1; M.layers = grp[g]; M.norm = norm if g == 'B' else nn.Identity()
    P(f'loaded {n_ab} LoRA tensors; trainable {sum(p.numel() for p in train_p) / 1e6:.1f}M (B v/o Δb); load {time.time() - t0:.0f} s')

    def lp_of(hid, tgt, v, grad=False):
        lp = []
        for c in range(0, hid.shape[1], 64):
            lg = head(hid[:, c:c + 64]).float()
            lp.append(-F.cross_entropy(lg.reshape(-1, lg.shape[-1]), tgt[:, c:c + 64].reshape(-1), reduction='none').reshape(lg.shape[:2]))
        lp = torch.cat(lp, 1); return (lp * v).sum(1) / v.sum(1).clamp_min(1)

    def score(texts, srcs, maxlen=512, bs=8, chunk=64, out_path=None):
        out = np.full((len(texts), len(srcs)), np.nan, np.float32)
        enc = tok(texts, truncation=True, max_length=maxlen)['input_ids']; order = np.argsort([len(e) for e in enc])
        with torch.no_grad():
            for c0 in range(0, len(order), chunk):
                ch = order[c0:c0 + chunk]; bat = []
                for b0 in range(0, len(ch), bs):
                    idx = ch[b0:b0 + bs]; pk = tok.pad({'input_ids': [enc[i] for i in idx]}, padding=True, return_tensors='pt'); bat.append((idx, pk['input_ids'], pk['attention_mask']))
                mid = {}; on('A')
                for bi, (idx, ids, m) in enumerate(bat):
                    n = len(idx); e = F.embedding(ids, W).to(dev); am = torch.cat([m.new_ones(n, 1), m], 1).to(dev)
                    for j, s in enumerate(srcs):
                        route.set(s, n, [dev]); x = torch.cat([control[s][None].expand(n, -1, -1).to(e.dtype), e], 1)
                        mid[bi, j] = M(inputs_embeds=x, attention_mask=am, use_cache=False).last_hidden_state.to('cpu')
                on('B')
                for bi, (idx, ids, m) in enumerate(bat):
                    n = len(idx); am = torch.cat([m.new_ones(n, 1), m], 1).to(dev); v = m[:, 1:].float().to(dev); tgt = ids[:, 1:].contiguous().to(dev)
                    for j, s in enumerate(srcs):
                        route.set(s, n, [dev]); hid = M(inputs_embeds=mid.pop((bi, j)).to(dev), attention_mask=am, use_cache=False).last_hidden_state[:, 1:-1]
                        out[idx, j] = lp_of(hid, tgt, v).cpu().numpy()
                if out_path: np.save(out_path, out); P(f'{os.path.basename(out_path)}: {min(len(order), c0 + chunk)}/{len(order)} rows | swaps {swaps[0]} | {(time.time() - t0) / 60:.1f} min')
        return out

    tr = pd.read_csv(a.train_csv)['text'].astype(str).tolist()
    ref = np.load(a.ref); rr = np.load(a.ref_rows).astype(int); g = {}
    for f, srcs in (('gpt', [11, 12, 13, 14, 15]), ('claude', [0, 1, 2, 3, 4])):
        v = score([tr[i] for i in rr], srcs); r = ref[f]
        g[f] = (float(np.abs(v - r).max()), float(np.abs((v - v.mean(1, keepdims=True)) - (r - r.mean(1, keepdims=True))).max()))
    gate = all(c < 0.01 for _, c in g.values()); P('GATE', 'PASS' if gate else 'FAIL', ' '.join(f'{f} raw {x:.4f} centered {c:.4f}' for f, (x, c) in g.items()))
    if not gate: sys.exit(3)
    h = pd.read_parquet(a.h46); h = h[h.keep].reset_index(drop=True); h['src'] = h.model.map({l: i for i, l in enumerate(CL)})
    pids = np.array(sorted(h.pidx.unique())); np.random.RandomState(0).shuffle(pids); devp = set(pids[:a.n_dev * 3])   # dev = Colab l과 같은 프롬프트(seed 0)
    dv = h[h.pidx.isin(devp)].groupby('src').head(a.n_dev); trn = h[~h.pidx.isin(devp)].sample(frac=1, random_state=a.seed).reset_index(drop=True)
    trn = trn.groupby('src').head(a.n_cache // NC).sample(frac=1, random_state=a.seed).reset_index(drop=True)
    def dev_acc(tag):
        s = score(dv.text.tolist(), list(range(NC))); acc = float((s.argmax(1) == dv.src.values).mean()); P(f'dev acc {tag} {acc:.3f} (n {len(dv)})'); return acc
    acc0 = dev_acc('before')
    # A 출력 캐시(라벨 source 경로, 고정)
    enc = tok(trn.text.tolist(), truncation=True, max_length=a.tlen)['input_ids']; cache = []; on('A')
    with torch.no_grad():
        for b0 in range(0, len(trn), 8):
            idx = list(range(b0, min(len(trn), b0 + 8))); pk = tok.pad({'input_ids': [enc[i] for i in idx]}, padding=True, return_tensors='pt')
            ids, m = pk['input_ids'], pk['attention_mask']; n = len(idx); e = F.embedding(ids, W).to(dev); am = torch.cat([m.new_ones(n, 1), m], 1).to(dev); hs = []
            for s_ in range(NC):
                route.set(s_, n, [dev]); x = torch.cat([control[s_][None].expand(n, -1, -1).to(e.dtype), e], 1)
                hs.append(M(inputs_embeds=x, attention_mask=am, use_cache=False).last_hidden_state.to('cpu'))
            for k, i in enumerate(idx):
                T = int(m[k].sum()); cache.append((int(trn.src.values[i]), torch.stack([h_[k, :T + 1] for h_ in hs]).clone(), ids[k:k + 1, :T].clone()))
    P(f'A cache {len(cache)} texts, {sum(c[1].numel() for c in cache) * 2 / 2**30:.2f} GiB CPU, {(time.time() - t0) / 60:.1f} min')
    on('B')                                                        # Δb는 B 층 모듈의 매개변수라 같이 GPU로
    opt = torch.optim.AdamW(train_p, lr=a.lr, weight_decay=0.0); scaler = torch.amp.GradScaler('cuda', init_scale=2.0 ** 12)
    M.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False}); M.train()
    by = {s: list(rs.permutation([i for i, c in enumerate(cache) if c[0] == s])) for s in range(NC)}; t_end = time.time() + a.train_min * 60; step = 0; seen = 0; losses = []; ts = time.time()
    while time.time() < t_end:
        s = step % NC
        if not by[s]: by[s] = list(rs.permutation([i for i, c in enumerate(cache) if c[0] == s]))
        i = by[s].pop(); hA5 = cache[i][1]; ids = cache[i][2]; T = ids.shape[1]
        am = torch.ones(1, T + 1, dtype=torch.long, device=dev); v = torch.ones(1, T - 1, device=dev); tgt = ids[:, 1:].contiguous().to(dev); lps = []
        for s_ in range(NC):
            route.set(s_, 1, [dev]); hid = M(inputs_embeds=hA5[s_:s_ + 1].to(dev), attention_mask=am, use_cache=False).last_hidden_state[:, 1:-1]
            lg = head(hid).float(); lps.append(-(F.cross_entropy(lg.reshape(-1, lg.shape[-1]), tgt.reshape(-1), reduction='none')).mean()); del lg
        z = torch.stack(lps)[None] / a.tau; loss = F.cross_entropy(z, torch.tensor([s], device=dev)); n = 1
        lr = a.lr * min(1.0, (step + 1) / 20); [pg.__setitem__('lr', lr) for pg in opt.param_groups]
        opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
        losses.append(float(loss.detach())); step += 1; seen += n
        if step % 100 == 0: P(f'step {step} texts {seen} loss {np.mean(losses[-100:]):.4f} {(time.time() - ts) / step:.2f} s/step peak {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB')
    M.gradient_checkpointing_disable(); M.eval(); opt.zero_grad(set_to_none=True); del opt, cache; torch.cuda.empty_cache()
    P(f'train done: {step} steps, {seen} texts, loss first100 {np.mean(losses[:100]):.4f} last100 {np.mean(losses[-100:]):.4f}')
    # 점수 때 A로 바꾸면 Δb(B 쪽)도 같이 CPU로 감 — Δb는 B 층 안 모듈이라 grp 이동에 따라감
    acc1 = dev_acc('after')
    rows = np.load(a.rows).astype(int); sc = score([tr[i] for i in rows], list(range(NC)), out_path=os.path.join(a.out, 'claude_pcd.npy'))
    meta = dict(tau=a.tau, gate=g, dev_acc_before=acc0, dev_acc_after=acc1, steps=step, texts=seen, cache=len(by), lr=a.lr, seed=a.seed, split=S,
                loss_first100=float(np.mean(losses[:100])), loss_last100=float(np.mean(losses[-100:])), scored=int(np.isfinite(sc[:, 0]).sum()), minutes=round((time.time() - t0) / 60, 1))
    json.dump(meta, open(os.path.join(a.out, 'meta.json'), 'w'), indent=1); P('R2C03PCD_DONE', json.dumps(meta))


if __name__ == '__main__':
    main()
