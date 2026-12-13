#!/usr/bin/env python3
"""v21-H24 카드 R2C-03(S1 10:0x): ATLAS 8B Claude source(0 ~ 4)를 H46 공식 Claude 5종 글로 짧게 이어 학습 → Claude 행 다시 점수.
atl8_stage1을 atlas_member2_q.build로 그대로 올리고(fp16, 임베딩 · lm_head CPU), 기존 A · B · control은 얼림.
학습 몫 = Claude source 0 ~ 4 전용 덧 B(Δb, v_proj · o_proj만, 0 초기화) + 덧 control(Δc, 0 초기화) — 다른 가족 source는 그대로.
목적 = 그 source로 그 라벨 글의 토큰 평균 NLL(stage 1과 같은 꼴의 우도). T4 메모리(가중치 13.35GiB / 14.56)라 bs 2 · 256토큰 · grad ckpt,
lm_head는 CPU에서 vocab 조각으로 흘리는 사용자 autograd(앞 · 뒤 둘 다 흘림).
순서: 관문(공개 atl_ref16_t4 16행, 학습 전) → dev 정확도(학습 전) → 학습(시간 맞춤) → dev 정확도(뒤) → Claude 1,121행 점수(5 source).
  python atlas_train_c.py --base M --state atl8_stage1.safetensors --train_csv train.csv --h46 h46_claude.parquet --rows rows_claude_a.npy
      --ref atl_ref16_t4.npz --ref_rows rows_ref.npy --out out/r2c03 --deadline <epoch s>"""
import argparse, json, os, sys, time, types
os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')
import numpy as np, pandas as pd, torch
from torch import nn
from torch.nn import functional as F
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import atlas_member2_q as AM  # noqa: E402
P = lambda *a: print(time.strftime('%H:%M:%S'), *a, flush=True)
NC = 5                      # Claude sources 0..4 (원작자 라벨 순: fable-5, opus-4-6, opus-4-8, opus-5, sonnet-5)
CL = ['claude-fable-5', 'claude-opus-4-6', 'claude-opus-4-8', 'claude-opus-5', 'claude-sonnet-5']


def main():
    ap = argparse.ArgumentParser()
    for k in ('base', 'state', 'train_csv', 'h46', 'rows', 'ref', 'ref_rows', 'out'): ap.add_argument('--' + k, required=True)
    ap.add_argument('--deadline', type=float, required=True)
    ap.add_argument('--lr', type=float, default=1e-4); ap.add_argument('--bs', type=int, default=2); ap.add_argument('--tlen', type=int, default=256)
    ap.add_argument('--vchunk', type=int, default=8192); ap.add_argument('--score_s_pass', type=float, default=0.20)
    ap.add_argument('--n_dev', type=int, default=10, help='dev texts per label (prompt-held-out)')
    ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args(); t0 = time.time(); os.makedirs(a.out, exist_ok=True); dt = torch.float16
    torch.manual_seed(a.seed); rs = np.random.RandomState(a.seed)
    from safetensors.torch import load_file
    from safetensors import safe_open
    sd = load_file(a.state); n_src = sd['control'].shape[0]
    tok, lm, route = AM.build(a.base, n_src, 16, 32, dt, emb_cpu=True, quant='', head_cpu=True)
    mods = dict(lm.named_modules()); n_ab = 0
    with torch.no_grad():
        for k, v in sd.items():
            if k == 'control': continue
            mname, pname = k[3:].rsplit('.', 1); p = getattr(mods[mname], pname); assert p.shape == v.shape; p.copy_(v.to(p.device)); n_ab += 1
    sls = [(n, m) for n, m in mods.items() if isinstance(m, AM.SourceLinear)]
    assert n_ab == 2 * len(sls)
    dev = next(m.b.device for _, m in sls)
    ix = json.load(open(os.path.join(a.base, 'model.safetensors.index.json')))['weight_map']
    with safe_open(os.path.join(a.base, ix['model.embed_tokens.weight']), framework='pt') as fh: W = fh.get_tensor('model.embed_tokens.weight').to('cpu', dt).contiguous()
    with safe_open(os.path.join(a.base, ix['lm_head.weight']), framework='pt') as fh: WH = fh.get_tensor('lm_head.weight').to('cpu', dt).contiguous().pin_memory()
    embed = lambda ids: F.embedding(ids, W).to(dev)
    control = sd['control'].to(dev)                                  # [18, 1, 4096] fp32, 얼림
    # 덧 몫: v_proj · o_proj의 Claude source Δb, Δcontrol
    train_p = []
    for n, m in sls:
        m.db = None
        if n.endswith('v_proj') or n.endswith('o_proj'):
            m.db = nn.Parameter(torch.zeros(NC, m.b.shape[1], m.b.shape[2], device=dev, dtype=torch.float32)); train_p.append(m.db)

    def fwd(self, x):
        y = self.base(x); h = F.linear(x.float(), self.a); lab = self.route.lab[self.b.device]
        bsel = self.b.index_select(0, lab)
        if self.db is not None and bool((lab < NC).any()):
            bsel = bsel + self.db.index_select(0, lab.clamp(max=NC - 1)) * (lab < NC).float()[:, None, None]
        return y + (torch.bmm(h, bsel.transpose(1, 2)) * self.scaling).to(y.dtype)
    AM.SourceLinear.forward = fwd
    dctl = nn.Parameter(torch.zeros(NC, 1, control.shape[-1], device=dev)); train_p.append(dctl)
    ctl = lambda s: control[s] + (dctl[s] if s < NC else 0)
    P(f'loaded {n_ab} LoRA tensors; trainable {sum(p.numel() for p in train_p) / 1e6:.1f}M (v/o Δb + Δcontrol); load {time.time() - t0:.0f} s; GPU {torch.cuda.memory_allocated() / 2**30:.2f} GiB')

    VC = a.vchunk
    def stream(hid, tgt):
        lse = torch.full(tgt.shape, -float('inf'), device=dev); tl = torch.zeros(tgt.shape, device=dev)
        for v0 in range(0, WH.shape[0], VC):
            Wc = WH[v0:v0 + VC].to(dev, non_blocking=True); lg = torch.matmul(hid, Wc.t()).float()
            lse = torch.logaddexp(lse, lg.logsumexp(-1)); rel = tgt - v0; inr = (rel >= 0) & (rel < Wc.shape[0])
            tl = tl + torch.where(inr, lg.gather(-1, rel.clamp(0, Wc.shape[0] - 1)[..., None])[..., 0], torch.zeros_like(tl)); del lg, Wc
        return tl, lse

    class StreamLP(torch.autograd.Function):
        @staticmethod
        def forward(ctx, hid, tgt):
            tl, lse = stream(hid.detach(), tgt); ctx.save_for_backward(hid, tgt, lse); return tl - lse
        @staticmethod
        def backward(ctx, g):
            hid, tgt, lse = ctx.saved_tensors; g = g.float(); gh = torch.zeros(hid.shape, device=dev, dtype=torch.float32)
            for v0 in range(0, WH.shape[0], VC):
                Wc = WH[v0:v0 + VC].to(dev, non_blocking=True); pr = torch.exp(torch.matmul(hid.detach(), Wc.t()).float() - lse[..., None])
                gh -= torch.matmul((g[..., None] * pr).to(dt), Wc).float(); del pr, Wc
            gh += g[..., None] * WH[tgt.cpu()].to(dev).float()
            return gh.to(hid.dtype), None

    def score(texts, srcs, maxlen=512, bs=8, out_path=None, budget_end=None):
        lm.eval(); out = np.full((len(texts), len(srcs)), np.nan, np.float32)
        enc = tok(texts, truncation=True, max_length=maxlen)['input_ids']; order = np.argsort([len(e) for e in enc])
        with torch.no_grad():
            for c0 in range(0, len(order), 64):
                if budget_end and time.time() > budget_end: P('score budget stop', c0); break
                for b0 in range(c0, min(len(order), c0 + 64), bs):
                    idx = order[b0:min(b0 + bs, c0 + 64)]; pk = tok.pad({'input_ids': [enc[i] for i in idx]}, padding=True, return_tensors='pt')
                    ids, m = pk['input_ids'], pk['attention_mask']; n = len(idx); e = embed(ids); v = m[:, 1:].float().to(dev); tgt = ids[:, 1:].contiguous().to(dev)
                    am = torch.cat([m.new_ones(n, 1), m], 1).to(dev)
                    for j, s in enumerate(srcs):
                        route.set(s, n, [dev]); x = torch.cat([ctl(s)[None].expand(n, -1, -1).to(e.dtype), e], 1)
                        hid = lm.model(inputs_embeds=x, attention_mask=am, use_cache=False).last_hidden_state[:, 1:-1]
                        tl, lse = stream(hid, tgt); out[idx, j] = (((tl - lse) * v).sum(1) / v.sum(1).clamp_min(1)).cpu().numpy()
                if out_path: np.save(out_path, out)
        return out

    tr = pd.read_csv(a.train_csv)['text'].astype(str).tolist()
    # 1) 관문(학습 전, 공개 16행)
    ref = np.load(a.ref); rr = np.load(a.ref_rows).astype(int); g = {}
    for f, srcs in (('gpt', [11, 12, 13, 14, 15]), ('claude', [0, 1, 2, 3, 4])):
        v = score([tr[i] for i in rr], srcs); r = ref[f]
        g[f] = (float(np.abs(v - r).max()), float(np.abs((v - v.mean(1, keepdims=True)) - (r - r.mean(1, keepdims=True))).max()))
    gate = all(c < 0.01 for _, c in g.values())
    P('GATE', 'PASS' if gate else 'FAIL', ' '.join(f'{f} raw {x:.4f} centered {c:.4f}' for f, (x, c) in g.items()))
    if not gate: sys.exit(3)
    # 2) H46 자료: 프롬프트 묶음으로 dev 떼기
    h = pd.read_parquet(a.h46); h = h[h.keep].reset_index(drop=True); h['src'] = h.model.map({l: i for i, l in enumerate(CL)}); assert h.src.notna().all()
    pids = np.array(sorted(h.pidx.unique())); rs.shuffle(pids); devp = set(pids[:a.n_dev * 3])
    dv = h[h.pidx.isin(devp)].groupby('src').head(a.n_dev); trn = h[~h.pidx.isin(devp)].sample(frac=1, random_state=a.seed).reset_index(drop=True)
    P(f'H46 Claude keep {len(h)}, train {len(trn)}, dev {len(dv)} ({dv.src.value_counts().to_dict()})')
    def dev_acc(tag):
        s = score(dv.text.tolist(), list(range(NC))); acc = float((s.argmax(1) == dv.src.values).mean()); P(f'dev acc {tag} {acc:.3f} (n {len(dv)})'); return acc
    acc0 = dev_acc('before')
    # 3) 학습(시간 맞춤): 점수 예약 = Claude 행 × 5 × s/통과 + 여유
    rows = np.load(a.rows).astype(int); reserve = len(rows) * 5 * a.score_s_pass + dv.shape[0] * 5 * a.score_s_pass + 150
    t_end = a.deadline - reserve; P(f'train until {time.strftime("%H:%M:%S", time.localtime(t_end))} ({(t_end - time.time()) / 60:.1f} min), reserve {reserve / 60:.1f} min')
    opt = torch.optim.AdamW(train_p, lr=a.lr, weight_decay=0.0); scaler = torch.amp.GradScaler('cuda', init_scale=2.0 ** 12)
    lm.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False}); lm.train()
    enc = tok(trn.text.tolist(), truncation=True, max_length=a.tlen)['input_ids']
    by = {s: list(np.flatnonzero(trn.src.values == s)) for s in range(NC)}; step = 0; seen = 0; losses = []; ts = time.time()
    while time.time() < t_end:
        s = step % NC
        if len(by[s]) < a.bs: by[s] = list(rs.permutation(np.flatnonzero(trn.src.values == s)))
        idx = [by[s].pop() for _ in range(a.bs)]
        pk = tok.pad({'input_ids': [enc[i] for i in idx]}, padding=True, return_tensors='pt'); ids, m = pk['input_ids'], pk['attention_mask']; n = len(idx)
        e = embed(ids); v = m[:, 1:].float().to(dev); tgt = ids[:, 1:].contiguous().to(dev); am = torch.cat([m.new_ones(n, 1), m], 1).to(dev)
        route.set(s, n, [dev]); x = torch.cat([ctl(s)[None].expand(n, -1, -1).to(e.dtype), e], 1)
        hid = lm.model(inputs_embeds=x, attention_mask=am, use_cache=False).last_hidden_state[:, 1:-1]
        lp = StreamLP.apply(hid, tgt); loss = -(lp * v).sum() / v.sum()
        lr = a.lr * min(1.0, (step + 1) / 20); [pg.__setitem__('lr', lr) for pg in opt.param_groups]
        opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
        losses.append(float(loss)); step += 1; seen += n
        if step % 50 == 0:
            P(f'step {step} texts {seen} loss {np.mean(losses[-50:]):.4f} scale {scaler.get_scale():.0f} {(time.time() - ts) / step:.2f} s/step peak {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB')
    lm.model.gradient_checkpointing_disable(); lm.eval(); opt.zero_grad(set_to_none=True); del opt; torch.cuda.empty_cache()
    P(f'train done: {step} steps, {seen} texts ({seen / len(trn):.2f} pass), loss first50 {np.mean(losses[:50]) if losses else float("nan"):.4f} last50 {np.mean(losses[-50:]) if losses else float("nan"):.4f}')
    acc1 = dev_acc('after')
    # 4) Claude 행 점수(새 source)
    sc = score([tr[i] for i in rows], list(range(NC)), out_path=os.path.join(a.out, 'claude_new.npy'), budget_end=a.deadline)
    meta = dict(gate=g, dev_acc_before=acc0, dev_acc_after=acc1, steps=step, texts=seen, train_n=len(trn), loss_first50=float(np.mean(losses[:50])) if losses else None,
                loss_last50=float(np.mean(losses[-50:])) if losses else None, scored=int(np.isfinite(sc[:, 0]).sum()), rows=len(rows), lr=a.lr, bs=a.bs, tlen=a.tlen,
                peak_gib=round(torch.cuda.max_memory_allocated() / 2**30, 2), minutes=round((time.time() - t0) / 60, 1))
    json.dump(meta, open(os.path.join(a.out, 'meta.json'), 'w'), indent=1); P('R2C03_DONE', json.dumps(meta))


if __name__ == '__main__':
    main()
