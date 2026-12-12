"""v21-H24 카드 R2-03(VM): ModernBERT-base를 adisak 무리 셋(GPT 5 · Claude 5 · GLM 2) 글로 2단 SupCon(DeTeCtive 꼴) 학습 → train 2,699행 · dev 임베딩.
배치 = prompt 묶음 G개의 무리 셋 형제 전부(같은 prompt 다른 모델 = 하드 네거티브, 다른 prompt 같은 모델 = 양성). 손실 = SupCon(모델) + lam · SupCon(무리), tau 0.07.
증강: 학습 글 p 0.5로 무작위 연속 구간(≥ 64 토큰 또는 글 전부). 평균 풀링 + L2. fp16 autocast + GradScaler, AdamW, warmup 5 % · 선형 감소, 시간 맞춤(deadline).
점검(0 · 25 · 50 · 75 · 100 %): 공식 train 무리 안 k-NN BA(B0 fold 교차, k 15) · dev(adisak) 무리 안 k-NN BA(남김 하나). 판정은 서버 knn_head.py + measure_h24.py.
  python supcon.py --base answerdotai/ModernBERT-base --rows rows.parquet --train_csv train.csv --out out/r203 --deadline <epoch s>"""
import argparse, hashlib, json, math, time
from pathlib import Path
import numpy as np, pandas as pd

LABELS = ['gpt-5.5', 'gpt-5.6-luna', 'gpt-5.6-sol', 'gpt-5.6-terra', 'gpt-6-astra', 'gemini-3.1-pro-preview', 'gemini-3.6-flash',
          'gemini-3.7-flash', 'gemini-3.8-flash', 'claude-fable-5', 'claude-opus-4-6', 'claude-opus-4-8', 'claude-opus-5',
          'claude-sonnet-5', 'qwen3.8-max', 'glm-5.3', 'glm-5.3-flash', 'kimi-k3']
FAMS = ('gpt', 'claude', 'glm')
CLASSES = [l for f in FAMS for l in LABELS if l.startswith(f)]
FAM_OF = np.array([FAMS.index(next(f for f in FAMS if c.startswith(f))) for c in CLASSES])
T0 = time.time()
log = lambda *a: print(f'[sc {time.time() - T0:7.1f}s]', *a, flush=True)


def b0_fold(tr):
    P = np.array(sorted(tr.prompt_id.unique())); np.random.RandomState(0).shuffle(P)
    return tr.prompt_id.map({p: i % 5 for i, p in enumerate(P)}).values.astype(int)


def knn_scores(E, y12, cand_mask_fn, k=15, tk=0.1, alpha=0.5):
    """행마다 무리마다 이웃(cand_mask_fn(i) ∧ 그 무리 정답) top-k 코사인 가중 표 → 12열 log 확률."""
    S = E @ E.T; out = np.zeros((len(E), 12), np.float32)
    for i in range(len(E)):
        cm = cand_mask_fn(i)
        for f in range(3):
            cols = np.flatnonzero(FAM_OF == f); m = cm & np.isin(y12, cols)
            idx = np.flatnonzero(m)
            if len(idx) == 0: out[i, cols] = -np.log(len(cols)); continue
            s = S[i, idx]; top = idx[np.argsort(-s)[:k]]; w = np.exp(S[i, top] / tk); w = w / w.max()
            sc = np.full(len(cols), alpha)
            for j, ww in zip(top, w): sc[np.flatnonzero(cols == y12[j])[0]] += ww
            out[i, cols] = np.log(sc / sc.sum())
    return out


def within_ba(lg, y12):
    r = {}
    for f, fam in enumerate(FAMS):
        cols = np.flatnonzero(FAM_OF == f); m = np.isin(y12, cols)
        if m.sum() == 0: continue
        p = cols[lg[m][:, cols].argmax(1)]; yy = y12[m]
        r[fam] = round(float(np.mean([(p[yy == c] == c).mean() for c in cols if (yy == c).any()])), 4)
    r['mean'] = round(float(np.mean([r[f] for f in FAMS if f in r])), 4); return r


def supcon(z, lab, tau):
    import torch
    sim = z @ z.T / tau; n = len(z); eye = torch.eye(n, dtype=torch.bool, device=z.device)
    sim = sim.masked_fill(eye, -1e4); pos = (lab[:, None] == lab[None, :]) & ~eye
    lp = sim - torch.logsumexp(sim, 1, keepdim=True); has = pos.any(1)
    return -((lp * pos).sum(1)[has] / pos.sum(1)[has]).mean()


def main():
    import torch, torch.nn.functional as Fn
    ap = argparse.ArgumentParser()
    ap.add_argument('--base', required=True); ap.add_argument('--rows', required=True); ap.add_argument('--train_csv', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--maxlen', type=int, default=320); ap.add_argument('--emb_maxlen', type=int, default=640); ap.add_argument('--groups', type=int, default=6)
    ap.add_argument('--lr', type=float, default=3e-5); ap.add_argument('--epochs', type=float, default=1.0); ap.add_argument('--tau', type=float, default=0.07)
    ap.add_argument('--lam', type=float, default=0.5); ap.add_argument('--crop_p', type=float, default=0.5); ap.add_argument('--deadline', type=float, default=0)
    ap.add_argument('--max_steps', type=int, default=0); ap.add_argument('--dev_frac', type=float, default=0.03); ap.add_argument('--dev_n', type=int, default=1200)
    ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    rng = np.random.RandomState(a.seed); torch.manual_seed(a.seed); dev = torch.device('cuda:0')
    from transformers import AutoTokenizer, AutoModel
    tok = AutoTokenizer.from_pretrained(a.base)
    ad = pd.read_parquet(a.rows, columns=['text', 'model', 'prompt_group']); ad = ad[ad.model.isin(CLASSES)].reset_index(drop=True)
    g = ad.prompt_group.astype(str).map(lambda s: int(hashlib.md5(s.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF); isdev = (g < a.dev_frac).values
    d_dev = ad[isdev].sample(n=min(a.dev_n, int(isdev.sum())), random_state=0).reset_index(drop=True); d_tr = ad[~isdev].reset_index(drop=True)
    cmap = {c: i for i, c in enumerate(CLASSES)}; ytr = d_tr.model.map(cmap).values; ydev = d_dev.model.map(cmap).values
    tr = pd.read_csv(a.train_csv); fold = b0_fold(tr); y12 = tr.model.map(cmap); infam = y12.notna().values; y12 = y12.fillna(-1).astype(int).values
    enc = lambda texts, L: tok(list(texts), add_special_tokens=True, truncation=True, max_length=L)['input_ids']
    ids_tr = enc(d_tr.text.fillna('').astype(str), a.maxlen)
    ids_off = enc(tr.text.fillna('').astype(str), a.emb_maxlen); ids_dev = enc(d_dev.text.fillna('').astype(str), a.emb_maxlen)
    pad = tok.pad_token_id; cls_id, sep_id = ids_tr[0][0], ids_tr[0][-1]
    log(f'adisak train {len(d_tr)} dev {len(d_dev)} groups {d_tr.prompt_group.nunique()} official {len(tr)} pad {pad} cls {cls_id} sep {sep_id}')
    model = AutoModel.from_pretrained(a.base, dtype=torch.float32).to(dev)
    model.gradient_checkpointing_enable()  # 첫 smoke OOM(8묶음 ≈ 96글 × 320, 14.3GB)

    def batch_tensor(seqs):
        L = max(len(s) for s in seqs); x = torch.full((len(seqs), L), pad, dtype=torch.long); m = torch.zeros((len(seqs), L), dtype=torch.long)
        for j, s in enumerate(seqs): x[j, :len(s)] = torch.tensor(s); m[j, :len(s)] = 1
        return x.to(dev), m.to(dev)

    def embed_ids(seqs, bs=32):
        model.eval(); outs = []; order = np.argsort([-len(s) for s in seqs]); E = np.zeros((len(seqs), model.config.hidden_size), np.float32)
        with torch.no_grad():
            for s in range(0, len(seqs), bs):
                rows = order[s:s + bs]; x, m = batch_tensor([seqs[i] for i in rows])
                with torch.autocast('cuda', dtype=torch.float16):
                    h = model(input_ids=x, attention_mask=m).last_hidden_state.float()
                e = (h * m[..., None]).sum(1) / m.sum(1, keepdim=True); E[rows] = Fn.normalize(e, dim=-1).cpu().numpy()
        model.train(); return E

    def do_eval(tag, step):
        te = time.time(); Eo = embed_ids(ids_off); Ed = embed_ids(ids_dev)
        lo = knn_scores(Eo, y12, lambda i: (fold != fold[i]))
        ld = knn_scores(Ed, ydev, lambda i: np.arange(len(Ed)) != i)
        rec = dict(tag=tag, step=step, official=within_ba(lo[infam], y12[infam]), dev=within_ba(ld, ydev), sec=round(time.time() - te, 1))
        log('eval', json.dumps(rec)); curve.append(rec); (out / 'curve.json').write_text(json.dumps(curve, indent=1)); return Eo, Ed

    curve = []
    Eo0, _ = do_eval('pre', 0); np.save(out / 'emb_train_pre.npy', Eo0.astype(np.float16))
    groups = [np.array(ix) for ix in d_tr.groupby('prompt_group').indices.values() if len(ix) >= 2]
    nb = int(len(groups) * a.epochs) // a.groups; total = nb if not a.max_steps else min(nb, a.max_steps)
    order = np.concatenate([rng.permutation(len(groups)) for _ in range(math.ceil(a.epochs))])
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, betas=(0.9, 0.98), eps=1e-6, weight_decay=0.01); scaler = torch.amp.GradScaler('cuda')
    st = dict(total=total, planned=total, stopped_early=False); warm = lambda: max(1, int(0.05 * st['total']))
    lr_at = lambda s: a.lr * (s / warm() if s < warm() else max(0.0, (st['total'] - s) / max(1, st['total'] - warm())))
    evals = lambda: sorted({max(1, int(st['total'] * q)) for q in (0.25, 0.5, 0.75, 1.0)})
    t_run = time.time(); losses = []; step = 0; fitted = False
    yfam = FAM_OF[ytr]
    while step < st['total']:
        rows = np.concatenate([groups[order[step * a.groups + j]] for j in range(a.groups)])
        seqs = []
        for i in rows:
            s = ids_tr[i]
            if rng.rand() < a.crop_p and len(s) > 66:
                body = s[1:-1]; L = rng.randint(64, len(body) + 1); o = rng.randint(0, len(body) - L + 1); s = [cls_id] + body[o:o + L] + [sep_id]
            seqs.append(s)
        for gq in opt.param_groups: gq['lr'] = lr_at(step)
        x, m = batch_tensor(seqs)
        with torch.autocast('cuda', dtype=torch.float16):
            h = model(input_ids=x, attention_mask=m).last_hidden_state
        h = h.float(); z = Fn.normalize((h * m[..., None]).sum(1) / m.sum(1, keepdim=True), dim=-1)
        lab = torch.as_tensor(ytr[rows], device=dev); fl = torch.as_tensor(yfam[rows], device=dev)
        loss = supcon(z, lab, a.tau) + a.lam * supcon(z, fl, a.tau)
        scaler.scale(loss).backward(); scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True); losses.append(float(loss)); step += 1
        if step % 25 == 0 or step <= 3:
            log(f'step {step}/{st["total"]} loss {np.mean(losses[-25:]):.4f} n {len(rows)} lr {lr_at(step):.2e} {(time.time() - t_run) / step:.3f}s/step mem {torch.cuda.max_memory_allocated() / 2**30:.2f}GB')
        if a.deadline and not fitted and step >= 30:
            sps = (time.time() - t_run) / step; fit = step + int((a.deadline - time.time() - 420) / sps * 0.95); fitted = True; st['sps'] = round(sps, 4)
            if fit < st['total']: log(f'time-fit: {sps:.3f}s/step, total {st["total"]} → {fit}'); st['total'] = fit
            else: log(f'time-fit: {sps:.3f}s/step, planned {st["total"]} fits (est {st["total"] * sps / 60:.0f} min)')
        if step in evals(): do_eval('train', step)
        if a.deadline and time.time() > a.deadline: log('deadline stop', step); st['stopped_early'] = True; break
    if curve[-1]['step'] != step: do_eval('train', step)
    Eo = embed_ids(ids_off); Ed = embed_ids(ids_dev)
    np.save(out / 'emb_train.npy', Eo.astype(np.float16)); np.save(out / 'emb_dev.npy', Ed.astype(np.float16)); np.save(out / 'y_dev.npy', ydev)
    (out / 'meta.json').write_text(json.dumps(dict(args=vars(a), classes=CLASSES, state=dict(st, step=step), train_minutes=round((time.time() - t_run) / 60, 1)), indent=1, default=str))
    log('done', step)


if __name__ == '__main__':
    main()
