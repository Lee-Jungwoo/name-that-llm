"""v21-H24 카드 R2-04(VM): ImBD 꼴 Style Preference Optimization — Qwen3-4B-Base(fp16) + LoRA r 8(q · k · v · o)에
같은 prompt 쌍(3.8 = 고름, 3.7 = 버림) DPO형 손실 -log σ(β(Δ_38 − Δ_37)), Δ_y = 글 토큰 평균(log π_θ − log π_ref), π_ref = 어댑터 끈 같은 모델.
β 10(토큰 평균 Δ라 합 β 0.1 × 평균 약 100토큰 꼴). AdamW lr 1e-4, warmup 5 % · 선형 감소, fp16 autocast + GradScaler, grad ckpt, 시간 맞춤(deadline).
점검(25 · 50 · 75 · 100 %): dev 쌍 정답률(Δ_38 > Δ_37) · 평균 여유.
읽기: train 2,699행 특징 6열 [Δ, logp_pol, logp_ref, CPC_pol, CPC_ref, log 토큰 수] — CPC = Fast-DetectGPT 해석식 Σ(log p_t − μ_t)/√Σσ²_t / √T가 아니라 원식(합/√분산합).
출력 train_feats.npz(ids · feats · ok · classes = 3.7 · 3.8) → 서버 judge_r204.py."""
import argparse, json, math, time
from pathlib import Path
import numpy as np, pandas as pd, torch, torch.nn.functional as Fn

T0 = time.time()
log = lambda *a: print(f'[spo {time.time() - T0:7.1f}s]', *a, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--base', required=True); ap.add_argument('--pairs', required=True); ap.add_argument('--train_csv', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--n_pairs', type=int, default=1500); ap.add_argument('--beta', type=float, default=10.0); ap.add_argument('--lr', type=float, default=1e-4)
    ap.add_argument('--r', type=int, default=8); ap.add_argument('--maxlen', type=int, default=256); ap.add_argument('--deadline', type=float, default=0)
    ap.add_argument('--max_steps', type=int, default=0); ap.add_argument('--score_n', type=int, default=0); ap.add_argument('--dev_n', type=int, default=120)
    ap.add_argument('--seed', type=int, default=0); ap.add_argument('--rows_mask', default='')
    a = ap.parse_args(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True); torch.manual_seed(a.seed); dev = torch.device('cuda:0')
    from transformers import AutoTokenizer, AutoModelForCausalLM
    from peft import LoraConfig, get_peft_model
    tok = AutoTokenizer.from_pretrained(a.base)
    P = pd.read_parquet(a.pairs); Ptr = P[~P.dev].iloc[:a.n_pairs].reset_index(drop=True); Pdv = P[P.dev].iloc[:a.dev_n].reset_index(drop=True)
    tr = pd.read_csv(a.train_csv)
    bos = tok.bos_token_id if tok.bos_token_id is not None else tok.eos_token_id
    enc = lambda texts: [[bos] + t[:a.maxlen - 1] for t in tok(list(texts), add_special_tokens=False)['input_ids']]
    tr37, tr38 = enc(Ptr.text_37), enc(Ptr.text_38); dv37, dv38 = enc(Pdv.text_37), enc(Pdv.text_38)
    sel = np.flatnonzero(np.load(a.rows_mask)) if a.rows_mask else np.arange(len(tr))
    if a.score_n: sel = sel[:a.score_n]
    off = enc(tr.text.fillna('').astype(str).values[sel])
    log(f'pairs train {len(Ptr)} dev {len(Pdv)} official {len(off)} bos {bos}')
    model = AutoModelForCausalLM.from_pretrained(a.base, dtype=torch.float16).to(dev)
    model.gradient_checkpointing_enable(); model.enable_input_require_grads(); model.config.use_cache = False
    model = get_peft_model(model, LoraConfig(r=a.r, lora_alpha=2 * a.r, lora_dropout=0.0, target_modules=['q_proj', 'k_proj', 'v_proj', 'o_proj'], task_type='CAUSAL_LM'))
    for n, p_ in model.named_parameters():
        if p_.requires_grad: p_.data = p_.data.float()
    pad = tok.pad_token_id if tok.pad_token_id is not None else 0

    def pack(seqs):
        L = max(len(s) for s in seqs); x = torch.full((len(seqs), L), pad, dtype=torch.long); m = torch.zeros((len(seqs), L), dtype=torch.long)
        for j, s in enumerate(seqs): x[j, :len(s)] = torch.tensor(s); m[j, :len(s)] = 1
        return x.to(dev), m.to(dev)

    def seq_stats(x, m, cpc=False):
        with torch.autocast('cuda', dtype=torch.float16):
            lg = model(input_ids=x, attention_mask=m).logits[:, :-1]
        tgt = x[:, 1:]; mk = m[:, 1:].float(); res = []
        lp_all = Fn.log_softmax(lg.float(), -1); lp = lp_all.gather(-1, tgt[..., None])[..., 0]
        mean_lp = (lp * mk).sum(1) / mk.sum(1)
        if not cpc: return mean_lp
        pr = lp_all.exp(); mu = (pr * lp_all).sum(-1); m2 = (pr * lp_all.square_()).sum(-1); var = m2 - mu ** 2; del pr
        lp_all = None
        c = ((lp - mu) * mk).sum(1) / torch.sqrt((var * mk).sum(1).clamp_min(1e-6))
        return mean_lp, c

    def delta(seqs, grad):
        x, m = pack(seqs)
        with torch.no_grad(), model.disable_adapter():
            ref = seq_stats(x, m)
        if grad: pol = seq_stats(x, m)
        else:
            with torch.no_grad(): pol = seq_stats(x, m)
        return pol - ref

    def dev_eval(step):
        model.eval(); acc, mg = [], []
        for i in range(len(dv37)):
            d = delta([dv37[i], dv38[i]], False); acc.append(float(d[1] > d[0])); mg.append(float(d[1] - d[0]))
        model.train(); rec = dict(step=step, total=st['total'], dev_pair_acc=round(float(np.mean(acc)), 4), dev_margin=round(float(np.mean(mg)), 5))
        log('eval', json.dumps(rec)); curve.append(rec); (out / 'curve.json').write_text(json.dumps(curve, indent=1))

    opt = torch.optim.AdamW([p_ for p_ in model.parameters() if p_.requires_grad], lr=a.lr, weight_decay=0.0); scaler = torch.amp.GradScaler('cuda')
    total = len(tr37) if not a.max_steps else min(len(tr37), a.max_steps); st = dict(total=total, planned=total, stopped_early=False); curve = []
    warm = lambda: max(1, int(0.05 * st['total'])); lr_at = lambda s: a.lr * (s / warm() if s < warm() else max(0.0, (st['total'] - s) / max(1, st['total'] - warm())))
    evals = lambda: sorted({max(1, int(st['total'] * q)) for q in (0.25, 0.5, 0.75, 1.0)})
    model.train(); t_run = time.time(); losses = []; accs = []; fitted = False; step = 0
    dev_eval(0)
    while step < st['total']:
        for g in opt.param_groups: g['lr'] = lr_at(step)
        d = delta([tr37[step], tr38[step]], True)
        loss = -Fn.logsigmoid(a.beta * (d[1] - d[0]))
        if not torch.isfinite(loss): raise RuntimeError(f'non-finite loss at step {step}')
        scaler.scale(loss).backward(); scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_([p_ for p_ in model.parameters() if p_.requires_grad], 1.0)
        scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True); losses.append(float(loss)); accs.append(float(d[1] > d[0])); step += 1
        if step % 25 == 0 or step <= 3:
            log(f'step {step}/{st["total"]} loss {np.mean(losses[-50:]):.4f} acc50 {np.mean(accs[-50:]):.3f} {(time.time() - t_run) / step:.3f}s/step mem {torch.cuda.max_memory_allocated() / 2**30:.2f}GB')
        if a.deadline and not fitted and step >= 20:
            sps = (time.time() - t_run) / step; fit = step + int((a.deadline - time.time() - 150) / sps * 0.95); fitted = True; st['sps'] = round(sps, 4)
            if fit < st['total']: log(f'time-fit: {sps:.3f}s/step, total {st["total"]} → {fit}'); st['total'] = fit
            else: log(f'time-fit: {sps:.3f}s/step, planned fits')
        if step in evals(): dev_eval(step)
        if a.deadline and time.time() > a.deadline: log('deadline stop', step); st['stopped_early'] = True; break
    if curve[-1]['step'] != step: dev_eval(step)
    model.save_pretrained(str(out / 'lora'))
    # ---- 읽기: train 행 특징 ----
    model.eval(); F = np.zeros((len(off), 6), np.float32); order = np.argsort([-len(s) for s in off]); bs = 4; ts = time.time()
    with torch.no_grad():
        for s in range(0, len(off), bs):
            rows = order[s:s + bs]; x, m = pack([off[i] for i in rows])
            with model.disable_adapter():
                lr_, cr = seq_stats(x, m, cpc=True)
            lp_, cp = seq_stats(x, m, cpc=True)
            F[rows] = torch.stack([lp_ - lr_, lp_, lr_, cp, cr, torch.log(m.sum(1).float())], 1).cpu().numpy()
            if s == 0: log(f'score first batch {time.time() - ts:.1f}s')
    Fa = np.zeros((len(tr), 6), np.float32); ok = np.zeros(len(tr), bool); Fa[sel] = np.nan_to_num(F); ok[sel] = np.isfinite(F).all(1)
    ids = tr.id.astype(str).values.astype('U')   # judge_h20은 allow_pickle=False
    np.savez_compressed(out / 'train_feats.npz', ids=ids, feats=Fa, ok=ok, classes=np.array(['gemini-3.7-flash', 'gemini-3.8-flash']))
    (out / 'meta.json').write_text(json.dumps(dict(args=vars(a), state=dict(st, step=step), train_minutes=round((t_run and (time.time() - t_run)) / 60, 1), score_sec=round(time.time() - ts, 1)), indent=1, default=str))
    log('scored', len(off), 'ok', int(ok.sum()))


if __name__ == '__main__':
    main()
