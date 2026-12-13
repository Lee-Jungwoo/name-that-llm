"""v21-H85 PC trainer: Gemma-2-9B (official base, not a family in A) 18-way LoRA reader, honest 5-fold OOF on the B0 prompt folds (design.md §3).
Code base = v21-H77 h77_train.py (own LoRA class, masked mean pool, fp32 head, bf16 autocast, grad checkpointing); changes:
  body Gemma-2-9B first --keep (26 of 42) layers, nf4 double quant, eager attention (Gemma-2 softcapping), BOS added, final RMSNorm scale zeroed
  (= plain RMS norm; the shard holding model.norm.weight is not downloaded and that scale belongs to layer 42 anyway); head Linear(hidden, 18).
  Schedules: warmup 5 % then LINEAR decay to 0 (H77 lesson), bs 4.
Stage 1 (shared, honest for every fold: Open Pool sample only, no train.csv row): h85_s1.parquet 'train' rows in stored (label-interleaved) order,
  time-fit after 20 steps: steps = min(1 epoch, fit in --total_min minus the Stage-2/scoring estimate). Checks at 12.5/25/50/75/100 %:
  BA18 on a fixed 900-row train.csv monitor set (50/label, seed 85; honest since Stage 1 never sees train.csv) + pool dev 900 BA18.
  R1' exit: at the 50 % check, if BA(50 %) < BA(12.5 %) + 0.04 -> Stage 1 ends there (Stage 2 still runs).
  End: s1_lora_head.pt + s1_train_logits.npz (Stage-1 reader on all 2,699 train rows = honest reference line).
Stage 2 (per B0 fold k, resumable fold by fold): start from Stage-1 weights, new AdamW, train rows fold != k for --e2 epochs (perm seed 85 + k),
  checks at 50 / 100 % (val BA18 of fold k), score fold k -> fold{k}.npz + fold{k}_lora_head.pt. When all 5 exist -> h85_oof.npz.
End marker: '== H85 TRAIN DONE' / '== H85 TRAIN FAIL'. Dry-run (R80): --no_quant --device cpu --s1_steps N --limit_rows N with a tiny random Gemma-2.
"""
import argparse, json, math, os, sys, time, traceback
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

ap = argparse.ArgumentParser()
ap.add_argument('--base', required=True); ap.add_argument('--s1', required=True); ap.add_argument('--train_csv', required=True)
ap.add_argument('--fold_npz', required=True); ap.add_argument('--out', required=True)
ap.add_argument('--keep', type=int, default=26); ap.add_argument('--max_len', type=int, default=512); ap.add_argument('--bs', type=int, default=4)
ap.add_argument('--score_bs', type=int, default=16); ap.add_argument('--r', type=int, default=16); ap.add_argument('--alpha', type=float, default=32)
ap.add_argument('--lr1', type=float, default=1e-4); ap.add_argument('--head_lr1', type=float, default=5e-4)
ap.add_argument('--lr2', type=float, default=5e-5); ap.add_argument('--head_lr2', type=float, default=2.5e-4); ap.add_argument('--e2', type=float, default=2.0)
ap.add_argument('--total_min', type=float, default=540); ap.add_argument('--s1_steps', type=int, default=0); ap.add_argument('--s1_min_steps', type=int, default=1500)
ap.add_argument('--no_quant', action='store_true'); ap.add_argument('--device', default='cuda'); ap.add_argument('--limit_rows', type=int, default=0)
ap.add_argument('--seed', type=int, default=85)
A = ap.parse_args()
OUT = Path(A.out); OUT.mkdir(parents=True, exist_ok=True)
LABELS = ['gpt-5.5', 'gpt-5.6-luna', 'gpt-5.6-sol', 'gpt-5.6-terra', 'gpt-6-astra', 'gemini-3.1-pro-preview', 'gemini-3.6-flash', 'gemini-3.7-flash',
          'gemini-3.8-flash', 'claude-fable-5', 'claude-opus-4-6', 'claude-opus-4-8', 'claude-opus-5', 'claude-sonnet-5', 'qwen3.8-max', 'glm-5.3',
          'glm-5.3-flash', 'kimi-k3']   # = tools/eval/ntl_eval.LABELS (asserted against the B0 npz labels below)


def log(*a):
    print(time.strftime('%H:%M:%S'), *a, flush=True)


def _hook(tp, val, tb):
    traceback.print_exception(tp, val, tb); print(f'== H85 TRAIN FAIL {tp.__name__}: {val}', flush=True); sys.exit(1)


sys.excepthook = _hook
np.random.seed(A.seed); torch.manual_seed(A.seed)
dev = torch.device(A.device)
from transformers import AutoConfig, AutoModel, AutoTokenizer  # noqa: E402


class LoRA(nn.Module):
    def __init__(self, base, r, alpha, d_in, d_out):
        super().__init__(); self.base = base; self.s = alpha / r; self.drop = nn.Dropout(0.05)
        self.A = nn.Parameter(torch.empty(r, d_in, device=dev, dtype=torch.float32)); nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
        self.B = nn.Parameter(torch.zeros(d_out, r, device=dev, dtype=torch.float32))

    def forward(self, x):
        y = self.base(x)
        return y + ((self.drop(x).float() @ self.A.t()) @ self.B.t() * self.s).to(y.dtype)


class Reader(nn.Module):
    def __init__(self, body, hidden):
        super().__init__(); self.body = body; self.head = nn.Linear(hidden, 18).to(dev).float()

    def forward(self, ids, am):
        h = self.body(input_ids=ids, attention_mask=am).last_hidden_state
        m = am.unsqueeze(-1).to(h.dtype); p = (h * m).sum(1) / m.sum(1).clamp(min=1)
        return self.head(p.float())


def load():
    cfg = AutoConfig.from_pretrained(A.base); n_full = cfg.num_hidden_layers; cfg.num_hidden_layers = min(A.keep, n_full)
    if hasattr(cfg, 'layer_types') and cfg.layer_types is not None:
        cfg.layer_types = list(cfg.layer_types)[:cfg.num_hidden_layers]
    kw = dict(config=cfg, attn_implementation='eager')
    if A.no_quant:
        body = AutoModel.from_pretrained(A.base, dtype=torch.float32, **kw).to(dev)
    else:
        from transformers import BitsAndBytesConfig
        q = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4', bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16)
        body = AutoModel.from_pretrained(A.base, quantization_config=q, device_map={'': 0}, dtype=torch.bfloat16, **kw)
    with torch.no_grad():
        body.norm.weight.zero_()          # Gemma RMSNorm uses (1 + w): zero -> plain RMS norm (design §3)
    for p in body.parameters():
        p.requires_grad_(False)
    n_lora = 0
    for layer in body.layers:
        at = layer.self_attn
        for nm in ('q_proj', 'k_proj', 'v_proj', 'o_proj'):
            lin = getattr(at, nm); setattr(at, nm, LoRA(lin, A.r, A.alpha, lin.in_features, lin.out_features)); n_lora += 1
    body.config.use_cache = False
    body.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    m = Reader(body, cfg.hidden_size)
    ntr = sum(p.numel() for p in m.parameters() if p.requires_grad)
    log(f'model {type(body).__name__} layers {cfg.num_hidden_layers}/{n_full} hidden {cfg.hidden_size} lora modules {n_lora} trainable {ntr:,} '
        f'quant {not A.no_quant} attn {body.config._attn_implementation} norm|w| {body.norm.weight.abs().sum().item():.1f}')
    return m


tok = AutoTokenizer.from_pretrained(A.base)
if tok.pad_token_id is None:
    tok.pad_token = tok.eos_token
tok.padding_side = 'right'


def enc(texts):
    b = tok(list(texts), truncation=True, max_length=A.max_len, padding=True, return_tensors='pt', add_special_tokens=True)
    return b['input_ids'].to(dev), b['attention_mask'].to(dev)


def amp():
    return torch.autocast('cuda', dtype=torch.bfloat16) if dev.type == 'cuda' else torch.autocast('cpu', enabled=False)


@torch.no_grad()
def score(m, texts):
    m.eval(); out = np.zeros((len(texts), 18), np.float32)
    order = np.argsort([len(t) for t in texts])
    for i in range(0, len(texts), A.score_bs):
        ix = order[i:i + A.score_bs]; ids, am = enc([texts[j] for j in ix])
        with amp():
            out[ix] = m(ids, am).float().cpu().numpy()
    m.train(); return out


def ba(y, logits):
    p = logits.argmax(1); cs = [c for c in range(18) if (y == c).any()]
    return float(np.mean([np.mean(p[y == c] == c) for c in cs]))


def trainable(m):
    return {n: p for n, p in m.named_parameters() if p.requires_grad}


def save_w(m, fn):
    torch.save({n: p.detach().cpu() for n, p in trainable(m).items()}, fn)


def load_w(m, fn):
    sd = torch.load(fn, map_location='cpu'); tn = trainable(m)
    assert set(sd) == set(tn), 'weight names differ'
    with torch.no_grad():
        for n, p in tn.items():
            p.copy_(sd[n].to(p.device, p.dtype))


def make_opt(m, lr, head_lr):
    return torch.optim.AdamW([{'params': [p for n, p in trainable(m).items() if not n.startswith('head')], 'lr': lr},
                              {'params': m.head.parameters(), 'lr': head_lr}], weight_decay=0.01)


def step_fn(m, opt, base_lr, step, total, warm, texts, yy):
    f = (step + 1) / warm if step < warm else max(0.0, (total - step) / max(1, total - warm))     # warmup then linear to 0
    for g, b in zip(opt.param_groups, base_lr):
        g['lr'] = b * f
    ids, am = enc(texts); yt = torch.tensor(yy, device=dev)
    with amp():
        lo = m(ids, am)
    loss = F.cross_entropy(lo.float(), yt, label_smoothing=0.05)
    if not torch.isfinite(loss):
        raise RuntimeError(f'non-finite loss at step {step}')
    loss.backward(); torch.nn.utils.clip_grad_norm_(list(trainable(m).values()), 1.0)
    opt.step(); opt.zero_grad(set_to_none=True)
    return loss.item()


def main():
    T0 = time.time()
    S = pd.read_parquet(A.s1); s1 = S[S.split == 'train'].reset_index(drop=True); s1d = S[S.split == 'dev'].reset_index(drop=True)
    TR = pd.read_csv(A.train_csv); ids = TR.id.astype(str).values
    z = np.load(A.fold_npz, allow_pickle=False); assert list(z['labels']) == LABELS and (z['ids'] == ids).all(), 'fold npz order'
    fold = z['fold'].astype(int); y = np.array([LABELS.index(l) for l in TR.model.values]); assert (y == z['y']).all()
    rs = np.random.RandomState(A.seed); mon = np.sort(np.concatenate([rs.permutation(np.flatnonzero(y == c))[:50] for c in range(18)]))
    if A.limit_rows:   # dry-run only
        s1 = s1.iloc[:A.limit_rows].reset_index(drop=True); s1d = s1d.iloc[:A.limit_rows // 4].reset_index(drop=True); mon = mon[::25]
    texts = TR.text.tolist()
    log(f'rows stage1 {len(s1)} pool dev {len(s1d)} train.csv {len(TR)} monitor {len(mon)} folds {np.bincount(fold).tolist()}')
    m = load()
    w0 = OUT / 'init_w.pt'
    if not w0.exists():
        save_w(m, w0)
    else:
        load_w(m, w0)      # resume: same random init as the first launch
    sps = None
    # ---------------- Stage 1 ----------------
    if (OUT / 's1_lora_head.pt').exists() and (OUT / 's1_train_logits.npz').exists():
        load_w(m, OUT / 's1_lora_head.pt'); log('stage1: resume from s1_lora_head.pt (stage 1 already done)')
        sps = json.loads((OUT / 'stage1.json').read_text()).get('sps')
    else:
        opt = make_opt(m, A.lr1, A.head_lr1); base_lr = [g['lr'] for g in opt.param_groups]
        ep = len(s1) // A.bs; total = A.s1_steps or ep; warm = max(1, total // 20); fitted = bool(A.s1_steps)
        checks = sorted({max(1, round(total * f)) for f in (0.125, 0.25, 0.5, 0.75, 1.0)}); curve = []; t1 = time.time(); step = 0; rl = 0.0
        while step < total:
            ix = np.arange(step * A.bs, step * A.bs + A.bs) % len(s1)
            rl += step_fn(m, opt, base_lr, step, total, warm, s1.text.values[ix], s1.y.values[ix]); step += 1
            if step == 20:
                sps = (time.time() - t1) / 20
                if not fitted:
                    n2 = 5 * math.ceil(len(TR) * 0.8 * A.e2 / A.bs)                      # stage-2 train steps (all folds)
                    sc_rows = 5 * len(mon) + 2 * 900 + len(TR) + len(TR) + 5 * 2 * 540   # stage-1 checks + final scores + stage-2 checks/val
                    est2 = n2 * sps + sc_rows * sps / A.bs * 0.45 + 5 * 60                # scoring ~0.45 of a train step per batch (H77 estimate)
                    budget = A.total_min * 60 - (time.time() - T0) - est2 - 900          # 15-min margin
                    fit = int(20 + max(0, budget) / sps); total = max(min(ep, fit), min(ep, A.s1_min_steps)); warm = max(1, total // 20); fitted = True
                    checks = sorted({min(total, max(21, round(total * f))) for f in (0.125, 0.25, 0.5, 0.75, 1.0)})
                    log(f'time-fit: {sps:.3f} s/step, stage-2 est {est2 / 60:.0f} min, stage-1 budget {budget / 60:.0f} min, epoch {ep} -> total {total} '
                        f'({total / ep:.3f} epoch = {total * A.bs} rows), checks {checks}')
                if dev.type == 'cuda':
                    log(f'gpu peak {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB')
            if step % 100 == 0:
                log(f's1 step {step}/{total} loss {rl / 100:.4f}'); rl = 0.0
            if step in checks:
                sm = score(m, [texts[i] for i in mon]); sd = score(m, s1d.text.tolist())
                c = dict(step=step, frac=round(step / total, 3), mon_ba18=round(ba(y[mon], sm), 4), pool_dev_ba18=round(ba(s1d.y.values, sd), 4),
                         elapsed_min=round((time.time() - T0) / 60, 1))
                curve.append(c); log('CHECK S1', json.dumps(c)); (OUT / 'curve_s1.json').write_text(json.dumps(curve, indent=1))
                save_w(m, OUT / 's1_ckpt_w.pt')
                if c['frac'] == 0.5 and len(curve) >= 2 and c['mon_ba18'] < curve[0]['mon_ba18'] + 0.04:
                    log(f"R1' exit: BA50 {c['mon_ba18']} < BA12.5 {curve[0]['mon_ba18']} + 0.04 -> stage 1 ends at step {step}"); break
        log(f'stage1 done {step} steps in {(time.time() - t1) / 60:.1f} min')
        st = score(m, texts)
        np.savez(OUT / 's1_train_logits.npz', ids=ids.astype('U'), logits=st, y=y, fold=fold, labels=np.array(LABELS))
        save_w(m, OUT / 's1_lora_head.pt')
        (OUT / 'stage1.json').write_text(json.dumps(dict(steps=step, rows=step * A.bs, sps=sps, all_train_ba18=round(ba(y, st), 4), curve=curve)))
        log('S1SCORED', json.dumps(dict(steps=step, all_train_ba18=round(ba(y, st), 4), mon_last=curve[-1]['mon_ba18'] if curve else None)))
        (OUT / 's1_ckpt_w.pt').unlink(missing_ok=True); del opt
    # ---------------- Stage 2: folds ----------------
    for k in range(5):
        fk = OUT / f'fold{k}.npz'
        if fk.exists():
            log(f'fold {k}: exists, skip'); continue
        tk = time.time(); load_w(m, OUT / 's1_lora_head.pt')
        trr = np.flatnonzero(fold != k); va = np.flatnonzero(fold == k)
        if A.limit_rows:
            trr = trr[:A.limit_rows]
        opt = make_opt(m, A.lr2, A.head_lr2); base_lr = [g['lr'] for g in opt.param_groups]
        per = np.concatenate([np.random.RandomState(A.seed + k + 100 * e).permutation(trr) for e in range(int(math.ceil(A.e2)))])
        total = int(math.ceil(len(trr) * A.e2 / A.bs)); warm = max(1, total // 20); mid = max(1, total // 2); rl = 0.0; vc = []
        for step in range(total):
            ix = per[step * A.bs:(step + 1) * A.bs]
            rl += step_fn(m, opt, base_lr, step, total, warm, [texts[i] for i in ix], y[ix])
            if (step + 1) % 100 == 0:
                log(f'fold {k} step {step + 1}/{total} loss {rl / 100:.4f}'); rl = 0.0
            if step + 1 == mid:
                sv = score(m, [texts[i] for i in va]); vc.append(dict(step=step + 1, val_ba18=round(ba(y[va], sv), 4))); log('CHECK S2', k, json.dumps(vc[-1]))
        sv = score(m, [texts[i] for i in va]); vc.append(dict(step=total, val_ba18=round(ba(y[va], sv), 4)))
        np.savez(fk, ids=ids[va].astype('U'), rows=va, logits=sv, y=y[va], fold=k, curve=json.dumps(vc))
        save_w(m, OUT / f'fold{k}_lora_head.pt'); del opt
        log('CHECK S2', k, json.dumps(vc[-1]), f'fold {k} done {total} steps {(time.time() - tk) / 60:.1f} min, elapsed {(time.time() - T0) / 60:.1f} min')
    L = np.full((len(TR), 18), np.nan, np.float32); fb = []
    for k in range(5):
        zz = np.load(OUT / f'fold{k}.npz'); L[zz['rows']] = zz['logits']; fb.append(ba(y[zz['rows']], zz['logits']))
    assert not np.isnan(L).any()
    np.savez(OUT / 'h85_oof.npz', ids=ids.astype('U'), logits=L, y=y, fold=fold, labels=np.array(LABELS))
    meta = dict(oof_ba18=round(ba(y, L), 4), fold_ba18=[round(v, 4) for v in fb], minutes=round((time.time() - T0) / 60, 1), args=vars(A),
                gpu_peak_gib=round(torch.cuda.max_memory_allocated() / 2**30, 2) if dev.type == 'cuda' else None,
                torch=torch.__version__, transformers=__import__('transformers').__version__)
    (OUT / 'meta.json').write_text(json.dumps(meta, indent=1)); log('OOFDONE', json.dumps({k: meta[k] for k in ('oof_ba18', 'fold_ba18', 'minutes')}))
    print(f'== H85 TRAIN DONE {time.strftime("%c")}', flush=True)


if __name__ == '__main__':
    main()
