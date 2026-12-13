"""v21-H81 PC trainer = v21-H77 h77_train.py + four additions (H81 design.md 2; everything else byte-for-byte H77):
  --init <h77_lora_head.pt>  start LoRA A/B + head from saved weights (strict: every trainable name must be present, shapes equal)
  --perm_seed N              data order of this stage (H77 used seed 77; v2-A / v2-B use 78) — model seed (--seed) unchanged
  --lm <parquet> [--lm_init] score the lechmazur date-pure panel (R3f-05 second scale) after training (and before, with --lm_init)
  --tag H81a|H81b            end markers '== <tag> TRAIN DONE/FAIL', output file <tag>_scores.npz / <tag>_lora_head.pt
Original H77 docstring:
v21-H77 PC trainer: Gemini 3.7 vs 3.8 2-way reader (design.md 3). One stage, external text only (no train.csv row is trained on),
so its score on every train.csv row is honest (no folds needed for the reader itself).

Body: Qwen3-8B-Base (official base, already on the PC), first 24 of 36 layers (config.num_hidden_layers = 24, L24 readers),
  nf4 double-quant, compute bf16, sdpa; LoRA r 16 / alpha 32 / dropout 0.05 on q,k,v,o of all 24 layers (fp32 A/B, own code, no peft);
  masked mean pool of the last hidden state -> fp32 Linear(4096, 2). CE, label smoothing 0.05. AdamW (LoRA lr 1e-4, head 5e-4, wd 0.01),
  warmup 5 %, cosine to the time-fit step count. bf16 autocast, gradient checkpointing (non-reentrant). Max 320 tokens, batch 8, seed 77.
Time-fit: after 20 steps, total steps = min(1 epoch, steps that fit in --train_min minutes incl. 4 checks). Checks at 25/50/75/100 % of
  total steps: dev pair BA (h77 dev, 662 rows) and train.csv Gemini 3.7/3.8 rows (300) zero-shot pair BA (monitor only, never selects).
Final: score all train.csv rows + reference panel -> s = logit(3.8) - logit(3.7).
Outputs (--out): h77_scores.npz (train_ids, train_s, panel_ids, panel_s, panel_y), curve.json, meta.json, h77_lora_head.pt (final weights).
End marker: '== H77 TRAIN DONE' / '== H77 TRAIN FAIL'.
  --no_quant --device cpu --max_steps N --limit_rows N : CPU dry-run with a tiny random Qwen3 (R80), same code path otherwise.
"""
import argparse, json, math, os, random, sys, time, traceback
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

ap = argparse.ArgumentParser()
ap.add_argument('--base', required=True); ap.add_argument('--data', required=True); ap.add_argument('--panel', required=True)
ap.add_argument('--train_csv', required=True); ap.add_argument('--out', required=True)
ap.add_argument('--keep', type=int, default=24); ap.add_argument('--max_len', type=int, default=320); ap.add_argument('--bs', type=int, default=8)
ap.add_argument('--score_bs', type=int, default=16); ap.add_argument('--lr', type=float, default=1e-4); ap.add_argument('--head_lr', type=float, default=5e-4)
ap.add_argument('--r', type=int, default=16); ap.add_argument('--alpha', type=float, default=32); ap.add_argument('--train_min', type=float, default=60)
ap.add_argument('--no_quant', action='store_true'); ap.add_argument('--device', default='cuda'); ap.add_argument('--max_steps', type=int, default=0)
ap.add_argument('--limit_rows', type=int, default=0); ap.add_argument('--seed', type=int, default=77)
ap.add_argument('--init', default=''); ap.add_argument('--perm_seed', type=int, default=77); ap.add_argument('--lm', default='')
ap.add_argument('--lm_init', action='store_true'); ap.add_argument('--tag', default='H81a')
A = ap.parse_args()
OUT = Path(A.out); OUT.mkdir(parents=True, exist_ok=True)
G37, G38 = 'gemini-3.7-flash', 'gemini-3.8-flash'


def log(*a):
    print(time.strftime('%H:%M:%S'), *a, flush=True)


def _hook(tp, val, tb):
    traceback.print_exception(tp, val, tb); print(f'== {A.tag} TRAIN FAIL {tp.__name__}: {val}', flush=True); sys.exit(1)


sys.excepthook = _hook
random.seed(A.seed); np.random.seed(A.seed); torch.manual_seed(A.seed)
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
        super().__init__(); self.body = body; self.head = nn.Linear(hidden, 2).to(dev).float()

    def forward(self, ids, am):
        h = self.body(input_ids=ids, attention_mask=am).last_hidden_state
        m = am.unsqueeze(-1).to(h.dtype); p = (h * m).sum(1) / m.sum(1).clamp(min=1)
        return self.head(p.float())


def load():
    cfg = AutoConfig.from_pretrained(A.base); n_full = cfg.num_hidden_layers; cfg.num_hidden_layers = min(A.keep, n_full)
    kw = dict(config=cfg, attn_implementation='sdpa')
    if A.no_quant:
        body = AutoModel.from_pretrained(A.base, dtype=torch.float32, **kw).to(dev)
    else:
        from transformers import BitsAndBytesConfig
        q = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4', bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16)
        body = AutoModel.from_pretrained(A.base, quantization_config=q, device_map={'': 0}, dtype=torch.bfloat16, **kw)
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
    log(f'model layers {cfg.num_hidden_layers}/{n_full} hidden {cfg.hidden_size} lora modules {n_lora} trainable {ntr:,} quant {not A.no_quant}')
    return m


tok = AutoTokenizer.from_pretrained(A.base)
if tok.pad_token_id is None:
    tok.pad_token = tok.eos_token
tok.padding_side = 'right'


def enc(texts):
    b = tok(list(texts), truncation=True, max_length=A.max_len, padding=True, return_tensors='pt', add_special_tokens=False)
    return b['input_ids'].to(dev), b['attention_mask'].to(dev)


def amp():
    return torch.autocast('cuda', dtype=torch.bfloat16) if dev.type == 'cuda' else torch.autocast('cpu', enabled=False)


@torch.no_grad()
def score(m, texts):
    m.eval(); out = np.zeros(len(texts), np.float32)
    order = np.argsort([len(t) for t in texts])          # length-sorted for less padding; written back in place
    for i in range(0, len(texts), A.score_bs):
        ix = order[i:i + A.score_bs]; ids, am = enc([texts[j] for j in ix])
        with amp():
            lo = m(ids, am).float()
        out[ix] = (lo[:, 1] - lo[:, 0]).cpu().numpy()
    m.train(); return out


def pair_ba(s, y):
    p = (s > 0).astype(int); return float(np.mean([np.mean(p[y == c] == c) for c in (0, 1)]))


def story_ba(L, s):
    g = pd.DataFrame(dict(g=L.group.values, y=L.y.values, s=s)).groupby('g').agg(y=('y', 'first'), s=('s', 'mean'))
    return pair_ba(g.s.values, g.y.values)


def main():
    T0 = time.time()
    D = pd.read_parquet(A.data); tr = D[D.split == 'train'].reset_index(drop=True); dv = D[D.split == 'dev'].reset_index(drop=True)
    TR = pd.read_csv(A.train_csv); PN = pd.read_parquet(A.panel)
    if A.limit_rows:   # dry-run only: fewer training/dev rows; train.csv and panel stay whole (same id path as the PC run)
        tr = tr.sample(min(A.limit_rows, len(tr)), random_state=0).reset_index(drop=True); dv = dv.sample(min(A.limit_rows // 4, len(dv)), random_state=0).reset_index(drop=True)
    og = TR[TR.model.isin([G37, G38])]; og_t = og.text.tolist(); og_y = (og.model == G38).astype(int).values
    log(f'rows train {len(tr)} (y1 {int(tr.y.sum())}) dev {len(dv)} official pair {len(og)} train.csv {len(TR)} panel {len(PN)}')
    m = load()
    if A.init:
        sd = torch.load(A.init, map_location='cpu'); tn = {n: p for n, p in m.named_parameters() if p.requires_grad}
        miss = sorted(set(tn) - set(sd)); extra = sorted(set(sd) - set(tn))
        assert not miss and not extra, f'init names: missing {miss[:3]} extra {extra[:3]}'
        with torch.no_grad():
            for n, p in tn.items():
                assert tuple(sd[n].shape) == tuple(p.shape), f'init shape {n}'; p.copy_(sd[n].to(p.device, p.dtype))
        log(f'init from {A.init}: {len(tn)} tensors, head |w| {m.head.weight.abs().mean().item():.5f}')
    LM = pd.read_parquet(A.lm) if A.lm else None
    lm0 = score(m, LM.text.tolist()) if (LM is not None and A.lm_init) else None
    if lm0 is not None:
        log('LM0 (init weights) story pair BA', round(story_ba(LM, lm0), 4), 'chunk pair BA', round(pair_ba(lm0, LM.y.values), 4))
    opt = torch.optim.AdamW([{'params': [p for n, p in m.named_parameters() if p.requires_grad and not n.startswith('head')], 'lr': A.lr},
                             {'params': m.head.parameters(), 'lr': A.head_lr}], weight_decay=0.01)
    base_lr = [g['lr'] for g in opt.param_groups]
    perm = np.random.RandomState(A.perm_seed).permutation(len(tr)); ep_steps = len(tr) // A.bs
    total = A.max_steps or ep_steps; warm = max(1, total // 20); fitted = bool(A.max_steps)
    checks = sorted({max(1, round(total * f)) for f in (0.25, 0.5, 0.75, 1.0)}); curve = []
    t_train0 = time.time(); step = 0; run_loss = 0.0; t_chk = 0.0
    while step < total:
        ix = perm[(step * A.bs) % len(perm):(step * A.bs) % len(perm) + A.bs]
        ids, am = enc(tr.text.values[ix]); yy = torch.tensor(tr.y.values[ix], device=dev)
        f = (step + 1) / warm if step < warm else 0.5 * (1 + math.cos(math.pi * (step - warm) / max(1, total - warm)))
        for g, b in zip(opt.param_groups, base_lr):
            g['lr'] = b * f
        with amp():
            lo = m(ids, am)
        loss = F.cross_entropy(lo.float(), yy, label_smoothing=0.05)
        loss.backward(); torch.nn.utils.clip_grad_norm_([p for p in m.parameters() if p.requires_grad], 1.0)
        opt.step(); opt.zero_grad(set_to_none=True); step += 1; run_loss += loss.item()
        if step == 20 and not fitted:
            sps = (time.time() - t_train0) / 20; budget = A.train_min * 60 - (time.time() - T0)
            chk_cost = 4 * (len(dv) + len(og)) * sps / A.bs * 0.45          # scoring ~0.45 of a train step per row-batch (estimate)
            fit = int(20 + max(0, budget - chk_cost) / sps); total = min(ep_steps, fit); warm = max(1, total // 20); fitted = True
            checks = sorted({min(total, max(20, round(total * f))) for f in (0.25, 0.5, 0.75, 1.0)})
            log(f'time-fit: {sps:.3f} s/step, budget {budget / 60:.1f} min, epoch {ep_steps} steps -> total {total} ({total / ep_steps:.3f} epoch), checks {checks}')
            if dev.type == 'cuda':
                log(f'gpu peak {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB')
        if step % 50 == 0:
            log(f'step {step}/{total} loss {run_loss / 50:.4f}'); run_loss = 0.0
        if step in checks:
            tc = time.time(); sd = score(m, dv.text.tolist()); so = score(m, og_t); t_chk += time.time() - tc
            c = dict(step=step, frac=round(step / total, 3), dev_pair_ba=round(pair_ba(sd, dv.y.values), 4), official_pair_ba=round(pair_ba(so, og_y), 4),
                     elapsed_min=round((time.time() - T0) / 60, 1))
            curve.append(c); log('CHECK', json.dumps(c)); (OUT / 'curve.json').write_text(json.dumps(curve, indent=1))
    log(f'train done {step} steps in {(time.time() - t_train0) / 60:.1f} min (checks {t_chk / 60:.1f} min)')
    st = score(m, TR.text.tolist()); sp = score(m, PN.text.tolist())
    lm1 = score(m, LM.text.tolist()) if LM is not None else None
    ex = dict(lm_ids=LM.id.astype(str).values.astype('U'), lm_s1=lm1) if LM is not None else {}
    if lm0 is not None: ex['lm_s0'] = lm0
    np.savez(OUT / f'{A.tag}_scores.npz', train_ids=TR.id.astype(str).values.astype('U'), train_s=st, panel_ids=PN.id.astype(str).values.astype('U'), panel_s=sp, panel_y=PN.y.values, **ex)
    torch.save({n: p.detach().cpu() for n, p in m.named_parameters() if p.requires_grad}, OUT / f'{A.tag}_lora_head.pt')
    ogs = st[TR.model.isin([G37, G38]).values]
    meta = dict(steps=step, epoch_frac=round(step / ep_steps, 4), rows_train=len(tr), official_pair_ba=round(pair_ba(ogs, og_y), 4),
                panel_pair_ba=round(pair_ba(sp, PN.y.values), 4) if len(PN) else None, minutes=round((time.time() - T0) / 60, 1),
                gpu_peak_gib=round(torch.cuda.max_memory_allocated() / 2**30, 2) if dev.type == 'cuda' else None, args=vars(A),
                torch=torch.__version__, transformers=__import__('transformers').__version__,
                lm_story_pair_ba=(round(story_ba(LM, lm0), 4) if lm0 is not None else None, round(story_ba(LM, lm1), 4) if LM is not None else None))
    (OUT / 'meta.json').write_text(json.dumps(meta, indent=1))
    log('HSCORED', json.dumps({k: meta[k] for k in ('steps', 'epoch_frac', 'official_pair_ba', 'panel_pair_ba', 'lm_story_pair_ba', 'minutes')}))
    print(f'== {A.tag} TRAIN DONE {time.strftime("%c")}', flush=True)


if __name__ == '__main__':
    main()
