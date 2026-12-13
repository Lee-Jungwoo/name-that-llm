"""v21-H89 Colab T4 relay trainer: Llama-3.2-3B (official base, byte-identical unsloth mirror) 18-way NF4 LoRA reader, honest 5-fold OOF
on the B0 prompt folds, resumable in ~1h chunks (design.md §3-4). Code base = v21-H85 h85_train.py (same LoRA class, masked mean pool, fp32 head,
same data, same Stage-1 / Stage-2 recipe, same monitor rows); changes:
  body all 28 Llama layers, nf4 compute fp16 + fp16 autocast + GradScaler (T4: no bf16), sdpa attention, pool summed in fp32, seed 89;
  ledger.json + ckpt.pt (LoRA/head fp32 + AdamW moments bf16 + scaler + phase/step), written atomically every --ckpt_min minutes, at phase ends
  and at the chunk deadline (--deadline, epoch seconds) -> '== H89 CHUNK END' (more work left) / '== H89 TRAIN DONE' (all folds scored).
Phases: s1 (Stage 1, pool sample, time-fit once and fixed in the ledger) -> f0..f4 (Stage 2 per fold) -> done. Each phase resumes from ckpt.pt.
Outputs (in --out, all listed with sha256 in ledger['files']): s1_lora_head.pt, s1_train_logits.npz, stage1.json, fold{k}.npz, fold{k}_lora_head.pt.
The server assembles h89_oof.npz (assemble_h89.py). Dry-run: --no_quant --device cpu --s1_steps N --limit_rows N with a tiny random Llama.
"""
import argparse, hashlib, json, math, os, sys, time, traceback
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

ap = argparse.ArgumentParser()
ap.add_argument('--base', required=True); ap.add_argument('--s1', required=True); ap.add_argument('--train_csv', required=True)
ap.add_argument('--fold_npz', required=True); ap.add_argument('--out', required=True)
ap.add_argument('--deadline', type=float, required=True, help='epoch seconds: stop (ckpt + CHUNK END) before this')
ap.add_argument('--max_len', type=int, default=256); ap.add_argument('--bs', type=int, default=4)
ap.add_argument('--score_bs', type=int, default=16); ap.add_argument('--r', type=int, default=16); ap.add_argument('--alpha', type=float, default=32)
ap.add_argument('--lr1', type=float, default=1e-4); ap.add_argument('--head_lr1', type=float, default=5e-4)
ap.add_argument('--lr2', type=float, default=5e-5); ap.add_argument('--head_lr2', type=float, default=2.5e-4); ap.add_argument('--e2', type=float, default=2.0)
ap.add_argument('--job_min', type=float, default=420); ap.add_argument('--overhead_min', type=float, default=60)
ap.add_argument('--s1_steps', type=int, default=0); ap.add_argument('--s1_min_steps', type=int, default=1500)
ap.add_argument('--ckpt_min', type=float, default=8.0)
ap.add_argument('--no_quant', action='store_true'); ap.add_argument('--device', default='cuda'); ap.add_argument('--limit_rows', type=int, default=0)
ap.add_argument('--seed', type=int, default=89); ap.add_argument('--margin', type=float, default=100.0)
ap.add_argument('--dry_sleep', type=float, default=0.0)
ap.add_argument('--dtype', default='fp16', choices=['fp16', 'bf16'], help='CUDA compute dtype: fp16 (T4) or bf16 (PC 3060, design A2)')
A = ap.parse_args()
OUT = Path(A.out); OUT.mkdir(parents=True, exist_ok=True)
LABELS = ['gpt-5.5', 'gpt-5.6-luna', 'gpt-5.6-sol', 'gpt-5.6-terra', 'gpt-6-astra', 'gemini-3.1-pro-preview', 'gemini-3.6-flash', 'gemini-3.7-flash',
          'gemini-3.8-flash', 'claude-fable-5', 'claude-opus-4-6', 'claude-opus-4-8', 'claude-opus-5', 'claude-sonnet-5', 'qwen3.8-max', 'glm-5.3',
          'glm-5.3-flash', 'kimi-k3']   # = tools/eval/ntl_eval.LABELS (asserted against the B0 npz labels below)
MARGIN = A.margin  # seconds kept before the deadline for the final ckpt write
# design A2 (12-14 07:4x, before any fold result): OUT/folds.txt = the folds this run does (Colab 0,1,2 / PC 3,4); absent = all five
FOLDS = [int(x) for x in (OUT / 'folds.txt').read_text().replace(',', ' ').split()] if (OUT / 'folds.txt').exists() else [0, 1, 2, 3, 4]
CDT = torch.bfloat16 if A.dtype == 'bf16' else torch.float16


def log(*a):
    print(time.strftime('%H:%M:%S'), *a, flush=True)


def _hook(tp, val, tb):
    traceback.print_exception(tp, val, tb); print(f'== H89 TRAIN FAIL {tp.__name__}: {val}', flush=True); sys.exit(1)


sys.excepthook = _hook
np.random.seed(A.seed); torch.manual_seed(A.seed)
dev = torch.device(A.device)
CUDA = dev.type == 'cuda'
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
        h = self.body(input_ids=ids, attention_mask=am).last_hidden_state.float()
        m = am.unsqueeze(-1).float(); p = (h * m).sum(1) / m.sum(1).clamp(min=1)
        return self.head(p)


def load():
    cfg = AutoConfig.from_pretrained(A.base)
    kw = dict(config=cfg, attn_implementation='sdpa')
    if A.no_quant:
        body = AutoModel.from_pretrained(A.base, dtype=torch.float32, **kw).to(dev)
    else:
        from transformers import BitsAndBytesConfig
        q = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4', bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=CDT)
        body = AutoModel.from_pretrained(A.base, quantization_config=q, device_map={'': 0}, dtype=CDT, **kw)
    for p in body.parameters():
        p.requires_grad_(False)
    torch.manual_seed(A.seed)            # LoRA init independent of how many RNG draws loading took
    n_lora = 0
    for layer in body.layers:
        at = layer.self_attn
        for nm in ('q_proj', 'k_proj', 'v_proj', 'o_proj'):
            lin = getattr(at, nm); setattr(at, nm, LoRA(lin, A.r, A.alpha, lin.in_features, lin.out_features)); n_lora += 1
    body.config.use_cache = False
    body.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    m = Reader(body, cfg.hidden_size)
    ntr = sum(p.numel() for p in m.parameters() if p.requires_grad)
    log(f'model {type(body).__name__} layers {cfg.num_hidden_layers} hidden {cfg.hidden_size} lora modules {n_lora} trainable {ntr:,} '
        f'quant {not A.no_quant} attn {body.config._attn_implementation} dtype {A.dtype if CUDA else "fp32"} folds {FOLDS}')
    return m


tok = AutoTokenizer.from_pretrained(A.base)
if tok.pad_token_id is None:
    tok.pad_token = tok.eos_token
tok.padding_side = 'right'


def enc(texts):
    b = tok(list(texts), truncation=True, max_length=A.max_len, padding=True, return_tensors='pt', add_special_tokens=True)
    return b['input_ids'].to(dev), b['attention_mask'].to(dev)


def amp():
    return torch.autocast('cuda', dtype=CDT) if CUDA else torch.autocast('cpu', enabled=False)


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


def sha(fn):
    h = hashlib.sha256()
    with open(fn, 'rb') as f:
        for b in iter(lambda: f.read(1 << 22), b''):
            h.update(b)
    return h.hexdigest()


def atomic_save(obj, fn):
    tmp = Path(str(fn) + '.tmp'); torch.save(obj, tmp); os.replace(tmp, fn)


def save_w(m, fn):
    atomic_save({n: p.detach().cpu() for n, p in trainable(m).items()}, fn)


def load_w(m, fn):
    sd = torch.load(fn, map_location='cpu'); sd = sd.get('w', sd); tn = trainable(m)
    assert set(sd) == set(tn), 'weight names differ'
    with torch.no_grad():
        for n, p in tn.items():
            p.copy_(sd[n].to(p.device, p.dtype))


def make_opt(m, lr, head_lr):
    return torch.optim.AdamW([{'params': [p for n, p in trainable(m).items() if not n.startswith('head')], 'lr': lr},
                              {'params': m.head.parameters(), 'lr': head_lr}], weight_decay=0.01)


def make_scaler():
    return torch.amp.GradScaler('cuda', enabled=CUDA and A.dtype == 'fp16')


# ---------------- ledger / checkpoint ----------------
LED = OUT / 'ledger.json'


def led_load():
    if LED.exists():
        return json.loads(LED.read_text())
    return dict(phase='s1', step=0, s1_total=None, s1_fitted=False, r1_exit=False, sps=None, curve_s1=[], curve_f={}, ckpt_seq=0, ckpt_sha=None,
                ckpt_phase=None, ckpt_step=None, files={}, chunks=[], nonfinite=0)


def led_save(L):
    tmp = Path(str(LED) + '.tmp'); tmp.write_text(json.dumps(L, indent=1)); os.replace(tmp, LED)


def add_file(L, name):
    L['files'][name] = sha(OUT / name)


def ckpt_save(L, m, opt, scaler, phase, step):
    st = opt.state_dict()      # its per-param dicts are the live optimizer state: build copies, never convert in place
    st = dict(st, state={i: {k: (v.detach().to('cpu', torch.bfloat16) if k in ('exp_avg', 'exp_avg_sq') else v) for k, v in s.items()}
                         for i, s in st['state'].items()})          # bf16 keeps fp32 range (fp16 would flush exp_avg_sq to 0)
    atomic_save(dict(w={n: p.detach().cpu() for n, p in trainable(m).items()}, opt=st, scaler=scaler.state_dict(), phase=phase, step=step),
                OUT / 'ckpt.pt')
    L['ckpt_seq'] += 1; L['ckpt_sha'] = sha(OUT / 'ckpt.pt'); L['ckpt_phase'] = phase; L['ckpt_step'] = step
    L['files']['ckpt.pt'] = L['ckpt_sha']; led_save(L)
    log(f'CKPT seq {L["ckpt_seq"]} phase {phase} step {step} sha {L["ckpt_sha"][:12]}')


def ckpt_load(L, m, opt, scaler, phase, step):
    fn = OUT / 'ckpt.pt'
    assert fn.exists() and L['ckpt_phase'] == phase and L['ckpt_step'] == step, f'no ckpt for {phase}@{step} (ledger {L["ckpt_phase"]}@{L["ckpt_step"]})'
    assert sha(fn) == L['ckpt_sha'], 'ckpt sha256 != ledger'
    c = torch.load(fn, map_location='cpu', weights_only=False); load_w(m, fn)
    st = c['opt']
    for s in st['state'].values():
        for k in ('exp_avg', 'exp_avg_sq'):
            if k in s:
                s[k] = s[k].float()
    opt.load_state_dict(st)
    for s in opt.state.values():
        for k, v in s.items():
            if torch.is_tensor(v) and k != 'step':
                s[k] = v.to(dev)
    scaler.load_state_dict(c['scaler'])
    log(f'resume ckpt phase {phase} step {step} (seq {L["ckpt_seq"]})')


class Chunk:
    """time keeper: deadline, periodic checkpoint."""
    def __init__(self):
        self.last_ck = time.time()

    def left(self):
        return A.deadline - time.time()

    def need_stop(self, extra=0.0):
        return self.left() < MARGIN + extra

    def ck_due(self):
        return time.time() - self.last_ck > A.ckpt_min * 60

    def ck_done(self):
        self.last_ck = time.time()


def step_fn(L, m, opt, scaler, base_lr, step, total, warm, texts, yy):
    f = (step + 1) / warm if step < warm else max(0.0, (total - step) / max(1, total - warm))     # warmup then linear to 0
    for g, b in zip(opt.param_groups, base_lr):
        g['lr'] = b * f
    ids, am = enc(texts); yt = torch.tensor(yy, device=dev)
    with amp():
        lo = m(ids, am)
    loss = F.cross_entropy(lo.float(), yt, label_smoothing=0.05)
    if not torch.isfinite(loss):          # fp16 forward overflow: skip the batch, count it (fail if it keeps happening)
        L['nonfinite'] += 1; opt.zero_grad(set_to_none=True)
        log(f'non-finite loss at step {step} (total {L["nonfinite"]})')
        if L['nonfinite'] > 50:
            raise RuntimeError('more than 50 non-finite losses (fp16 overflow)')
        return float('nan')
    scaler.scale(loss).backward(); scaler.unscale_(opt)
    torch.nn.utils.clip_grad_norm_(list(trainable(m).values()), 1.0)
    scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True)
    if A.dry_sleep:
        time.sleep(A.dry_sleep)
    return loss.item()


def est_score_s(n_rows, sps):
    return n_rows * (sps or 2.0) / A.bs * 0.45 + 30        # scoring ~0.45 of a train step per batch (H77/H85 estimate) + slack


def main():
    T0 = time.time(); CK = Chunk(); L = led_load()
    ch = dict(start=time.strftime('%Y-%m-%d %H:%M:%S'), phase_start=L['phase'], step_start=L['step'],
              gpu=torch.cuda.get_device_name(0) if CUDA else 'cpu')
    L['chunks'].append(ch); led_save(L)
    if L['phase'] == 'done':
        log('ledger says done'); print('== H89 TRAIN DONE (nothing left)', flush=True); return
    S = pd.read_parquet(A.s1); s1 = S[S.split == 'train'].reset_index(drop=True); s1d = S[S.split == 'dev'].reset_index(drop=True)
    TR = pd.read_csv(A.train_csv); ids = TR.id.astype(str).values
    z = np.load(A.fold_npz, allow_pickle=False); assert list(z['labels']) == LABELS and (z['ids'] == ids).all(), 'fold npz order'
    fold = z['fold'].astype(int); y = np.array([LABELS.index(l) for l in TR.model.values]); assert (y == z['y']).all()
    rs = np.random.RandomState(85); mon = np.sort(np.concatenate([rs.permutation(np.flatnonzero(y == c))[:50] for c in range(18)]))   # = H85 rows
    if A.limit_rows:   # dry-run only
        s1 = s1.iloc[:A.limit_rows].reset_index(drop=True); s1d = s1d.iloc[:A.limit_rows // 4].reset_index(drop=True); mon = mon[::25]
    texts = TR.text.tolist()
    log(f'rows stage1 {len(s1)} pool dev {len(s1d)} train.csv {len(TR)} monitor {len(mon)} folds {np.bincount(fold).tolist()} '
        f'ledger phase {L["phase"]} step {L["step"]} left {CK.left() / 60:.1f} min')
    m = load()
    if CUDA:
        torch.cuda.reset_peak_memory_stats()

    def end_chunk(msg):
        ch.update(end=time.strftime('%Y-%m-%d %H:%M:%S'), phase_end=L['phase'], step_end=L['step'], minutes=round((time.time() - T0) / 60, 1),
                  gpu_peak_gib=round(torch.cuda.max_memory_allocated() / 2**30, 2) if CUDA else None)
        led_save(L); log(msg); print(f'== H89 CHUNK END phase {L["phase"]} step {L["step"]} {time.strftime("%c")}', flush=True)
        sys.exit(0)

    # ---------------- Stage 1 ----------------
    if L['phase'] == 's1':
        opt = make_opt(m, A.lr1, A.head_lr1); base_lr = [g['lr'] for g in opt.param_groups]; scaler = make_scaler()
        ep = len(s1) // A.bs
        if L['s1_total'] is None:
            L['s1_total'] = A.s1_steps or ep; L['s1_fitted'] = bool(A.s1_steps)
        step = L['step']
        if step > 0:
            ckpt_load(L, m, opt, scaler, 's1', step)
        total = L['s1_total']; t1 = time.time(); st0 = step; rl, rn = 0.0, 0

        def checks_of(total):
            return sorted({min(total, max(21, round(total * f))) for f in (0.125, 0.25, 0.5, 0.75, 1.0)}) if total > 21 else [total]
        done_checks = {c['step'] for c in L['curve_s1']}
        while True:
            total = L['s1_total']; checks = checks_of(total)
            if step in checks and step not in done_checks:
                if step != st0 and CK.need_stop(est_score_s(len(mon) + len(s1d), L['sps'])):
                    L['step'] = step; ckpt_save(L, m, opt, scaler, 's1', step); end_chunk('deadline before stage-1 check')
                sm = score(m, [texts[i] for i in mon]); sd = score(m, s1d.text.tolist())
                c = dict(step=step, frac=round(step / total, 3), mon_ba18=round(ba(y[mon], sm), 4), pool_dev_ba18=round(ba(s1d.y.values, sd), 4),
                         chunk=len(L['chunks']))
                L['curve_s1'].append(c); done_checks.add(step); log('CHECK S1', json.dumps(c))
                if c['frac'] == 0.5 and len(L['curve_s1']) >= 2 and c['mon_ba18'] < L['curve_s1'][0]['mon_ba18'] + 0.04:
                    log(f"R1' exit: BA50 {c['mon_ba18']} < BA12.5 {L['curve_s1'][0]['mon_ba18']} + 0.04 -> stage 1 ends at step {step}")
                    L['s1_total'] = step; L['r1_exit'] = True; total = step
                L['step'] = step; ckpt_save(L, m, opt, scaler, 's1', step); CK.ck_done()
            if step >= total:
                break
            if CK.need_stop():
                L['step'] = step; ckpt_save(L, m, opt, scaler, 's1', step); end_chunk('deadline in stage 1')
            ix = np.arange(step * A.bs, step * A.bs + A.bs) % len(s1)
            lv = step_fn(L, m, opt, scaler, base_lr, step, total, max(1, total // 20), s1.text.values[ix], s1.y.values[ix]); step += 1
            if lv == lv:
                rl += lv; rn += 1
            if step - st0 == 20:
                sps = (time.time() - t1) / 20; L['sps'] = round(sps, 4)
                if not L['s1_fitted']:
                    n2 = 5 * math.ceil(len(TR) * 0.8 * A.e2 / A.bs)                      # stage-2 train steps (all folds)
                    sc_rows = 5 * (len(mon) + len(s1d)) + len(TR) + 5 * 2 * 540            # stage-1 checks + s1 train score + stage-2 checks/val
                    est2 = n2 * sps + sc_rows * sps / A.bs * 0.45
                    budget = (A.job_min - A.overhead_min) * 60 - est2
                    fit = int(20 + max(0, budget) / sps); L['s1_total'] = max(min(ep, fit), min(ep, A.s1_min_steps)); L['s1_fitted'] = True
                    log(f'time-fit: {sps:.3f} s/step, stage-2+scoring est {est2 / 60:.0f} min, stage-1 budget {budget / 60:.0f} min, epoch {ep} '
                        f'-> s1_total {L["s1_total"]} ({L["s1_total"] / ep:.3f} epoch = {L["s1_total"] * A.bs} rows), checks {checks_of(L["s1_total"])}')
                    led_save(L)
                if CUDA:
                    log(f'gpu peak {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB')
            if step % 100 == 0:
                log(f's1 step {step}/{L["s1_total"]} loss {rl / max(1, rn):.4f} {(time.time() - t1) / max(1, step - st0):.3f} s/step'); rl, rn = 0.0, 0
            if CK.ck_due():
                L['step'] = step; ckpt_save(L, m, opt, scaler, 's1', step); CK.ck_done()
        # stage-1 end: score all train rows (honest reference line), save weights, move to f0
        if step != st0 and CK.need_stop(est_score_s(len(TR), L['sps'])):
            L['step'] = step; ckpt_save(L, m, opt, scaler, 's1', step); end_chunk('deadline before stage-1 train scoring')
        st = score(m, texts)
        np.savez(OUT / 's1_train_logits.npz', ids=ids.astype('U'), logits=st, y=y, fold=fold, labels=np.array(LABELS))
        save_w(m, OUT / 's1_lora_head.pt')
        info = dict(steps=step, rows=step * A.bs, sps=L['sps'], all_train_ba18=round(ba(y, st), 4), curve=L['curve_s1'], r1_exit=L['r1_exit'])
        (OUT / 'stage1.json').write_text(json.dumps(info))
        for fn in ('s1_train_logits.npz', 's1_lora_head.pt', 'stage1.json'):
            add_file(L, fn)
        log('S1SCORED', json.dumps(dict(steps=step, all_train_ba18=info['all_train_ba18'], mon_last=L['curve_s1'][-1]['mon_ba18'] if L['curve_s1'] else None)))
        L['phase'] = f'f{FOLDS[0]}'; L['step'] = 0; led_save(L); del opt
    # ---------------- Stage 2: folds ----------------
    while L['phase'].startswith('f'):
        k = int(L['phase'][1:]); tk = time.time()
        if k not in FOLDS:
            nxt = [j for j in FOLDS if j > k]; L['phase'] = f'f{nxt[0]}' if nxt else 'done'; L['step'] = 0; led_save(L); log(f'fold {k} not in {FOLDS}: skip'); continue
        trr = np.flatnonzero(fold != k); va = np.flatnonzero(fold == k)
        if A.limit_rows:
            trr = trr[:A.limit_rows]
        opt = make_opt(m, A.lr2, A.head_lr2); base_lr = [g['lr'] for g in opt.param_groups]; scaler = make_scaler()
        step = L['step']
        if step == 0:
            assert sha(OUT / 's1_lora_head.pt') == L['files']['s1_lora_head.pt'], 's1_lora_head.pt sha256 != ledger'
            load_w(m, OUT / 's1_lora_head.pt')
        else:
            ckpt_load(L, m, opt, scaler, L['phase'], step)
        per = np.concatenate([np.random.RandomState(A.seed + k + 100 * e).permutation(trr) for e in range(int(math.ceil(A.e2)))])
        total = int(math.ceil(len(trr) * A.e2 / A.bs)); warm = max(1, total // 20); mid = max(1, total // 2); rl, rn = 0.0, 0; st0 = step
        vc = L['curve_f'].setdefault(str(k), [])
        while True:
            if step == mid and not any(c['step'] == mid for c in vc):
                if step != st0 and CK.need_stop(est_score_s(len(va), L['sps'])):
                    L['step'] = step; ckpt_save(L, m, opt, scaler, L['phase'], step); end_chunk(f'deadline before fold {k} mid check')
                sv = score(m, [texts[i] for i in va]); vc.append(dict(step=step, val_ba18=round(ba(y[va], sv), 4), chunk=len(L['chunks'])))
                log('CHECK S2', k, json.dumps(vc[-1])); led_save(L)
            if step >= total:
                break
            if CK.need_stop():
                L['step'] = step; ckpt_save(L, m, opt, scaler, L['phase'], step); end_chunk(f'deadline in fold {k}')
            ix = per[step * A.bs:(step + 1) * A.bs]
            lv = step_fn(L, m, opt, scaler, base_lr, step, total, warm, [texts[i] for i in ix], y[ix]); step += 1
            if lv == lv:
                rl += lv; rn += 1
            if step % 100 == 0:
                log(f'fold {k} step {step}/{total} loss {rl / max(1, rn):.4f} {(time.time() - tk) / max(1, step - st0):.3f} s/step'); rl, rn = 0.0, 0
            if CK.ck_due():
                L['step'] = step; ckpt_save(L, m, opt, scaler, L['phase'], step); CK.ck_done()
        if step != st0 and CK.need_stop(est_score_s(len(va), L['sps']) + 20):
            L['step'] = step; ckpt_save(L, m, opt, scaler, L['phase'], step); end_chunk(f'deadline before fold {k} scoring')
        sv = score(m, [texts[i] for i in va]); vc.append(dict(step=total, val_ba18=round(ba(y[va], sv), 4), chunk=len(L['chunks'])))
        np.savez(OUT / f'fold{k}.npz', ids=ids[va].astype('U'), rows=va, logits=sv, y=y[va], fold=k, curve=json.dumps(vc))
        save_w(m, OUT / f'fold{k}_lora_head.pt')
        add_file(L, f'fold{k}.npz'); add_file(L, f'fold{k}_lora_head.pt')
        log('CHECK S2', k, json.dumps(vc[-1]), f'fold {k} done {total} steps, this chunk {(time.time() - tk) / 60:.1f} min')
        nxt = [j for j in FOLDS if j > k]; L['phase'] = f'f{nxt[0]}' if nxt else 'done'; L['step'] = 0; led_save(L); CK.ck_done(); del opt
    L['meta'] = dict(args=vars(A), torch=torch.__version__, transformers=__import__('transformers').__version__)
    ch.update(end=time.strftime('%Y-%m-%d %H:%M:%S'), phase_end=L['phase'], step_end=0, minutes=round((time.time() - T0) / 60, 1),
              gpu_peak_gib=round(torch.cuda.max_memory_allocated() / 2**30, 2) if CUDA else None)
    led_save(L)
    print(f'== H89 TRAIN DONE {time.strftime("%c")}', flush=True)


if __name__ == '__main__':
    main()
