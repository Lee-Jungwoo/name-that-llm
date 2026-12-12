"""v21-H12 · H13: v20-H20 sibtrain에 (1) --init_adapter(sanpier 어댑터에서 이어 학습) (2) --ckpt_every · 재개(PC용)를 더한 판.
원 설명(v20-H20): class-tagged sibling LM 학습(우리 코드; sanpier C17_2 꼴을 공개 글 · head.json · clm_member.py에서 거꾸로 세움).

Qwen3-4B-Base(고정, fp16) + LoRA r16(q k v o gate up down, scale alpha/r). 입력 = `Model: <class>\\n` + 글(토큰 최대 288).
손실 = 행의 후보 클래스(cands, 같은 출처 안 클래스) 위 판별 CE: 점수_c = 태그 c 아래 글 토큰 log-prob 합.
DDP는 torchrun 환경(WORLD_SIZE)에서 LoRA 기울기만 all_reduce로 평균(래퍼 없음). 학습 중간 점검 = dev 글의 4태그 argmax BA.
저장: <out>/adapter.safetensors (키 `<모듈 경로>.lora_A` (r, in) · `.lora_B` (out, r), clm_member.merge_lora 꼴), <out>/meta.json, <out>/curve.json
usage: torchrun --standalone --nproc_per_node 2 sibtrain.py --base DIR --rows PARQUET --out DIR [--deadline UNIX] ...
"""
import os
os.environ.setdefault('HF_HUB_OFFLINE', '1'); os.environ.setdefault('TRANSFORMERS_OFFLINE', '1'); os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
import argparse, json, math, re, time
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F
import torch.distributed as dist
import transformers
from torch.utils.checkpoint import checkpoint
from safetensors.torch import save_file, load_file
from transformers import AutoModelForCausalLM, AutoTokenizer

T0 = time.time()
TARGETS = ('q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj')
PREFIX, MIN_TOK, CH = 'Model: {c}\n', 16, 512
RANK, WORLD = int(os.environ.get('RANK', 0)), int(os.environ.get('WORLD_SIZE', 1))


def log(*x):
    if RANK == 0:
        print(f'[sib {time.time() - T0:7.0f}s]', *x, flush=True)


class LoRALinear(nn.Module):
    def __init__(self, base, r, scale):
        super().__init__()
        self.base, self.scale = base, scale
        self.lora_A = nn.Parameter(torch.empty(r, base.in_features, dtype=torch.float32, device=base.weight.device))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, r, dtype=torch.float32, device=base.weight.device))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x):
        y = self.base(x)
        return y + (F.linear(F.linear(x.to(self.lora_A.dtype) if not torch.is_autocast_enabled() else x, self.lora_A), self.lora_B) * self.scale).to(y.dtype)


def add_lora(model, r, scale):
    names = [n for n, m in model.named_modules() if isinstance(m, nn.Linear) and n.rsplit('.', 1)[-1] in TARGETS and '.layers.' in n]
    for n in names:
        parent, child = n.rsplit('.', 1)
        p = model.get_submodule(parent); setattr(p, child, LoRALinear(getattr(p, child), r, scale))
    return names


def seq_lp(model, items, pad, device, grad):
    """items = [(ids, n_prefix)] -> (n,) 글 토큰 log-prob 합 텐서, 토큰 수 리스트. lm_head는 조각마다 checkpoint."""
    L = max(len(i) for i, _ in items); n = len(items)
    x = torch.full((n, L), pad, dtype=torch.long); att = torch.zeros((n, L), dtype=torch.long); lab = torch.full((n, L), -100, dtype=torch.long)
    for r, (ids, h) in enumerate(items):
        x[r, :len(ids)] = torch.tensor(ids); att[r, :len(ids)] = 1; lab[r, h:len(ids)] = torch.tensor(ids[h:])
    x, att, lab = x.to(device), att.to(device), lab.to(device)
    with torch.set_grad_enabled(grad):
        h = model.model(input_ids=x, attention_mask=att, use_cache=False).last_hidden_state[:, :-1]
        tgt = lab[:, 1:]; m = tgt != -100; rows = m.nonzero(as_tuple=False)[:, 0]
        hs, tg = h[m], tgt[m]; W = model.lm_head.weight
        fn = lambda a, b: torch.log_softmax((a @ W.t()).float(), -1).gather(-1, b[:, None])[:, 0]
        parts = [checkpoint(fn, hs[a:a + CH], tg[a:a + CH], use_reentrant=False) if grad else fn(hs[a:a + CH], tg[a:a + CH]) for a in range(0, len(tg), CH)]
        v = torch.cat(parts)
        out = torch.zeros(n, dtype=torch.float32, device=device).index_add(0, rows, v)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--base', required=True); ap.add_argument('--rows', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--classes', default='gemini-3.1-pro-preview,gemini-3.6-flash,gemini-3.7-flash,gemini-3.8-flash')
    ap.add_argument('--maxt', type=int, default=288); ap.add_argument('--epochs', type=float, default=1.0); ap.add_argument('--lr', type=float, default=1e-4)
    ap.add_argument('--r', type=int, default=16); ap.add_argument('--alpha', type=float, default=32.); ap.add_argument('--warmup', type=float, default=0.03)
    ap.add_argument('--micro', type=int, default=1, help='texts per micro step'); ap.add_argument('--accum', type=int, default=8)
    ap.add_argument('--deadline', type=float, default=0.); ap.add_argument('--evals', default='0,0.25,0.5,0.75,1')
    ap.add_argument('--dev_n', type=int, default=400); ap.add_argument('--limit', type=int, default=0); ap.add_argument('--max_steps', type=int, default=0)
    ap.add_argument('--dtype', default='fp16', choices=['fp16', 'fp32']); ap.add_argument('--threads', type=int, default=0)
    ap.add_argument('--no_ckpt', action='store_true'); ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--init_adapter', default='', help='lora_A/lora_B safetensors(clm_member 꼴)에서 시작'); ap.add_argument('--ckpt_every', type=int, default=0)
    a = ap.parse_args()
    if a.threads: torch.set_num_threads(a.threads)
    os.makedirs(a.out, exist_ok=True)
    cuda = torch.cuda.is_available()
    if WORLD > 1:
        dist.init_process_group('nccl' if cuda else 'gloo')
    lr_ = int(os.environ.get('LOCAL_RANK', 0)); device = f'cuda:{lr_}' if cuda else 'cpu'
    if cuda: torch.cuda.set_device(device); torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    torch.manual_seed(a.seed)
    G = a.classes.split(','); gi = {c: i for i, c in enumerate(G)}
    tok = AutoTokenizer.from_pretrained(a.base, local_files_only=True); pad = tok.pad_token_id or 0
    head = {c: tok(PREFIX.format(c=c), add_special_tokens=False).input_ids for c in G}
    R = pd.read_parquet(a.rows); R['text'] = R.text.fillna('').astype(str)
    tr, dv = R[R.split == 'train'].reset_index(drop=True), R[R.split == 'dev'].reset_index(drop=True)
    if a.limit: tr = tr.sample(min(a.limit, len(tr)), random_state=a.seed).reset_index(drop=True)
    dv = dv.sample(min(a.dev_n, len(dv)), random_state=0).reset_index(drop=True)
    ids = lambda texts: [tok(t, add_special_tokens=False).input_ids[:a.maxt] for t in texts]
    Ttr, Tdv = ids(tr.text), ids(dv.text)
    keep = np.array([len(t) >= MIN_TOK for t in Ttr]); tr = tr[keep].reset_index(drop=True); Ttr = [t for t, k in zip(Ttr, keep) if k]
    cands = [[gi[c] for c in s.split('|')] for s in tr.cands]; y = [gi[c] for c in tr.model]
    ydv = np.array([gi[c] for c in dv.model])
    log(f'train {len(Ttr)} texts (seq {sum(len(c) for c in cands)}), dev {len(Tdv)}, world {WORLD}, device {device}, torch {torch.__version__}, tf {transformers.__version__}')
    log('train per class', tr.model.value_counts().reindex(G).tolist(), '| cands', tr.cands.value_counts().to_dict())

    dt = torch.float16 if (a.dtype == 'fp16' and cuda) else torch.float32
    v = tuple(int(x) for x in re.findall(r'\d+', transformers.__version__)[:2])
    kw = {('dtype' if v >= (4, 56) else 'torch_dtype'): dt, 'attn_implementation': 'sdpa', 'local_files_only': True}
    model = AutoModelForCausalLM.from_pretrained(a.base, **kw).to(device)
    model.config.use_cache = False
    for p in model.parameters(): p.requires_grad_(False)
    names = add_lora(model, a.r, a.alpha / a.r)
    if a.init_adapter:
        sd = load_file(a.init_adapter); want = {n + s_ for n in names for s_ in ('.lora_A', '.lora_B')}
        assert set(sd) == want, f'init adapter keys differ: {len(set(sd) ^ want)}'
        with torch.no_grad():
            for n in names:
                m = model.get_submodule(n)
                assert sd[n + '.lora_A'].shape == m.lora_A.shape and sd[n + '.lora_B'].shape == m.lora_B.shape, n
                m.lora_A.copy_(sd[n + '.lora_A'].float()); m.lora_B.copy_(sd[n + '.lora_B'].float())
        log(f'init adapter {a.init_adapter}: {len(names)} projections loaded, |B| mean {float(np.mean([sd[n + ".lora_B"].abs().mean() for n in names])):.3e}')
    params = [p for n, p in model.named_parameters() if p.requires_grad]
    log(f'model {dt} + LoRA r{a.r} scale {a.alpha / a.r} on {len(names)} projections, {sum(p.numel() for p in params) / 1e6:.1f}M trainable, load {time.time() - T0:.0f}s')
    if not a.no_ckpt:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    model.train()

    rs = np.random.RandomState(a.seed); order = np.concatenate([rs.permutation(len(Ttr)) for _ in range(int(math.ceil(a.epochs)))])[:int(round(a.epochs * len(Ttr)))]
    per_step = a.micro * a.accum * WORLD
    steps = len(order) // per_step
    if a.max_steps: steps = min(steps, a.max_steps)
    warm = max(1, int(a.warmup * steps))
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0, betas=(0.9, 0.999))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, steps - warm))))
    scaler = torch.amp.GradScaler('cuda', enabled=(dt == torch.float16))
    ev_at = sorted({int(round(float(f) * steps)) for f in a.evals.split(',')})
    log(f'steps {steps} (texts/step {per_step}), warmup {warm}, lr {a.lr}, evals at {ev_at}')
    curve = []

    def evaluate(step):
        model.eval(); t = time.time()
        mine = list(range(RANK, len(Tdv), WORLD)); S = np.zeros((len(mine), len(G)))
        with torch.no_grad(), torch.autocast('cuda', dtype=torch.float16, enabled=(dt == torch.float16)):
            for j, i in enumerate(mine):
                S[j] = seq_lp(model, [(head[c] + Tdv[i], len(head[c])) for c in G], pad, device, False).cpu().numpy()
        res = [(mine, S)]
        if WORLD > 1:
            allr = [None] * WORLD; dist.all_gather_object(allr, (mine, S)); res = allr
        full = np.zeros((len(Tdv), len(G)))
        for m_, s_ in res: full[m_] = s_
        pred = full.argmax(1); ba = float(np.mean([(pred[ydv == k] == k).mean() for k in range(len(G)) if (ydv == k).any()]))
        z = full - full.max(1, keepdims=True); ce = float(-(z[np.arange(len(ydv)), ydv] - np.log(np.exp(z).sum(1))).mean())
        rec = dict(step=step, frac=round(step / max(1, steps), 3), dev_ba4=round(ba, 4), dev_ce=round(ce, 4), s=round(time.time() - t, 1), t=round(time.time() - T0))
        curve.append(rec); log('dev', json.dumps(rec))
        if RANK == 0: json.dump(curve, open(os.path.join(a.out, 'curve.json'), 'w'), indent=1)
        model.train()

    step, k, run_loss, stopped = 0, 0, [], ''
    ck = os.path.join(a.out, 'ckpt.pt')
    if a.ckpt_every and os.path.exists(ck):
        st = torch.load(ck, map_location=device, weights_only=False)
        assert st['steps'] == steps and st['n_train'] == len(Ttr), 'ckpt plan differs'
        with torch.no_grad():
            for p, v in zip(params, st['params']): p.copy_(v.to(p.device))
        opt.load_state_dict(st['opt']); sched.load_state_dict(st['sched']); scaler.load_state_dict(st['scaler']); step = st['step']; curve[:] = st['curve']
        log(f'resumed from {ck} at step {step}/{steps}')

    def save_ckpt():
        if RANK != 0: return
        tmp = ck + '.tmp'
        torch.save(dict(params=[p.detach().cpu() for p in params], opt=opt.state_dict(), sched=sched.state_dict(), scaler=scaler.state_dict(),
                        step=step, steps=steps, n_train=len(Ttr), curve=list(curve)), tmp); os.replace(tmp, ck)
    if 0 in ev_at and step == 0: evaluate(0)
    while step < steps:
        if a.deadline and time.time() > a.deadline:
            stopped = f'deadline at step {step}/{steps}'; log(stopped)
            if a.ckpt_every: save_ckpt()
            break
        base = step * per_step
        for m in range(a.accum):
            sl = order[base + (m * WORLD + RANK) * a.micro: base + (m * WORLD + RANK + 1) * a.micro]
            items, seg = [], []
            for i in sl:
                for c in cands[i]: items.append((head[G[c]] + Ttr[i], len(head[G[c]])))
                seg.append((len(cands[i]), cands[i].index(y[i])))
            with torch.autocast('cuda', dtype=torch.float16, enabled=(dt == torch.float16)):
                s = seq_lp(model, items, pad, device, True)
            loss, o = 0., 0
            for nc, t_ in seg:
                loss = loss + F.cross_entropy(s[o:o + nc][None], torch.tensor([t_], device=device)); o += nc
            loss = loss / (len(seg) * a.accum)
            scaler.scale(loss).backward(); run_loss.append(float(loss) * a.accum)
        if WORLD > 1:
            flat = torch.cat([p.grad.reshape(-1) for p in params]); dist.all_reduce(flat); flat /= WORLD; o = 0
            for p in params:
                n_ = p.numel(); p.grad.copy_(flat[o:o + n_].view_as(p)); o += n_
        scaler.unscale_(opt); gn = torch.nn.utils.clip_grad_norm_(params, 1.0)
        scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True); sched.step(); step += 1
        if step % 25 == 0 or step == steps:
            log(f'step {step}/{steps} loss {np.mean(run_loss[-25 * a.accum:]):.4f} gnorm {float(gn):.3f} lr {sched.get_last_lr()[0]:.2e} scale {scaler.get_scale():.0f} '
                f'{(time.time() - T0) / 3600:.2f}h' + (f' mem {torch.cuda.max_memory_allocated() / 2**30:.1f}G' if cuda else ''))
        if step in ev_at and step > 0: evaluate(step)
        if a.ckpt_every and step % a.ckpt_every == 0 and step < steps: save_ckpt()
    if stopped and (not curve or curve[-1]['step'] != step): evaluate(step)
    if RANK == 0:
        sd = {}
        for n in names:
            m = model.get_submodule(n); sd[n + '.lora_A'] = m.lora_A.detach().float().cpu().contiguous(); sd[n + '.lora_B'] = m.lora_B.detach().float().cpu().contiguous()
        save_file(sd, os.path.join(a.out, 'adapter.safetensors'))
        meta = dict(format='ntl-sibclm-1', classes=G, prefix=PREFIX, max_text_tokens=a.maxt, min_text_tokens=MIN_TOK, lora_scale=a.alpha / a.r, lora_r=a.r,
                    lora_modules=len(names), steps_done=step, steps_planned=steps, texts_per_step=per_step, lr=a.lr, epochs=a.epochs, world=WORLD,
                    stopped=stopped, train_texts=len(Ttr), init_adapter=a.init_adapter, hours=(time.time() - T0) / 3600, curve=curve, torch=torch.__version__, transformers=transformers.__version__)
        json.dump(meta, open(os.path.join(a.out, 'meta.json'), 'w'), indent=1)
        log(f'saved adapter ({len(names)} modules), steps {step}/{steps}, {(time.time() - T0) / 3600:.3f}h')
    if WORLD > 1:
        dist.barrier(); dist.destroy_process_group()


if __name__ == '__main__':
    main()
