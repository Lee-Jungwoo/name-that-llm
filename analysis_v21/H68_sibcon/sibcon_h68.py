"""v21-H68 PC trainer: small reader (DeBERTa-v3-large) for the Claude 5-way decision, trained with a same-prompt SIBLING loss.

Loss per micro-batch of whole prompt groups (each group = the Claude texts written for ONE prompt, labels distinct):
  L = CE(text -> 5 Claude labels)  +  lam * mean_{group g, label c in g} CE( softmax over siblings s in g of logit[s, c] -> the sibling with label c )
The second term ("which of these same-prompt siblings did model c write") is a listwise pair-ranking loss: prompt content is shared by
all siblings, so it cancels and only the per-model style difference is left (what H22 CE · H39/H46 n-gram heads did not isolate).

Stage A: train on the v21-H46 official-API Claude texts only (9,985 texts, 2,000 prompts x 5 models, out/v21/H46/gen_main*.parquet;
         no train.csv text) -> score ALL 2,699 train rows (honest for every row) -> HA.
Stage B (P0 extension, honest OOF): for each fold j (cq_base folds): restart from stage-A weights, fine-tune on the train.csv Claude
         rows with fold != j (prompt_id sibling groups of 5), score fold j rows -> HB.
Mid-checks (logged, never used for selection): stage A at 25/50/75/100 % of steps -> H46-dev BA and train-Claude-rows BA (zero-shot);
         stage B at the end of every epoch -> fold-j Claude BA.
Time fit: after 20 steps the stage measures s/step and cuts its total steps (and LR schedule) to fit --a_min / --b_min.
Out: <out>/h68_scores.npz (ids, HA (n,5), HB (n,5; nan where a fold did not finish), labels), curve.json, meta.json.

  python sibcon_h68.py --base /home/linux/jw/models/deberta-v3-large --h46 <pc_in>/h46_claude.parquet --folds <pc_in>/folds.csv \
     --train_csv data/name-that-llm/train.csv --out out/v21/H68/pc
  CPU dry-run (R80): --base <deberta-v3-xsmall dir> --limit_groups 12 --a_epochs 1 --b_epochs 1 --maxlen 64 --device cpu
"""
import argparse, copy, json, math, os, time
from pathlib import Path
import numpy as np, pandas as pd, torch
import torch.nn.functional as F

LAB = ['claude-fable-5', 'claude-opus-4-6', 'claude-opus-4-8', 'claude-opus-5', 'claude-sonnet-5']
T0 = time.time()


def log(*a):
    print(f'[{time.strftime("%H:%M:%S")} +{(time.time() - T0) / 60:5.1f}m]', *a, flush=True)


def wba(y, p, k=5):
    r = [np.mean(p[y == c] == c) for c in range(k) if (y == c).any()]
    return float(np.mean(r)) if r else float('nan')


def groups_of(df, key):
    """list of index arrays, one per prompt group with >= 2 distinct labels (sibling loss needs >= 2)."""
    out = []
    for _, g in df.groupby(key, sort=False):
        g = g.drop_duplicates('y')
        if len(g) >= 2:
            out.append(g.index.values)
    return out


class Tok:
    """DeBERTa-v3 spm 직접(v21-H22 Tok 그대로: PC venv의 transformers 5.24는 spm → fast 변환에 protobuf/tiktoken이 없어 실패). [CLS]=1 · [SEP]=2 · [PAD]=0."""
    pad_token_id = 0

    def __init__(self, base):
        import sentencepiece as spm
        self.sp = spm.SentencePieceProcessor(model_file=str(Path(base) / 'spm.model'))
        assert [self.sp.id_to_piece(i) for i in range(3)] == ['[PAD]', '[CLS]', '[SEP]']


def encode(tok, texts, maxlen):
    return [[1] + ids[: maxlen - 2] + [2] for ids in tok.sp.encode([str(t) for t in texts])]


def collate(ids_list, pad, dev):
    L = max(len(x) for x in ids_list); n = len(ids_list)
    inp = torch.full((n, L), pad, dtype=torch.long); att = torch.zeros((n, L), dtype=torch.long)
    for i, x in enumerate(ids_list):
        inp[i, :len(x)] = torch.tensor(x); att[i, :len(x)] = 1
    return inp.to(dev), att.to(dev)


@torch.no_grad()
def predict(model, ids, pad, dev, bs, amp):
    model.eval(); order = np.argsort([len(x) for x in ids]); out = np.zeros((len(ids), 5), np.float32)
    for s in range(0, len(ids), bs):
        sl = order[s:s + bs]; inp, att = collate([ids[i] for i in sl], pad, dev)
        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=amp):
            out[sl] = model(input_ids=inp, attention_mask=att).logits.float().cpu().numpy()
    model.train(); return out


def sib_loss(logits, y, gid):
    """listwise: for each group and each label c in it, softmax over the group's siblings of logits[:, c] -> sibling with label c."""
    tot, cnt = logits.new_zeros(()), 0
    for g in torch.unique(gid):
        m = gid == g; lg, yy = logits[m], y[m]
        if len(yy) < 2:
            continue
        col = lg[:, yy]                       # (siblings, labels present): column k = scores for label yy[k]
        tot = tot + F.cross_entropy(col.T, torch.arange(len(yy), device=lg.device), reduction='sum'); cnt += len(yy)
    return tot / max(cnt, 1)


def train_stage(model, opt_fn, ids, y, groups, a, dev, amp, pad, epochs, lr, cap_min, tag, evals):
    """groups: list of index arrays into ids/y. evals(step_frac) -> dict, called at 25/50/75/100 % (stage A) or per epoch (B)."""
    opt = opt_fn(model, lr); rng = np.random.RandomState(a.seed)
    micro = []
    for ep in range(epochs):
        perm = rng.permutation(len(groups))
        micro += [(ep, [groups[i] for i in perm[s:s + a.groups_per_micro]]) for s in range(0, len(perm), a.groups_per_micro)]
    steps = [micro[s:s + a.accum] for s in range(0, len(micro), a.accum)]
    total = len(steps); planned = total; warm = max(1, int(0.06 * total)); curve = []; ts = time.time(); last_ep = 0
    lr_at = lambda st: lr * (st / warm if st < warm else max(0.0, (total - st) / max(1, total - warm)))
    marks = sorted({max(1, int(total * q)) for q in (0.25, 0.5, 0.75, 1.0)}) if tag == 'A' else []
    model.train(); yt = torch.as_tensor(y, device=dev); st = 0
    while st < total:
        for pg in opt.param_groups:
            pg['lr'] = lr_at(st)
        ls = []
        for ep, grp in steps[st]:
            idx = np.concatenate(grp); gid = torch.as_tensor(np.concatenate([[k] * len(g) for k, g in enumerate(grp)]), device=dev)
            inp, att = collate([ids[i] for i in idx], pad, dev)
            with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=amp):
                lg = model(input_ids=inp, attention_mask=att).logits.float()
            yy = yt[idx]; l_ce = F.cross_entropy(lg, yy); l_sb = sib_loss(lg, yy, gid)
            loss = (l_ce + a.lam * l_sb) / len(steps[st]); loss.backward(); ls.append((float(l_ce), float(l_sb)))
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); opt.zero_grad(set_to_none=True); st += 1
        if st == 20 and cap_min > 0:
            sps = (time.time() - ts) / 20; fit = int(cap_min * 60 / sps)
            if fit < total:
                total = max(fit, 21); marks = sorted({max(21, int(total * q)) for q in (0.25, 0.5, 0.75, 1.0)}) if marks else []
            log(f'{tag} time-fit {sps:.3f} s/step -> {total}/{planned} steps (cap {cap_min} min)')
        if st % 50 == 0 or st == total:
            ce, sb = np.mean(ls, 0); log(f'{tag} step {st}/{total} ce {ce:.4f} sib {sb:.4f} lr {lr_at(st):.2e}')
        ep_now = steps[min(st, len(steps) - 1)][0][0]
        hit = (st in marks) if marks else (ep_now != last_ep or st == total)
        if hit:
            r = dict(stage=tag, step=st, total=total, frac=round(st / total, 3), min=round((time.time() - ts) / 60, 2), **evals())
            curve.append(r); log('CHECK', json.dumps(r))
        last_ep = ep_now
    return curve, dict(planned=planned, done=st, min=round((time.time() - ts) / 60, 2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--base', required=True); ap.add_argument('--h46', required=True); ap.add_argument('--folds', required=True)
    ap.add_argument('--train_csv', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--maxlen', type=int, default=320); ap.add_argument('--groups_per_micro', type=int, default=2)
    ap.add_argument('--accum', type=int, default=3); ap.add_argument('--lam', type=float, default=1.0)
    ap.add_argument('--a_epochs', type=int, default=3); ap.add_argument('--a_lr', type=float, default=1.5e-5); ap.add_argument('--a_min', type=float, default=30)
    ap.add_argument('--b_epochs', type=int, default=4); ap.add_argument('--b_lr', type=float, default=1e-5); ap.add_argument('--b_min', type=float, default=4)
    ap.add_argument('--dev_groups', type=int, default=100); ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--limit_groups', type=int, default=0, help='dry-run: H46 groups used'); ap.add_argument('--limit_train', type=int, default=0)
    ap.add_argument('--device', default='cuda'); ap.add_argument('--skip_b', action='store_true'); ap.add_argument('--grad_ckpt', action='store_true')
    a = ap.parse_args()
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    dev = torch.device(a.device if (a.device == 'cpu' or torch.cuda.is_available()) else 'cpu'); amp = dev.type == 'cuda'
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    from transformers import AutoModelForSequenceClassification
    tok = Tok(a.base); pad = tok.pad_token_id
    # ---- data ----
    h = pd.read_parquet(a.h46); h = h[h['keep']].reset_index(drop=True) if 'keep' in h else h
    assert set(h.model) <= set(LAB), set(h.model) - set(LAB)
    h['y'] = h.model.map(LAB.index)
    up = np.random.RandomState(0).permutation(np.unique(h.pidx))
    if a.limit_groups:
        up = up[:a.limit_groups]; h = h[h.pidx.isin(up)].reset_index(drop=True)
    dev_p = set(up[:min(a.dev_groups, len(up) // 4)])
    h_tr = h[~h.pidx.isin(dev_p)].reset_index(drop=True); h_dv = h[h.pidx.isin(dev_p)].reset_index(drop=True)
    tr = pd.read_csv(a.train_csv); fo = pd.read_csv(a.folds); tr = tr.merge(fo, on='id', how='left'); assert tr.fold.notna().all()
    if a.limit_train:
        keep_p = tr.prompt_id.drop_duplicates().sample(n=min(a.limit_train, tr.prompt_id.nunique()), random_state=0)
        tr = tr[tr.prompt_id.isin(keep_p)].reset_index(drop=True)
    isc = tr.model.isin(LAB).values; tr['y'] = tr.model.map(lambda m: LAB.index(m) if m in LAB else -1)
    log(f'H46 train {len(h_tr)} texts / {h_tr.pidx.nunique()} prompts, dev {len(h_dv)}; train.csv {len(tr)} rows, Claude {isc.sum()}; device {dev}')
    ids_h = encode(tok, h_tr.text.tolist(), a.maxlen); ids_dv = encode(tok, h_dv.text.tolist(), a.maxlen)
    ids_t = encode(tok, tr.text.tolist(), a.maxlen)
    trunc = float(np.mean([len(x) >= a.maxlen for x in ids_h + ids_t])); log(f'tokenized; truncated share {trunc:.4f}')
    g_h = groups_of(h_tr.assign(y=h_tr.y), 'pidx')
    model = AutoModelForSequenceClassification.from_pretrained(a.base, num_labels=5).to(dev)
    if a.grad_ckpt:
        model.gradient_checkpointing_enable()

    def opt_fn(m, lr):
        if dev.type == 'cuda':
            import bitsandbytes as bnb
            return bnb.optim.AdamW8bit(m.parameters(), lr=lr, betas=(0.9, 0.98), eps=1e-6, weight_decay=0.01)
        return torch.optim.AdamW(m.parameters(), lr=lr, betas=(0.9, 0.98), eps=1e-6, weight_decay=0.01)

    yc = tr.y.values[isc]; ids_c = [ids_t[i] for i in np.flatnonzero(isc)]
    bs_pred = 32 if dev.type == 'cuda' else 8

    def eval_a():
        pd_ = predict(model, ids_dv, pad, dev, bs_pred, amp); pc = predict(model, ids_c, pad, dev, bs_pred, amp)
        return dict(h46_dev_ba=round(wba(h_dv.y.values, pd_.argmax(1)), 4), train_claude_ba=round(wba(yc, pc.argmax(1)), 4))

    meta = dict(args={k: v for k, v in vars(a).items()}, labels=LAB, n_h46_train=len(h_tr), n_h46_dev=len(h_dv), n_groups=len(g_h),
                n_train=len(tr), n_claude=int(isc.sum()), truncated=trunc)
    curve_a, info_a = train_stage(model, opt_fn, ids_h, h_tr.y.values, g_h, a, dev, amp, pad, a.a_epochs, a.a_lr, a.a_min, 'A', eval_a)
    meta['stage_a'] = info_a
    HA = predict(model, ids_t, pad, dev, bs_pred, amp); log('HA scored', HA.shape, 'train Claude BA', round(wba(yc, HA[isc].argmax(1)), 4))
    state_a = {k: v.detach().to('cpu', copy=True) for k, v in model.state_dict().items()}
    HB = np.full_like(HA, np.nan); curve_b = []; meta['stage_b'] = []
    np.savez(out / 'h68_scores.npz', ids=tr.id.values.astype(str), HA=HA, HB=HB, labels=np.array(LAB), fold=tr.fold.values.astype(int))
    if not a.skip_b:
        for j in sorted(tr.fold.unique().astype(int)):
            model.load_state_dict(state_a)
            fit = tr[isc & (tr.fold.values != j)]; app = np.flatnonzero(tr.fold.values == j); appc = np.flatnonzero(isc & (tr.fold.values == j))
            g_t = groups_of(fit, 'prompt_id')
            ids_appc = [ids_t[i] for i in appc]
            ev = lambda: dict(fold=int(j), fold_claude_ba=round(wba(tr.y.values[appc], predict(model, ids_appc, pad, dev, bs_pred, amp).argmax(1)), 4))
            c, info = train_stage(model, opt_fn, ids_t, tr.y.values, g_t, a, dev, amp, pad, a.b_epochs, a.b_lr, a.b_min, f'B{j}', ev)
            curve_b += c; meta['stage_b'].append(dict(fold=int(j), n_fit=len(fit), groups=len(g_t), **info))
            HB[app] = predict(model, [ids_t[i] for i in app], pad, dev, bs_pred, amp)
            np.savez(out / 'h68_scores.npz', ids=tr.id.values.astype(str), HA=HA, HB=HB, labels=np.array(LAB), fold=tr.fold.values.astype(int))
            log(f'B{j} done: fold Claude BA {wba(tr.y.values[appc], HB[appc].argmax(1)):.4f}')
    okb = np.isfinite(HB[isc]).all(1)
    meta.update(ba_HA_claude=round(wba(yc, HA[isc].argmax(1)), 4),
                ba_HB_claude=round(wba(yc[okb], HB[isc][okb].argmax(1)), 4) if okb.any() else None, hb_rows=int(np.isfinite(HB).all(1).sum()),
                minutes=round((time.time() - T0) / 60, 2), max_mem_gb=round(torch.cuda.max_memory_allocated() / 2**30, 2) if amp else None)
    (out / 'curve.json').write_text(json.dumps(dict(A=curve_a, B=curve_b), indent=1)); (out / 'meta.json').write_text(json.dumps(meta, indent=1, default=str))
    log('== H68 TRAIN DONE', json.dumps({k: meta[k] for k in ('ba_HA_claude', 'ba_HB_claude', 'hb_rows', 'minutes', 'max_mem_gb')}))


if __name__ == '__main__':
    main()
