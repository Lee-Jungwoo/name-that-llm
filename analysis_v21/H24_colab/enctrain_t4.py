"""v21-H24 Colab T4 판(H22 enctrain.py 사본, 바뀐 곳: --amp fp16 + GradScaler, --optim adamw(torch), 나머지 같음).
원본 설명: v21-H22 PC 학습: DeBERTa-v3-large 무리 안 head(GPT 5 · Claude 5 · GLM 2 = 12열)를 adisak 글로만 학습 → train 2,699행 12열 로짓.

손실 = 정답 무리 열만 남긴 softmax CE(무리 안 결정용, 무리 안 class 균형 무게). bf16 autocast, bnb AdamW8bit, 토큰 예산 묶음(길이 정렬).
시간 맞춤: 40 step 뒤 s/step을 재어 deadline 안에 끝나도록 전체 step을 줄이고(LR 일정도 그 길이로) 데이터 앞쪽만 씀.
중간 점검(25 · 50 · 75 · 100 %): adisak dev 무리 안 BA + 공식 train 무리 안 BA(학습에는 안 씀, 고르기에도 안 씀).
ckpt(--ckpt_every step)에서 재개. 끝: final_bf16.safetensors, train_logits.npz(id · logits 12 · classes), dev_logits.npz, curve.json, meta.json.

  python enctrain.py --base /home/linux/jw/models/deberta-v3-large --rows out/v20/H18/ds/rows_h18_adisak.parquet \
     --train_csv data/name-that-llm/train.csv --out out/v21/H22/enc --deadline <epoch s>
"""
import argparse, hashlib, json, math, os, random, time
from pathlib import Path
import numpy as np, pandas as pd, torch

LABELS = ['gpt-5.5', 'gpt-5.6-luna', 'gpt-5.6-sol', 'gpt-5.6-terra', 'gpt-6-astra', 'gemini-3.1-pro-preview', 'gemini-3.6-flash',
          'gemini-3.7-flash', 'gemini-3.8-flash', 'claude-fable-5', 'claude-opus-4-6', 'claude-opus-4-8', 'claude-opus-5',
          'claude-sonnet-5', 'qwen3.8-max', 'glm-5.3', 'glm-5.3-flash', 'kimi-k3']
FAMS = ('gpt', 'claude', 'glm')
CLASSES = [l for f in FAMS for l in LABELS if l.startswith(f)]           # 12열, 무리 순서 gpt · claude · glm
FAM_OF = np.array([FAMS.index(next(f for f in FAMS if c.startswith(f))) for c in CLASSES])
T0 = time.time()


def log(*a):
    print(f'[enc {time.time() - T0:7.1f}s]', *a, flush=True)


def get_args():
    ap = argparse.ArgumentParser()
    ap.add_argument('--base', required=True); ap.add_argument('--rows', required=True); ap.add_argument('--train_csv', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--maxlen', type=int, default=512); ap.add_argument('--tok_budget', type=int, default=2048)
    ap.add_argument('--accum', type=int, default=2); ap.add_argument('--lr', type=float, default=1.5e-5)
    ap.add_argument('--warmup', type=float, default=0.05); ap.add_argument('--epochs', type=float, default=1.0)
    ap.add_argument('--dev_frac', type=float, default=0.03); ap.add_argument('--dev_n', type=int, default=1200)
    ap.add_argument('--deadline', type=float, default=0.0, help='학습 멈출 epoch 초(0 = 없음)')
    ap.add_argument('--ckpt_every', type=int, default=400); ap.add_argument('--grad_ckpt', action='store_true')
    ap.add_argument('--limit', type=int, default=0, help='smoke: 학습 행 수'); ap.add_argument('--max_steps', type=int, default=0)
    ap.add_argument('--smoke_longest', action='store_true', help='smoke: 가장 긴 묶음부터(메모리 확인)')
    ap.add_argument('--official_n', type=int, default=0, help='점검용 공식 행 수(0 = 무리 셋 전부)')
    ap.add_argument('--score_only', action='store_true'); ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--amp', default='bf16', choices=['bf16', 'fp16']); ap.add_argument('--optim', default='bnb8', choices=['bnb8', 'adamw'])
    return ap.parse_args()


class Tok:
    """DeBERTa-v3 spm 직접(이 venv의 transformers 5.24는 spm → fast 변환에 protobuf/tiktoken이 없어 실패). [CLS]=1 · [SEP]=2 · [PAD]=0."""
    def __init__(self, base, maxlen):
        import sentencepiece as spm
        self.sp = spm.SentencePieceProcessor(model_file=str(Path(base) / 'spm.model')); self.maxlen = maxlen
        assert [self.sp.id_to_piece(i) for i in range(3)] == ['[PAD]', '[CLS]', '[SEP]']

    def __call__(self, texts):
        return [[1] + ids[: self.maxlen - 2] + [2] for ids in self.sp.encode(list(texts))]


def make_batches(lens, budget, rng, longest_first=False):
    idx = np.arange(len(lens))
    if longest_first:
        order = idx[np.argsort(-lens, kind='stable')]
    else:
        order = rng.permutation(idx)
    chunks = [order[i:i + 4000] for i in range(0, len(order), 4000)]     # 덩어리 안에서 길이 정렬 → 패딩 줄임
    out = []
    for ch in chunks:
        ch = ch[np.argsort(-lens[ch], kind='stable')]
        cur, mx = [], 0
        for i in ch:
            m2 = max(mx, lens[i])
            if cur and m2 * (len(cur) + 1) > budget:
                out.append(cur); cur, mx = [], 0; m2 = lens[i]
            cur.append(int(i)); mx = m2
        if cur: out.append(cur)
    if not longest_first:
        perm = rng.permutation(len(out)); out = [out[i] for i in perm]
    return out


def collate(ids_list, rows, dev):
    L = max(len(ids_list[i]) for i in rows)
    x = torch.zeros((len(rows), L), dtype=torch.long); a = torch.zeros((len(rows), L), dtype=torch.long)
    for j, i in enumerate(rows):
        s = ids_list[i]; x[j, :len(s)] = torch.tensor(s); a[j, :len(s)] = 1
    return x.to(dev, non_blocking=True), a.to(dev, non_blocking=True)


def fam_mask_logits(logits, fam):
    """정답 무리 밖 열을 -inf로(무리 안 softmax)."""
    m = torch.as_tensor(FAM_OF, device=logits.device)[None, :] != fam[:, None]
    return logits.float().masked_fill(m, -1e4)


AMP = torch.bfloat16


@torch.no_grad()
def predict(model, ids_list, dev, budget):
    model.eval(); lens = np.array([len(s) for s in ids_list]); out = np.zeros((len(ids_list), len(CLASSES)), np.float32)
    for rows in make_batches(lens, budget * 2, np.random.RandomState(0), longest_first=True):
        x, a = collate(ids_list, rows, dev)
        with torch.autocast('cuda', dtype=AMP, enabled=dev.type == 'cuda'):
            out[rows] = model(input_ids=x, attention_mask=a).logits.float().cpu().numpy()
    model.train(); return out


def within_ba(logits, y12):
    """무리 안 BA(무리마다 class 평균 재현율), 무리 셋 평균도."""
    r = {}
    for f, fam in enumerate(FAMS):
        cols = np.flatnonzero(FAM_OF == f); m = np.isin(y12, cols)
        if m.sum() == 0: continue
        p = cols[logits[m][:, cols].argmax(1)]; yy = y12[m]
        r[fam] = round(float(np.mean([(p[yy == c] == c).mean() for c in cols if (yy == c).any()])), 4)
    r['mean'] = round(float(np.mean([r[f] for f in FAMS if f in r])), 4); return r


def main():
    global AMP
    a = get_args(); AMP = torch.float16 if a.amp == 'fp16' else torch.bfloat16; out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    dev = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    tok = Tok(a.base, a.maxlen)
    # ---- 데이터 ----
    ad = pd.read_parquet(a.rows, columns=['text', 'model', 'prompt_group'])
    ad = ad[ad.model.isin(CLASSES)].reset_index(drop=True)
    g = ad.prompt_group.astype(str).map(lambda s: int(hashlib.md5(s.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF)
    isdev = (g < a.dev_frac).values
    d_dev = ad[isdev].sample(n=min(a.dev_n, int(isdev.sum())), random_state=0).reset_index(drop=True)
    d_tr = ad[~isdev].sample(frac=1.0, random_state=a.seed).reset_index(drop=True)
    if a.limit: d_tr = d_tr.iloc[:a.limit]
    cmap = {c: i for i, c in enumerate(CLASSES)}
    ytr = d_tr.model.map(cmap).values; ydev = d_dev.model.map(cmap).values
    tr_csv = pd.read_csv(a.train_csv); off_y = tr_csv.model.map(cmap)
    off_rows = np.flatnonzero(off_y.notna().values)
    if a.official_n: off_rows = off_rows[:a.official_n]
    off_y12 = off_y.values[off_rows].astype(int)
    log(f'rows train {len(d_tr)} dev {len(d_dev)} official(무리 셋) {len(off_rows)} classes {CLASSES}')
    log('train counts', np.bincount(ytr, minlength=12).tolist())
    ids_tr = tok(d_tr.text.fillna('').astype(str).values); ids_dev = tok(d_dev.text.fillna('').astype(str).values)
    ids_all = tok(tr_csv.text.fillna('').astype(str).values); ids_off = [ids_all[i] for i in off_rows]
    lens = np.array([len(s) for s in ids_tr]); log(f'tok len p50 {np.median(lens):.0f} p99 {np.percentile(lens, 99):.0f} max {lens.max()} (cut {a.maxlen})')
    # 무리 안 class 균형 무게
    cnt = np.bincount(ytr, minlength=12).astype(float); wts = np.zeros(12)
    for f in range(len(FAMS)):
        cols = np.flatnonzero(FAM_OF == f); wts[cols] = cnt[cols].sum() / (len(cols) * np.maximum(cnt[cols], 1))
    wts_t = torch.tensor(wts, dtype=torch.float32, device=dev)
    fam_t = torch.as_tensor(FAM_OF[ytr], device=dev)
    # ---- 모델 ----
    from transformers import AutoModelForSequenceClassification
    model = AutoModelForSequenceClassification.from_pretrained(a.base, num_labels=len(CLASSES), dtype=torch.float32).to(dev)  # H24: fp32 마스터(5.x dtype auto면 fp16으로 올라와 GradScaler 실패)
    if a.grad_ckpt: model.gradient_checkpointing_enable()
    final = out / 'final_bf16.safetensors'
    if a.score_only:
        from safetensors.torch import load_file
        model.load_state_dict({k: v.float() for k, v in load_file(str(final)).items()}); log('score_only: loaded', final)
    else:
        if a.optim == 'bnb8':
            import bitsandbytes as bnb
            opt = bnb.optim.AdamW8bit(model.parameters(), lr=a.lr, betas=(0.9, 0.98), eps=1e-6, weight_decay=0.01)
        else:
            opt = torch.optim.AdamW(model.parameters(), lr=a.lr, betas=(0.9, 0.98), eps=1e-6, weight_decay=0.01)
        scaler = torch.amp.GradScaler('cuda', enabled=a.amp == 'fp16')
        rng = np.random.RandomState(a.seed)
        batches = []
        for ep in range(math.ceil(a.epochs)):
            b = make_batches(lens, a.tok_budget, rng, longest_first=a.smoke_longest)
            if ep + 1 > a.epochs: b = b[:int(len(b) * (a.epochs - ep))]
            batches += b
        total = len(batches) // a.accum
        if a.max_steps: total = min(total, a.max_steps)
        state = dict(step=0, total=total, planned=total, curve=[], sps=None, fit_total=None)
        ck = out / 'ckpt.pt'
        if ck.exists():
            s = torch.load(ck, map_location='cpu', weights_only=False)
            model.load_state_dict(s['model']); opt.load_state_dict(s['opt']); state = s['state']
            log(f"resume step {state['step']}/{state['total']}")
        sched_total = lambda: max(state['total'], 1)
        warm = lambda: max(1, int(a.warmup * sched_total()))
        lr_at = lambda st: a.lr * (st / warm() if st < warm() else max(0.0, (sched_total() - st) / max(1, sched_total() - warm())))
        def evals_at():
            return sorted({max(1, int(sched_total() * q)) for q in (0.25, 0.5, 0.75, 1.0)})
        def do_eval(st):
            te = time.time()
            lg_dev = predict(model, ids_dev, dev, a.tok_budget); lg_off = predict(model, ids_off, dev, a.tok_budget)
            rec = dict(step=st, total=state['total'], dev=within_ba(lg_dev, ydev), official=within_ba(lg_off, off_y12), sec=round(time.time() - te, 1))
            state['curve'].append(rec); log('eval', json.dumps(rec))
            (out / 'curve.json').write_text(json.dumps(state['curve'], indent=1))
        model.train(); t_run = time.time(); st0 = state['step']; run_loss = []
        while state['step'] < state['total']:
            st = state['step']
            for gq in opt.param_groups: gq['lr'] = lr_at(st)
            for k in range(a.accum):
                rows = batches[st * a.accum + k]
                x, am = collate(ids_tr, rows, dev); yy = torch.as_tensor(ytr[rows], device=dev)
                with torch.autocast('cuda', dtype=AMP, enabled=dev.type == 'cuda'):
                    lg = model(input_ids=x, attention_mask=am).logits
                loss = torch.nn.functional.cross_entropy(fam_mask_logits(lg, fam_t[rows]), yy, weight=wts_t) / a.accum
                scaler.scale(loss).backward(); run_loss.append(float(loss) * a.accum)
            scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True)
            state['step'] = st = st + 1
            if st % 20 == 0 or st <= 3:
                el = time.time() - t_run; sps = el / max(1, st - st0)
                log(f'step {st}/{state["total"]} loss {np.mean(run_loss[-40:]):.4f} lr {lr_at(st):.2e} {sps:.3f}s/step '
                    f'mem {torch.cuda.max_memory_allocated() / 2**30 if dev.type == "cuda" else 0:.2f}GB')
            # 시간 맞춤: 40 step 뒤 한 번, deadline 안에 끝나도록 total을 줄임(평가 4번 · 저장 몫 600 s 남김)
            if a.deadline and state['fit_total'] is None and st - st0 >= 40:
                sps = (time.time() - t_run) / (st - st0); room = a.deadline - time.time() - 600
                fit = st + int(room / sps * 0.95)
                state['sps'] = round(sps, 4); state['fit_total'] = min(state['total'], fit)
                if fit < state['total']:
                    log(f'time-fit: {sps:.3f}s/step, total {state["total"]} → {fit} ({fit / state["total"]:.2%} of planned)'); state['total'] = fit
                else:
                    log(f'time-fit: {sps:.3f}s/step, planned {state["total"]} fits (est {state["total"] * sps / 60:.0f} min)')
            if st in evals_at(): do_eval(st)
            if a.ckpt_every and st % a.ckpt_every == 0 and st < state['total']:
                torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), state=state), str(ck) + '.tmp'); os.replace(str(ck) + '.tmp', ck)
                log('ckpt', st)
            if a.deadline and time.time() > a.deadline:
                log(f'deadline: stop at step {st}/{state["total"]}'); state['stopped_early'] = True
                break
        if not state['curve'] or state['curve'][-1]['step'] != state['step']: do_eval(state['step'])
        from safetensors.torch import save_file
        save_file({k: v.detach().to(torch.bfloat16).contiguous().cpu() for k, v in model.state_dict().items()}, str(final))
        (out / 'meta.json').write_text(json.dumps(dict(args=vars(a), classes=CLASSES, n_train=len(d_tr), n_dev=len(d_dev), state={k: v for k, v in state.items() if k != 'curve'},
                                                       train_minutes=round((time.time() - t_run) / 60, 1)), indent=1, default=str))
        log('saved', final)
    # ---- 읽기: train 2,699행 전부 + dev ----
    lg_all = predict(model, ids_all, dev, a.tok_budget); lg_dev = predict(model, ids_dev, dev, a.tok_budget)
    np.savez_compressed(out / 'train_logits.npz', ids=tr_csv.id.astype(str).values, logits=lg_all, classes=np.array(CLASSES))
    np.savez_compressed(out / 'dev_logits.npz', logits=lg_dev, y=ydev, classes=np.array(CLASSES))
    log('official within BA', within_ba(lg_all[off_rows], off_y12), 'dev', within_ba(lg_dev, ydev))
    log('scored', out / 'train_logits.npz')


if __name__ == '__main__':
    main()
