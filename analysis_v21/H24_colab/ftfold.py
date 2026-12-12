"""v21-H24 카드 b: 카드 a(adisak만 학습한 deberta-v3-base 무리 안 head)에서 B0 5 fold마다 train 무리 셋 행(학습 fold)으로 이어 학습 → 2,699행 정직 OOF 12열 로짓.
fold k: 가중치를 a로 되돌림 → fold ≠ k인 GPT · Claude · GLM 정답 행으로 --epochs 학습(무리 안 CE · 무리 안 class 균형 무게, fp16, AdamW, 선형 감소) → fold k 행 전부 읽기.
점검: fold마다 이어 학습 전 · 후 fold k 무리 안 BA(공식 행), curve.json. B0 분할 = judge_h20.load_base와 같은 식(prompt_id 정렬 → RandomState(0) 섞음 → i % 5).
  python ftfold.py --base <deberta-v3-base> --init <a/final_bf16.safetensors> --train_csv train.csv --out out/b [--epochs 2 --lr 1e-5]"""
import argparse, json, sys, time
from pathlib import Path
import numpy as np, pandas as pd, torch
sys.path.insert(0, str(Path(__file__).resolve().parent))
import enctrain_t4 as E  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument('--base', required=True); ap.add_argument('--init', required=True); ap.add_argument('--train_csv', required=True); ap.add_argument('--out', required=True)
ap.add_argument('--epochs', type=float, default=2.0); ap.add_argument('--lr', type=float, default=1e-5); ap.add_argument('--tok_budget', type=int, default=4096)
ap.add_argument('--maxlen', type=int, default=512); ap.add_argument('--seed', type=int, default=0); ap.add_argument('--folds', default='0,1,2,3,4')
a = ap.parse_args(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
E.AMP = torch.float16; dev = torch.device('cuda:0'); T0 = time.time()
log = lambda *x: print(f'[ft {time.time() - T0:7.1f}s]', *x, flush=True)
tr = pd.read_csv(a.train_csv)
P = np.array(sorted(tr.prompt_id.unique())); np.random.RandomState(0).shuffle(P)
fold = tr.prompt_id.map({p: i % 5 for i, p in enumerate(P)}).values.astype(int)
cmap = {c: i for i, c in enumerate(E.CLASSES)}; y12 = tr.model.map(cmap)
infam = y12.notna().values; y12 = y12.fillna(-1).astype(int).values
ids = E.Tok(a.base, a.maxlen)(tr.text.fillna('').astype(str).values)
lens = np.array([len(s) for s in ids])
from transformers import AutoModelForSequenceClassification
from safetensors.torch import load_file
init_sd = {k: v.float() for k, v in load_file(a.init).items()}
oof = np.full((len(tr), len(E.CLASSES)), np.nan, np.float32); curve = []
for k in [int(x) for x in a.folds.split(',')]:
    torch.manual_seed(a.seed + k); rng = np.random.RandomState(a.seed + k)
    model = AutoModelForSequenceClassification.from_pretrained(a.base, num_labels=len(E.CLASSES), dtype=torch.float32)
    model.load_state_dict(init_sd); model.to(dev)
    te = np.flatnonzero(fold == k); trn = np.flatnonzero((fold != k) & infam); te_off = te[infam[te]]
    pre = E.predict(model, [ids[i] for i in te_off], dev, a.tok_budget); ba_pre = E.within_ba(pre, y12[te_off])
    yt = y12[trn]; cnt = np.bincount(yt, minlength=12).astype(float); wts = np.zeros(12)
    for f in range(3):
        cols = np.flatnonzero(E.FAM_OF == f); wts[cols] = cnt[cols].sum() / (len(cols) * np.maximum(cnt[cols], 1))
    wts_t = torch.tensor(wts, dtype=torch.float32, device=dev); fam_t = torch.as_tensor(E.FAM_OF[y12], device=dev)
    batches = []
    for ep in range(int(np.ceil(a.epochs))):
        b = E.make_batches(lens[trn], a.tok_budget, rng)
        if ep + 1 > a.epochs: b = b[:int(len(b) * (a.epochs - ep))]
        batches += [[int(trn[j]) for j in bb] for bb in b]
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, betas=(0.9, 0.98), eps=1e-6, weight_decay=0.01)
    scaler = torch.amp.GradScaler('cuda'); total = len(batches); warm = max(1, int(0.1 * total)); model.train(); losses = []
    for st, rows in enumerate(batches):
        lr = a.lr * ((st + 1) / warm if st < warm else max(0.0, (total - st) / max(1, total - warm)))
        for g in opt.param_groups: g['lr'] = lr
        x, am = E.collate(ids, rows, dev); yy = torch.as_tensor(y12[rows], device=dev)
        with torch.autocast('cuda', dtype=torch.float16):
            lg = model(input_ids=x, attention_mask=am).logits
        loss = torch.nn.functional.cross_entropy(E.fam_mask_logits(lg, fam_t[rows]), yy, weight=wts_t)
        scaler.scale(loss).backward(); scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True); losses.append(float(loss))
        if (st + 1) % max(1, total // 4) == 0 or st + 1 == total:
            mid = E.predict(model, [ids[i] for i in te_off], dev, a.tok_budget)
            rec = dict(fold=k, step=st + 1, total=total, loss=round(float(np.mean(losses[-20:])), 4), official_fold=E.within_ba(mid, y12[te_off]))
            curve.append(rec); log('eval', json.dumps(rec))
    oof[te] = E.predict(model, [ids[i] for i in te], dev, a.tok_budget)
    post = E.within_ba(oof[te_off], y12[te_off]); curve.append(dict(fold=k, pre=ba_pre, post=post, n_train=len(trn), n_te=len(te)))
    log(f'fold {k}: n_train {len(trn)} steps {total} pre {ba_pre} post {post}')
    (out / 'curve_ft.json').write_text(json.dumps(curve, indent=1))  # measure_h22 미결 길은 a 꼴 curve.json만 읽음
    del model, opt; torch.cuda.empty_cache()
done = ~np.isnan(oof).any(1); log('rows with OOF', int(done.sum()), '/', len(tr))
np.savez_compressed(out / 'train_logits.npz', ids=tr.id.astype(str).values, logits=np.nan_to_num(oof), classes=np.array(E.CLASSES), done=done)
(out / 'meta.json').write_text(json.dumps(dict(args=vars(a), state=dict(stopped_early=False), minutes=round((time.time() - T0) / 60, 1)), indent=1))
log('official within BA (OOF, 무리 셋)', E.within_ba(oof[infam & done], y12[infam & done]))
