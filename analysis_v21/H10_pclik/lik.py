"""v21-H10 PC: 열린 베이스 LM 우도 특징(글마다 토큰 log-prob 통계) — train 2,699행(P0) 또는 test.
    python lik.py --model DIR --csv data/name-that-llm/train.csv --out OUT.npz [--max_tok 512] [--bs 8]
특징 12개: lp 평균 · 표준편차 · p10 · p50 · p90, 엔트로피 평균, lp + 엔트로피 평균(놀람 − 기대), top1 · top5 적중률, rank 로그 평균, log 토큰 수, 첫 64토큰 lp 평균.
200글마다 부분 저장(이어 하기)."""
import argparse, os, time, numpy as np, pandas as pd, torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
p = argparse.ArgumentParser(); p.add_argument('--model'); p.add_argument('--csv'); p.add_argument('--out')
p.add_argument('--max_tok', type=int, default=512); p.add_argument('--bs', type=int, default=8); p.add_argument('--limit', type=int, default=0)
a = p.parse_args()
df = pd.read_csv(a.csv); df = df.iloc[:a.limit] if a.limit else df
tok = AutoTokenizer.from_pretrained(a.model); tok.padding_side = 'right'
if tok.pad_token is None: tok.pad_token = tok.eos_token
m = AutoModelForCausalLM.from_pretrained(a.model, quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4', bnb_4bit_compute_dtype=torch.bfloat16), device_map={'': 0}, dtype=torch.bfloat16).eval()
print('loaded', torch.cuda.memory_allocated() / 2**30, 'GiB', flush=True)
enc = [tok(t, add_special_tokens=False)['input_ids'][:a.max_tok - 1] for t in df.text.fillna('').astype(str)]
bos = tok.bos_token_id if tok.bos_token_id is not None else tok.eos_token_id
enc = [[bos] + e for e in enc]
NF = 12; F = np.full((len(df), NF), np.nan, np.float32); part = a.out + '.part.npz'; done = np.zeros(len(df), bool)
if os.path.exists(part):
    z = np.load(part); F, done = z['F'], z['done']; print('resume', done.sum(), flush=True)
order = [i for i in np.argsort([len(e) for e in enc]) if not done[i]]
t0 = time.time(); n = 0
with torch.no_grad():
    for s in range(0, len(order), a.bs):
        idx = order[s:s + a.bs]; L = max(len(enc[i]) for i in idx)
        ids = torch.full((len(idx), L), tok.pad_token_id); att = torch.zeros((len(idx), L), dtype=torch.long)
        for r, i in enumerate(idx): ids[r, :len(enc[i])] = torch.tensor(enc[i]); att[r, :len(enc[i])] = 1
        ids, att = ids.cuda(), att.cuda()
        lg = m(input_ids=ids, attention_mask=att).logits[:, :-1].float()
        ls = torch.log_softmax(lg, -1); tgt = ids[:, 1:]
        lp = ls.gather(-1, tgt[..., None])[..., 0]; ent = -(ls.exp() * ls).sum(-1)
        rank = (ls > lp[..., None]).sum(-1)
        for r, i in enumerate(idx):
            k = len(enc[i]) - 1
            if k < 1: F[i] = 0; done[i] = True; continue
            x = lp[r, :k].cpu().numpy(); e = ent[r, :k].cpu().numpy(); rk = rank[r, :k].cpu().numpy()
            F[i] = [x.mean(), x.std(), np.percentile(x, 10), np.median(x), np.percentile(x, 90), e.mean(), (x + e).mean(),
                    (rk == 0).mean(), (rk < 5).mean(), np.log1p(rk).mean(), np.log(k), x[:64].mean()]
            done[i] = True
        n += len(idx); del lg, ls
        if n % 200 < a.bs or s + a.bs >= len(order):
            np.savez(part, F=F, done=done); print(f'{n}/{len(order)} {time.time()-t0:.0f}s peak {torch.cuda.max_memory_allocated()/2**30:.2f}GiB', flush=True)
np.savez(a.out, F=F, ids=df.id.astype(str).values, names=np.array(['lp_mean','lp_std','lp_p10','lp_p50','lp_p90','ent_mean','lp_plus_ent','top1','top5','logrank','log_ntok','lp_first64']), model=a.model)
os.remove(part); print('== H10 LIK DONE', len(df), f'{time.time()-t0:.0f}s', flush=True)
