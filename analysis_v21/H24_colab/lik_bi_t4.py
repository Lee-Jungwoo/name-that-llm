"""v21-H24 Colab T4 사본(H40 pc/lik_bi.py 그대로 + --dtype 스위치 하나: T4(sm75)에 bf16 없음 → fp16 계산).
원본: v21-H40 R2B-05 PC: BiScope 역방향 CE 탐침. v21-H10 lik.py(b03853e 판)와 같은 읽기에 역방향 gather 2줄만 더함.
    python lik_bi.py --model DIR --csv data/name-that-llm/train.csv --out OUT.npz [--max_tok 512] [--bs 8] [--limit N]
위치 t의 분포 ls[t] = log_softmax(logits[t]) (입력 ids[t], 다음 ids[t+1]을 예측)에서
  fwd[t]  = ls[t, ids[t+1]]   (H10과 같음)
  bwd[t]  = ls[t, ids[t]]     (BiScope: 방금 읽은 입력 토큰을 다시 내놓을 확률, t ≥ 1)
  bwd2[t] = ls[t, ids[t-1]]   (한 칸 더 앞, t ≥ 2)
특징 22개 = H10 12개(fwd) + 역방향 10개. 200글마다 부분 저장(이어 하기).
"""
import argparse, os, time, numpy as np, pandas as pd, torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
p = argparse.ArgumentParser(); p.add_argument('--model'); p.add_argument('--csv'); p.add_argument('--out')
p.add_argument('--max_tok', type=int, default=512); p.add_argument('--bs', type=int, default=8); p.add_argument('--limit', type=int, default=0); p.add_argument('--dtype', default='bf16', choices=['bf16', 'fp16'])
a = p.parse_args(); DT = torch.float16 if a.dtype == 'fp16' else torch.bfloat16
df = pd.read_csv(a.csv); df = df.iloc[:a.limit] if a.limit else df
tok = AutoTokenizer.from_pretrained(a.model); tok.padding_side = 'right'
if tok.pad_token is None: tok.pad_token = tok.eos_token
m = AutoModelForCausalLM.from_pretrained(a.model, quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4', bnb_4bit_compute_dtype=DT), device_map={'': 0}, dtype=DT).eval()
print('loaded', torch.cuda.memory_allocated() / 2**30, 'GiB', flush=True)
enc = [tok(t, add_special_tokens=False)['input_ids'][:a.max_tok - 1] for t in df.text.fillna('').astype(str)]
bos = tok.bos_token_id if tok.bos_token_id is not None else tok.eos_token_id
enc = [[bos] + e for e in enc]
NAMES = ['lp_mean', 'lp_std', 'lp_p10', 'lp_p50', 'lp_p90', 'ent_mean', 'lp_plus_ent', 'top1', 'top5', 'logrank', 'log_ntok', 'lp_first64',
         'bwd_mean', 'bwd_std', 'bwd_p10', 'bwd_p50', 'bwd_p90', 'bwd2_mean', 'bwd2_std', 'bwd_minus_fwd', 'bwd_fwd_corr', 'bwd_first64']
NF = len(NAMES); F = np.full((len(df), NF), np.nan, np.float32); part = a.out + '.part.npz'; done = np.zeros(len(df), bool)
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
        bw = ls.gather(-1, ids[:, :-1, None])[..., 0]                      # BiScope 줄 1: 입력 토큰 x_t
        bw2 = ls[:, 1:].gather(-1, ids[:, :-2, None])[..., 0]              # BiScope 줄 2: 한 칸 앞 x_{t-1}
        for r, i in enumerate(idx):
            k = len(enc[i]) - 1
            if k < 3: F[i] = 0; done[i] = True; continue
            x = lp[r, :k].cpu().numpy(); e = ent[r, :k].cpu().numpy(); rk = rank[r, :k].cpu().numpy()
            b = bw[r, 1:k].cpu().numpy(); b2 = bw2[r, 1:k - 1].cpu().numpy()   # t ≥ 1 (BOS 입력 뺌) · t ≥ 2
            xf = x[1:]
            F[i] = [x.mean(), x.std(), np.percentile(x, 10), np.median(x), np.percentile(x, 90), e.mean(), (x + e).mean(),
                    (rk == 0).mean(), (rk < 5).mean(), np.log1p(rk).mean(), np.log(k), x[:64].mean(),
                    b.mean(), b.std(), np.percentile(b, 10), np.median(b), np.percentile(b, 90), b2.mean(), b2.std(),
                    (b - xf).mean(), float(np.corrcoef(b, xf)[0, 1]) if b.std() > 0 and xf.std() > 0 else 0.0, b[:64].mean()]
            done[i] = True
        n += len(idx); del lg, ls
        if n % 200 < a.bs or s + a.bs >= len(order):
            np.savez(part, F=F, done=done); print(f'{n}/{len(order)} {time.time()-t0:.0f}s peak {torch.cuda.max_memory_allocated()/2**30:.2f}GiB', flush=True)
np.savez(a.out, F=F, ids=df.id.astype(str).values, names=np.array(NAMES), model=a.model)
os.remove(part); print('== H40 BISCOPE DONE', len(df), f'{time.time()-t0:.0f}s', flush=True)
