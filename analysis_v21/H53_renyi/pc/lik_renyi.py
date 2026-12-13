"""v21-H53 PC(비교용): Qwen3-8B-Base NF4 토큰마다 정확한 다중척도 Rényi 엔트로피 흔적. v21-H40 lik_bi.py · H10 lik.py와 같은 읽기.
    python lik_renyi.py --model DIR --csv data/name-that-llm/train.csv --out OUT.npz [--max_tok 512] [--bs 4] [--limit N]
위치 t의 분포 ls = log_softmax(logits[t]) (다음 토큰 ids[t+1]을 예측)에서 토큰마다 8값(float16):
  lp = ls[ids[t+1]], h = −Σ p ls (Shannon), m2 = Σ p ls² (= E[logp²], V1 흔적과 같은 정의), rank,
  H_α = logsumexp(α · ls) / (1 − α)  (α = 0.5, 2, 5),  H_∞ = −max ls.
글마다 순서대로 이어 붙여 tok (Ntok, 8) · offsets 저장. 200글마다 부분 저장(이어 하기, 체크포인트). 메모리: 행마다 따로 float32 log_softmax.
"""
import argparse, os, time, numpy as np, pandas as pd, torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
p = argparse.ArgumentParser(); p.add_argument('--model'); p.add_argument('--csv'); p.add_argument('--out')
p.add_argument('--max_tok', type=int, default=512); p.add_argument('--bs', type=int, default=4); p.add_argument('--limit', type=int, default=0)
a = p.parse_args()
df = pd.read_csv(a.csv); df = df.iloc[:a.limit] if a.limit else df
tok = AutoTokenizer.from_pretrained(a.model); tok.padding_side = 'right'
if tok.pad_token is None: tok.pad_token = tok.eos_token
m = AutoModelForCausalLM.from_pretrained(a.model, quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4', bnb_4bit_compute_dtype=torch.bfloat16), device_map={'': 0}, dtype=torch.bfloat16).eval()
print('loaded', torch.cuda.memory_allocated() / 2**30, 'GiB', flush=True)
enc = [tok(t, add_special_tokens=False)['input_ids'][:a.max_tok - 1] for t in df.text.fillna('').astype(str)]
bos = tok.bos_token_id if tok.bos_token_id is not None else tok.eos_token_id
enc = [[bos] + e for e in enc]
N = len(df); TR = [None] * N; part = a.out + '.part.npz'; done = np.zeros(N, bool)
if os.path.exists(part):
    z = np.load(part, allow_pickle=True); done = z['done']
    for i, t in zip(np.flatnonzero(done), z['tr']): TR[i] = t
    print('resume', done.sum(), flush=True)
order = [i for i in np.argsort([len(e) for e in enc]) if not done[i]]
t0 = time.time(); n = 0


def save_part():
    np.savez(part, done=done, tr=np.array([TR[i] for i in np.flatnonzero(done)], dtype=object))


with torch.no_grad():
    for s in range(0, len(order), a.bs):
        idx = order[s:s + a.bs]; L = max(len(enc[i]) for i in idx)
        ids = torch.full((len(idx), L), tok.pad_token_id); att = torch.zeros((len(idx), L), dtype=torch.long)
        for r, i in enumerate(idx): ids[r, :len(enc[i])] = torch.tensor(enc[i]); att[r, :len(enc[i])] = 1
        ids, att = ids.cuda(), att.cuda()
        out = m(input_ids=ids, attention_mask=att).logits
        for r, i in enumerate(idx):
            k = len(enc[i]) - 1
            if k < 1: TR[i] = np.zeros((0, 8), np.float16); done[i] = True; continue
            ls = torch.log_softmax(out[r, :k].float(), -1); tg = ids[r, 1:k + 1]
            lp = ls.gather(-1, tg[:, None])[:, 0]; pr = ls.exp()
            h = -(pr * ls).sum(-1); m2 = (pr * ls * ls).sum(-1); rank = (ls > lp[:, None]).sum(-1).float()
            hr = [torch.logsumexp(al * ls, -1) / (1 - al) for al in (0.5, 2.0, 5.0)]; hinf = -ls.max(-1).values
            TR[i] = torch.stack([lp, h, m2, rank] + hr + [hinf], 1).cpu().numpy().astype(np.float16); done[i] = True
            del ls, pr
        n += len(idx); del out
        if n % 200 < a.bs or s + a.bs >= len(order):
            save_part(); print(f'{n}/{len(order)} {time.time()-t0:.0f}s peak {torch.cuda.max_memory_allocated()/2**30:.2f}GiB', flush=True)
off = np.zeros(N + 1, np.int64); off[1:] = np.cumsum([len(t) for t in TR])
np.savez_compressed(a.out, tok=np.concatenate(TR), offsets=off, ids=df.id.astype(str).values,
                    cols=np.array(['lp', 'h', 'm2', 'rank', 'H0.5', 'H2', 'H5', 'Hinf']), model=a.model, max_tok=a.max_tok)
os.remove(part); print('== H53 RENYI DONE', N, f'{time.time()-t0:.0f}s', flush=True)
