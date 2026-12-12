"""v21-H32 K4 조건부 우도(Bayesian ICL) 채점 — PC RTX 3060 또는 Colab T4. 학습 0. design.md K4-2 · K4-5.

    python icl_lik.py --model DIR --csv data/name-that-llm/train.csv --plan out/v21/H32/k4/icl_plan.json \
        --out out/v21/H32/k4/icl_scores.npz [--budget_min 55] [--bs 4] [--limit_rows 0]

열(job) 순서: ① 주 대상(low) 팔 A → ② 같은 행 U(예시 없음) → ③ 같은 행 팔 B → ④ 나머지 행 팔 A(GPT → Gemini → Claude).
열마다 대상 토큰(앞 192) 평균 · 합 log p. 배치마다 부분 저장, 시간 가드를 넘으면 그 자리에서 멈추고 저장(끝난 열만 done).
"""
import argparse, hashlib, json, os, time
import numpy as np, pandas as pd, torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig

HEAD = 'Below are several texts written by the same AI model.\n\n'
p = argparse.ArgumentParser()
for k, d in [('--model', None), ('--csv', None), ('--plan', None), ('--out', None)]: p.add_argument(k, default=d)
p.add_argument('--budget_min', type=float, default=55); p.add_argument('--bs', type=int, default=4)
p.add_argument('--ex_tok', type=int, default=128); p.add_argument('--tgt_tok', type=int, default=192); p.add_argument('--limit_rows', type=int, default=0)
p.add_argument('--cpu', action='store_true', help='smoke only: no quant, CPU fp32')
a = p.parse_args()
T0 = time.time()
plan = json.load(open(a.plan)); rows = plan['rows'] if not a.limit_rows else plan['rows'][:a.limit_rows]
df = pd.read_csv(a.csv); txt = dict(zip(df.id.astype(str), df.text.fillna('').astype(str)))
cfg_sha = hashlib.sha256(open(os.path.join(a.model, 'config.json'), 'rb').read()).hexdigest()
tok = AutoTokenizer.from_pretrained(a.model)
dev = 'cpu' if a.cpu else 'cuda'
GPU = (lambda f, d=0.0: f() if not a.cpu else d)
if a.cpu: m = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.float32).eval()
else: m = AutoModelForCausalLM.from_pretrained(a.model, quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4', bnb_4bit_compute_dtype=torch.bfloat16),
                                              device_map={'': 0}, dtype=torch.bfloat16).eval()
print('loaded', round(GPU(lambda: torch.cuda.memory_allocated() / 2**30), 2), 'GiB config sha', cfg_sha[:12], flush=True)
E = lambda s: tok(s, add_special_tokens=False)['input_ids']
cache = {}
def ids_of(i, n):
    k = (i, n)
    if k not in cache: cache[k] = E(txt[i])[:n]
    return cache[k]
bos = [tok.bos_token_id if tok.bos_token_id is not None else tok.eos_token_id]
H = E(HEAD); SEP = E('\n\n')
def seq(ex_ids, tgt_id):
    s = bos + (H if ex_ids else [])
    for j, e in enumerate(ex_ids): s += E(f'### Text {j + 1}\n') + ids_of(e, a.ex_tok) + SEP
    s += E(f'### Text {len(ex_ids) + 1}\n'); t = ids_of(tgt_id, a.tgt_tok)
    return s + t, len(s), len(s) + len(t)

# jobs: (kind 0=A 1=U 2=B, row_i, class or '')
jobs = []
low = [i for i, r in enumerate(rows) if r['low']]
for i in low:
    for c in rows[i]['classes']: jobs.append((0, i, c))
for i in low: jobs.append((1, i, ''))
for i in low:
    for c in rows[i]['classes']: jobs.append((2, i, c))
for f in plan['meta']['fam_order']:
    for i, r in enumerate(rows):
        if r['fam'] == f and not r['low']:
            for c in r['classes']: jobs.append((0, i, c))
N = len(jobs); s_mean = np.full(N, np.nan, np.float32); s_sum = np.full(N, np.nan, np.float32); ntok = np.zeros(N, np.int32); done = np.zeros(N, bool)
kind = np.array([j[0] for j in jobs], np.int8); jrow = np.array([j[1] for j in jobs], np.int32); jcls = np.array([j[2] for j in jobs])
part = a.out + '.part.npz'
if os.path.exists(part):
    z = np.load(part); s_mean, s_sum, ntok, done = z['s_mean'], z['s_sum'], z['ntok'], z['done']; print('resume', int(done.sum()), flush=True)
def save(path, final=False):
    np.savez(path, s_mean=s_mean, s_sum=s_sum, ntok=ntok, done=done, kind=kind, row=jrow, cls=jcls, ids=np.array([r['id'] for r in rows]),
             idx=np.array([r['idx'] for r in rows]), elapsed=time.time() - T0, tokens=tok_count, gpu_s=gpu_s, cfg_sha=cfg_sha, model=a.model, final=final)
tok_count, gpu_s, stopped = 0, 0.0, False
todo = [k for k in range(N) if not done[k]]
print('jobs', N, 'todo', len(todo), 'low rows', len(low), flush=True)
with torch.no_grad():
    for s0 in range(0, len(todo), a.bs):
        if time.time() - T0 > a.budget_min * 60: stopped = True; print('budget stop at', s0, flush=True); break
        b = todo[s0:s0 + a.bs]; built = []
        for k in b:
            kd, i, c = jobs[k]; r = rows[i]
            ex = [] if kd == 1 else (r['exA'][c] if kd == 0 else plan['exB'][c])
            built.append(seq(ex, r['id']))
        L = max(len(x[0]) for x in built); t1 = time.time()
        ids = torch.full((len(b), L), tok.pad_token_id or bos[0]); att = torch.zeros((len(b), L), dtype=torch.long)
        for q, (sq, _, _) in enumerate(built): ids[q, :len(sq)] = torch.tensor(sq); att[q, :len(sq)] = 1
        ids, att = ids.to(dev), att.to(dev)
        hs = m.model(input_ids=ids, attention_mask=att).last_hidden_state
        for q, (sq, st, en) in enumerate(built):
            lg = m.lm_head(hs[q, st - 1:en - 1]).float(); lp = torch.log_softmax(lg, -1).gather(-1, ids[q, st:en, None])[:, 0]
            k = b[q]; s_mean[k] = lp.mean().item(); s_sum[k] = lp.sum().item(); ntok[k] = en - st; done[k] = True
            tok_count += len(sq)
        GPU(torch.cuda.synchronize, None); gpu_s += time.time() - t1
        if (s0 // a.bs) % 20 == 0:
            save(part); print(f'{s0 + len(b)}/{len(todo)} kinds_done {[int((done & (kind == x)).sum()) for x in range(3)]} '
                              f'{time.time() - T0:.0f}s tok/s {tok_count / max(gpu_s, 1e-9):.0f} peak {GPU(lambda: torch.cuda.max_memory_allocated() / 2**30):.2f}GiB', flush=True)
save(a.out, final=not stopped)
if os.path.exists(part): os.remove(part)
print(f'== H32 ICL DONE jobs {int(done.sum())}/{N} stopped {stopped} {time.time() - T0:.0f}s tok/s {tok_count / max(gpu_s, 1e-9):.0f}', flush=True)
