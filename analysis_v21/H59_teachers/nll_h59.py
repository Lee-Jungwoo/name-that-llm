"""v21-H59 PC: per-token NLL of train rows under one Qwen3.5-9B GGUF (Q4_K_M) loaded into HF Qwen3_5ForCausalLM.
GGUF tensors are dequantized with gguf-py (0.19.0), mapped back to HF layout by g2hf.py (checked against HF base in r76_tensors.py),
then decoder Linear weights go to bitsandbytes NF4 (bf16 compute); embed / lm_head / norms / linear-attn small params stay bf16 (A_log, dt_bias fp32).
  python nll_h59.py --gguf F.gguf --name opus --cfg qwen35_9b_config.json --tok TOKDIR --csv train.csv --ids rows_h59.txt --out OUT.npz
       [--max_tok 256] [--bs 8] [--device cuda:0] [--quant nf4|none] [--stop_min 14] [--limit N]
Output npz: ids, ntok, lp (n, max_tok-1) float16 token log-probs (pad 0), ent_mean, top1 (fraction of argmax hits), name, gguf, done.
Mid checks: a log line + partial save every 200 rows (resume from OUT.part.npz). Time guard --stop_min: stops after that many minutes
of scoring (rows done are kept; judge uses rows present in every model). Sanity: base-type model mean NLL/token must be < 6 nats
(prints '== H59 NLL SANITY FAIL' and exits 3 otherwise: mapping broken)."""
import argparse, json, os, sys, time
from pathlib import Path
import numpy as np, pandas as pd, torch
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE)); import g2hf  # noqa: E402
from gguf import GGUFReader, quants  # noqa: E402

p = argparse.ArgumentParser()
for a in ('--gguf', '--name', '--cfg', '--tok', '--csv', '--ids', '--out'): p.add_argument(a)
p.add_argument('--max_tok', type=int, default=256); p.add_argument('--bs', type=int, default=8); p.add_argument('--device', default='cuda:0')
p.add_argument('--quant', default='nf4'); p.add_argument('--layers', type=int, default=0); p.add_argument('--dtype', default=''); p.add_argument('--stop_min', type=float, default=14.0); p.add_argument('--limit', type=int, default=0)
a = p.parse_args(); dev = torch.device(a.device); t_start = time.time()

from transformers import AutoTokenizer  # noqa: E402
from transformers.models.qwen3_5 import modeling_qwen3_5 as MQ  # noqa: E402
from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig  # noqa: E402
cj = json.load(open(a.cfg)); tc = dict(cj['text_config']); tc.pop('model_type', None)
if a.layers:   # R80 dry-run only: first N layers of the real file (no sanity meaning)
    tc['num_hidden_layers'] = a.layers; tc['layer_types'] = tc['layer_types'][:a.layers]
cfg = Qwen3_5TextConfig(**tc); cfg.tie_word_embeddings = False
gc = dict(nk=cfg.linear_num_key_heads, nv=cfg.linear_num_value_heads, dk=cfg.linear_key_head_dim, dv=cfg.linear_value_head_dim)

# ---- model skeleton on meta, decoder Linear -> NF4 ----
with torch.device('meta'):
    model = MQ.Qwen3_5ForCausalLM(cfg)
if a.quant == 'nf4':
    import bitsandbytes as bnb
    for name, mod in list(model.model.layers.named_modules()):
        for cn, ch in list(mod.named_children()):
            if isinstance(ch, torch.nn.Linear):
                setattr(mod, cn, bnb.nn.Linear4bit(ch.in_features, ch.out_features, bias=ch.bias is not None, compute_dtype=torch.bfloat16,
                                                   quant_type='nf4', compress_statistics=True, device='meta'))
DT = torch.bfloat16 if (dev.type == 'cuda' or a.dtype == 'bf16') else torch.float32
FP32 = ('linear_attn.A_log', 'linear_attn.dt_bias')


def put(key, arr):
    mod_name, pname = key.rsplit('.', 1); mod = model.get_submodule(mod_name); t = torch.from_numpy(np.ascontiguousarray(arr))
    old = getattr(mod, pname); assert tuple(old.shape) == tuple(t.shape), (key, tuple(old.shape), tuple(t.shape))
    if a.quant == 'nf4' and isinstance(mod, bnb.nn.Linear4bit) and pname == 'weight':
        w = bnb.nn.Params4bit(t.to(torch.bfloat16), requires_grad=False, quant_type='nf4', compress_statistics=True)
        mod.weight = w.to(dev)
    else:
        dt = torch.float32 if key.endswith(FP32) else DT
        setattr(mod, pname, torch.nn.Parameter(t.to(dtype=dt, device=dev), requires_grad=False))


rd = GGUFReader(a.gguf); seen = set(); t0 = time.time()
for tn in rd.tensors:
    g = tn.name
    if g.startswith('blk.') and int(g.split('.')[1]) >= cfg.num_hidden_layers: continue   # MTP block (kimi blk.32)
    key = g2hf.hf_name(g)
    if key is None: raise SystemExit(f'unmapped tensor {g}')
    shape = [int(x) for x in reversed(tn.shape.tolist())]
    isq = tn.tensor_type.name not in ('F32', 'F16', 'BF16')
    if g in ('token_embd.weight', 'output.weight'):   # 248,320 rows: dequant in row chunks straight into one DT tensor (RAM peak; no transform)
        out = torch.empty(shape, dtype=DT); CH = 8192
        for r0 in range(0, shape[0], CH):
            blk = tn.data[r0:r0 + CH]
            out[r0:r0 + CH] = torch.from_numpy(quants.dequantize(blk, tn.tensor_type).reshape(-1, shape[1]) if isq else np.asarray(blk, np.float32))
        mod_name, pname = key.rsplit('.', 1); mod = model.get_submodule(mod_name)
        assert tuple(getattr(mod, pname).shape) == tuple(out.shape), (key, out.shape)
        setattr(mod, pname, torch.nn.Parameter(out.to(dev), requires_grad=False)); del out; seen.add(key); continue
    x = quants.dequantize(tn.data, tn.tensor_type).reshape(shape) if isq else np.asarray(tn.data, np.float32).reshape(shape)
    put(key, g2hf.to_hf(g, x, gc)); seen.add(key)
need = {k for k, _ in model.named_parameters()}
miss = sorted(need - seen); assert not miss, f'missing params {miss[:8]} ({len(miss)})'
model.model.rotary_emb = MQ.Qwen3_5TextRotaryEmbedding(config=cfg).to(dev)
model.eval()
print(f'loaded {a.name} {len(seen)} tensors in {time.time()-t0:.0f}s; gpu {torch.cuda.memory_allocated()/2**30 if dev.type=="cuda" else 0:.2f} GiB', flush=True)

# ---- data ----
tok = AutoTokenizer.from_pretrained(a.tok)
df = pd.read_csv(a.csv); df['id'] = df['id'].astype(str)
if a.ids: keep = [s.strip() for s in open(a.ids) if s.strip()]; df = df.set_index('id').loc[keep].reset_index()
if a.limit: df = df.iloc[:a.limit]
N = len(df); BOS = 248044   # <|endoftext|> as the start context (Qwen has no BOS)
enc = [[BOS] + tok(t, add_special_tokens=False)['input_ids'][:a.max_tok - 1] for t in df.text.fillna('').astype(str)]
K = a.max_tok - 1
LP = np.zeros((N, K), np.float16); ENT = np.full(N, np.nan, np.float32); TOP1 = np.full(N, np.nan, np.float32); NT = np.zeros(N, np.int32); done = np.zeros(N, bool)
part = a.out + '.part.npz'
if os.path.exists(part):
    z = np.load(part); LP, ENT, TOP1, NT, done = z['lp'], z['ent'], z['top1'], z['ntok'], z['done']; print('resume', int(done.sum()), flush=True)
order = [i for i in np.argsort([-len(e) for e in enc]) if not done[i]]   # longest first: OOM shows up at once


def save(path):
    np.savez(path, ids=np.array(df.id.tolist(), dtype=str), ntok=NT, lp=LP, ent=ENT, top1=TOP1, done=done, name=a.name, gguf=os.path.basename(a.gguf))


t1 = time.time(); n = 0; stopped = ''; nll_sum = 0.0; tok_sum = 0
with torch.no_grad():
    for s in range(0, len(order), a.bs):
        if (time.time() - t1) / 60 > a.stop_min: stopped = f'stop_min {a.stop_min}'; break
        idx = order[s:s + a.bs]; L = max(len(enc[i]) for i in idx)
        ids = torch.full((len(idx), L), BOS, dtype=torch.long); att = torch.zeros((len(idx), L), dtype=torch.long)
        for r, i in enumerate(idx): ids[r, :len(enc[i])] = torch.tensor(enc[i]); att[r, :len(enc[i])] = 1
        ids, att = ids.to(dev), att.to(dev)
        h = model.model(input_ids=ids, attention_mask=att, use_cache=False).last_hidden_state[:, :-1]
        for r, i in enumerate(idx):
            k = len(enc[i]) - 1
            if k < 1: NT[i] = 0; done[i] = True; continue
            lg = model.lm_head(h[r, :k]).float(); ls = torch.log_softmax(lg, -1); tg = ids[r, 1:k + 1]
            lp = ls.gather(-1, tg[:, None])[:, 0]
            LP[i, :k] = lp.cpu().numpy().astype(np.float16); NT[i] = k
            ENT[i] = float(-(ls.exp() * ls).sum(-1).mean()); TOP1[i] = float((ls.argmax(-1) == tg).float().mean())
            nll_sum -= float(lp.sum()); tok_sum += k; done[i] = True
        n += len(idx)
        if n % 200 < a.bs or s + a.bs >= len(order):
            save(part); el = time.time() - t1
            print(f'{a.name} {int(done.sum())}/{N} {el:.0f}s {el/max(n,1):.3f}s/row nll/tok {nll_sum/max(tok_sum,1):.3f} peak {torch.cuda.max_memory_allocated()/2**30 if dev.type=="cuda" else 0:.2f}GiB', flush=True)
        if not a.layers and tok_sum > 2000 and nll_sum / tok_sum > 6.0:
            print(f'== H59 NLL SANITY FAIL {a.name} nll/tok {nll_sum/tok_sum:.3f} > 6 (mapping broken?)', flush=True); save(part); sys.exit(3)
save(a.out)
if os.path.exists(part): os.remove(part)
print(f'== H59 NLL DONE {a.name} rows {int(done.sum())}/{N} nll/tok {nll_sum/max(tok_sum,1):.3f} score {time.time()-t1:.0f}s total {time.time()-t_start:.0f}s stopped {stopped!r}', flush=True)
