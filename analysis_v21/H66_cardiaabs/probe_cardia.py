"""v21-H66 K1 (PC 3060): honest abs-only OOF of the public CARDIA fold adapters (fcscardia/cardia-qwen3-lora-v1, Apache-2.0).
5 fold LoRA adapters x all 2,699 train rows on Qwen3-8B 4-bit NF4 (QLoRA base, fp16 compute), hidden states at depths 18 / 27 / 36
pooled in several candidate ways (the author's exact pooling is not public). After all units:
  G1  per row, cosine of each (adapter, pooling variant) feature to the PUBLIC oof_features row -> variant with the highest median
      best-adapter cosine; a row's OOF adapter = argmax cosine (fallback when G1 < 0.99: lowest true-class prob, v20-H7 judge rule).
  out abs-only log-probs of the row's OOF adapter head (head_fold{k}.pt norm_abs + head_abs, NO prompt-group centering), all 5x
      abs log-probs, rel without centering (reference only), the chosen variant's OOF features (fp16, for a server LR head).
LoRA is applied as forward hooks (out += scale * B(A(x))) on the 4-bit Linear modules - no merge, no peft needed. CPU dry-run with a
tiny random Qwen3 and fake adapters/heads: dryrun_h66.py (hook path == merged-weight path).

  python -u probe_cardia.py --src <unpacked dataset dir> --model_path <Qwen3-8B dir> --data data/name-that-llm --out <dir> --t0 <epoch>
"""
import argparse, gc, glob, json, os, re, sys, time
import numpy as np, pandas as pd, torch
from safetensors.torch import load_file

LABELS = ['claude-fable-5','claude-opus-4-6','claude-opus-4-8','claude-opus-5','claude-sonnet-5',
 'gemini-3.1-pro-preview','gemini-3.6-flash','gemini-3.7-flash','gemini-3.8-flash','glm-5.3','glm-5.3-flash',
 'gpt-5.5','gpt-5.6-luna','gpt-5.6-sol','gpt-5.6-terra','gpt-6-astra','kimi-k3','qwen3.8-max']
L2I = {l: i for i, l in enumerate(LABELS)}
DEPTHS = (18, 27, 36)
# pooling variants: (name, pool, final-norm on depth 36)
# v21-H66 addendum (before any P0b result): 6 -> 4 variants so feats_all.npy is 1.33 GB, not 2.0 GB (PC df 73 % at 14:5x)
VARIANTS = [('mean_all_post', 'mean_all', True), ('mean_nobos_post', 'mean_nobos', True), ('last_post', 'last', True),
            ('mean_nobos_pre', 'mean_nobos', False)]

p = argparse.ArgumentParser()
p.add_argument('--src', required=True); p.add_argument('--model_path', required=True); p.add_argument('--data', required=True)
p.add_argument('--out', required=True); p.add_argument('--t0', type=float, required=True); p.add_argument('--stop_h', type=float, default=1.0)
p.add_argument('--quarters', type=int, default=4); p.add_argument('--n_rows', type=int, default=0); p.add_argument('--bs', type=int, default=8)
p.add_argument('--max_len', type=int, default=512); p.add_argument('--device', default='cuda:0')
p.add_argument('--load', default='nf4', choices=['nf4', 'fp32'])   # fp32 = CPU dry-run only
a = p.parse_args()
torch.set_grad_enabled(False)
T0 = time.time(); STOP_AT = a.t0 + a.stop_h * 3600
def log(*x): print(f'[{time.time()-T0:7.0f}s]', *x, flush=True)


def find_parts(src):
    """5 adapter dirs (adapter_config.json + adapter_model.safetensors), head_fold{k}.pt, label_classes.json, oof_features.npy."""
    cfgs = sorted(glob.glob(os.path.join(src, '**', 'adapter_config.json'), recursive=True))
    ad = {}
    for c in cfgs:
        m = re.findall(r'fold[_-]?(\d)', os.path.relpath(c, src))
        if m: ad.setdefault(int(m[-1]), os.path.dirname(c))
    heads = {int(re.search(r'head_fold(\d)\.pt$', h).group(1)): h for h in glob.glob(os.path.join(src, '**', 'head_fold*.pt'), recursive=True)}
    labs = glob.glob(os.path.join(src, '**', 'label_classes.json'), recursive=True)
    feats = glob.glob(os.path.join(src, '**', 'oof_features.npy'), recursive=True)
    assert sorted(ad) == list(range(5)), f'adapter folds found {sorted(ad)} from {cfgs}'
    assert sorted(heads) == list(range(5)), f'heads found {sorted(heads)}'
    assert len(labs) >= 1 and len(feats) == 1, (labs, feats)
    return [ad[k] for k in range(5)], [heads[k] for k in range(5)], labs[0], feats[0]


ADS, HEADS, LABF, FEATF = find_parts(a.src)
lab_c = [str(x) for x in json.load(open(LABF))]; PERM = [lab_c.index(l) for l in LABELS]
log('adapters', ADS); log('heads', HEADS)
train = pd.read_csv(os.path.join(a.data, 'train.csv')); train['text'] = train.text.fillna('')
if a.n_rows: train = train.iloc[:a.n_rows].reset_index(drop=True)
N = len(train); y = train.model.map(L2I).values
PUB = np.load(FEATF, mmap_mode='r'); assert PUB.shape[0] >= N, PUB.shape
perm = np.random.RandomState(0).permutation(N); QROWS = np.array_split(perm, a.quarters)

from transformers import AutoModel, AutoTokenizer
tok = AutoTokenizer.from_pretrained(a.model_path)
if tok.pad_token_id is None: tok.pad_token = tok.eos_token
enc_all = [tok(t, add_special_tokens=True, truncation=True, max_length=a.max_len)['input_ids'] for t in train.text.values]
if a.load == 'nf4':
    from transformers import BitsAndBytesConfig
    q = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4', bnb_4bit_compute_dtype=torch.float16, bnb_4bit_use_double_quant=True)
    model = AutoModel.from_pretrained(a.model_path, quantization_config=q, dtype=torch.float16, device_map={'': a.device})
else:
    model = AutoModel.from_pretrained(a.model_path, dtype=torch.float32).to(a.device)
model.eval(); assert model.config.num_hidden_layers >= max(DEPTHS), model.config.num_hidden_layers
MODS = dict(model.named_modules())
log('base loaded', type(model).__name__, 'layers', model.config.num_hidden_layers,
    f'gpu {torch.cuda.memory_allocated()/2**30:.2f} GiB' if torch.cuda.is_available() else 'cpu')
PRE = {}
model.layers[max(DEPTHS) - 1].register_forward_hook(lambda m, i, o: PRE.__setitem__('h', o[0] if isinstance(o, tuple) else o))


def lora_hooks(adir):
    cfg = json.load(open(os.path.join(adir, 'adapter_config.json'))); scale = cfg['lora_alpha'] / cfg['r']
    sd = load_file(os.path.join(adir, 'adapter_model.safetensors')); hs = []; other = []
    for k, v in sd.items():
        if '.lora_B.' in k: continue
        if '.lora_A.' not in k: other.append(k); continue
        name = k.replace('base_model.model.', '', 1).split('.lora_A.')[0]
        if name not in MODS and name.startswith('model.'): name = name[6:]
        assert name in MODS, f'LoRA target {name} not in the base'
        A_ = v.to(a.device, torch.float16 if a.load == 'nf4' else torch.float32)
        B_ = sd[k.replace('.lora_A.', '.lora_B.')].to(A_.device, A_.dtype)
        hs.append(MODS[name].register_forward_hook(lambda m, i, o, A_=A_, B_=B_: o + (scale * ((i[0].to(A_.dtype) @ A_.T) @ B_.T)).to(o.dtype)))
    assert not other, f'adapter has non-LoRA keys (modules_to_save?) {other[:5]}'
    return hs, cfg


def pool(h, att, how):
    m = att.unsqueeze(-1).to(h.dtype)
    if how == 'mean_nobos': m = m.clone(); m[:, 0] = 0
    if how == 'last':
        idx = att.sum(1) - 1
        return h[torch.arange(h.shape[0]), idx].float()
    return ((h.float() * m.float()).sum(1) / m.float().sum(1).clamp_min(1))


def feats_batch(b):
    w = max(len(enc_all[j]) for j in b)
    ids = torch.full((len(b), w), tok.pad_token_id); att = torch.zeros((len(b), w), dtype=torch.long)
    for r, j in enumerate(b): ids[r, :len(enc_all[j])] = torch.tensor(enc_all[j]); att[r, :len(enc_all[j])] = 1
    ids, att = ids.to(a.device), att.to(a.device)
    hs = model(input_ids=ids, attention_mask=att, output_hidden_states=True, use_cache=False).hidden_states
    out = []
    for _, how, post in VARIANTS:
        parts = [pool(hs[d], att, how) for d in DEPTHS[:-1]] + [pool(hs[DEPTHS[-1]] if post else PRE['h'], att, how)]
        out.append(torch.cat(parts, -1))
    return torch.stack(out, 1).cpu().numpy()     # (b, V, 3*hid)


hid = model.config.hidden_size; V = len(VARIANTS); D = hid * len(DEPTHS)
os.makedirs(a.out, exist_ok=True)
F = np.lib.format.open_memmap(os.path.join(a.out, 'feats_all.npy'), mode='w+', dtype=np.float16, shape=(5, N, V, D))
DONE = np.zeros((5, a.quarters), bool); UNIT_S = np.zeros((5, a.quarters), np.float32); STATE = {'stopped': ''}
CK = []   # mid checks: (adapter, quarter, best variant, median cos)


def unit_check(k, rows):
    pub = np.asarray(PUB[rows], np.float32); pn = pub / np.linalg.norm(pub, axis=1, keepdims=True)
    res = []
    for v in range(V):
        f = F[k, rows, v].astype(np.float32); fn = f / np.maximum(np.linalg.norm(f, axis=1, keepdims=True), 1e-6)
        res.append(np.median((fn * pn).sum(1)))
    return int(np.argmax(res)), float(np.max(res))


def run():
    last = None
    for q, rows in enumerate(QROWS):
        order = rows[np.argsort([len(enc_all[j]) for j in rows])]
        batches = [order[i:i + a.bs] for i in range(0, len(order), a.bs)]
        for k in range(5):
            est = last if last is not None else 0.15 * len(rows)
            if time.time() + est > STOP_AT - 60:
                STATE['stopped'] = f'guard before q{q} a{k} (est {est:.0f}s)'; log('TIME GUARD:', STATE['stopped']); return
            tu = time.time(); hooks, cfg = lora_hooks(ADS[k])
            for b in batches: F[k, b] = feats_batch(b)
            for h in hooks: h.remove()
            F.flush(); last = time.time() - tu; DONE[k, q] = True; UNIT_S[k, q] = last
            bv, bc = unit_check(k, rows); CK.append((k, q, VARIANTS[bv][0], round(bc, 4)))
            log(f'unit q{q} adapter f{k} r{cfg["r"]} a{cfg["lora_alpha"]} {last:.0f}s ({last/len(rows):.3f} s/row) | best variant vs public '
                f'{VARIANTS[bv][0]} median cos {bc:.4f} (all rows of this quarter; only ~1/5 are this adapter OOF rows)'
                + (f' | gpu peak {torch.cuda.max_memory_allocated()/2**30:.2f} GiB' if torch.cuda.is_available() else ''))
            gc.collect(); torch.cuda.empty_cache() if torch.cuda.is_available() else None


def lsm(z): z = z - z.max(1, keepdims=True); return z - np.log(np.exp(z).sum(1, keepdims=True))


def finish():
    full_q = [q for q in range(a.quarters) if DONE[:, q].all()]
    rows = np.sort(np.concatenate([QROWS[q] for q in full_q])) if full_q else np.array([], int)
    log('full quarters', full_q, 'rows', len(rows))
    if not len(rows): return None
    pub = np.asarray(PUB[rows], np.float32); pn = pub / np.linalg.norm(pub, axis=1, keepdims=True)
    cos = np.zeros((5, len(rows), V), np.float32)
    for k in range(5):
        for v in range(V):
            f = F[k, rows, v].astype(np.float32); cos[k, :, v] = (f / np.maximum(np.linalg.norm(f, axis=1, keepdims=True), 1e-6) * pn).sum(1)
    best_cos = cos.max(0)                                # (rows, V)
    v_sel = int(np.argmax(np.median(best_cos, 0)))
    g1 = float(np.median(best_cos[:, v_sel]))
    fold_cos = cos[:, :, v_sel].argmax(0)
    Hs = [torch.load(h, map_location='cpu', weights_only=True) for h in HEADS]
    def head(H, which, X):
        n_, l_ = H[f'norm_{which}'], H[f'head_{which}']
        Z = torch.nn.functional.layer_norm(torch.tensor(X), (X.shape[1],), n_['weight'].float(), n_['bias'].float())
        return (Z @ l_['weight'].float().T + l_['bias'].float()).numpy()[:, PERM]
    ABS = np.stack([lsm(head(Hs[k], 'abs', F[k, rows, v_sel].astype(np.float32))) for k in range(5)])   # (5, rows, 18)
    REL = np.stack([lsm(head(Hs[k], 'rel', F[k, rows, v_sel].astype(np.float32))) for k in range(5)])
    fold_j = ABS[:, np.arange(len(rows)), y[rows]].argmin(0)            # judge rule: the adapter that did not see the row is least sure
    fold = fold_cos if g1 >= 0.99 else fold_j
    pid = train.prompt_id.values[rows]
    disj = all(len(set(pid[fold == i]) & set(pid[fold == j])) == 0 for i in range(5) for j in range(i + 1, 5))
    ix = np.arange(len(rows))
    oof_abs = ABS[fold, ix]; oof_feat = F[fold, rows, v_sel]
    st = dict(rows=int(len(rows)), variant=VARIANTS[v_sel][0], G1_median_cos=round(g1, 5),
              G1_cos_by_variant={VARIANTS[v][0]: round(float(np.median(best_cos[:, v])), 5) for v in range(V)},
              fold_rule='cos' if g1 >= 0.99 else 'judge', fold_cos_vs_judge_agree=round(float((fold_cos == fold_j).mean()), 4),
              fold_sizes=np.bincount(fold, minlength=5).tolist(), prompt_disjoint=bool(disj),
              oof_abs_acc=round(float((oof_abs.argmax(1) == y[rows]).mean()), 4),
              inbag_abs_acc_mean=round(float(np.mean([(ABS[k, fold != k].argmax(1) == y[rows][fold != k]).mean() for k in range(5)])), 4),
              mid_checks=CK, unit_s=UNIT_S.round(1).tolist(), stopped=STATE['stopped'])
    np.savez(os.path.join(a.out, 'cardia_oof_lp.npz'), rows=rows, y=y[rows], fold=fold, fold_cos=fold_cos, fold_judge=fold_j,
             oof_abs=oof_abs.astype(np.float32), abs_all=ABS.astype(np.float32), rel_nocenter_all=REL.astype(np.float32),
             best_cos=best_cos, labels=np.array(LABELS), stats=json.dumps(st))
    np.save(os.path.join(a.out, 'cardia_oof_feat.npy'), oof_feat.astype(np.float16))
    json.dump(st, open(os.path.join(a.out, 'cardia_stats.json'), 'w'), indent=1)
    log('stats', json.dumps(st)); return st


try:
    run(); st = finish()
    print(f'== H66 PROBE DONE {int(DONE.sum())}/{DONE.size} G1 {st and st["G1_median_cos"]} rule {st and st["fold_rule"]} '
          f'oof_abs_acc {st and st["oof_abs_acc"]}' + (f' (time stop: {STATE["stopped"]})' if STATE['stopped'] else ''), flush=True)
except Exception as e:
    import traceback; traceback.print_exc(); print('== H66 PROBE FAIL', repr(e)[:300], flush=True); sys.exit(1)
