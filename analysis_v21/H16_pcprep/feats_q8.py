"""v21-H16 카드 3 P0 (PC GPU): q8v5 어댑터 6개(f0..f4 · full)로 train 2,699행 L24 특징을 셈 — A 셀 24 l24_predict featurize를 그대로 옮김
(keep 24, LAYERS 2..24, max_len 384, 첫 토큰 가림, 층별 LayerNorm(heads.pt norms), fp16, 비유한 배치는 bf16로 다시).
usage: python feats_q8.py --base DIR --adapters DIR --train CSV --out DIR [--bs 4]"""
import argparse, json, os, time, gc
import numpy as np, pandas as pd, torch
from safetensors.torch import load_file
from transformers import AutoConfig, AutoModel, AutoTokenizer

ap = argparse.ArgumentParser(); ap.add_argument('--base', required=True); ap.add_argument('--adapters', required=True)
ap.add_argument('--train', required=True); ap.add_argument('--out', required=True); ap.add_argument('--bs', type=int, default=4)
ap.add_argument('--names', default='q8v5_f0,q8v5_f1,q8v5_f2,q8v5_f3,q8v5_f4,q8v5'); ap.add_argument('--limit', type=int, default=0); ap.add_argument('--device', default='cuda:0')
ap.add_argument('--fold_npz', default='')   # v21-H18: q8v5_f<k>는 B0 fold k 행만 셈(정직 OOF 행), full은 모든 행
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
torch.set_grad_enabled(False)   # 병합(W +=)이 leaf requires_grad 오류를 내지 않게(02:10 smoke FAIL 고침)
KEEP, L, MAXLEN = 24, [2, 4, 6, 8, 12, 16, 20, 24], 384
T0 = time.time()
def log(*x): print(f'[{time.time() - T0:6.0f}s]', *x, flush=True)
texts = pd.read_csv(a.train).text.fillna('').astype(str).tolist()   # A: train.text.values (NaN 없음 확인은 아래)
if a.limit: texts = texts[:a.limit]
tok = AutoTokenizer.from_pretrained(a.base)
if tok.pad_token is None: tok.pad_token = tok.eos_token
cfg = AutoConfig.from_pretrained(a.base); tc = cfg.text_config if hasattr(cfg, 'text_config') else cfg
tc.num_hidden_layers = KEEP; tc.use_cache = False
if getattr(tc, 'layer_types', None) is not None: tc.layer_types = tc.layer_types[:KEEP]
m = AutoModel.from_pretrained(a.base, config=cfg, dtype=torch.float16, device_map={'': a.device}).eval()
m.requires_grad_(False)
mods = dict(m.named_modules()); dev = next(m.parameters()).device
enc = tok(texts, truncation=True, max_length=MAXLEN)['input_ids']
order = np.argsort([len(x) for x in enc]); batches = [order[i:i + a.bs] for i in range(0, len(order), a.bs)]
log('loaded', len(texts), 'texts', (torch.cuda.memory_allocated() / 2**30) if torch.cuda.is_available() else 0, 'GiB')

def feats(b, norms, check=True):
    width = max(len(enc[j]) for j in b)
    ids = torch.full((len(b), width), tok.pad_token_id); att = torch.zeros((len(b), width), dtype=torch.long)
    for r, j in enumerate(b):
        ids[r, :len(enc[j])] = torch.tensor(enc[j]); att[r, :len(enc[j])] = 1
    with torch.no_grad():
        hs = m(input_ids=ids.to(dev), attention_mask=att.to(dev), output_hidden_states=True, use_cache=False).hidden_states
        if check and not all(torch.isfinite(hs[l]).all() for l in L): return None
        mask = att.unsqueeze(-1).float(); mask[:, 0] = 0; mk = mask.to(dev)
        return torch.cat([nm(((hs[l].float() * mk).sum(1) / mk.sum(1)).cpu()) for l, nm in zip(L, norms)], -1).numpy()

info = {}
for name in a.names.split(','):
    ad = os.path.join(a.adapters, name)
    adp = os.path.join(ad, 'adapter') if os.path.exists(os.path.join(ad, 'adapter', 'adapter_config.json')) else ad
    acfg = json.load(open(os.path.join(adp, 'adapter_config.json'))); scale = acfg['lora_alpha'] / acfg['r']
    sd = load_file(os.path.join(adp, 'adapter_model.safetensors')); deltas = []
    for k, v in sd.items():
        if '.lora_A.' not in k: continue
        nmod = k.replace('base_model.model.', '', 1).split('.lora_A.')[0]
        if nmod not in mods and ('model.' + nmod) in mods: nmod = 'model.' + nmod
        B = sd[k.replace('.lora_A.', '.lora_B.')]; W = mods[nmod].weight
        W += ((B.to(W.device, torch.float32) @ v.to(W.device, torch.float32)) * scale).to(W.dtype); deltas.append((W, B, v))
    assert len(deltas) == sum('.lora_A.' in k for k in sd) > 0, f'LoRA 병합 {len(deltas)} 모듈 — 키 이름 확인'
    H = torch.load(os.path.join(ad, 'heads.pt'), map_location='cpu') if os.path.exists(os.path.join(ad, 'heads.pt')) else dict(load_file(os.path.join(ad, 'heads.safetensors')))
    hid = H['norms.0.weight'].shape[0]; norms = [torch.nn.LayerNorm(hid) for _ in L]
    for i, nm in enumerate(norms): nm.load_state_dict({'weight': H[f'norms.{i}.weight'], 'bias': H[f'norms.{i}.bias']})
    Z = np.zeros((len(texts), hid * len(L)), np.float32); redo = 0; t = time.time(); bl = batches
    if a.fold_npz and name.rsplit('_', 1)[-1].startswith('f'):
        _fz = np.load(a.fold_npz, allow_pickle=True); _k = list(_fz['pair_fold_to_adapter'].astype(int)).index(int(name.rsplit('_f', 1)[1]))
        _rows = np.flatnonzero(_fz['fold'].astype(int)[:len(texts)] == _k); _o = _rows[np.argsort([len(enc[j]) for j in _rows])]
        bl = [_o[i:i + a.bs] for i in range(0, len(_o), a.bs)]
    for b in bl:
        r = feats(b, norms)
        if r is None:
            m.to(torch.bfloat16); r = feats(b, norms, check=False); m.to(torch.float16); redo += 1
        Z[b] = r
    for W, B, A_ in deltas:
        W -= ((B.to(W.device, torch.float32) @ A_.to(W.device, torch.float32)) * scale).to(W.dtype)
    np.save(os.path.join(a.out, f'Z_{name}.npy'), Z.astype(np.float16))
    np.savez(os.path.join(a.out, f'heads_{name}.npz'), **{k: v.float().numpy() for k, v in H.items() if k.startswith(('plain', 'centered'))})
    info[name] = dict(rows=int(sum(len(b) for b in bl)), lora_modules=len(deltas), lora_keys=sum('.lora_A.' in k for k in sd), redo=redo, seconds=round(time.time() - t, 1), finite=bool(np.isfinite(Z).all()))
    log(name, json.dumps(info[name])); del sd, deltas; gc.collect()
    if torch.cuda.is_available(): torch.cuda.empty_cache()
json.dump(dict(info=info, n=len(texts), bs=a.bs, torch=torch.__version__, gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu'), open(os.path.join(a.out, 'feats_info.json'), 'w'), indent=1)
log('== FEATS DONE')
