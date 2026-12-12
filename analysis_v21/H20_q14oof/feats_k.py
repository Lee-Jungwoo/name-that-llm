"""v21-H20 (Kaggle T4): 판독기 하나의 어댑터들로 train 특징을 셈 — A 셀 24 l24_predict featurize를 옮김(H16 feats_q8.py 꼴).
keep · bs · device_map은 A MODELS 값, LAYERS 2..24, max_len 384, 첫 토큰 가림, 층별 LayerNorm(heads norms), fp16, 비유한 배치는 bf16로 다시,
LoRA 병합(W += BA·scale, fp32 곱 → W dtype) 뒤 되돌림. 어댑터 순서는 A와 같게(f0..f4 → full) 두어 병합 · 되돌림 반올림 상태도 A와 같게 둠.
행 모드: own = 자기 B0 fold 행, rest = 나머지 행(대리용), rest_guard = 시간 가드 통과 때만 rest, anchor = A 배치(길이 정렬, bs)에서 행 0 · 1이 든 배치만.
usage: python feats_k.py --spec spec.json   (spec: reader, base, keep, bs, device_map, train, out, t0, budget_s, adapters=[{name, dir, rows}])"""
import argparse, gc, json, os, time
import numpy as np, pandas as pd, torch
from safetensors.torch import load_file
from transformers import AutoConfig, AutoModel, AutoTokenizer

LABELS = ['claude-fable-5','claude-opus-4-6','claude-opus-4-8','claude-opus-5','claude-sonnet-5','gemini-3.1-pro-preview','gemini-3.6-flash',
          'gemini-3.7-flash','gemini-3.8-flash','glm-5.3','glm-5.3-flash','gpt-5.5','gpt-5.6-luna','gpt-5.6-sol','gpt-5.6-terra','gpt-6-astra','kimi-k3','qwen3.8-max']   # A infer.py LABELS
L, MAXLEN = [2, 4, 6, 8, 12, 16, 20, 24], 384
ap = argparse.ArgumentParser(); ap.add_argument('--spec', required=True); S = json.load(open(ap.parse_args().spec))
T0 = float(S.get('t0') or time.time()); TS = time.time()
def log(*x): print(f'[{time.time() - TS:6.0f}s | nb {time.time() - T0:6.0f}s]', *x, flush=True)
os.makedirs(S['out'], exist_ok=True); R = S['reader']
torch.set_grad_enabled(False)

tr = pd.read_csv(S['train']); tr['text'] = tr.text.fillna('')   # A infer.py 68 · 70행
texts = tr.text.values
if S.get('limit'): texts = texts[:S['limit']]; tr = tr.iloc[:S['limit']]
n = len(texts)
P = np.array(sorted(tr.prompt_id.unique())); np.random.RandomState(0).shuffle(P)   # B0 분할(judge_h20 load_base와 같음)
fold = tr.prompt_id.map({p: i % 5 for i, p in enumerate(P)}).values.astype(int)

tok = AutoTokenizer.from_pretrained(S['base'])
if tok.pad_token is None: tok.pad_token = tok.eos_token
cfg = AutoConfig.from_pretrained(S['base']); tc = cfg.text_config if hasattr(cfg, 'text_config') else cfg
tc.num_hidden_layers = S['keep']; tc.use_cache = False
if getattr(tc, 'layer_types', None) is not None: tc.layer_types = tc.layer_types[:S['keep']]
dm = S['device_map'] if S['device_map'] == 'auto' else {'': S['device_map']}
m = AutoModel.from_pretrained(S['base'], config=cfg, dtype=torch.float16, device_map=dm).eval()
for _n in ('vision_tower', 'multi_modal_projector'):
    if getattr(m, _n, None) is not None: setattr(m, _n, None)
mods = dict(m.named_modules()); first = next(m.parameters()).device
enc = [x for x in tok(list(texts), truncation=True, max_length=MAXLEN)['input_ids']]   # A _tk (eos 없음)
bs = S['bs']
log(R, 'loaded', n, 'texts, devices', sorted({str(p.device) for p in m.parameters()}))

def feats(b, norms, check=True):   # A featurize.feats 그대로(장치별 mask)
    width = max(len(enc[j]) for j in b)
    ids = torch.full((len(b), width), tok.pad_token_id); att = torch.zeros((len(b), width), dtype=torch.long)
    for r, j in enumerate(b):
        ids[r, :len(enc[j])] = torch.tensor(enc[j]); att[r, :len(enc[j])] = 1
    with torch.no_grad():
        hs = m(input_ids=ids.to(first), attention_mask=att.to(first), output_hidden_states=True, use_cache=False).hidden_states
        if check and not all(torch.isfinite(hs[l]).all() for l in L): return None
        mask = att.unsqueeze(-1).float(); mask[:, 0] = 0
        mg = {d_: mask.to(d_) for d_ in {hs[l].device for l in L}}
        return torch.cat([nm(((hs[l].float() * mg[hs[l].device]).sum(1) / mg[hs[l].device].sum(1)).cpu()) for l, nm in zip(L, norms)], -1).numpy()

def run_rows(rows, norms, hid):
    o = rows[np.argsort([len(enc[j]) for j in rows])]; Z = np.zeros((len(rows), hid * len(L)), np.float32); pos = {j: i for i, j in enumerate(rows)}; redo = 0
    for i in range(0, len(o), bs):
        b = o[i:i + bs]; r = feats(b, norms)
        if r is None:
            m.to(torch.bfloat16); r = feats(b, norms, check=False); m.to(torch.float16); redo += 1
        Z[[pos[j] for j in b]] = r
    return Z, redo

info = dict(reader=R, n=n, adapters={}, torch=torch.__version__, gpus=[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())] if torch.cuda.is_available() else ['cpu'])
Zown = None; rate = None; ads = S['adapters']
for ai, A in enumerate(ads):
    ad, name, mode = A['dir'], A['name'], A['rows']; t = time.time()
    adp = os.path.join(ad, 'adapter') if os.path.exists(os.path.join(ad, 'adapter', 'adapter_config.json')) else ad
    acfg = json.load(open(os.path.join(adp, 'adapter_config.json'))); scale = acfg['lora_alpha'] / acfg['r']
    sd = load_file(os.path.join(adp, 'adapter_model.safetensors')); deltas = []
    for k, v in sd.items():
        if '.lora_A.' not in k: continue
        nm_ = k.replace('base_model.model.', '', 1).split('.lora_A.')[0]
        if nm_ not in mods and ('model.' + nm_) in mods: nm_ = 'model.' + nm_
        B = sd[k.replace('.lora_A.', '.lora_B.')]; W = mods[nm_].weight
        W += ((B.to(W.device, torch.float32) @ v.to(W.device, torch.float32)) * scale).to(W.dtype); deltas.append((W, B, v))
    assert len(deltas) == sum('.lora_A.' in k for k in sd) > 0, f'{name}: LoRA 병합 {len(deltas)} 모듈'
    H = torch.load(os.path.join(ad, 'heads.pt'), map_location='cpu') if os.path.exists(os.path.join(ad, 'heads.pt')) else dict(load_file(os.path.join(ad, 'heads.safetensors')))
    permuted = os.path.exists(os.path.join(ad, 'meta.json'))
    if permuted:   # A와 같이 머리를 A LABELS 순서로
        _lab = json.load(open(os.path.join(ad, 'meta.json')))['labels']; _perm = [_lab.index(l) for l in LABELS]
        for _p in ('plain', 'centered'): H[f'{_p}.weight'] = H[f'{_p}.weight'][_perm]; H[f'{_p}.bias'] = H[f'{_p}.bias'][_perm]
    hid = H['norms.0.weight'].shape[0]; norms = [torch.nn.LayerNorm(hid) for _ in L]
    for i, nm in enumerate(norms): nm.load_state_dict({'weight': H[f'norms.{i}.weight'], 'bias': H[f'norms.{i}.bias']})
    np.savez(os.path.join(S['out'], f'heads_{name}.npz'), **{k: v.float().numpy() for k, v in H.items() if k.startswith(('plain', 'centered'))})
    rec = dict(lora_modules=len(deltas), meta_perm=permuted, mode=mode)
    if mode == 'anchor':
        order = np.argsort([len(x) for x in enc]); bt = [order[i:i + bs] for i in range(0, len(order), bs)]   # A featurize 배치 그대로
        sel = [b for b in bt if 0 in b or 1 in b]; Za = {}; red = 0
        for b in sel:
            r = feats(b, norms)
            if r is None:
                m.to(torch.bfloat16); r = feats(b, norms, check=False); m.to(torch.float16); red += 1
            for i_, j in enumerate(b): Za[int(j)] = r[i_]
        idx = np.array(sorted(Za)); np.savez(os.path.join(S['out'], f'anchor_{name}.npz'), idx=idx, Z=np.stack([Za[j] for j in idx]).astype(np.float32))
        rec.update(rows=len(idx), redo=red)
    else:
        k = int(name.rsplit('_f', 1)[1]); own = np.flatnonzero(fold == k); rest = np.flatnonzero(fold != k)
        t1 = time.time(); Zo, red = run_rows(own, norms, hid); rate = (time.time() - t1) / max(len(own), 1)
        if Zown is None: Zown = np.zeros((n, hid * len(L)), np.float32)
        Zown[own] = Zo; rec.update(rows_own=len(own), redo=red, s_per_row=round(rate, 4))
        do_rest = mode == 'rest' or mode == 'own+rest'
        if mode == 'own+rest_guard':
            left_own = sum(int((fold == int(x['name'].rsplit('_f', 1)[1])).sum()) for x in ads[ai + 1:] if x['rows'] != 'anchor')
            est = time.time() - T0 + rate * len(rest) + rate * left_own + 120
            do_rest = est <= S['budget_s']; rec['guard'] = dict(est_end_s=round(est), budget_s=S['budget_s'], pass_=bool(do_rest))
            log(name, 'guard', json.dumps(rec['guard']))
        if do_rest:
            Zr, red2 = run_rows(rest, norms, hid); rec.update(rows_rest=len(rest), redo_rest=red2)
            np.save(os.path.join(S['out'], f'Z_{name}_rest.npy'), Zr.astype(np.float16)); np.save(os.path.join(S['out'], f'idx_{name}_rest.npy'), rest)
            rec['finite_rest'] = bool(np.isfinite(Zr).all()); del Zr
        rec['finite_own'] = bool(np.isfinite(Zo).all())
    for W, B, A_ in deltas:
        W -= ((B.to(W.device, torch.float32) @ A_.to(W.device, torch.float32)) * scale).to(W.dtype)
    rec['seconds'] = round(time.time() - t, 1); info['adapters'][name] = rec; log(name, json.dumps(rec))
    del sd, deltas; gc.collect()
    if torch.cuda.is_available(): torch.cuda.empty_cache()
if Zown is not None:
    assert (np.abs(Zown).sum(1) > 0).all(), '자기 fold 행 빈 칸'
    np.save(os.path.join(S['out'], f'Zown_{R}.npy'), Zown)
np.save(os.path.join(S['out'], 'fold_b0.npy'), fold)
info['wall_s'] = round(time.time() - TS, 1); info['nb_s'] = round(time.time() - T0, 1)
json.dump(info, open(os.path.join(S['out'], f'feats_info_{R}.json'), 'w'), indent=1)
log(f'== {R} FEATS OK')
