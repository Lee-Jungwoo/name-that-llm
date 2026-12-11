"""v20-H16 A 꼴 fp16 확인 커널(ntl-v20-h16-astyle, design 6장 주 입력, R61): TPU 커널 ntl-v20-h16-tpuws 출력의 A 꼴 폴더를 A Av20c 셀 23
`l24_predict`와 같은 길(H7 probe_v5 · H15 probe_q14의 l24_probe 몸통 그대로: fp16 베이스에 LoRA 합침 → fp16 forward → CPU LayerNorm · heads.pt)로
B0 fold k 행에 돌린다. 어댑터 <cell>_fk는 fold k 행만(정직 OOF). 칸마다 공개 <cell>_f0도 fold 0 행에 한 번(기준 fp16 재현, 참고).
스펙 = A 셀 26 칸 줄(adapters만 바꿈). 출력 astyle_<run>.npz(ids, labels = A LABELS, lp[N,18] NaN = 안 한 칸, have), pub_f0_<cell>.npz.
"""
import os, sys, time, gc, argparse, json, re, glob, threading
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd, torch
from pipe import pipelined, spans_devices

LABELS = ['claude-fable-5','claude-opus-4-6','claude-opus-4-8','claude-opus-5','claude-sonnet-5',
 'gemini-3.1-pro-preview','gemini-3.6-flash','gemini-3.7-flash','gemini-3.8-flash','glm-5.3','glm-5.3-flash',
 'gpt-5.5','gpt-5.6-luna','gpt-5.6-sol','gpt-5.6-terra','gpt-6-astra','kimi-k3','qwen3.8-max']
L2I = {l: i for i, l in enumerate(LABELS)}
p = argparse.ArgumentParser()
p.add_argument('--data', required=True); p.add_argument('--out', required=True); p.add_argument('--t0', type=float, required=True)
p.add_argument('--stop_h', type=float, default=1.5); p.add_argument('--runs', default='q8v5,ll8v5,q14v5,q8v5x2,ll8v5x2,q14v5x2')
p.add_argument('--weights', default=''); p.add_argument('--max_len', type=int, default=384); p.add_argument('--n_rows', type=int, default=0)
p.add_argument('--model_q8', default=''); p.add_argument('--model_ll8', default=''); p.add_argument('--model_q14', default=''); p.add_argument('--pub', default='')
a = p.parse_args()
torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
T0 = time.time(); STOP_AT = a.t0 + a.stop_h * 3600
def log(*x): print(f'[{time.time()-T0:7.0f}s]', *x, flush=True)
train = pd.read_csv(os.path.join(a.data, 'train.csv')); train['text'] = train.text.fillna('')
if a.n_rows: train = train.iloc[:a.n_rows].reset_index(drop=True)
y = train.model.map(L2I).values; N = len(train)
prompts = np.array(sorted(train.prompt_id.unique())); np.random.RandomState(0).shuffle(prompts)   # B0 rule
FOLD = train.prompt_id.map({p_: i % 5 for i, p_ in enumerate(prompts)}).values
configs = sorted(glob.glob('/kaggle/input/**/config.json', recursive=True))
def model_dir(*parts):
    hits = [os.path.dirname(c) for c in configs if all(p_ in c.lower() for p_ in parts)]; assert hits, parts; return hits[0]
WROOT = a.weights or os.path.dirname(sorted(glob.glob('/kaggle/input/**/ntl_h16_weights', recursive=True))[0] + '/x')
PUBROOT = a.pub
def pub_dir(name):
    if PUBROOT: return os.path.join(PUBROOT, name)
    hits = [h for h in glob.glob(f'/kaggle/input/**/{name}/heads.pt', recursive=True) if 'ntl_h16_weights' not in h]; assert hits, name; return os.path.dirname(hits[0])
CELL = {'q8v5': (a.model_q8 or model_dir('/qwen-3/', '/8b-base/'), 24, 16, True), 'll8v5': (a.model_ll8 or model_dir('/llama-3-1-8b-base/'), 24, 16, True),
        'q14v5': (a.model_q14 or model_dir('/qwen-3/', '/14b-base/'), 27, 8, False)}   # A cell 26 lines: keep, bs, dp (q14v5: no dp, device_map auto over both T4)
log('train', N, '| weights', WROOT, '| stop at T0+', round(STOP_AT - a.t0), 's')
os.makedirs(a.out, exist_ok=True)
STATE = {'stopped': '', 'load_s': 0.0}
RES = {}
_save_lock = threading.Lock()
def save():
    with _save_lock:
        for key, (lp, done, adapters) in RES.items():
            tmp = os.path.join(a.out, f'{key}.tmp.npz')
            np.savez(tmp, ids=np.array([str(x) for x in train.id.values], dtype='U'), y=y, fold=FOLD, labels=np.array(LABELS), lp=lp, have=np.isfinite(lp).all(1), done=done, adapters=np.array(adapters), stopped=STATE['stopped'])
            os.replace(tmp, os.path.join(a.out, f'{key}.npz'))
def _watchdog():
    while time.time() < STOP_AT: time.sleep(5)
    STATE['stopped'] = 'watchdog'
    try: save()
    finally:
        print('== ASTYLE DONE (time stop, watchdog)', flush=True); os._exit(0)
threading.Thread(target=_watchdog, daemon=True).start()

from transformers import AutoTokenizer, AutoModel
@torch.no_grad()
def l24_probe(spec, texts, row_sets):
    from transformers import AutoConfig
    from safetensors.torch import load_file
    from concurrent.futures import ThreadPoolExecutor
    adapters = spec.get('adapters') or [spec['adapter']]
    aw = spec.get('adapter_weights')
    if aw is None or len(aw) != len(adapters): aw = [1.0 / len(adapters)] * len(adapters)
    tok = AutoTokenizer.from_pretrained(spec['path'])
    if tok.pad_token is None: tok.pad_token = tok.eos_token
    cfg = AutoConfig.from_pretrained(spec['path']); tc = cfg.text_config if hasattr(cfg, 'text_config') else cfg
    tc.num_hidden_layers = spec['keep']; tc.use_cache = False
    if getattr(tc, 'layer_types', None) is not None: tc.layer_types = tc.layer_types[:spec['keep']]
    _ms = []
    if spec.get('dp') and torch.cuda.device_count() >= 2:
        try:
            for _d in range(2):
                _ms.append(AutoModel.from_pretrained(spec['path'], config=cfg, dtype=torch.float16, device_map={'': _d}).eval())
                for _n in ('vision_tower', 'multi_modal_projector'):
                    if getattr(_ms[-1], _n, None) is not None: setattr(_ms[-1], _n, None)
                gc.collect(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(_d)
                _ms[-1](input_ids=torch.full((spec.get('bs', 16), spec.get('max_len', 384)), tok.pad_token_id, device=f'cuda:{_d}'), output_hidden_states=True, use_cache=False)
                assert torch.cuda.max_memory_allocated(_d) < torch.cuda.get_device_properties(_d).total_memory - (1 << 30), 'under 1 GiB to spare'
        except Exception as _e:
            log(f'  l24 {spec["name"]}: one split copy instead of one per GPU ({_e!r:.80})'); _ms = []
        gc.collect(); torch.cuda.empty_cache()
    if not _ms: _ms = [AutoModel.from_pretrained(spec['path'], config=cfg, dtype=torch.float16, device_map='auto').eval()]
    m = _ms[0]
    if spec.get('no_final_norm'):
        for _m in _ms: _m.norm = torch.nn.Identity()
    mods = dict(m.named_modules()); first = next(m.parameters()).device; L = spec['layers']
    _mods = [dict(_m.named_modules()) for _m in _ms]
    _eos = spec.get('eos_id')
    _tk = lambda tx: [x + ([_eos] if _eos is not None else []) for x in tok(list(tx), truncation=True, max_length=spec.get('max_len', 384) - (1 if _eos is not None else 0))['input_ids']]
    enc_all = _tk(texts)
    bs = spec.get('bs', 16)
    def lsm(z): return z - z.max(1, keepdims=True) - np.log(np.exp(z - z.max(1, keepdims=True)).sum(1, keepdims=True))
    OVF = [0, 0]
    STATE['load_s'] = time.time() - T0
    log(f'  l24 {spec["name"]}: {len(_ms)} model copies loaded, ' + ' '.join(f'gpu{i}:{torch.cuda.memory_allocated(i)/1e9:.1f}GB' for i in range(torch.cuda.device_count())))
    def featurize(enc_, norms, hid):
        order_ = np.argsort([len(x) for x in enc_])
        Z_ = np.zeros((len(enc_), hid * len(L)), np.float32)
        batches = [order_[i:i + bs] for i in range(0, len(order_), bs)]

        def feats(mm, b, check=True):
            dev = next(mm.parameters()).device
            width = max(len(enc_[j]) for j in b)
            ids = torch.full((len(b), width), tok.pad_token_id)
            att = torch.zeros((len(b), width), dtype=torch.long)
            for r, j in enumerate(b):
                ids[r, :len(enc_[j])] = torch.tensor(enc_[j])
                att[r, :len(enc_[j])] = 1
            with torch.no_grad():
                hs = mm(input_ids=ids.to(dev), attention_mask=att.to(dev), output_hidden_states=True, use_cache=False).hidden_states
                if check and not all(torch.isfinite(hs[l]).all() for l in L):
                    return None
                mask = att.unsqueeze(-1).float()
                mask[:, 0] = 0
                mg = {d_: mask.to(d_) for d_ in {hs[l].device for l in L}}
                return torch.cat([nm(((hs[l].float() * mg[hs[l].device]).sum(1) / mg[hs[l].device].sum(1)).cpu()) for l, nm in zip(L, norms)], -1).numpy()

        def put(b, r):
            Z_[b] = r

        def checked(k, b):
            mm = _ms[k]
            r = feats(mm, b)
            if r is None:
                mm.to(torch.bfloat16)
                r = feats(mm, b, check=False)
                mm.to(torch.float16)
                OVF[k] += 1
            put(b, r)

        def run_copy(k, n):
            for b in batches[k::n]:
                checked(k, b)

        if len(_ms) == 1:
            if spans_devices(_ms[0]):
                pipelined(batches, lambda b: feats(_ms[0], b), put, lambda b: checked(0, b), workers=2, tag='l24 ' + spec['name'], log=log)
            else:
                for b in batches:
                    checked(0, b)
        else:
            try:
                with ThreadPoolExecutor(len(_ms)) as _ex:
                    for _f in [_ex.submit(run_copy, k, len(_ms)) for k in range(len(_ms))]:
                        _f.result()
            except Exception as _e:
                log(f'  l24 {spec["name"]}: two-copy pass failed ({_e!r:.80}), one copy from here on')
                del _ms[1:], _mods[1:]
                gc.collect()
                torch.cuda.empty_cache()
                for b in batches:
                    checked(0, b)
        return Z_
    last_unit = None
    for (key, rows, ai, ad) in spec['pairs']:
        enc = [enc_all[i] for i in rows]
        lp_arr, done_arr, _ = RES[key]
        if True:
            est = last_unit if last_unit is not None else 0.12 * len(rows) * 1.25
            if time.time() + est > STOP_AT - 60:
                STATE['stopped'] = f'guard before {key} a{ai} (est {est:.0f}s)'
                log('TIME GUARD:', STATE['stopped']); return
            tu = time.time()
            adp = os.path.join(ad, 'adapter') if os.path.exists(os.path.join(ad, 'adapter', 'adapter_config.json')) else ad
            acfg = json.load(open(os.path.join(adp, 'adapter_config.json'))); scale = acfg['lora_alpha'] / acfg['r']
            sd = load_file(os.path.join(adp, 'adapter_model.safetensors')); deltas = []
            for k, v in sd.items():
                if '.lora_A.' not in k: continue
                name = k.replace('base_model.model.', '', 1).split('.lora_A.')[0]
                if name not in mods and ('model.' + name) in mods: name = 'model.' + name
                B = sd[k.replace('.lora_A.', '.lora_B.')]
                for _md in _mods:
                    W = _md[name].weight
                    W += ((B.to(W.device, torch.float32) @ v.to(W.device, torch.float32)) * scale).to(W.dtype)
                    deltas.append((W, B, v))
            if os.path.exists(os.path.join(ad, 'heads.pt')): H = torch.load(os.path.join(ad, 'heads.pt'), map_location='cpu')
            else: H = dict(load_file(os.path.join(ad, 'heads.safetensors')))
            if os.path.exists(os.path.join(ad, 'meta.json')):
                _lab = json.load(open(os.path.join(ad, 'meta.json')))['labels']; _perm = [_lab.index(l) for l in LABELS]
                for _p in ('plain', 'centered'): H[f'{_p}.weight'] = H[f'{_p}.weight'][_perm]; H[f'{_p}.bias'] = H[f'{_p}.bias'][_perm]
            hid = H['norms.0.weight'].shape[0]
            norms = [torch.nn.LayerNorm(hid) for _ in L]
            for i, nm in enumerate(norms): nm.load_state_dict({'weight': H[f'norms.{i}.weight'], 'bias': H[f'norms.{i}.bias']})
            Z = featurize(enc, norms, hid)
            for W, B, A_ in deltas:
                W -= ((B.to(W.device, torch.float32) @ A_.to(W.device, torch.float32)) * scale).to(W.dtype)
            torch.cuda.empty_cache()
            del deltas, sd; gc.collect()
            hd = lambda p, X: lsm(X @ H[f'{p}.weight'].float().numpy().T + H[f'{p}.bias'].float().numpy())
            lp_arr[rows] = hd('plain', Z)
            done_arr[ai] = True; last_unit = time.time() - tu
            save()
            c = np.exp(lp_arr[rows, y[rows]]); ba = float(np.mean([np.mean(lp_arr[rows][y[rows] == q].argmax(1) == q) for q in np.unique(y[rows])]))
            log(f'  l24 {spec["name"]}: {key} adapter {os.path.basename(ad)} done {last_unit:.0f}s ({len(rows)} rows, '
                f'{last_unit/len(rows):.3f} s/row, bf16 redo batches {sum(OVF)}) | mean correct-prob {c.mean():.4f} | BA {ba:.4f}')
    del m, mods, _ms, _mods; gc.collect(); torch.cuda.empty_cache()


FOLDS = ['f0', 'f1', 'f2', 'f3', 'f4']
runs = [r for r in a.runs.split(',') if r]
try:
    for cell in ('q8v5', 'll8v5', 'q14v5'):
        pairs = []
        mine = [r for r in runs if r.replace('x2', '') == cell and os.path.isdir(os.path.join(WROOT, r))]
        for r in mine:
            ads = [os.path.join(WROOT, r, f'{cell}_{f}') for f in FOLDS]
            RES[f'astyle_{r}'] = (np.full((N, 18), np.nan, np.float32), np.zeros(5, bool), ads)
            for k, ad in enumerate(ads):
                if os.path.exists(os.path.join(ad, 'heads.pt')): pairs.append((f'astyle_{r}', np.where(FOLD == k)[0], k, ad))
                else: log(f'  {r} {cell}_f{k}: no folder (job not done)')
        if not pairs: log(f'{cell}: nothing to do'); continue
        RES[f'pub_f0_{cell}'] = (np.full((N, 18), np.nan, np.float32), np.zeros(1, bool), [pub_dir(f'{cell}_f0')])
        pairs.append((f'pub_f0_{cell}', np.where(FOLD == 0)[0], 0, pub_dir(f'{cell}_f0')))
        path, keep, bs, dp = CELL[cell]
        SPEC = {"name": cell, "type": "l24", "path": path, "keep": keep, "layers": [2, 4, 6, 8, 12, 16, 20, 24], "bs": bs, "max_len": a.max_len, "twin": 0.35, "dp": dp, "pairs": pairs, "adapters": [p_[3] for p_ in pairs]}
        log(f'{cell}: {len(pairs)} units ({mine}) | base {path} | keep {keep} bs {bs}')
        l24_probe(SPEC, train.text.values, None)
        save()
    print('== ASTYLE DONE' + (f' (time stop: {STATE["stopped"]})' if STATE['stopped'] else ''), flush=True)
except Exception as e:
    import traceback; traceback.print_exc()
    try: save()
    except Exception: pass
    print('== ASTYLE FAIL', repr(e)[:300], flush=True); sys.exit(1)
