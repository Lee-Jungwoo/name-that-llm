"""v21-H55 탐침: 공개 LoRA24 fold 어댑터 5개(_f0.._f4)로 train 2,699행 plain 로그 확률을 어댑터별로 낸다 (PC 3060 · Colab T4).

v20-H7 probe_v5.py(A Av20c 셀 23 l24_predict 사본, 그 diff는 analysis_v20/H7_v5fold/l24_diff.txt)를 옮겨 씀. 바뀐 곳:
  ① /kaggle glob 대신 --model_path · --adapters(로컬 폴더), 출력 <name>_lp.npz
  ② spec(keep · layers · max_len · eos_id · no_final_norm)을 어댑터 meta.json cfg에서 읽음(mathleteutd LoRA24 형식, A l24_predict가 읽는 꼴)
  ③ --embed_cpu: 임베딩만 CPU에 두어 3060 12GB에 fp16 몸통을 올림(값은 같음, 임베딩 찾기는 연산 없음)
  ④ LoRA 키가 keep 밖 층이면 건너뜀(그 층은 읽지 않으므로 출력에 영향 없음) — 건너뛴 수를 로그에 적음
pipe.py = Av734p20 셀 12 바이트 그대로. 설계: analysis_v21/H55_foldoof/design.md (결과 전 커밋).
v21-H57 고침(12-13 11:33 PC FAIL `Cannot copy out of meta tensor`, accelerate hook send_to_device): ③ 임베딩 CPU device_map을 버리고
  v21-H16 feats_q8.py 꼴로 올림 — keep 24층만 fp16 · device_map={'': --device}(한 장치, accelerate 분할 없음) · set_grad_enabled(False) ·
  requires_grad_(False) · 올린 뒤 meta 텐서 0개 assert · LoRA 병합 모듈 수 assert(keep 안 lora_A 키 수와 같음). 셈은 그대로.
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
p.add_argument('--data', required=True)
p.add_argument('--out', required=True)
p.add_argument('--t0', type=float, required=True)          # 커널 첫 셀 시각(epoch s)
p.add_argument('--stop_h', type=float, default=0.75)
p.add_argument('--quarters', type=int, default=4)
p.add_argument('--n_rows', type=int, default=0)            # smoke용: 앞 n행만(0이면 전부)
p.add_argument('--model_path', required=True)
p.add_argument('--adapters', required=True)                # 쉼표로 이은 폴더 5개(_f0.._f4 순서)
p.add_argument('--name', required=True)
p.add_argument('--bs', type=int, default=4)
p.add_argument('--embed_cpu', type=int, default=0)        # v21-H57: 1은 없앰(meta tensor FAIL 길)
p.add_argument('--device', default='cuda:0')              # v21-H57: 몸통 전체를 이 장치 하나에(CPU dry-run은 cpu)
a = p.parse_args()
assert not a.embed_cpu, 'v21-H57: --embed_cpu 1 길은 meta tensor FAIL — --device 하나로 올림'
torch.set_grad_enabled(False)   # feats_q8: 병합(W +=)이 leaf requires_grad 오류를 내지 않게
torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
T0 = time.time()
STOP_AT = a.t0 + a.stop_h * 3600
def log(*x): print(f'[{time.time()-T0:7.0f}s]', *x, flush=True)

train = pd.read_csv(os.path.join(a.data, 'train.csv'))
train['text'] = train.text.fillna('')
if a.n_rows: train = train.iloc[:a.n_rows].reset_index(drop=True)
y = train.model.map(L2I).values
N = len(train)
perm = np.random.RandomState(0).permutation(N)
QROWS = np.array_split(perm, a.quarters)
quarter = np.empty(N, np.int64)
for q, r in enumerate(QROWS): quarter[r] = q
log('train', N, 'quarters', [len(r) for r in QROWS], 'stop at T0+', round(STOP_AT - a.t0), 's')

AQ8V5F = a.adapters.split(',')
assert len(AQ8V5F) == 5 and all(os.path.exists(os.path.join(d, 'heads.pt')) for d in AQ8V5F), AQ8V5F
B8 = a.model_path
CFG = json.load(open(os.path.join(AQ8V5F[0], 'meta.json')))['cfg']
for d in AQ8V5F[1:]: assert json.load(open(os.path.join(d, 'meta.json')))['cfg'] == CFG, d
log('base', B8); [log(f'  {a.name}_f{k}', d) for k, d in enumerate(AQ8V5F)]; log('meta cfg', CFG)
SPEC = {"name": a.name, "type": "l24", "path": B8, "adapters": AQ8V5F, "keep": int(CFG['keep']), "layers": [int(x) for x in CFG['layers']],
        "bs": a.bs, "max_len": int(CFG.get('max_len', 384)), "eos_id": CFG.get('eos_id'), "no_final_norm": bool(CFG.get('no_final_norm')), "dp": False}
log('spec', {k: v for k, v in SPEC.items() if k != 'adapters'})

os.makedirs(a.out, exist_ok=True)
LP = np.full((5, N, 18), np.nan, np.float32)
DONE = np.zeros((5, a.quarters), bool)
UNIT_S = np.zeros((5, a.quarters), np.float32)
STATE = {'load_s': 0.0, 'stopped': ''}
_save_lock = threading.Lock()
def save():
    with _save_lock:
        tmp = os.path.join(a.out, f'{a.name}_lp.tmp.npz')
        np.savez(tmp, ids=train.id.values.astype(str), y=y, prompt_id=train.prompt_id.values.astype(str), lp=LP, quarter=quarter,
                 done=DONE, unit_s=UNIT_S, load_s=STATE['load_s'], stopped=STATE['stopped'],
                 adapters=np.array(AQ8V5F), labels=np.array(LABELS), spec=json.dumps({k: v for k, v in SPEC.items() if k != 'adapters'}))
        os.replace(tmp, os.path.join(a.out, f'{a.name}_lp.npz'))

def _watchdog():
    while time.time() < STOP_AT:
        time.sleep(5)
    STATE['stopped'] = 'watchdog'
    try:
        save()
    finally:
        print(f'== H55 PROBE DONE {int(DONE.sum())}/{DONE.size} (time stop, watchdog)', flush=True)
        os._exit(0)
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
    if not _ms:
        # v21-H57: feats_q8.py 꼴 — 한 장치에 keep층 fp16 몸통 전부(PC 3060에서 9.79 GiB, H16 p0_run_pc.log)
        _ms = [AutoModel.from_pretrained(spec['path'], config=cfg, dtype=torch.float16, device_map={'': a.device}).eval()]
    m = _ms[0]
    for _m in _ms:
        _m.requires_grad_(False)
        _meta = [n for n, t in list(_m.named_parameters()) + list(_m.named_buffers()) if t.is_meta]
        assert not _meta, f'v21-H57: meta 텐서 {len(_meta)}개 {_meta[:3]}'
        _devs = {t.device for t in list(_m.parameters()) + list(_m.buffers())}
        assert len(_devs) == 1, f'v21-H57: 장치 여럿 {_devs}'
        assert len(_m.layers) == spec['keep'], (len(_m.layers), spec['keep'])
    log(f'  l24 {spec["name"]}: loaded on {_devs.pop()}, layers {len(m.layers)}, dtype {next(m.parameters()).dtype}')
    if spec.get('no_final_norm'):
        for _m in _ms: _m.norm = torch.nn.Identity()
    mods = dict(m.named_modules()); first = next(m.parameters()).device; L = spec['layers']
    _mods = [dict(_m.named_modules()) for _m in _ms]
    _eos = spec.get('eos_id')
    _tk = lambda tx: [x + ([_eos] if _eos is not None else []) for x in tok(list(tx), truncation=True, max_length=spec.get('max_len', 384) - (1 if _eos is not None else 0))['input_ids']]
    enc_all = _tk(texts)
    bs = spec.get('bs', 16)
    def lsm(z): return z - z.max(1, keepdims=True) - np.log(np.exp(z - z.max(1, keepdims=True)).sum(1, keepdims=True))
    OVF = [0, 0]; SKIP = [0]
    STATE['load_s'] = time.time() - T0
    log(f'  l24 {spec["name"]}: {len(_ms)} model copies loaded, ' + ' '.join(f'gpu{i}:{torch.cuda.memory_allocated(i)/1e9:.1f}GB' for i in range(torch.cuda.device_count())))
    def featurize(enc_, norms, hid):
        order_ = np.argsort([len(x) for x in enc_])
        Z_ = np.zeros((len(enc_), hid * len(L)), np.float32)
        batches = [order_[i:i + bs] for i in range(0, len(order_), bs)]

        def feats(mm, b, check=True):
            dev = mm.get_input_embeddings().weight.device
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
    for q, rows in enumerate(row_sets):
        enc = [enc_all[i] for i in rows]
        for ai, ad in enumerate(adapters):
            est = last_unit if last_unit is not None else 0.12 * len(rows) * 1.25
            if time.time() + est > STOP_AT - 60:
                STATE['stopped'] = f'guard before q{q} a{ai} (est {est:.0f}s)'
                log('TIME GUARD:', STATE['stopped']); return
            tu = time.time()
            adp = os.path.join(ad, 'adapter') if os.path.exists(os.path.join(ad, 'adapter', 'adapter_config.json')) else ad
            acfg = json.load(open(os.path.join(adp, 'adapter_config.json'))); scale = acfg['lora_alpha'] / acfg['r']
            sd = load_file(os.path.join(adp, 'adapter_model.safetensors')); deltas = []; _skip0 = SKIP[0]
            for k, v in sd.items():
                if '.lora_A.' not in k: continue
                name = k.replace('base_model.model.', '', 1).split('.lora_A.')[0]
                if name not in mods and ('model.' + name) in mods: name = 'model.' + name
                if name not in mods and name.startswith('model.') and name[6:] in mods: name = name[6:]
                _li = re.search(r'layers\.(\d+)\.', name)
                if _li and int(_li.group(1)) >= spec['keep']: SKIP[0] += 1; continue   # ④
                B = sd[k.replace('.lora_A.', '.lora_B.')]
                for _md in _mods:
                    W = _md[name].weight
                    W += ((B.to(W.device, torch.float32) @ v.to(W.device, torch.float32)) * scale).to(W.dtype)
                    deltas.append((W, B, v))
            _n_in = sum('.lora_A.' in k for k in sd) - (SKIP[0] - _skip0)
            assert _n_in > 0 and len(deltas) == _n_in * len(_mods), f'v21-H57: LoRA 병합 {len(deltas)} 모듈 ≠ keep 안 키 {_n_in} × {len(_mods)}'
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
            LP[ai, rows] = hd('plain', Z)
            DONE[ai, q] = True; last_unit = time.time() - tu; UNIT_S[ai, q] = last_unit
            save()
            c = np.exp(LP[ai, rows, y[rows]])
            log(f'  l24 {spec["name"]}: quarter {q} adapter {os.path.basename(ad)} done {last_unit:.0f}s ({len(rows)} rows, '
                f'{last_unit/len(rows):.3f} s/row, bf16 redo batches {sum(OVF)}, lora keys skipped {SKIP[0]}) | mean correct-prob {c.mean():.4f} '
                f'acc {(LP[ai, rows].argmax(1) == y[rows]).mean():.4f} | gpu peak {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB')
    del m, mods, _ms, _mods; gc.collect(); torch.cuda.empty_cache()

try:
    l24_probe(SPEC, train.text.values, QROWS)
    save()
    n = int(DONE.sum())
    print(f'== H55 PROBE DONE {n}/{DONE.size}' + (f' (time stop: {STATE["stopped"]})' if n < DONE.size else ''), flush=True)
except Exception as e:
    import traceback; traceback.print_exc()
    try: save()
    except Exception: pass
    print('== H55 PROBE FAIL', repr(e)[:300], flush=True)
    sys.exit(1)
