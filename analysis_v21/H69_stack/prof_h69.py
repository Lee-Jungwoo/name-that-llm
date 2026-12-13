"""v21-H69 R2e-02 (design.md 6장): where does q38r's time go? PC 3060, H37 PC two-part form (q38r_split load_half / Half / batches).

  P1 wall s/row per part for bs in --bs-list x LoRA {off, full} (64 rows, one warm batch first, cuda sync).
  P2 torch.profiler (bs --pbs, LoRA full, --prof-rows rows): kernel device time grouped by name + record_function scopes
     LIN4 (Linear4bit.forward = NF4 dequant + matmul), LORA (fp32 hook), DELTA (gated delta rule), SDPA.
  P3 the same scopes as cuda-synced wall timers.
  Rule (design, before results): a category >= 40 % of the GPU time (both parts) -> its lever card; else 'near the bound, close'.

  python -u prof_h69.py --halves <parts dir> --code out/v21/H37/pc_in --train data/name-that-llm/train.csv --tokenizer <base dir> --out prof_h69.json
  python -u prof_h69.py ... --smoke        (CPU, tiny unquantized parts; test_prof_h69.py)
"""
import argparse, json, re, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'analysis_v21/H37_q38r'))
import q38r_reader as Q  # noqa: E402
import q38r_split as S  # noqa: E402

T0 = time.time()
SCOPES = ('LIN4', 'LORA', 'DELTA', 'DELTA_T', 'SDPA')   # DELTA = module-level torch_chunk_gated_delta_rule (tf 5.24 calls it), DELTA_T = H37's per-layer attribute
MODE = {'m': 'off'}                       # off | prof | sync
SYNC_T = {k: 0.0 for k in SCOPES}
KGROUPS = [('dequant', r'dequant|kDequantize'), ('trsm', r'trsm|triangular|solve'),
           ('attention', r'flash|fmha|attention|softmax'),
           ('gemm', r'gemm|gemv|cutlass|sm8\d|ampere|xmma|s16816|Kernel2|matmul|cublas')]


def log(*a):
    print(f'[{time.time() - T0:7.1f}s]', *a, flush=True)


def wrap(name, fn):
    import torch

    def inner(*a, **k):
        m = MODE['m']
        if m == 'prof':
            with torch.profiler.record_function(name):
                return fn(*a, **k)
        if m == 'sync':
            if torch.cuda.is_available(): torch.cuda.synchronize()
            t = time.perf_counter(); o = fn(*a, **k)
            if torch.cuda.is_available(): torch.cuda.synchronize()
            SYNC_T[name] += time.perf_counter() - t; return o
        return fn(*a, **k)
    return inner


class PHalf(S.Half):
    """S.Half with the LoRA hook inside the LORA scope."""

    def _lora_hook(self, name):
        return wrap('LORA', Q.Q38R._lora_hook(self, name))


def patch(model, smoke):
    """LIN4 on every 4-bit linear (smoke: every nn.Linear) of the language model; DELTA on the gated delta rule."""
    import torch
    lm = model.model.language_model; n4 = 0; lin_params = 0
    for nm, mod in lm.named_modules():
        cls = type(mod).__name__
        if cls == 'Linear4bit' or (smoke and isinstance(mod, torch.nn.Linear)):
            mod.forward = wrap('LIN4', mod.forward); n4 += 1; lin_params += int(mod.in_features) * int(mod.out_features)
    nd = 0
    for layer in lm.layers:
        if hasattr(layer, 'linear_attn'):
            layer.linear_attn.chunk_gated_delta_rule = wrap('DELTA_T', layer.linear_attn.chunk_gated_delta_rule); nd += 1
    return dict(n_lin4=n4, lin_params=lin_params, n_delta=nd)


def run_cfg(hf, j, bl, keep, key, cuda):
    import torch
    if cuda: torch.cuda.synchronize()
    t = time.perf_counter()
    for bi, (idx, ids, mask) in enumerate(bl):
        emb = None if j == 0 else keep[(key, bi)]
        o = hf.run(ids=ids, mask=mask, embeds=emb); keep[(key, bi)] = o['edge']
    if cuda: torch.cuda.synchronize()
    return time.perf_counter() - t


def evt_dev(e):
    for k in ('device_time_total', 'cuda_time_total'):
        v = getattr(e, k, None)
        if v is not None:
            return float(v)
    return 0.0


def evt_self_dev(e):
    for k in ('self_device_time_total', 'self_cuda_time_total'):
        v = getattr(e, k, None)
        if v is not None:
            return float(v)
    return 0.0


def main(a):
    import torch
    cuda = torch.cuda.is_available() and not a.smoke
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.tokenizer, local_files_only=True)
    st = torch.load(Path(a.code) / 'q38r__full.pt', map_location='cpu', weights_only=True)
    tr = pd.read_csv(a.train); texts = tr.sample(a.rows, random_state=3).text.fillna('').tolist(); ptexts = texts[:a.prof_rows]
    eos = a.eos
    import torch.nn.functional as F
    F.scaled_dot_product_attention = wrap('SDPA', F.scaled_dot_product_attention)
    from transformers.models.qwen3_5 import modeling_qwen3_5 as qwen
    qwen.torch_chunk_gated_delta_rule = wrap('DELTA', qwen.torch_chunk_gated_delta_rule)
    bs_list = [int(x) for x in a.bs_list.split(',')]
    REC = dict(gpu=torch.cuda.get_device_name(0) if cuda else 'cpu', versions=dict(torch=torch.__version__), rows=a.rows, prof_rows=a.prof_rows,
               bs_list=bs_list, pbs=a.pbs, P1={}, P2={}, P3={}, parts=[])
    try:
        import transformers, bitsandbytes
        REC['versions'].update(transformers=transformers.__version__, bitsandbytes=bitsandbytes.__version__)
    except Exception as e:
        REC['versions']['note'] = repr(e)[:100]
    ntok = {bs: int(sum(m.sum() for _, _, m in S.batches(tok, texts, eos, bs))) for bs in bs_list}
    ntok_pad = {bs: int(sum(m.numel() for _, _, m in S.batches(tok, texts, eos, bs))) for bs in bs_list}
    REC['tokens'] = dict(real=ntok[bs_list[0]], padded=ntok_pad, mean_per_row=round(ntok[bs_list[0]] / a.rows, 1))
    keep = {}; oom = set(); dm = {'': 0} if cuda else None; dt = torch.float32 if a.smoke else None
    for j, (lo, hi) in enumerate(S.PARTS):
        t = time.time(); model = S.load_half(Path(a.halves) / f'part{j}', quantized=not a.smoke, dtype=dt, device_map=dm)
        hf = PHalf(model, lo, hi - lo); pi = patch(model, a.smoke); nl = hf.load_lora(st)
        pi.update(part=j, layers=[lo, hi], load_s=round(time.time() - t, 1), lora_modules=nl,
                  gpu_gib=round(torch.cuda.memory_allocated() / 2 ** 30, 2) if cuda else 0); REC['parts'].append(pi); log('part', j, pi)
        if cuda: torch.cuda.reset_peak_memory_stats()
        # ---- P1 ----
        for bs in bs_list:
            bl = S.batches(tok, texts, eos, bs)
            for lo_st in ('off', 'full'):
                key = f'bs{bs}_{lo_st}'
                if key in oom: continue
                hf.enabled = lo_st == 'full'
                try:
                    MODE['m'] = 'off'
                    # warm: batch 0 once (part 1 needs part 0's edge of that batch, kept under the same key)
                    emb = None if j == 0 else keep[(key, 0)]
                    hf.run(ids=bl[0][1], mask=bl[0][2], embeds=emb)
                    s = run_cfg(hf, j, bl, keep, key, cuda)
                except torch.cuda.OutOfMemoryError:
                    oom.add(key); REC['P1'].setdefault(key, {})[f'part{j}'] = 'oom'; log('oom', key, 'part', j); torch.cuda.empty_cache(); continue
                REC['P1'].setdefault(key, {})[f'part{j}'] = round(s, 3); log(f'P1 part {j} {key}: {s:.2f}s  {s / a.rows:.4f} s/row')
        if cuda:
            REC['parts'][-1]['peak_gib_P1'] = round(torch.cuda.max_memory_allocated() / 2 ** 30, 2)
        # ---- P2 / P3 (bs pbs, LoRA full, prof rows) ----
        pbs = a.pbs if f'bs{a.pbs}_full' not in oom else max(b for b in bs_list if f'bs{b}_full' not in oom)
        REC['pbs_used'] = pbs; hf.enabled = True; pbl = S.batches(tok, ptexts, eos, pbs)
        MODE['m'] = 'off'; hf.run(ids=pbl[0][1], mask=pbl[0][2], embeds=None if j == 0 else keep[('prof', 0)])
        acts = [torch.profiler.ProfilerActivity.CPU] + ([torch.profiler.ProfilerActivity.CUDA] if cuda else [])
        MODE['m'] = 'prof'
        with torch.profiler.profile(activities=acts) as prof:
            wall = run_cfg(hf, j, pbl, keep, 'prof', cuda)
        MODE['m'] = 'off'
        scope = {k: 0.0 for k in SCOPES}; kern = {}; nscope = {k: 0 for k in SCOPES}
        for e in prof.events():
            dtp = str(getattr(e, 'device_type', ''))
            if e.name in SCOPES and 'CPU' in dtp:
                scope[e.name] += evt_dev(e) / 1e6; nscope[e.name] += 1
            elif 'CUDA' in dtp and e.name not in SCOPES:
                kern[e.name] = kern.get(e.name, 0.0) + (evt_dev(e) or evt_self_dev(e)) / 1e6
        grp = {g: 0.0 for g, _ in KGROUPS}; grp['other'] = 0.0
        for nm, v in kern.items():
            g = next((g for g, rx in KGROUPS if re.search(rx, nm, re.I)), 'other'); grp[g] += v
        ksum = sum(kern.values())
        top = sorted(kern.items(), key=lambda kv: -kv[1])[:25]
        sortkey = 'self_cuda_time_total' if cuda else 'self_cpu_time_total'
        try:
            table = prof.key_averages().table(sort_by=sortkey, row_limit=30)
        except Exception as ex:
            table = repr(ex)
        print(table, flush=True)
        REC['P2'][f'part{j}'] = dict(wall_s=round(wall, 3), kernel_sum_s=round(ksum, 3), idle_s=round(wall - ksum, 3), scope_s={k: round(v, 3) for k, v in scope.items()},
                                     scope_calls=nscope, kernel_groups_s={k: round(v, 3) for k, v in grp.items()}, top_kernels=[(n[:90], round(v, 4)) for n, v in top])
        log(f'P2 part {j}', json.dumps({k: REC['P2'][f'part{j}'][k] for k in ('wall_s', 'kernel_sum_s', 'scope_s', 'kernel_groups_s')}))
        # ---- P3 ----
        for k in SCOPES: SYNC_T[k] = 0.0
        MODE['m'] = 'sync'; wall3 = run_cfg(hf, j, pbl, keep, 'prof', cuda); MODE['m'] = 'off'
        REC['P3'][f'part{j}'] = dict(wall_s=round(wall3, 3), scope_s={k: round(v, 3) for k, v in SYNC_T.items()}, rest_s=round(wall3 - sum(SYNC_T.values()), 3))
        log(f'P3 part {j}', REC['P3'][f'part{j}'])
        del hf, model
        import gc; gc.collect()
        if cuda: torch.cuda.empty_cache()
    # ---- summary + rule ----
    P2 = REC['P2']; parts = [f'part{j}' for j in range(len(S.PARTS))]
    wall = sum(P2[p]['wall_s'] for p in parts); dq = sum(P2[p]['kernel_groups_s']['dequant'] for p in parts)
    lin4 = sum(P2[p]['scope_s']['LIN4'] for p in parts)
    cat = dict(dequant=dq, base_gemm_etc=max(lin4 - dq, 0.0), lora=sum(P2[p]['scope_s']['LORA'] for p in parts),
               deltanet=sum(P2[p]['scope_s']['DELTA'] + P2[p]['scope_s']['DELTA_T'] for p in parts), sdpa=sum(P2[p]['scope_s']['SDPA'] for p in parts),
               gpu_idle=sum(P2[p]['idle_s'] for p in parts))
    cat['other'] = max(wall - sum(cat.values()), 0.0)
    src = 'P2'
    if cuda and sum(sum(P2[p]['scope_s'].values()) for p in parts) == 0:     # scope device times did not parse -> P3 sync timers (fixed before results)
        P3 = REC['P3']; src = 'P3'; wall = sum(P3[p]['wall_s'] for p in parts)
        cat = dict(lin4=sum(P3[p]['scope_s']['LIN4'] for p in parts), lora=sum(P3[p]['scope_s']['LORA'] for p in parts),
                   deltanet=sum(P3[p]['scope_s']['DELTA'] + P3[p]['scope_s']['DELTA_T'] for p in parts), sdpa=sum(P3[p]['scope_s']['SDPA'] for p in parts))
        cat['other'] = max(wall - sum(cat.values()), 0.0)
    frac = {k: round(v / wall, 4) for k, v in cat.items()} if wall > 0 else {}
    big = [k for k, v in frac.items() if v >= 0.40 and k != 'other']
    s_row = {key: round(sum(v[p] for p in parts) / a.rows, 4) for key, v in REC['P1'].items() if all(isinstance(v.get(p), float) for p in parts)}
    ref = s_row.get(f'bs{bs_list[0]}_full'); best = min((v for k, v in s_row.items() if k.endswith('_full')), default=None)
    REC['summary'] = dict(rule_source=src, rule_wall_s=round(wall, 3), category_s={k: round(v, 3) for k, v in cat.items()}, category_frac=frac, rule_ge_40=big,
                          verdict=('lever: ' + ', '.join(big)) if big else 'near the bound: no category >= 40 % -> close the engineering path',
                          s_per_row=s_row, lora_ratio={bs: round(s_row[f'bs{bs}_full'] / s_row[f'bs{bs}_off'], 3) for bs in bs_list
                                                       if f'bs{bs}_full' in s_row and f'bs{bs}_off' in s_row})
    if ref and best:
        sp = ref / best; s_new = 0.86 / sp
        REC['summary'].update(best_full_s_row=best, speedup_vs_bs4_full=round(sp, 3), t4_s_row_est=round(s_new, 3), cover_est=round(0.25 * 0.86 / s_new, 3))
    lp = sum(p['lin_params'] for p in REC['parts']); tk = REC['tokens']['real']
    for key, v in s_row.items():
        REC['summary'].setdefault('tflops', {})[key] = round(2 * lp * tk / (v * a.rows) / 1e12, 2)
    REC['summary']['lin_params'] = lp; REC['total_s'] = round(time.time() - T0, 1)
    Path(a.out).write_text(json.dumps(REC, indent=1, default=str))
    log('summary', json.dumps(REC['summary']))
    print('== H69 PROF DONE ==', flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--halves', required=True); ap.add_argument('--code', required=True); ap.add_argument('--train', required=True)
    ap.add_argument('--tokenizer', required=True); ap.add_argument('--out', default='prof_h69.json')
    ap.add_argument('--rows', type=int, default=64); ap.add_argument('--prof-rows', type=int, default=32)
    ap.add_argument('--bs-list', default='4,8,16'); ap.add_argument('--pbs', type=int, default=16); ap.add_argument('--eos', type=int, default=248046)
    ap.add_argument('--smoke', action='store_true')
    main(ap.parse_args())
