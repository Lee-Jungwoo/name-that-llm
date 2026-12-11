"""v20-H16 CPU 시험 길(design 5장 (c)): 작은 Qwen3(26층) · 작은 Llama(26층) · 작은 Qwen3-14B 꼴(30층), 진짜 토크나이저, bf16 저장.
가짜 공개 어댑터(공개 파일 셋 꼴: config 바이트 = 진짜 공개 것, 키 = 진짜 공개 키 집합, 작은 shape, 무작위 값; q14v5는 0 ~ 26층 378키)와
가짜 공개 OOF(= A Av20c `l24_predict` 원문(fp32)으로 가짜 공개 fold 어댑터를 그 fold 행에 돌린 값)를 만들고, 노트북 셀 전부
(QUICK, REQUIRE_XLA 0, 칩 하나 일 = cpu, SPMD 일 = cpu)를 돌린다. 그다음 A `l24_predict` 원문으로 내보낸 폴더를 읽어 학습 코드 끝 예측과 비교.

    out/venv_torch/venv/bin/python analysis_v20/H16_tpuws/cpu_test.py --tok <dir> --scratch <빈 폴더> [--neg] [--skip-run]
판정: (a) 일 done 수, (k) fold 일 K0 PASS(cos 중앙값 ≥ 0.999, argmax ≥ 0.98) · full go, (e) 내보낸 파일 셋 = 공개(키 순서 · shape · dtype ·
config 바이트 · heads 키 순서, meta.json 없음) + q14v5 24 ~ 26층 42키 바이트 그대로, (b) A 원문 fp32 vs 학습 코드 끝 예측 최대 |Δlog p| < 1e-3 ·
argmax 같음, (c) A 원문 fp16 최대 |Δ| < 0.05, (g) 대조: q14v5 A keep 24(hs[24]에 norm)면 달라짐, (n) --neg: 라벨 순서를 바꾼 공개 OOF → K0 FAIL ·
full stop · 내보내기 없음.
"""
import argparse, json, os, re, shutil, subprocess, sys, time, gc
from collections import OrderedDict
from pathlib import Path

import numpy as np, pandas as pd, torch

ROOT = Path(os.environ.get('H16_ROOT', '') or Path(__file__).resolve().parents[2])
HERE = Path(os.environ.get('H16_HERE', '') or Path(__file__).resolve().parent)
A_NB = ROOT / 'analysis_v19/H3_pool20/kernel_Av20c/ntl-v19-h3-av20c.ipynb'
LABELS = ['claude-fable-5', 'claude-opus-4-6', 'claude-opus-4-8', 'claude-opus-5', 'claude-sonnet-5',
          'gemini-3.1-pro-preview', 'gemini-3.6-flash', 'gemini-3.7-flash', 'gemini-3.8-flash', 'glm-5.3', 'glm-5.3-flash',
          'gpt-5.5', 'gpt-5.6-luna', 'gpt-5.6-sol', 'gpt-5.6-terra', 'gpt-6-astra', 'kimi-k3', 'qwen3.8-max']   # A infer.py LABELS
CELLS = {'q8v5': ('tinyq', 24, ROOT / 'out/v20/H14/adapters_v5/q8v5_f0/adapter_config.json', 24),
         'll8v5': ('tinyl', 24, ROOT / 'out/v20/H15/adapters_v5/ll8v5_f0/adapter_config.json', 24),
         'q14v5': ('tinyq14', 27, ROOT / 'out/v20/H15/adapters_v5/q14v5_f0/adapter_config.json', 27)}   # tiny model, A keep, public config, public key layers
SPEC = {'q8v5': '"keep": 24, "layers": LAYERS, "w": 2.0, "bs": 16, "max_len": 384', 'll8v5': '"keep": 24, "layers": LAYERS, "w": 1.0, "bs": 16, "max_len": 384',
        'q14v5': '"keep": 27, "layers": LAYERS, "w": 3.0, "bs": 8, "max_len": 384'}
TARGETS = ('q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj')
RUNS_ALL = ['q8v5', 'll8v5', 'q14v5', 'q8v5x2', 'll8v5x2', 'q14v5x2']


def a_src():
    nb = json.load(open(A_NB)); s = ''.join(nb['cells'][23]['source'])
    i = s.find('@torch.no_grad()\ndef l24_predict'); assert i >= 0
    rest = s[i:].split('\n'); out = [rest[0], rest[1]]
    for ln in rest[2:]:
        if ln and not ln[0].isspace(): break
        out.append(ln)
    c26 = ''.join(nb['cells'][26]['source'])
    for cell, sp in SPEC.items():
        ln = next(l for l in c26.split('\n') if '"name": "%s"' % cell in l); assert sp in ln and 'no_final_norm' not in ln and 'eos_id' not in ln, ln
    return '\n'.join(out) + '\n'


def make_tiny(kind, tok_dir, dst, layers):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(tok_dir); torch.manual_seed({'tinyq': 0, 'tinyl': 1, 'tinyq14': 2}[kind])
    if kind == 'tinyl':
        from transformers import LlamaConfig, LlamaModel
        cfg = LlamaConfig(vocab_size=len(tok), hidden_size=32, intermediate_size=64, num_hidden_layers=layers, num_attention_heads=4, num_key_value_heads=2,
                          max_position_embeddings=512, tie_word_embeddings=False, bos_token_id=tok.bos_token_id, eos_token_id=tok.eos_token_id, architectures=['LlamaModel'])
        m = LlamaModel(cfg)
    else:
        from transformers import Qwen3Config, Qwen3Model
        cfg = Qwen3Config(vocab_size=len(tok), hidden_size=32, intermediate_size=64, num_hidden_layers=layers, num_attention_heads=4, num_key_value_heads=2,
                          head_dim=8, max_position_embeddings=512, tie_word_embeddings=False, architectures=['Qwen3Model'])
        m = Qwen3Model(cfg)
    with torch.no_grad(): m.norm.weight.copy_(torch.rand_like(m.norm.weight) + 0.5)   # a non-trivial final norm
    m = m.to(torch.bfloat16); m.save_pretrained(dst, safe_serialization=True, max_shard_size='60KB'); tok.save_pretrained(dst)
    return m


def fake_public(cell, m, out_root, seed):
    """public file set: adapter_config.json bytes of the real public cell, keys base_model.model.layers.{i}.{self_attn|mlp}.{proj}.lora_{A,B}.weight
    (layers 0..n-1, the real key order = sorted), fp32 random (B != 0 so the start is not the base), heads.pt OrderedDict (real key order)"""
    from safetensors.torch import save_file
    _, _, cfgp, nl = CELLS[cell]; D = m.config.hidden_size; I = m.config.intermediate_size
    L0 = m.layers[0]; shp = {t: (getattr(getattr(L0, 'self_attn' if t in TARGETS[:4] else 'mlp'), t).out_features, getattr(getattr(L0, 'self_attn' if t in TARGETS[:4] else 'mlp'), t).in_features) for t in TARGETS}
    dirs = {}
    for j, f in enumerate(['full', 'f0', 'f1', 'f2', 'f3', 'f4']):
        g = torch.Generator().manual_seed(seed * 100 + j); sd = {}
        for i in range(nl):
            for t in TARGETS:
                par = 'self_attn' if t in TARGETS[:4] else 'mlp'; o, inn = shp[t]
                sd['base_model.model.layers.%d.%s.%s.lora_A.weight' % (i, par, t)] = torch.randn(16, inn, generator=g) * 0.05
                sd['base_model.model.layers.%d.%s.%s.lora_B.weight' % (i, par, t)] = torch.randn(o, 16, generator=g) * 0.05
        sd = OrderedDict((k, sd[k]) for k in sorted(sd))
        H = OrderedDict()
        for i in range(8): H['norms.%d.weight' % i] = 1 + 0.1 * torch.randn(D, generator=g); H['norms.%d.bias' % i] = 0.1 * torch.randn(D, generator=g)
        for p in ('plain', 'centered'): H['%s.weight' % p] = 0.3 * torch.randn(18, D * 8, generator=g); H['%s.bias' % p] = 0.1 * torch.randn(18, generator=g)
        d = out_root / (cell if f == 'full' else '%s_%s' % (cell, f)); d.mkdir(parents=True, exist_ok=True)
        save_file(sd, str(d / 'adapter_model.safetensors'), metadata={'format': 'pt'}); torch.save(H, d / 'heads.pt'); shutil.copy(cfgp, d / 'adapter_config.json')
        dirs[f] = d
    return dirs


def make_l24(src, strict):
    from transformers import AutoTokenizer, AutoModel
    _orig = AutoModel.from_pretrained
    class _AM:
        @staticmethod
        def from_pretrained(*x, **k): return _orig(*x, **{q: v for q, v in k.items() if q != 'device_map'})
    g = dict(np=np, torch=torch, os=os, json=json, gc=gc, time=time, AutoTokenizer=AutoTokenizer, AutoModel=_AM, LABELS=LABELS,
             log=lambda *x: None, pipelined=None, spans_devices=lambda m: False)
    exec(src.replace('torch.float16', 'torch.float32') if strict else src, g)
    return g['l24_predict']


def spec(cell, path, adapters, keep=None):
    k = CELLS[cell][1] if keep is None else keep
    return {"name": cell, "type": "l24", "path": path, "adapters": adapters, "keep": k, "layers": [2, 4, 6, 8, 12, 16, 20, 24], "bs": 8, "max_len": 384}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--tok', required=True); ap.add_argument('--scratch', required=True); ap.add_argument('--skip-run', action='store_true'); ap.add_argument('--run-only', default='', help='run only these tags (pos,neg) on the existing setup; checks run for all')
    ap.add_argument('--neg', action='store_true'); ap.add_argument('--xla', action='store_true'); ap.add_argument('--runs', default=','.join(RUNS_ALL)); ap.add_argument('--time-limit-h', default='6.0')   # >= q14v5 est 1.5 h x 1.2 + 0.1 + results, or the queue skips it
    a = ap.parse_args()
    S = Path(a.scratch); S.mkdir(parents=True, exist_ok=True); T = Path(a.tok)
    src = a_src()
    fb = pd.read_csv(ROOT / 'out/v20/H7/judge/fold_B0.csv', dtype={'id': str}); fmap = dict(zip(fb.id, fb.fold))
    tr = pd.read_csv(ROOT / 'data/name-that-llm/train.csv', dtype={'id': str}); tr['text'] = tr.text.fillna('')
    tr = tr.groupby(tr.id.map(fmap), group_keys=False).head(20).reset_index(drop=True)   # = main_prep QUICK (H12_QUICK_TRAIN 100)
    FOLD = tr.id.map(fmap).values
    if not a.skip_run and not a.run_only:
        for d in ('models', 'pub', 'input'): shutil.rmtree(S / d, ignore_errors=True)
        paths = {}
        for cell, (kind, keep, _, _) in CELLS.items():
            tk = T / ('llama31' if kind == 'tinyl' else ('qwen3_14' if kind == 'tinyq14' else 'qwen3'))
            paths[cell] = S / 'models' / kind
            if not paths[cell].exists(): make_tiny(kind, tk, str(paths[cell]), 30 if kind == 'tinyq14' else 26)
        from transformers import AutoModel
        lp = {}; l24 = make_l24(src, True)
        for ci, cell in enumerate(CELLS):
            m = AutoModel.from_pretrained(str(paths[cell])); dirs = fake_public(cell, m, S / 'pub', ci + 1); del m
            L = np.zeros((len(tr), 18), np.float32)
            for k in range(5):
                ev = np.where(FOLD == k)[0]; P, _ = l24(spec(cell, str(paths[cell]), [str(dirs['f%d' % k])]), tr.text.values[ev]); L[ev] = P
            lp[cell] = L; print('fake public OOF', cell, 'BA-ish acc %.3f' % float((L.argmax(1) == tr.model.map({l: i for i, l in enumerate(LABELS)}).values).mean()))
        for tag, perm in (('input', None), ('input_neg', np.roll(np.arange(18), 5))):
            dd = S / tag / 'ntl-v20h16-data'; dd.mkdir(parents=True, exist_ok=True); (S / tag / 'name-that-llm').mkdir(exist_ok=True)
            for f in ('train.csv', 'test.csv'):
                if not (S / tag / 'name-that-llm' / f).exists(): os.symlink(ROOT / 'data/name-that-llm' / f, S / tag / 'name-that-llm' / f)
            shutil.copy(ROOT / 'out/v20/H7/judge/fold_B0.csv', dd / 'fold_B0.csv'); shutil.copy(ROOT / 'out/v20/H2/rows_nq8_p0.parquet', dd / 'rows_nq8_p0.parquet')
            np.savez(dd / 'pub_oof_B0.npz', ids=np.array([str(x) for x in tr.id.values], dtype='U'), labels=np.array(LABELS), **{'lp_' + c: (v if perm is None else v[:, perm]) for c, v in lp.items()})
            if not (S / tag / 'adapters').exists(): os.symlink(S / 'pub', S / tag / 'adapters')
    paths = {c: S / 'models' / CELLS[c][0] for c in CELLS}
    results = {}
    for tag, runs in (('pos', a.runs), ('neg', 'q8v5')) if a.neg else (('pos', a.runs),):
        run, kw, work = S / ('run_' + tag), S / ('working_' + tag), S / ('work_' + tag)
        if not a.skip_run and (not a.run_only or tag in a.run_only.split(',')):
            for d in (run, kw, work): shutil.rmtree(d, ignore_errors=True); d.mkdir(parents=True)
            for f in ('cl6_load.py', 'ntl_ws.py'): shutil.copy(HERE / 'src' / f, run / f)
            (run / 'main.py').write_text(''.join(open(HERE / 'src' / f).read() + '\n' for f in ('main_prep.py', 'main_queue.py', 'main_results.py')))
            env = dict(os.environ, H12_QUICK='1', H12_REQUIRE_XLA='0', H12_INPUT=str(S / ('input' if tag == 'pos' else 'input_neg')), H12_WORKING=str(kw), H12_WORK=str(work),
                       H12_MODEL_PATH_qwen3_8b=str(paths['q8v5']), H12_MODEL_PATH_llama31_8b=str(paths['ll8v5']), H12_MODEL_PATH_qwen3_14b=str(paths['q14v5']),
                       H12_THREADS='2', H12_QUICK_TRAIN='100', H16_QUICK_EXTRA='90', H12_TIME_LIMIT_H=a.time_limit_h, H16_RUNS=runs, H16_CPU_SLOTS='3', H12_START_GAP_S='1', H12_RAM_MIN_FREE_GB='2')
            if a.xla: env.update(H12_REQUIRE_XLA='1', H12_PJRT_DEVICE='CPU', PJRT_DEVICE='CPU', CPU_NUM_DEVICES='8', H16_FP32='1')   # XLA on PJRT CPU, fp32 (all checks apply)
            t = time.time(); r = subprocess.run([sys.executable, '-u', 'main.py'], cwd=run, env=env, capture_output=True, text=True)
            (S / ('main_%s.log' % tag)).write_text(r.stdout + r.stderr)
            print('main.py (%s) exit %d, %.0f s' % (tag, r.returncode, time.time() - t)); print('\n'.join((r.stdout + r.stderr).splitlines()[-45:]))
            assert r.returncode == 0
        OUT, WS = kw / 'ntl_h16_tpu', kw / 'ntl_h16_weights'
        if tag == 'neg':
            js = {f: json.load(open(OUT / 'q8v5' / ('job_%s.json' % f))) for f in ('f0', 'f1', 'f2', 'f3', 'f4', 'full')}
            ok = all(js['f%d' % k]['status'] == 'k0_fail' for k in range(5)) and js['full']['status'] == 'k0_fail' and (not (WS / 'q8v5').exists() or not os.listdir(WS / 'q8v5'))
            print('NEG: statuses', {f: j['status'] for f, j in js.items()}, '| K0 f0', {k: round(v, 4) if isinstance(v, float) else v for k, v in js['f0']['k0'].items()}, '->', 'PASS' if ok else 'FAIL')
            results['neg'] = dict(n_k0_fail_and_full_stop=bool(ok)); continue
        from safetensors.torch import load_file
        l24s, l24h = make_l24(src, True), make_l24(src, False)
        for rn in runs.split(','):
            cell = rn.replace('x2', ''); pub = S / 'pub'
            js = {f: json.load(open(OUT / rn / ('job_%s.json' % f))) for f in ('f0', 'f1', 'f2', 'f3', 'f4', 'full')}
            ok_a = all(j['status'] == 'done' for j in js.values())
            ok_k = all(js['f%d' % k]['k0']['pass'] for k in range(5)) and js['full']['k0']['pass']
            k0min = min(js['f%d' % k]['k0']['cos_median'] for k in range(5)); argmin = min(js['f%d' % k]['k0']['argmax_agree'] for k in range(5))
            ok_e = True; same_top = True
            for f in ('full', 'f0', 'f1', 'f2', 'f3', 'f4'):
                nm = cell if f == 'full' else '%s_%s' % (cell, f); d, p = WS / rn / nm, pub / nm
                ok_e &= sorted(os.listdir(d)) == ['adapter_config.json', 'adapter_model.safetensors', 'h16_meta.json', 'heads.pt']
                ok_e &= (d / 'adapter_config.json').read_bytes() == (p / 'adapter_config.json').read_bytes()
                a_, b_ = load_file(str(d / 'adapter_model.safetensors')), load_file(str(p / 'adapter_model.safetensors'))
                from safetensors import safe_open
                ok_e &= list(safe_open(str(d / 'adapter_model.safetensors'), 'pt').keys()) == list(safe_open(str(p / 'adapter_model.safetensors'), 'pt').keys())
                ok_e &= all(a_[k].shape == b_[k].shape and a_[k].dtype == b_[k].dtype for k in b_)
                ha, hb = torch.load(d / 'heads.pt'), torch.load(p / 'heads.pt'); ok_e &= list(ha) == list(hb) and all(ha[k].dtype == hb[k].dtype for k in hb)
                top = [k for k in b_ if int(re.search(r'layers\.(\d+)\.', k).group(1)) >= 24]
                same_top &= all(torch.equal(a_[k], b_[k]) for k in top) and len(top) == (42 if cell == 'q14v5' else 0)
                changed = sum(1 for k in b_ if k not in top and not torch.equal(a_[k], b_[k]))
                ok_e &= changed == len(b_) - len(top)       # every trained tensor moved
            worst = {True: 0.0, False: 0.0}; agree = 1.0; d_norm = None
            for k in range(5):
                z = np.load(OUT / rn / ('job_f%d.npz' % k)); ev = z['ev']; G = z['G']
                for strict, fn in ((True, l24s), (False, l24h)):
                    P, _ = fn(spec(cell, str(paths[cell]), [str(WS / rn / ('%s_f%d' % (cell, k)))]), tr.text.values[ev])
                    worst[strict] = max(worst[strict], float(np.abs(P - G).max()))
                    if strict: agree = min(agree, float((P.argmax(1) == G.argmax(1)).mean()))
                if k == 0 and cell == 'q14v5':
                    cd = S / ('ctrl24_%s' % rn); shutil.rmtree(cd, ignore_errors=True); shutil.copytree(WS / rn / ('%s_f0' % cell), cd)   # keep-24 control: A code at keep 24 has no layers 24..26,
                    from safetensors.torch import save_file                                                                              # so the control copy drops their 42 (unused) keys
                    _sd = load_file(str(cd / 'adapter_model.safetensors')); save_file({k_: v_ for k_, v_ in _sd.items() if int(re.search(r'layers\.(\d+)\.', k_).group(1)) < 24}, str(cd / 'adapter_model.safetensors'))
                    Pn, _ = l24s(spec(cell, str(paths[cell]), [str(cd)], keep=24), tr.text.values[ev]); d_norm = float(np.abs(Pn - G).max())
            curve = js['f0'].get('curve', [])
            results[rn] = dict(a_done=ok_a, k_k0=ok_k, e_fileset=bool(ok_e), e_top_bytes=bool(same_top), b_fp32=worst[True] < 1e-3 and agree == 1.0, c_fp16=worst[False] < 0.05,
                               g_control=(d_norm is None) or d_norm > 1e-3, _k0_cos_min_median=k0min, _k0_arg_min=argmin, _max_fp32=worst[True], _max_fp16=worst[False],
                               _curve_f0=[(c_['phase'], round(c_['ba'], 3)) for c_ in curve], _d_norm=d_norm,
                               _extra_micros=[p_['micros'] for p_ in js['f0']['phases']])
            print('CHECKS', rn, results[rn])
    passed = all(v for r_ in results.values() for kk, v in r_.items() if not kk.startswith('_'))
    json.dump(results, open(S / 'cpu_test_result.json', 'w'), indent=1, default=float)
    print('CPU TEST', 'PASS' if passed else 'FAIL')


if __name__ == '__main__':
    main()
