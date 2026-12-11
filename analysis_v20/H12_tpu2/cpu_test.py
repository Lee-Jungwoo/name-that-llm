"""v20-H12 CPU 시험 길: 작은 Qwen3·작은 Llama(26층, hidden 32, 진짜 Qwen·Llama-3.1 토크나이저)로 커널 셀 전부(QUICK, REQUIRE_XLA False,
stage 1 = gloo 데이터 병렬 world 2 = TPU의 xla 길과 같은 코드)를 돌리고, 세 run(q8v5, ll8v5, q8v5e2)의 A-format 출력을
**A Av20c infer.py의 l24_predict 원문**으로 읽어 학습 코드의 stage 2 held-out 예측과 비교한다.

    out/venv_torch/venv/bin/python analysis_v20/H12_tpu2/cpu_test.py --tok <Qwen 토크나이저> --tok-llama <Llama 토크나이저> --scratch <빈 폴더>
판정(run마다): (a) 6일 done, (b) fp32로 바꾼 A 코드 vs 학습 코드 log-prob 최대 차 < 1e-3, argmax 같음, (c) A 코드 원문(fp16) 최대 차 < 0.05,
(d) 6어댑터 + groups + train_texts, (e) meta.json 라벨, (f) 키 336·heads 20, (g) final norm 켬 대조, + (h) stage 1 DP 4번 점검·가중치 공유.
"""
import argparse, glob, json, os, re, shutil, subprocess, sys, time
from pathlib import Path

import numpy as np, pandas as pd, torch

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
RUNS = [('q8v5', 'tinyq'), ('ll8v5', 'tinyl'), ('q8v5e2', 'tinyq')]
A_NB = ROOT / 'analysis_v19/H3_pool20/kernel_Av20c/ntl-v19-h3-av20c.ipynb'
LABELS = ['claude-fable-5', 'claude-opus-4-6', 'claude-opus-4-8', 'claude-opus-5', 'claude-sonnet-5',
          'gemini-3.1-pro-preview', 'gemini-3.6-flash', 'gemini-3.7-flash', 'gemini-3.8-flash', 'glm-5.3', 'glm-5.3-flash',
          'gpt-5.5', 'gpt-5.6-luna', 'gpt-5.6-sol', 'gpt-5.6-terra', 'gpt-6-astra', 'kimi-k3', 'qwen3.8-max']   # A infer.py LABELS


def a_l24_source():
    nb = json.load(open(A_NB)); s = ''.join(nb['cells'][23]['source'])
    i = s.find('@torch.no_grad()\ndef l24_predict'); assert i >= 0
    rest = s[i:].split('\n'); out = [rest[0], rest[1]]
    for ln in rest[2:]:
        if ln and not ln[0].isspace(): break
        out.append(ln)
    return '\n'.join(out) + '\n'


def make_tiny(tok_dir, dst, kind='qwen'):
    from transformers import AutoTokenizer, Qwen3Config, Qwen3Model, LlamaConfig, LlamaModel
    tok = AutoTokenizer.from_pretrained(tok_dir)
    torch.manual_seed(0 if kind == 'qwen' else 1)
    if kind == 'qwen':
        cfg = Qwen3Config(vocab_size=len(tok), hidden_size=32, intermediate_size=64, num_hidden_layers=26, num_attention_heads=2, num_key_value_heads=1,
                          head_dim=16, max_position_embeddings=512, tie_word_embeddings=False, architectures=['Qwen3Model'])
        m = Qwen3Model(cfg)
    else:
        cfg = LlamaConfig(vocab_size=len(tok), hidden_size=32, intermediate_size=64, num_hidden_layers=26, num_attention_heads=2, num_key_value_heads=1,
                          head_dim=16, max_position_embeddings=512, tie_word_embeddings=False, bos_token_id=tok.bos_token_id, eos_token_id=tok.eos_token_id,
                          architectures=['LlamaModel'])
        m = LlamaModel(cfg)
    with torch.no_grad():   # a non-trivial final norm, so 'final norm on/off' would show
        m.norm.weight.copy_(torch.rand_like(m.norm.weight) + 0.5)
    m = m.to(torch.bfloat16)   # the real base is bf16: save_cut keeps bf16, so the A path and the cut read the same weights
    m.save_pretrained(dst, safe_serialization=True); tok.save_pretrained(dst)
    return dst


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--tok', required=True); ap.add_argument('--tok-llama', required=True); ap.add_argument('--scratch', required=True); ap.add_argument('--skip-run', action='store_true')
    a = ap.parse_args()
    S = Path(a.scratch); S.mkdir(parents=True, exist_ok=True)
    run, inp, kw, work = S / 'run', S / 'input', S / 'working', S / 'work'
    if not a.skip_run:
        for d in (run, inp, kw, work): shutil.rmtree(d, ignore_errors=True); d.mkdir(parents=True)
        make_tiny(a.tok, str(S / 'tinyq')); make_tiny(a.tok_llama, str(S / 'tinyl'), 'llama')
        (inp / 'name-that-llm').mkdir(); (inp / 'ntl-v20h12-data').mkdir()
        for f in ('train.csv', 'test.csv'): os.symlink(ROOT / 'data/name-that-llm' / f, inp / 'name-that-llm' / f)
        for f in ('pool_h12.parquet', 'fold_B0.csv'): os.symlink(ROOT / 'out/v20/H12/ds' / f, inp / 'ntl-v20h12-data' / f)
        for f in ('cl6_load.py', 'ntl_tpu.py', 'ntl_dp.py'): shutil.copy(HERE / 'src' / f, run / f)
        code = ''.join(open(HERE / 'src' / f).read() + '\n' for f in ('main_prep.py', 'main_queue.py', 'main_results.py'))
        (run / 'main.py').write_text(code)
        env = dict(os.environ, H12_QUICK='1', H12_REQUIRE_XLA='0', H12_INPUT=str(inp), H12_WORKING=str(kw), H12_WORK=str(work),
                   H12_MODEL_PATH_qwen3_8b=str(S / 'tinyq'), H12_MODEL_PATH_llama31_8b=str(S / 'tinyl'), H12_CPU_WORLD='2', H12_THREADS='2',
                   H12_QUICK_TRAIN='100', H12_QUICK_POOL='20', H12_RAM_MIN_FREE_GB='1', H12_START_GAP_S='1', H12_TIME_LIMIT_H=os.environ.get('H12_TIME_LIMIT_H', '2.0'))
        t = time.time()
        r = subprocess.run([sys.executable, '-u', 'main.py'], cwd=run, env=env, capture_output=True, text=True)
        (S / 'main.log').write_text(r.stdout + r.stderr)
        print('main.py exit', r.returncode, '%.0f s' % (time.time() - t)); print('\n'.join((r.stdout + r.stderr).splitlines()[-70:]))
        assert r.returncode == 0
    fb = pd.read_csv(ROOT / 'out/v20/H12/ds/fold_B0.csv', dtype={'id': str}); fmap = dict(zip(fb.id, fb.fold))
    tr = pd.read_csv(ROOT / 'data/name-that-llm/train.csv', dtype={'id': str}); tr['text'] = tr.text.fillna('')
    tr = tr.groupby(tr.id.map(fmap), group_keys=False).head(20).reset_index(drop=True)
    import gc
    from transformers import AutoTokenizer, AutoModel
    _orig = AutoModel.from_pretrained
    class _AM:   # CPU: no accelerate -> drop device_map only (as H7 smoke_run.py)
        @staticmethod
        def from_pretrained(*x, **k): return _orig(*x, **{q: v for q, v in k.items() if q != 'device_map'})
    src = a_l24_source()
    def make(strict):
        g = dict(np=np, torch=torch, os=os, json=json, gc=gc, time=time, AutoTokenizer=AutoTokenizer, AutoModel=_AM, LABELS=LABELS,
                 log=lambda *x: None, pipelined=None, spans_devices=lambda m: False)
        exec(src.replace('torch.float16', 'torch.float32') if strict else src, g)
        return g['l24_predict']
    ALL = {}
    for run_name, tiny in RUNS:
        model = str(S / tiny); WS = kw / 'ntl_h12_weights' / run_name; OUTD = kw / 'ntl_h12_tpu' / run_name
        folders = sorted(d for d in os.listdir(WS) if (WS / d).is_dir()) if WS.exists() else []; raw = sorted(f for f in os.listdir(WS) if f.endswith('_stage2.pt'))
        print('\n==', run_name, 'A folders', folders, '| raw stage-2 weights', raw)
        ok_a = folders == sorted([run_name] + [f'{run_name}_f{k}' for k in range(5)]) and len(raw) == 6
        spec0 = {"name": run_name, "type": "l24", "path": model, "keep": 24, "layers": [2, 4, 6, 8, 12, 16, 20, 24], "w": 2.0, "bs": 16, "max_len": 384}  # A cell 26 q8v5 / ll8v5 line
        worst = {True: 0.0, False: 0.0}; agree = {True: 1.0, False: 1.0}; nrows = 0
        for k in range(5):
            z = np.load(OUTD / f'job_f{k}.npz'); ev = z['ev']; G = z['s2_G'][-1]; nrows += len(ev)
            assert (np.array(tr.id.map(fmap).values)[ev] == k).all()
            for strict in (True, False):
                P, _ = make(strict)(dict(spec0, adapters=[str(WS / f'{run_name}_f{k}')]), tr.text.values[ev])
                d = float(np.abs(P - G).max()); worst[strict] = max(worst[strict], d); agree[strict] = min(agree[strict], float((P.argmax(1) == G.argmax(1)).mean()))
        print(f'held-out rows compared {nrows} | A code fp32: max |dlogp| {worst[True]:.2e}, argmax agree {agree[True]:.3f} | A code as is (fp16): max |dlogp| {worst[False]:.2e}, argmax agree {agree[False]:.3f}')
        six = [str(WS / f'{run_name}_f{k}') for k in range(5)] + [str(WS / run_name)]
        grp = np.unique(tr.prompt_id.values[:30], return_inverse=True)[1]
        P6, C6, (Zte, Ztr) = make(False)(dict(spec0, adapters=six), tr.text.values[:30], grp, train_texts=tr.text.values[:12])
        ok_full = np.isfinite(P6).all() and np.isfinite(C6).all() and Zte.shape == (30, 32 * 8) and Ztr.shape == (12, 32 * 8)
        print('six adapters with groups + train_texts: plain', P6.shape, 'centered', C6.shape, 'features', Zte.shape, Ztr.shape, 'finite', ok_full)
        Pn, _ = make(True)(dict(spec0, adapters=[str(WS / f'{run_name}_f0')], no_final_norm=True), tr.text.values[np.load(OUTD / 'job_f0.npz')['ev']])
        d_norm = float(np.abs(Pn - np.load(OUTD / 'job_f0.npz')['s2_G'][-1]).max())
        print(f'control: A path with no_final_norm differs by {d_norm:.2e} (must be > 1e-3)')
        meta = json.load(open(WS / f'{run_name}_f0/meta.json')); cfg = json.load(open(WS / f'{run_name}_f0/adapter_config.json'))
        ok_lab = meta['labels'] == LABELS
        from safetensors.torch import load_file
        sd = load_file(str(WS / f'{run_name}_f0/adapter_model.safetensors')); H = torch.load(WS / f'{run_name}_f0/heads.pt')
        print('adapter keys', len(sd), 'e.g.', sorted(sd)[:1], '| r', cfg['r'], 'alpha', cfg['lora_alpha'], '| heads', len(H), '| meta stage1', meta.get('stage1'))
        ok_keys = len(sd) == 24 * 7 * 2 and all(k.startswith('base_model.model.layers.') for k in sd) and set(H) == {f'norms.{i}.{w}' for i in range(8) for w in ('weight', 'bias')} | {f'{p}.{w}' for p in ('plain', 'centered') for w in ('weight', 'bias')}
        s1 = np.load(OUTD / f'{run_name}_s1.npz'); sd1 = json.load(open(work / 'runs' / f'{run_name}_s1_done.json'))
        ok_s1 = len(s1['bz']) == 4 and int(s1['world']) == 2 and len(s1['ev']) == len(tr) and meta.get('stage1', {}).get('world') == 2 and np.isfinite(s1['G']).all()
        print(f'stage 1 (gloo world {int(s1["world"])}): evals {len(s1["bz"])} at {s1["steps"].tolist()} on {len(s1["ev"])} rows, BA_zero {np.round(s1["bz"], 4).tolist()}, {sd1["steps"]}/{sd1["total"]} steps')
        ALL[run_name] = dict(a_six_jobs=ok_a, b_fp32_exact=worst[True] < 1e-3 and agree[True] == 1.0, c_fp16_close=worst[False] < 0.05, d_full_and_six=bool(ok_full),
                             e_labels=ok_lab, f_keys=ok_keys, g_final_norm_on=d_norm > 1e-3, h_stage1_dp=bool(ok_s1), _max_fp32=worst[True], _max_fp16=worst[False])
    # q8v5e2 really continued from q8v5 (its init file = the q8v5 stage-1 weights)
    r2 = json.load(open(work / 'runs' / 'q8v5e2.json')); ok_init = r2['INIT'].endswith('stage1/q8v5_s1.pt')
    for rn, c in ALL.items(): print('CHECKS', rn, c)
    passed = all(v for c in ALL.values() for kk, v in c.items() if not kk.startswith('_')) and ok_init and len(ALL) == 3
    print('q8v5e2 init', r2['INIT'], ok_init); print('CPU TEST', 'PASS' if passed else 'FAIL')


if __name__ == '__main__':
    main()
