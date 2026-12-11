"""v20-H13 CPU 시험 길: 작은 Qwen3(30층, hidden 32, 머리 4·kv 2, 진짜 Qwen3-14B 토크나이저, bf16, 여러 shard + index로 저장)로 커널 셀 전부
(QUICK, REQUIRE_XLA False, backend cpu = 나누지 않은 같은 코드)를 돌리고, 두 run(q14v5, q14v5e2)의 A 꼴 출력을
**A Av20c infer.py의 l24_predict 원문(q14v5 줄: keep 27)**으로 읽어 학습 코드의 stage 2 held-out 예측과 비교한다.

    out/venv_torch/venv/bin/python analysis_v20/H13_tpu3/cpu_test.py --tok <Qwen3 토크나이저> --scratch <빈 폴더>
판정(run마다): (a) A 폴더 6 + 원 .pt 6, (b) fp32로 바꾼 A 코드(keep 27) vs 학습 코드 log-prob 최대 차 < 1e-3, argmax 같음, (c) A 원문(fp16) < 0.05,
(d) 6어댑터 + groups + train_texts 유한, (e) meta.json 라벨, (f) 키 24층 × 7 × 2·heads 20, (g) 대조: keep 24(final norm 켬)면 달라짐(> 1e-3),
(h) stage 1 점검·가중치 공유, (i) shard 고르기: 0..23층 + 임베딩이 든 shard만 복사, index 줄임.
"""
import argparse, glob, json, os, shutil, subprocess, sys, time
from pathlib import Path

import numpy as np, pandas as pd, torch

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
RUNS = ['q14v5', 'q14v5e2']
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


def a_q14v5_line():
    nb = json.load(open(A_NB)); s = ''.join(nb['cells'][26]['source'])
    ln = next(l for l in s.split('\n') if '"name": "q14v5"' in l); print('A cell 26 q14v5 line:', ln.strip())
    assert '"keep": 27' in ln and '"max_len": 384' in ln and 'no_final_norm' not in ln and 'eos_id' not in ln
    return 27


def make_tiny(tok_dir, dst, layers=30):
    from transformers import AutoTokenizer, Qwen3Config, Qwen3Model
    tok = AutoTokenizer.from_pretrained(tok_dir); torch.manual_seed(0)
    cfg = Qwen3Config(vocab_size=len(tok), hidden_size=32, intermediate_size=64, num_hidden_layers=layers, num_attention_heads=4, num_key_value_heads=2,
                      head_dim=8, max_position_embeddings=512, tie_word_embeddings=False, architectures=['Qwen3Model'])
    m = Qwen3Model(cfg)
    with torch.no_grad(): m.norm.weight.copy_(torch.rand_like(m.norm.weight) + 0.5)   # a non-trivial final norm: 'norm on/off' shows
    m = m.to(torch.bfloat16)
    m.save_pretrained(dst, safe_serialization=True, max_shard_size='60KB'); tok.save_pretrained(dst)   # many shards + index, as the real 8-shard model
    return dst


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--tok', required=True); ap.add_argument('--scratch', required=True); ap.add_argument('--skip-run', action='store_true')
    a = ap.parse_args()
    S = Path(a.scratch); S.mkdir(parents=True, exist_ok=True)
    run, inp, kw, work = S / 'run', S / 'input', S / 'working', S / 'work'
    A_KEEP = a_q14v5_line()
    if not a.skip_run:
        for d in (run, inp, kw, work): shutil.rmtree(d, ignore_errors=True); d.mkdir(parents=True)
        make_tiny(a.tok, str(S / 'tinyq14'))
        (inp / 'name-that-llm').mkdir(); (inp / 'ntl-v20h12-data').mkdir()
        for f in ('train.csv', 'test.csv'): os.symlink(ROOT / 'data/name-that-llm' / f, inp / 'name-that-llm' / f)
        for f in ('pool_h12.parquet', 'fold_B0.csv'): os.symlink(ROOT / 'out/v20/H12/ds' / f, inp / 'ntl-v20h12-data' / f)
        for f in ('cl6_load.py', 'ntl_spmd.py'): shutil.copy(HERE / 'src' / f, run / f)
        code = ''.join(open(HERE / 'src' / f).read() + '\n' for f in ('main_prep.py', 'main_queue.py', 'main_results.py'))
        (run / 'main.py').write_text(code)
        env = dict(os.environ, H12_QUICK='1', H12_REQUIRE_XLA='0', H13_BACKEND='cpu', H12_INPUT=str(inp), H12_WORKING=str(kw), H12_WORK=str(work),
                   H12_MODEL_PATH_qwen3_14b=str(S / 'tinyq14'), H12_THREADS='3', H12_QUICK_TRAIN='100', H12_QUICK_POOL='40',
                   H12_TIME_LIMIT_H=os.environ.get('H12_TIME_LIMIT_H', '2.0'))
        t = time.time()
        r = subprocess.run([sys.executable, '-u', 'main.py'], cwd=run, env=env, capture_output=True, text=True)
        (S / 'main.log').write_text(r.stdout + r.stderr)
        print('main.py exit', r.returncode, '%.0f s' % (time.time() - t)); print('\n'.join((r.stdout + r.stderr).splitlines()[-60:]))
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
    # (i) shard selection: only shards with layers 0..23 + embeddings copied, index pruned
    mc = json.load(open(work / 'models/qwen3_14b.json')); ixs = json.load(open(S / 'tinyq14/model.safetensors.index.json'))['weight_map']
    ixd = json.load(open(Path(mc['MODEL_PATH']) / 'model.safetensors.index.json'))['weight_map']
    import re
    want = {k for k in ixs if (('layers.' in k and int(re.search(r'layers\.(\d+)\.', k).group(1)) < 24) or 'embed_tokens' in k)}
    ok_shards = set(ixd) == want and sorted(set(ixd.values())) == sorted(f for f in os.listdir(mc['MODEL_PATH']) if f.endswith('.safetensors')) and len(set(ixd.values())) < len(set(ixs.values()))
    print(f'(i) shards: source {len(set(ixs.values()))} files / {len(ixs)} tensors -> copied {len(set(ixd.values()))} files / {len(ixd)} tensors (layers 0..23 + embeddings) {ok_shards}')
    model = str(S / 'tinyq14'); ALL = {}
    for run_name in RUNS:
        WS = kw / 'ntl_h13_weights' / run_name; OUTD = kw / 'ntl_h13_tpu' / run_name
        folders = sorted(d for d in os.listdir(WS) if (WS / d).is_dir()) if WS.exists() else []; raw = sorted(f for f in os.listdir(WS) if f.endswith('_stage2.pt')) if WS.exists() else []
        print('\n==', run_name, 'A folders', folders, '| raw stage-2 weights', raw)
        ok_a = folders == sorted([run_name] + [f'{run_name}_f{k}' for k in range(5)]) and len(raw) == 6
        spec0 = {"name": run_name, "type": "l24", "path": model, "keep": A_KEEP, "layers": [2, 4, 6, 8, 12, 16, 20, 24], "w": 3.0, "bs": 8, "max_len": 384, "twin": 0.35, "gauss": 0.70}  # A cell 26 q14v5 line
        worst = {True: 0.0, False: 0.0}; agree = {True: 1.0, False: 1.0}; nrows = 0
        for k in range(5):
            z = np.load(OUTD / f'job_f{k}.npz'); ev = z['ev']; G = z['s2_G'][-1]; nrows += len(ev)
            assert (np.array(tr.id.map(fmap).values)[ev] == k).all()
            for strict in (True, False):
                P, _ = make(strict)(dict(spec0, adapters=[str(WS / f'{run_name}_f{k}')]), tr.text.values[ev])
                d = float(np.abs(P - G).max()); worst[strict] = max(worst[strict], d); agree[strict] = min(agree[strict], float((P.argmax(1) == G.argmax(1)).mean()))
        print(f'held-out rows compared {nrows} | A code fp32 keep {A_KEEP}: max |dlogp| {worst[True]:.2e}, argmax agree {agree[True]:.3f} | A code as is (fp16): max |dlogp| {worst[False]:.2e}, argmax agree {agree[False]:.3f}')
        six = [str(WS / f'{run_name}_f{k}') for k in range(5)] + [str(WS / run_name)]
        grp = np.unique(tr.prompt_id.values[:30], return_inverse=True)[1]
        P6, C6, (Zte, Ztr) = make(False)(dict(spec0, adapters=six), tr.text.values[:30], grp, train_texts=tr.text.values[:12])
        ok_full = np.isfinite(P6).all() and np.isfinite(C6).all() and Zte.shape == (30, 32 * 8) and Ztr.shape == (12, 32 * 8)
        print('six adapters with groups + train_texts: plain', P6.shape, 'centered', C6.shape, 'features', Zte.shape, Ztr.shape, 'finite', ok_full)
        ev0 = np.load(OUTD / 'job_f0.npz')['ev']; G0 = np.load(OUTD / 'job_f0.npz')['s2_G'][-1]
        Pn, _ = make(True)(dict(spec0, keep=24, adapters=[str(WS / f'{run_name}_f0')]), tr.text.values[ev0])
        d_norm = float(np.abs(Pn - G0).max())
        Pk, _ = make(True)(dict(spec0, keep=24, no_final_norm=True, adapters=[str(WS / f'{run_name}_f0')]), tr.text.values[ev0])
        d_k24n = float(np.abs(Pk - G0).max())
        print(f'control: A path keep 24 (final norm on hs[24]) differs by {d_norm:.2e} (must be > 1e-3) | keep 24 + no_final_norm {d_k24n:.2e} (must be < 1e-3: same as keep 27)')
        meta = json.load(open(WS / f'{run_name}_f0/meta.json')); cfg = json.load(open(WS / f'{run_name}_f0/adapter_config.json'))
        ok_lab = meta['labels'] == LABELS
        from safetensors.torch import load_file
        sd = load_file(str(WS / f'{run_name}_f0/adapter_model.safetensors')); H = torch.load(WS / f'{run_name}_f0/heads.pt')
        print('adapter keys', len(sd), 'e.g.', sorted(sd)[:1], '| r', cfg['r'], 'alpha', cfg['lora_alpha'], '| heads', len(H), '| meta stage1', meta.get('stage1'), '| a_keep', meta.get('a_keep'))
        ok_keys = len(sd) == 24 * 7 * 2 and all(k.startswith('base_model.model.layers.') for k in sd) and max(int(re.search(r'layers\.(\d+)\.', k).group(1)) for k in sd) == 23 and \
            set(H) == {f'norms.{i}.{w}' for i in range(8) for w in ('weight', 'bias')} | {f'{p}.{w}' for p in ('plain', 'centered') for w in ('weight', 'bias')}
        s1 = np.load(OUTD / f'{run_name}_s1.npz'); sd1 = json.load(open(work / 'runs' / f'{run_name}_s1_done.json'))
        ok_s1 = len(s1['bz']) >= 1 and int(s1['world']) == 8 and len(s1['ev']) == len(tr) and meta.get('stage1', {}).get('world') == 8 and np.isfinite(s1['G']).all()
        print(f'stage 1 (backend {s1["backend"]}, {int(s1["world"])} slices x {int(s1["batch"])}): evals {len(s1["bz"])} at {s1["steps"].tolist()} on {len(s1["ev"])} rows, BA_zero {np.round(s1["bz"], 4).tolist()}, {sd1["steps"]}/{sd1["total"]} steps')
        ALL[run_name] = dict(a_six_jobs=ok_a, b_fp32_exact=worst[True] < 1e-3 and agree[True] == 1.0, c_fp16_close=worst[False] < 0.05, d_full_and_six=bool(ok_full),
                             e_labels=ok_lab, f_keys=ok_keys, g_keep27_no_norm=d_norm > 1e-3 and d_k24n < 1e-3, h_stage1=bool(ok_s1), _max_fp32=worst[True], _max_fp16=worst[False])
    r2 = json.load(open(work / 'runs' / 'q14v5e2.json')); ok_init = r2['INIT'].endswith('stage1/q14v5_s1.pt')
    for rn, c in ALL.items(): print('CHECKS', rn, c)
    passed = all(v for c in ALL.values() for kk, v in c.items() if not kk.startswith('_')) and ok_init and ok_shards and len(ALL) == 2
    print('q14v5e2 init', r2['INIT'], ok_init); print('CPU TEST', 'PASS' if passed else 'FAIL')


if __name__ == '__main__':
    main()
