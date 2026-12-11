"""v20-H12 실패 기준 점검(design 7장): 데이터 병렬 stage 1 == 칩 하나 판?
cpu_test.py가 만든 WORK(cfg.json, models/, meta_*.npz)를 그대로 쓰고, LoRA dropout 0·fp32로 ntl_dp.py를 네 번 돌린다:
  (a) gloo world 2 (accum 1)  vs  (b) single, accum 2   — 같은 seed·같은 전역 배치 30행
  (c) gloo world 4 (accum 1)  vs  (d) single, accum 4   — 같은 seed·같은 전역 배치 60행
stage 1 끝 점검의 logit(log-prob, 고른 train 행 전부) max |Δ| ≤ 1e-2면 PASS. 민감도 대조: 학습 전후 차, (a)와 (c) 차(전역 배치가 다르면 달라야 함).
    out/venv_torch/venv/bin/python analysis_v20/H12_tpu2/dp_equiv_test.py --scratch <cpu_test scratch> [--model qwen3_8b]
"""
import argparse, json, os, subprocess, sys, time
from pathlib import Path
import numpy as np

ap = argparse.ArgumentParser(); ap.add_argument('--scratch', required=True); ap.add_argument('--model', default='qwen3_8b'); ap.add_argument('--epochs', type=float, default=1.0)
a = ap.parse_args()
S = Path(a.scratch); run_dir, work = S / 'run', S / 'work'
C = json.load(open(work / 'cfg.json')); C['LORA_DROPOUT'] = 0.0; C['OUT'] = str(S / 'eq_out'); C['QUICK'] = True
cfgp = work / 'cfg_eq.json'; json.dump(C, open(cfgp, 'w'))
modes = {'eq_dp2': ('gloo', 2, 1), 'eq_acc2': ('single', 1, 2), 'eq_dp4': ('gloo', 4, 1), 'eq_acc4': ('single', 1, 4)}
G = {}
for name, (be, world, accum) in modes.items():
    R = dict(MODEL=a.model, A_NAME=name, EPOCHS1=a.epochs, LR_SCALE=2.0, INIT='', S1_PATH=str(work / 'stage1' / (name + '_s1.pt')), SEED_ADD=0, S1_DEADLINE=time.time() + 7200, MODE=be)
    json.dump(R, open(work / 'runs' / (name + '.json'), 'w'))
    env = dict(os.environ, H12_THREADS=str(max(1, 4 // world)), H12_GLOO_PORT=str(29600 + world))
    t = time.time()
    r = subprocess.run([sys.executable, 'ntl_dp.py', str(cfgp), name, '1', be, str(world), str(accum)], cwd=run_dir, env=env, capture_output=True, text=True)
    out = (r.stdout + r.stderr); open(S / (name + '.log'), 'w').write(out)
    print(f'{name}: backend {be} world {world} accum {accum} -> exit {r.returncode} ({time.time() - t:.0f} s)')
    print('\n'.join(l for l in out.splitlines() if l.startswith('[dp') and ('eval' in l or 'global' in l or 'done' in l))[-1500:])
    assert r.returncode == 0, out[-3000:]
    z = np.load(Path(C['OUT']) / name / (name + '_s1.npz')); G[name] = z['G']
d2 = float(np.abs(G['eq_dp2'][-1] - G['eq_acc2'][-1]).max()); d4 = float(np.abs(G['eq_dp4'][-1] - G['eq_acc4'][-1]).max())
d2_all = float(np.abs(G['eq_dp2'] - G['eq_acc2']).max()); d4_all = float(np.abs(G['eq_dp4'] - G['eq_acc4']).max())
moved = float(np.abs(G['eq_dp2'][-1] - G['eq_dp2'][0]).max()); cross = float(np.abs(G['eq_dp2'][-1] - G['eq_dp4'][-1]).max())
print(f'world 2 vs one chip accum 2: final max |dlogp| {d2:.2e} (all 4 evals {d2_all:.2e}) | world 4 vs accum 4: final {d4:.2e} (all evals {d4_all:.2e})')
print(f'sensitivity: dp2 first->last eval moved {moved:.2e} | dp2 vs dp4 (other global batch) {cross:.2e}')
ok = d2_all <= 1e-2 and d4_all <= 1e-2 and moved > 1e-2
print('DP EQUIVALENCE', 'PASS' if ok else 'FAIL', '(threshold 1e-2, design 7장)')
