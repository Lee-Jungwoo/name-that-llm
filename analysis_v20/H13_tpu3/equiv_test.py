"""v20-H13 일치 시험(design 9장). cpu_test.py가 만든 WORK(cfg.json, models/, meta_*.npz)를 쓰고 fp32·LoRA dropout 0으로:
  --mode tpu2 (로컬): (b) ntl_spmd.py backend cpu(나누지 않음)  vs  (c) TPU2 코드 그대로(ntl_dp.py single accum 8 → ntl_tpu.py stage 2 6일)
  --mode spmd (Kaggle CPU, torch_xla): (a) ntl_spmd.py backend spmd(메시 데이터 × 모델 2, 가상 장치 8)  vs  (b) backend cpu
비교: stage 1 점검 4번 logit(2,699행 중 고른 행) + stage 2 held-out logit(5 fold) + full 일의 내보낸 LoRA, max |Δ| ≤ 1e-2면 PASS.
민감도 대조: stage 1 첫 점검 → 끝 점검 변화 > 1e-2(학습이 실제로 값을 바꿈).
    python analysis_v20/H13_tpu3/equiv_test.py --scratch <cpu_test scratch> --mode tpu2 --h12 analysis_v20/H12_tpu2/src
"""
import argparse, json, os, shutil, subprocess, sys, time
from pathlib import Path
import numpy as np

ap = argparse.ArgumentParser(); ap.add_argument('--scratch', required=True); ap.add_argument('--mode', choices=['tpu2', 'spmd'], required=True)
ap.add_argument('--h12', default=''); ap.add_argument('--src', default=str(Path(__file__).resolve().parent / 'src')); ap.add_argument('--epochs', type=float, default=2.0)
ap.add_argument('--model', default='qwen3_14b'); ap.add_argument('--work', default=''); a = ap.parse_args()
S = Path(a.scratch); S.mkdir(parents=True, exist_ok=True); work = Path(a.work) if a.work else S / 'work'
C = json.load(open(work / 'cfg.json')); C['LORA_DROPOUT'] = 0.0; C['REQUIRE_XLA'] = False; C['OUT'] = str(S / 'eq_out'); C['WSTAGE'] = str(S / 'eq_weights'); C['QUICK'] = True
C['DEADLINE'] = time.time() + 6 * 3600
cfgp = work / 'cfg_eq.json'; json.dump(C, open(cfgp, 'w'))
ENV = dict(os.environ, H13_FP32='1', H12_THREADS='3')


def rdir(name, files, src):
    d = S / ('eq_' + name); d.mkdir(exist_ok=True)
    for f in files: shutil.copy(Path(src) / f, d / f)
    return d


def runjson(name, s1=None):
    R = dict(MODEL=a.model, A_NAME=name, EPOCHS1=a.epochs, LR_SCALE=2.0, INIT='', S1_PATH=str(work / 'stage1' / (name + '_s1.pt')), SEED_ADD=0,
             S1_DEADLINE=time.time() + 6 * 3600, MODE='eq')
    for f in [work / 'runs' / (name + '_s1_done.json'), Path(R['S1_PATH'])] + list((work / 'runs').glob(name + '_f*_done')) + list((work / 'runs').glob(name + '_full_done')):
        if f.exists(): f.unlink()
    json.dump(R, open(work / 'runs' / (name + '.json'), 'w'))


def sh(cmd, cwd, env, tag):
    t = time.time(); r = subprocess.run(cmd, cwd=cwd, env=env, capture_output=True, text=True); out = r.stdout + r.stderr
    open(S / ('eq_%s.log' % tag), 'w').write(out)
    print('%s: exit %d (%.0f s)' % (tag, r.returncode, time.time() - t))
    print('\n'.join(l for l in out.splitlines() if ('eval' in l or 'done' in l or 'mesh' in l or 'devices' in l) and l.startswith('['))[-2500:])
    assert r.returncode == 0, out[-4000:]


def outputs(name):
    z = np.load(Path(C['OUT']) / name / (name + '_s1.npz')); s2 = {}
    for f in C['FOLDS']:
        j = np.load(Path(C['OUT']) / name / ('job_%s.npz' % f))
        if len(j['ev']): s2[f] = j['s2_G'][-1]
    from safetensors.torch import load_file
    ad = load_file(str(Path(C['WSTAGE']) / name / name / 'adapter_model.safetensors'))
    return z['G'], s2, ad


B = 'eqb'; runjson(B); db = rdir('b', ['cl6_load.py', 'ntl_spmd.py'], a.src)
sh([sys.executable, 'ntl_spmd.py', str(cfgp), B, '1', 'cpu'], db, ENV, 'b_cpu')
if a.mode == 'tpu2':
    O = 'eqc'; runjson(O); dc = rdir('c', ['cl6_load.py', 'ntl_dp.py', 'ntl_tpu.py'], a.h12)
    sh([sys.executable, 'ntl_dp.py', str(cfgp), O, '1', 'single', '1', '8'], dc, ENV, 'c_tpu2_stage1')
    for f in C['FOLDS']: sh([sys.executable, 'ntl_tpu.py', str(cfgp), 'train', '0', O + ':' + f, '1'], dc, ENV, 'c_tpu2_' + f)
    other = 'TPU2 code (ntl_dp single accum 8 + ntl_tpu)'
else:
    O = 'eqa'; runjson(O); da = rdir('a', ['cl6_load.py', 'ntl_spmd.py'], a.src)
    sh([sys.executable, 'ntl_spmd.py', str(cfgp), O, '1', 'spmd'], da, dict(ENV, PJRT_DEVICE='CPU'), 'a_spmd')
    other = 'SPMD split (backend spmd)'
Gb, s2b, adb = outputs(B); Go, s2o, ado = outputs(O)
d1 = float(np.abs(Gb - Go).max()); d1f = float(np.abs(Gb[-1] - Go[-1]).max())
d2 = max(float(np.abs(s2b[f] - s2o[f]).max()) for f in s2b); dad = max(float((adb[k] - ado[k]).abs().max()) for k in adb)
moved = float(np.abs(Gb[-1] - Gb[0]).max())
print(f'{other} vs ntl_spmd cpu (not split): stage 1 evals {Gb.shape[0]} max |dlogp| {d1:.2e} (last {d1f:.2e}) | stage 2 held-out 5 folds {d2:.2e} | full-job LoRA factors {dad:.2e}')
print(f'sensitivity: stage 1 first -> last eval moved {moved:.2e}')
ok = d1 <= 1e-2 and d2 <= 1e-2 and moved > 1e-2
print('EQUIVALENCE (%s)' % a.mode, 'PASS' if ok else 'FAIL', '(threshold 1e-2, design 9장)')
