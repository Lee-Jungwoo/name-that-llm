"""v20-H4: build_an8_ds.py(+ dist_guard 한 줄) 끝까지 시험. 올리지 않음, CPU.
가짜 fold 가중치(공개 config로 셈한 524키 꼴, 값 0, F32) + 가짜 OOF(공개 OOF 변형)를 out/v20/H4/hooktest/에 만들고 두 경우를 돌림:
  case TEMP: fold 0,2,3,4 = 공개 OOF 그대로, fold1 = × 0.7  → fold1 TEMP, calibration/fold1.json 사본, check_swap 다시 PASS, BUILD OK, 공개 json 바이트 그대로
  case FAIL: fold3 = 클래스 0 +1.0 → DIST_GUARD FAIL, exit 1
"""
import hashlib, json, os, runpy, shutil, struct, subprocess, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / 'analysis_v20/H3_prep'))
import check_swap as C  # noqa: E402
G = runpy.run_path(str(HERE / 'dist_guard.py'))
PUB = G['PUB']
W = ROOT / 'out/v20/H4/hooktest'


def fake_weights(path):
    exp = C.expected_from_config(json.loads((PUB / 'base/config.json').read_text()))
    head, off = {}, 0
    for k, s in exp.items():
        n = int(np.prod(s)) * 4
        head[k] = dict(dtype='F32', shape=s, data_offsets=[off, off + n])
        off += n
    hb = json.dumps(head).encode()
    hb += b' ' * (-len(hb) % 8)
    with open(path, 'wb') as f:
        f.write(struct.pack('<Q', len(hb)) + hb)
        f.truncate(8 + len(hb) + off)   # 0으로 채움(희소 파일)


def case(name, mods):
    d = W / name / 'nq8'
    shutil.rmtree(W / name, ignore_errors=True)
    one = W / 'fake_trainables.safetensors'
    for k in range(5):
        (d / f'fold{k}').mkdir(parents=True)
        os.link(one, d / f'fold{k}' / 'trainables.safetensors')
        o = G['public_as_ours'](k, **mods.get(k, {}))
        np.savez(d / f'oof_fold{k}.npz', rows=o['rows'], plain=o['plain'], centered=o['centered'], centered_bias=o['centered_bias'])
    r = subprocess.run([str(ROOT / '.venv/bin/python'), str(ROOT / 'analysis_v20/H3_prep/build_an8_ds.py'), '--folds', str(d),
                        '--work', str(W / name / 'work')], capture_output=True, text=True)
    print(f'\n######## case {name}: exit {r.returncode}')
    print('\n'.join(l for l in r.stdout.splitlines() if not l.startswith('  ')), r.stderr[-2000:])
    return r, W / name / 'work' / 'ntl-native-q8-v20h2'


W.mkdir(parents=True, exist_ok=True)
fake_weights(W / 'fake_trainables.safetensors')
pub_sha = {k: hashlib.sha256((PUB / f'calibration/fold{k}.json').read_bytes()).hexdigest() for k in range(5)}
r1, t1 = case('temp', {1: dict(mul=0.7)})
sh = np.zeros(18); sh[0] = 1.0
r2, _ = case('fail', {3: dict(shift=sh)})
after = {k: hashlib.sha256((PUB / f'calibration/fold{k}.json').read_bytes()).hexdigest() for k in range(5)}
c1 = json.loads((t1 / 'calibration/fold1.json').read_text())['models']['qwen8']
p1 = json.loads((PUB / 'calibration/fold1.json').read_text())['models']['qwen8']
same_other = all(hashlib.sha256((t1 / f'calibration/fold{k}.json').read_bytes()).hexdigest() == pub_sha[k] for k in (0, 2, 3, 4))
linked = (t1 / 'calibration/fold1.json').stat().st_nlink
print(f'\ntemp case: fold1 plain_scale {p1["plain_scale"]:.6f} -> {c1["plain_scale"]:.6f} (×{c1["plain_scale"] / p1["plain_scale"]:.4f}), '
      f'centered_scale {p1["centered_scale"]:.6f} -> {c1["centered_scale"]:.6f} (×{c1["centered_scale"] / p1["centered_scale"]:.4f}); '
      f'fold1.json nlink {linked}; other folds = public bytes {same_other}')
print(f'public calibration bytes unchanged after both cases: {pub_sha == after}')
ok = (r1.returncode == 0 and 'BUILD OK' in r1.stdout and 'DIST_GUARD fold1 TEMP' in r1.stdout and linked == 1 and same_other
      and r2.returncode == 1 and 'DIST_GUARD fold3 FAIL' in r2.stdout and 'BUILD OK' not in r2.stdout and pub_sha == after)
print(f'== HOOK TEST {"PASS" if ok else "FAIL"} ==')
shutil.rmtree(W)
print('removed', W)
