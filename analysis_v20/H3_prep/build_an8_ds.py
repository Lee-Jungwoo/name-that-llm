"""v20-H3: native Q8 fold 0~4 커널 출력 → 바꿔 끼울 폴더 `ntl-native-q8-v20h2/` 조립 + check_swap + (--upload일 때만) 비공개 데이터셋.

    .venv/bin/python analysis_v20/H3_prep/build_an8_ds.py --folds out/v20/H2/nq8f0_out/nq8 out/v20/H2/nq8f12_out/nq8 out/v20/H2/nq8f34_out/nq8
    (한 fold 한 커널이면 nq8f1_out/nq8 … nq8f4_out/nq8를 넘김. 순서 상관없음: 각 폴더의 fold{k}/trainables.safetensors를 찾음)
    --simulate: (공개 fold 가중치가 있을 때만; 12-10 판정 뒤 지움 → out/v20/H3/dl_native.sh로 다시 받음) 공개 fold 가중치를 '우리 출력' 자리에 하드 링크로 넣어 조립·점검 경로만 시험(올리지 않음).
    --upload: check_swap PASS이고 다섯 fold 모두 공개와 바이트가 다를 때만 `blkbeansoymilk/ntl-native-q8-v20h2` 비공개로 올림.

조립: manifest.json·base/·calibration/·그 밖 공개 파일 = 공개 폴더 하드 링크(바이트 그대로; manifest의 file_hashes는 공개 가중치 값으로 남지만
A는 manifest에서 classes만 읽음), fold{k}/trainables.safetensors = 우리 것. 하드 링크라 디스크를 더 쓰지 않음.
"""
import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
import check_swap as C  # noqa: E402

PUB = ROOT / 'out/v20/H3/pub/ntl-native-q8-multidepth-fivefold-0679'
NAME, DS = 'ntl-native-q8-v20h2', 'blkbeansoymilk/ntl-native-q8-v20h2'
K = str(ROOT / '.venv/bin/kaggle')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--folds', nargs='*', default=[])
    p.add_argument('--simulate', action='store_true')
    p.add_argument('--upload', action='store_true')
    p.add_argument('--work', default=str(ROOT / 'out/v20/H3/an8ds'))
    a = p.parse_args()
    work = Path(a.work)
    if a.simulate:
        assert not a.upload
        sim = ROOT / 'out/v20/H3/sim_outputs/nq8'
        shutil.rmtree(sim.parent, ignore_errors=True)
        for k in range(5):
            (sim / f'fold{k}').mkdir(parents=True)
            (sim / f'fold{k}' / 'trainables.safetensors').hardlink_to(PUB / f'fold{k}' / 'trainables.safetensors')
        a.folds = [str(sim)]
        work = ROOT / 'out/v20/H3/an8ds_sim'
    src = {}
    for d in map(Path, a.folds):
        for k in range(5):
            f = d / f'fold{k}' / 'trainables.safetensors'
            if f.is_file():
                assert k not in src, f'fold{k} found twice: {src[k]} {f}'
                src[k] = f
    assert sorted(src) == list(range(5)), f'need fold0..4, got {sorted(src)}'
    tgt = work / NAME
    shutil.rmtree(work, ignore_errors=True)
    for f in PUB.rglob('*'):
        if f.is_file():
            r = f.relative_to(PUB)
            if r.parts[-1] == 'trainables.safetensors':
                continue
            (tgt / r).parent.mkdir(parents=True, exist_ok=True)
            (tgt / r).hardlink_to(f)
    for k, f in src.items():
        (tgt / f'fold{k}').mkdir(parents=True, exist_ok=True)
        (tgt / f'fold{k}' / 'trainables.safetensors').hardlink_to(f.resolve())
        print(f'fold{k} <- {f.relative_to(ROOT) if f.is_relative_to(ROOT) else f}')
    fails, warns, same = C.check(PUB, tgt)
    verdict = C.report(fails, warns, same)
    swapped = [k for k in range(5) if f'fold{k} trainables bytes differ (= swapped weights)' in warns]
    print(f'swapped folds (bytes differ from public): {swapped}')
    if verdict != 'PASS':
        sys.exit(1)
    if not __import__('runpy').run_path(str(ROOT / 'analysis_v20/H4_distguard/dist_guard.py'))['an8_hook'](PUB, tgt, src, a.simulate): sys.exit(1)  # v20-H4 R54 분포 가드(fold 0~4, TEMP면 calibration 사본)
    if not a.upload:
        print('== BUILD OK (not uploaded) ==')
        return
    assert swapped == list(range(5)), f'refuse to upload: folds {sorted(set(range(5)) - set(swapped))} are the public bytes'
    (work / 'dataset-metadata.json').write_text(json.dumps(dict(title=NAME, id=DS, isPrivate=True, licenses=[dict(name='other')]), indent=1))
    up = [K, 'datasets', 'create', '-p', str(work), '--dir-mode', 'zip', '-t']   # -u 없음 = 비공개; 폴더는 zip으로 올라가 Kaggle이 풂(추정)
    if subprocess.run([K, 'datasets', 'status', DS], capture_output=True, text=True).stdout.lower().count('ready'):
        up = [K, 'datasets', 'version', '-p', str(work), '--dir-mode', 'zip', '-t', '-m', f'v20-H3 AN8 {time.strftime("%F %T")}']
    subprocess.run(up, check=True)
    for _ in range(90):
        st = subprocess.run([K, 'datasets', 'status', DS], capture_output=True, text=True).stdout.strip()
        print(time.strftime('%T'), 'status', st[-40:], flush=True)
        if 'ready' in st.lower():
            break
        time.sleep(20)
    files = subprocess.run([K, 'datasets', 'files', DS, '--page-size', '200'], capture_output=True, text=True).stdout
    print(files)
    need = [f'fold{k}/trainables.safetensors' for k in range(5)] + ['manifest.json', 'base/vocab.json'] + [f'calibration/fold{k}.json' for k in range(5)]
    missing = [n for n in need if n not in files]
    print('== AN8 DS ' + ('UPLOADED' if not missing else f'FAIL: listing lacks {missing} (zip not unpacked into folders?)') + ' ==')
    sys.exit(1 if missing else 0)


if __name__ == '__main__':
    main()
