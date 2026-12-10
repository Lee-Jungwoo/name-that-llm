"""v20-H3: v20-H2 native Q8 fold 1~4 커널과 expq 요청서 빌드만(push 없음).

    .venv/bin/python analysis_v20/H3_prep/make_nq8_folds.py

- 한 fold 한 커널: `ntl-v20-h2-nq8f1`~`f4` = H2 `make_nq8_kernels.py`의 RUN 셀·설정(P0 f0과 같음) 그대로, FOLD만 바꿈.
  같은 빌더로 f0을 다시 만들어 H2 `kernel_nq8f0`과 바이트가 같은지 확인(회귀 점검).
- 두 fold 한 커널: `ntl-v20-h2-nq8f12`·`nq8f34` = 같은 자식 프로세스를 fold마다 차례로(각 stop 3.0h, 합 hard 6.6h).
H2 폴더 파일은 읽기만 함(import·read).
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
H2 = ROOT / 'analysis_v20/H2_cellretrain'
sys.path.insert(0, str(H2))
import make_nq8_kernels as M  # noqa: E402  (H2 빌더: RUN 틀, cell, 상수)

CFG = dict(stop_h=3.0, extra_epochs=1, official_epochs=1, checks=5)   # = H2 main()의 nq8f0 설정
HARD = 3.3
DATASETS = [M.ASSETS, M.DATA_DS]
REQ_DISPATCH = 'REPLACE_WITH_SUBMITTER_DISPATCH'   # 내는 세션이 자기 dispatch id로 바꿈(안 바꾸면 expq가 거절하도록)

RUN_PAIR = '''# === v20-H2 run cell, two folds in one session (ours, v20-H3 build) ===
import glob, json, os, subprocess, sys, threading, time
from pathlib import Path
T_NB = time.time()
MODE, FOLDS, HARD_H_EACH, HARD_H_ALL, CONFIG = 'fold', {folds!r}, {hard_each!r}, {hard_all!r}, {config!r}
def first(pattern):
    hits = sorted(glob.glob(pattern, recursive=True))
    assert hits, pattern
    return hits[0]
DATA = next(p for p in ['/kaggle/input/competitions/name-that-llm', '/kaggle/input/name-that-llm'] if os.path.exists(p + '/train.csv'))
NATIVE = os.path.dirname(first('/kaggle/input/**/ntl-native-q8-multidepth-fivefold-0679/manifest.json'))
BASE = [os.path.dirname(c) for c in glob.glob('/kaggle/input/**/config.json', recursive=True) if '/qwen-3-embedding/' in c.lower() and '/8b/' in c.lower()]
assert BASE, 'Qwen3-Embedding-8B not mounted'
BASE = BASE[0]
ROWS = first('/kaggle/input/**/rows_nq8_p0.parquet')
Path('/kaggle/working/nq8_config.json').write_text(json.dumps(CONFIG))
print('NATIVE', NATIVE, '| BASE', BASE, '| ROWS', ROWS, '| FOLDS', FOLDS, flush=True)
print(subprocess.run(['nvidia-smi', '--query-gpu=name,memory.used,memory.total', '--format=csv'], capture_output=True, text=True).stdout, flush=True)
os.makedirs('/kaggle/temp', exist_ok=True)
bad = []
for FOLD in FOLDS:
    left = HARD_H_ALL * 3600 - (time.time() - T_NB)
    if left < 1.0 * 3600:
        print(f'== H2 FAIL: fold {{FOLD}} not started, only {{left / 3600:.2f}} h left ==', flush=True)
        bad.append(FOLD)
        continue
    args = [sys.executable, '-u', 'nq8train.py', MODE, '--base', BASE, '--assets', NATIVE, '--data', DATA, '--rows', ROWS,
            '--work', '/kaggle/temp/nq8', '--out', '/kaggle/working/nq8', '--fold', str(FOLD), '--config', '/kaggle/working/nq8_config.json']
    t0 = time.time()
    proc = subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1, cwd='/kaggle/working',
                            env=dict(os.environ, HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', TOKENIZERS_PARALLELISM='false'))
    fired = []
    timer = threading.Timer(max(60.0, min(HARD_H_EACH * 3600, left)), lambda: (fired.append(1), proc.kill()))
    timer.start()
    try:
        for line in proc.stdout:
            print(line, end='', flush=True)
        rc = proc.wait()
    finally:
        timer.cancel()
    print(f'fold {{FOLD}}: child exit {{rc}}, killed by hard limit: {{bool(fired)}}, child {{(time.time() - t0) / 3600:.3f}} h, notebook {{(time.time() - T_NB) / 3600:.3f}} h', flush=True)
    if rc != 0 or fired:
        bad.append(FOLD)
for f in sorted(Path('/kaggle/working').rglob('*')):
    if f.is_file():
        print(f'  out {{f.relative_to("/kaggle/working")}} {{f.stat().st_size / 2**20:.1f}} MB', flush=True)
if bad:
    print(f'== H2 FAIL: folds {{bad}} ==', flush=True)
else:
    print(f'== PAIR DONE {{FOLDS}} ==', flush=True)
'''


def notebook(run_src):
    nb_a = json.loads(M.A_NB.read_text())
    nq = ''.join(nb_a['cells'][14]['source'])
    assert nq.startswith('%%writefile native_q8.py\n')
    assert nq[len('%%writefile native_q8.py\n'):] == (H2 / 'native_q8.py').read_text(), 'native_q8.py differs from A cell 14'
    cells = [M.cell(nq), M.cell('%%writefile nq8train.py\n' + (H2 / 'nq8train.py').read_text()), M.cell(run_src)]
    return dict(cells=cells, metadata=dict(kernelspec=dict(display_name='Python 3', language='python', name='python3'),
                                           language_info=dict(name='python')), nbformat=4, nbformat_minor=5)


def write_kernel(d, slug, nb):
    d.mkdir(parents=True, exist_ok=True)
    (d / f'{slug}.ipynb').write_text(json.dumps(nb, indent=1, ensure_ascii=False))
    meta = dict(id=f'{M.OWNER}/{slug}', title=slug, code_file=f'{slug}.ipynb', language='python', kernel_type='notebook', is_private=True,
                enable_gpu=True, enable_tpu=False, enable_internet=False, keywords=[], dataset_sources=DATASETS, kernel_sources=[],
                competition_sources=['name-that-llm'], model_sources=[M.MODEL], machine_shape='NvidiaTeslaT4')
    assert 'docker_image' not in meta
    (d / 'kernel-metadata.json').write_text(json.dumps(meta, indent=2) + '\n')


def request(name, kernel_dir, folds, timeout_h, title):
    dl = f'out/v20/H2/{name}_out'
    req = dict(requester_name='(내는 세션 이름)', requester_dispatch=REQ_DISPATCH, kind='kaggle_kernel', title=title,
               job_id=f'v20_h2_{name}', kernel_dir=str(kernel_dir.relative_to(ROOT)), download_dir=dl,
               outputs=[f'{dl}/nq8/fold{k}/trainables.safetensors' for k in folds] + [f'{dl}/nq8/result_fold{k}.json' for k in folds],
               done_marker=f'== FOLD {folds[-1]} DONE' if len(folds) == 1 else f'== PAIR DONE {list(folds)} ==',
               fail_marker='== H2 FAIL', timeout_h=timeout_h)
    (HERE / 'req').mkdir(exist_ok=True)
    (HERE / 'req' / f'{name}.json').write_text(json.dumps(req, indent=2, ensure_ascii=False) + '\n')


def main():
    # 회귀 점검: 같은 빌더로 f0을 만들면 H2 kernel_nq8f0 노트북과 바이트가 같아야 함
    f0 = json.dumps(notebook(M.RUN.format(mode='fold', fold=0, hard_h=HARD, config=CFG)), indent=1, ensure_ascii=False)
    h2f0 = (H2 / 'kernel_nq8f0' / 'ntl-v20-h2-nq8f0.ipynb').read_text()
    assert f0 == h2f0, 'f0 rebuild differs from H2 kernel_nq8f0'
    assert json.loads((H2 / 'kernel_nq8f0' / 'kernel-metadata.json').read_text())['dataset_sources'] == DATASETS
    print('regression: f0 rebuild == H2 kernel_nq8f0 (bytes)', len(h2f0))
    request('nq8f0', H2 / 'kernel_nq8f0', [0], 3.8,
            'v20-H2 P0 native Q8 fold 0(ntl-v20-h2-nq8f0): 공개 fold0에서 이어 학습, 추가 5,004행 + 공식 fold0 학습 행 각 1 epoch, stop 3.0h·hard 3.3h')
    for k in range(1, 5):
        name, slug = f'nq8f{k}', f'ntl-v20-h2-nq8f{k}'
        d = HERE / f'kernel_{name}'
        write_kernel(d, slug, notebook(M.RUN.format(mode='fold', fold=k, hard_h=HARD, config=CFG)))
        request(name, d, [k], 3.8, f'v20-H2 native Q8 fold {k}({slug}): P0 PASS 뒤, f0과 같은 설정, stop 3.0h·hard 3.3h')
        print('built', d.relative_to(ROOT), 'inputs', len(DATASETS) + 2)
    for folds in [(1, 2), (3, 4)]:
        name = 'nq8f' + ''.join(map(str, folds))
        slug = f'ntl-v20-h2-{name}'
        d = HERE / f'kernel_{name}'
        write_kernel(d, slug, notebook(RUN_PAIR.format(folds=list(folds), hard_each=HARD, hard_all=2 * HARD, config=CFG)))
        request(name, d, list(folds), 7.1, f'v20-H2 native Q8 fold {folds[0]}·{folds[1]} 한 세션({slug}): fold마다 stop 3.0h, 합 hard 6.6h')
        print('built', d.relative_to(ROOT), 'inputs', len(DATASETS) + 2)


if __name__ == '__main__':
    main()
