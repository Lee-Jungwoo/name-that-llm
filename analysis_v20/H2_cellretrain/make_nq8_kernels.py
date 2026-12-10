"""v20-H2 다음 GPU 카드: native Q8 K0 탐침·P0(fold 0) 커널 빌드만(push·데이터셋 올리기 없음).

    .venv/bin/python analysis_v20/H2_cellretrain/make_nq8_kernels.py

셀: (1) %%writefile native_q8.py = A(Av20c) 셀 14 바이트 그대로, (2) %%writefile nq8train.py, (3) 실행 셀(경로 찾기 → 자식 프로세스, 강제 상한).
입력: 대회, `lightningv08/ntl-olmo2-native24-final-inference-assets`(native 폴더: base 작은 파일·fold 가중치·split·probes·OOF),
모델 `qwen-lm/qwen-3-embedding/Transformers/8b/1`, (P0만) 우리 `blkbeansoymilk/ntl-v20h2-data`(rows_nq8_p0.parquet, 아직 안 올림).
비공개, 인터넷 끔, T4×2, docker_image 고정 없음.
"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OWNER = 'blkbeansoymilk'
A_NB = ROOT / 'analysis_v19/H3_pool20/kernel_Av20c/ntl-v19-h3-av20c.ipynb'
ASSETS = 'lightningv08/ntl-olmo2-native24-final-inference-assets'
DATA_DS = f'{OWNER}/ntl-v20h2-data'
MODEL = 'qwen-lm/qwen-3-embedding/Transformers/8b/1'

RUN = '''# === v20-H2 run cell (ours) ===
import glob, json, os, subprocess, sys, threading, time
from pathlib import Path
T_NB = time.time()
MODE, FOLD, HARD_H, CONFIG = {mode!r}, {fold!r}, {hard_h!r}, {config!r}
def first(pattern):
    hits = sorted(glob.glob(pattern, recursive=True))
    assert hits, pattern
    return hits[0]
DATA = next(p for p in ['/kaggle/input/competitions/name-that-llm', '/kaggle/input/name-that-llm'] if os.path.exists(p + '/train.csv'))
NATIVE = os.path.dirname(first('/kaggle/input/**/ntl-native-q8-multidepth-fivefold-0679/manifest.json'))
BASE = [os.path.dirname(c) for c in glob.glob('/kaggle/input/**/config.json', recursive=True) if '/qwen-3-embedding/' in c.lower() and '/8b/' in c.lower()]
assert BASE, 'Qwen3-Embedding-8B not mounted'
BASE = BASE[0]
ROWS = first('/kaggle/input/**/rows_nq8_p0.parquet') if MODE == 'fold' else ''
Path('/kaggle/working/nq8_config.json').write_text(json.dumps(CONFIG))
args = [sys.executable, '-u', 'nq8train.py', MODE, '--base', BASE, '--assets', NATIVE, '--data', DATA, '--rows', ROWS,
        '--work', '/kaggle/temp/nq8', '--out', '/kaggle/working/nq8', '--fold', str(FOLD), '--config', '/kaggle/working/nq8_config.json']
print('NATIVE', NATIVE, '| BASE', BASE, '| ROWS', ROWS, flush=True)
print(subprocess.run(['nvidia-smi', '--query-gpu=name,memory.used,memory.total', '--format=csv'], capture_output=True, text=True).stdout, flush=True)
os.makedirs('/kaggle/temp', exist_ok=True)
proc = subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1, cwd='/kaggle/working',
                        env=dict(os.environ, HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', TOKENIZERS_PARALLELISM='false'))
fired = []
timer = threading.Timer(max(60.0, HARD_H * 3600 - (time.time() - T_NB)), lambda: (fired.append(1), proc.kill()))
timer.start()
try:
    for line in proc.stdout:
        print(line, end='', flush=True)
    rc = proc.wait()
finally:
    timer.cancel()
print(f'child exit {{rc}}, killed by hard limit: {{bool(fired)}}, notebook {{(time.time() - T_NB) / 3600:.3f}} h', flush=True)
for f in sorted(Path('/kaggle/working').rglob('*')):
    if f.is_file():
        print(f'  out {{f.relative_to("/kaggle/working")}} {{f.stat().st_size / 2**20:.1f}} MB', flush=True)
if rc != 0 or fired:
    print(f'== H2 FAIL: child exit {{rc}}, killed {{bool(fired)}} ==', flush=True)
'''


def cell(src):
    return dict(cell_type='code', execution_count=None, metadata={}, outputs=[], source=src)


def build(name, mode, fold, hard_h, config, datasets):
    nb_a = json.loads(A_NB.read_text())
    nq = ''.join(nb_a['cells'][14]['source'])
    assert nq.startswith('%%writefile native_q8.py\n')
    assert nq[len('%%writefile native_q8.py\n'):] == (HERE / 'native_q8.py').read_text(), 'native_q8.py differs from A cell 14'
    cells = [cell(nq), cell('%%writefile nq8train.py\n' + (HERE / 'nq8train.py').read_text()),
             cell(RUN.format(mode=mode, fold=fold, hard_h=hard_h, config=config))]
    nb = dict(cells=cells, metadata=dict(kernelspec=dict(display_name='Python 3', language='python', name='python3'),
                                          language_info=dict(name='python')), nbformat=4, nbformat_minor=5)
    d = HERE / f'kernel_{name}'
    d.mkdir(exist_ok=True)
    slug = f'ntl-v20-h2-{name}'
    (d / f'{slug}.ipynb').write_text(json.dumps(nb, indent=1, ensure_ascii=False))
    meta = dict(id=f'{OWNER}/{slug}', title=slug, code_file=f'{slug}.ipynb', language='python', kernel_type='notebook', is_private=True,
                enable_gpu=True, enable_tpu=False, enable_internet=False, keywords=[], dataset_sources=datasets, kernel_sources=[],
                competition_sources=['name-that-llm'], model_sources=[MODEL], machine_shape='NvidiaTeslaT4')
    (d / 'kernel-metadata.json').write_text(json.dumps(meta, indent=2) + '\n')
    print('built', d, 'inputs', len(datasets) + 2)


def main():
    build('nq8probe', 'probe', 0, 0.25, {}, [ASSETS])
    # P0: fold 0, 5,004 closest-first rows x 1 + official fold-0 training rows x 1; stop 3.0h, hard 3.3h
    build('nq8f0', 'fold', 0, 3.3, dict(stop_h=3.0, extra_epochs=1, official_epochs=1, checks=5), [ASSETS, DATA_DS])


if __name__ == '__main__':
    main()
