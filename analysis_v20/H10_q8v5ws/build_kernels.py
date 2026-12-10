"""v20-H10 커널 빌드: kernel_q8wsk0/(K0 탐침) + kernel_q8wsp0/(P0 fold 0) + build_record.json. push 없음.

    .venv/bin/python analysis_v20/H10_q8v5ws/build_kernels.py [--p0-stop 1.9] [--p0-hard 2.0]

셀 0: 시각 T0(첫 셀), 입력 경로 찾기.  셀 1: %%writefile q8ws.py(바이트 그대로).  셀 2: q8ws.py 실행(stdout → 노트북 로그 + run.log),
자식 강제 상한(hard + 1분), 출력 목록, (K0) 탐침 어댑터 사본 지움.
입력: 대회, `dhruvtibarewal/nlm-l24-adapters-v5`(MIT, A가 이미 붙임), 모델 `qwen-lm/qwen-3/Transformers/8b-base/1`(A와 같음),
(P0만) 우리 `blkbeansoymilk/ntl-v20h2-data` v1(rows_nq8_p0.parquet 5,004행). 비공개, 인터넷 끔, T4×2, docker_image 고정 없음.
"""
import argparse
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OWNER = 'blkbeansoymilk'
ADAPTERS = 'dhruvtibarewal/nlm-l24-adapters-v5'
DATA_DS = f'{OWNER}/ntl-v20h2-data'
MODEL = 'qwen-lm/qwen-3/Transformers/8b-base/1'
A_META = ROOT / 'analysis_v19/H3_pool20/kernel_Av20c/kernel-metadata.json'

CELL0 = '''# v20-H10 (ours): q8v5 warm-start (B0 fold) {what}. T0 = first cell. design: analysis_v20/H10_q8v5ws/design.md (29c8335)
import glob, os, time
T0 = time.time()
DATA = next(p for p in ['/kaggle/input/competitions/name-that-llm', '/kaggle/input/name-that-llm'] if os.path.exists(p + '/train.csv'))
def first(pattern):
    hits = sorted(glob.glob(pattern, recursive=True))
    assert hits, pattern
    return hits[0]
ADAPTER = os.path.dirname(first('/kaggle/input/**/q8v5_f{fold}/heads.pt'))
BASE = [os.path.dirname(c) for c in sorted(glob.glob('/kaggle/input/**/config.json', recursive=True))
        if '/qwen-3/' in c.lower() and '/8b-base/' in c.lower()]
assert BASE, 'Qwen3-8B-Base not mounted'
BASE = BASE[0]
ROWS = first('/kaggle/input/**/rows_nq8_p0.parquet') if {need_rows} else ''
print('T0', T0, '| DATA', DATA, '| ADAPTER', ADAPTER, '| BASE', BASE, '| ROWS', ROWS, flush=True)
print('base files', sorted(os.listdir(BASE)), flush=True)
'''

RUN = '''import json, shutil, subprocess, sys, threading
OUT = '/kaggle/working/q8ws'
os.makedirs(OUT, exist_ok=True)
CONFIG = {config!r}
HARD_H = CONFIG['hard_h']
print(subprocess.run(['nvidia-smi', '--query-gpu=name,memory.used,memory.total', '--format=csv'], capture_output=True, text=True).stdout, flush=True)
cmd = [sys.executable, '-u', '-W', 'ignore', 'q8ws.py', {mode!r}, '--base', BASE, '--adapter', ADAPTER, '--data', DATA, '--rows', ROWS,
       '--work', '/tmp/qwen3-8b-base-24', '--out', OUT, '--fold', '{fold}', '--t0', str(T0), '--config', json.dumps(CONFIG)]
proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1,
                        env=dict(os.environ, HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', TOKENIZERS_PARALLELISM='false'))
fired = []
timer = threading.Timer(max(60.0, HARD_H * 3600 + 60 - (time.time() - T0)), lambda: (fired.append(1), proc.kill()))
timer.start()
skip = ('Loading weights', 'UNEXPECTED', 'LOAD REPORT', 'can be ignored', 'Warning', 'warn(')
with open(OUT + '/run.log', 'w') as fh:
    for line in proc.stdout:
        fh.write(line)
        fh.flush()
        if not any(s in line for s in skip):
            print(line, end='', flush=True)
rc = proc.wait()
timer.cancel()
print(f'child exit {{rc}}, killed by hard limit: {{bool(fired)}}, notebook {{(time.time() - T0) / 3600:.3f}} h', flush=True)
if {drop_probe_adapter}:
    shutil.rmtree(OUT + '/probe_adapter', ignore_errors=True)   # 검사는 커널 안에서 끝남(probe.json c), 121 MB 안 받음
for f in sorted(os.listdir(OUT)):
    p = os.path.join(OUT, f)
    print('  out', f, os.path.getsize(p) if os.path.isfile(p) else sorted(os.listdir(p)), flush=True)
os.remove('q8ws.py')
if rc != 0 or fired:
    print(f'== Q8WS FAIL: child exit {{rc}}, killed {{bool(fired)}} ==', flush=True)
'''


def cell(src):
    return dict(cell_type='code', execution_count=None, metadata={}, outputs=[], source=src.splitlines(keepends=True))


def build(name, what, mode, fold, config, datasets):
    code = (HERE / 'q8ws.py').read_text()
    cells = [cell(CELL0.format(what=what, fold=fold, need_rows=mode == 'fold')),
             cell('%%writefile q8ws.py\n' + code),
             cell(RUN.format(config=config, mode=mode, fold=fold, drop_probe_adapter=mode == 'probe'))]
    nb = dict(cells=cells, metadata=dict(kernelspec=dict(display_name='Python 3', language='python', name='python3'),
                                          language_info=dict(name='python')), nbformat=4, nbformat_minor=4)
    slug = f'ntl-v20-h10-{name}'
    d = HERE / f'kernel_{name}'
    d.mkdir(exist_ok=True)
    (d / f'{slug}.ipynb').write_text(json.dumps(nb, indent=1, ensure_ascii=False))
    meta = dict(id=f'{OWNER}/{slug}', title=slug, code_file=f'{slug}.ipynb', language='python', kernel_type='notebook', is_private=True,
                enable_gpu=True, enable_tpu=False, enable_internet=False, keywords=[], dataset_sources=datasets, kernel_sources=[],
                competition_sources=['name-that-llm'], model_sources=[MODEL], machine_shape='NvidiaTeslaT4')
    (d / 'kernel-metadata.json').write_text(json.dumps(meta, indent=2) + '\n')
    # 점검: 셀 1 = q8ws.py 바이트 그대로, docker 고정 없음, 입력 = A 입력 ∪ 우리 데이터셋
    nb2 = json.loads((d / f'{slug}.ipynb').read_text())
    assert ''.join(nb2['cells'][1]['source']) == '%%writefile q8ws.py\n' + code
    for i in (0, 2):
        compile(''.join(nb2['cells'][i]['source']), f'cell{i}', 'exec')
    assert 'docker_image' not in meta and 'docker_image_pinning_type' not in meta
    am = json.loads(A_META.read_text())
    assert set(datasets) - {DATA_DS} <= set(am['dataset_sources']) and set(meta['model_sources']) <= set(am['model_sources'])
    raw = (d / f'{slug}.ipynb').read_bytes()
    rec = dict(slug=meta['id'], mode=mode, fold=fold, config=config, inputs=len(datasets) + 2, datasets=datasets, model=MODEL,
               ipynb_bytes=len(raw), ipynb_sha256=hashlib.sha256(raw).hexdigest(), q8ws_sha256=hashlib.sha256(code.encode()).hexdigest(),
               q8ws_bytes=len(code.encode()))
    print('built', d.relative_to(ROOT), json.dumps({k: v for k, v in rec.items() if k != 'config'}))
    return rec


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--k0-hard', type=float, default=0.16)   # 첫 셀 기준; 세션 ≤ 0.2h(컨테이너 2~3분 더함)
    p.add_argument('--p0-stop', type=float, default=1.9)
    p.add_argument('--p0-hard', type=float, default=2.0)
    a = p.parse_args()
    recs = [build('q8wsk0', 'K0 probe (<= 0.2h)', 'probe', 0, dict(hard_h=a.k0_hard), [ADAPTERS]),
            build('q8wsp0', 'P0 fold 0', 'fold', 0, dict(stop_h=a.p0_stop, hard_h=a.p0_hard), [ADAPTERS, DATA_DS])]
    (HERE / 'build_record.json').write_text(json.dumps(recs, indent=1) + '\n')


if __name__ == '__main__':
    main()
