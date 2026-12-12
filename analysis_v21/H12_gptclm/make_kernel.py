"""v21-H12 P0 커널 빌드(push 없음). v20-H20 make_kernel.py를 고친 판.

    .venv/bin/python analysis_v21/H12_gptclm/make_kernel.py

순서: (0) sanpier 어댑터 sha256 확인 → (1) sanpier 어댑터로 train 2,699행 4태그 읽기(재현 · 기준) → (2) sanpier 어댑터에서 이어 학습(adisak 패널)
→ (3) 우리 어댑터로 같은 읽기. 출력 sib/train_feats_sanpier.npz · sib/train_feats_ours.npz · adapter · curve · meta.
입력: 대회, 우리 `blkbeansoymilk/ntl-v21h12-data`(rows_gpt4.parquet), `sanpier/ntl-classlm-gpt4`(Apache 2.0, 어댑터 sha256 5920b178…), 모델 Qwen3-4B-Base.
원 설명(v20-H20):

셀: (0) 설명, (1) %%writefile sibtrain.py, (2) %%writefile sibscore.py, (3) 실행 셀(경로 찾기 → torchrun 학습 → 두 장 train 2,699행 읽기 → 합침).
입력: 대회, 우리 `blkbeansoymilk/ntl-v20h20-data`(rows_gem.parquet), 모델 `qwen-lm/qwen-3/Transformers/4b-base/1`. 남의 학습 가중치 없음.
비공개, 인터넷 끔, T4×2, docker_image 고정 없음. 끝 표시 `== H20 P0 DONE`, 실패 `== H20 FAIL`.
"""
import argparse, hashlib, json
from pathlib import Path

HERE = Path(__file__).resolve().parent
OWNER = 'blkbeansoymilk'
DATA_DS = f'{OWNER}/ntl-v21h12-data'
SAN_DS = 'sanpier/ntl-classlm-gpt4'
SAN_SHA = '5920b178ca9f226a71c684f1d700ac083ee3c161b6f911fa9ff14fa7c9f6e171'
MODEL = 'qwen-lm/qwen-3/Transformers/4b-base/1'
STOP_H, HARD_H = 3.9, 4.5

RUN = '''# === v21-H12 run cell (ours) ===
import glob, hashlib, json, os, shutil, subprocess, sys, threading, time
from pathlib import Path
import numpy as np, pandas as pd
T_NB = time.time()
STOP_H, HARD_H, ROWS_NAME, CLASSES, SAN_SHA, TRAIN_ARGS = {stop_h!r}, {hard_h!r}, {rows!r}, {classes!r}, {san_sha!r}, {train_args!r}
KROOT = os.environ.get('SIB_KROOT', '/kaggle')   # smoke만 바꿈
SMOKE_ARGS, SMOKE_N, DEV = json.loads(os.environ.get('SIB_SMOKE_ARGS', '[]')), int(os.environ.get('SIB_SMOKE_N', '0')), os.environ.get('SIB_DEVICE', 'cuda:0')
WORK = KROOT + '/working'
OUT = Path(WORK + '/sib'); OUT.mkdir(parents=True, exist_ok=True)
def first(pattern):
    hits = sorted(glob.glob(pattern, recursive=True)); assert hits, pattern; return hits[0]
DATA = next(p for p in [KROOT + '/input/competitions/name-that-llm', KROOT + '/input/name-that-llm'] if os.path.exists(p + '/train.csv'))
BASE = [os.path.dirname(c) for c in glob.glob(KROOT + '/input/**/config.json', recursive=True) if '/qwen-3/' in c.lower() and '/4b-base/' in c.lower()]
assert BASE, 'Qwen3-4B-Base not mounted'
BASE = BASE[0]
ROWS = first(KROOT + '/input/**/' + ROWS_NAME)
SAN_AD = first(KROOT + '/input/**/ntl_classlm_adapter.safetensors')
_h = hashlib.sha256(open(SAN_AD, 'rb').read()).hexdigest()
print('sanpier adapter', SAN_AD, _h, flush=True)
assert os.environ.get('SIB_SKIP_SHA') or _h == SAN_SHA, 'sanpier adapter sha256 differs'
SDIR = Path(WORK + '/sanpier'); SDIR.mkdir(exist_ok=True)
if not (SDIR / 'adapter.safetensors').exists(): os.symlink(SAN_AD, SDIR / 'adapter.safetensors')
json.dump(dict(classes=CLASSES, prefix='Model: {{c}}\\n', max_text_tokens=288, min_text_tokens=16, lora_scale=2.0,
               lora_modules=int(os.environ.get('SIB_SAN_MODULES', '252'))), open(SDIR / 'meta.json', 'w'))
def smi(*a):
    try:
        return subprocess.run(['nvidia-smi', *a], capture_output=True, text=True, timeout=60).stdout
    except Exception as e:
        return f'nvidia-smi: {{e!r}}'
NG = max(1, min(2, sum(l.startswith('GPU ') for l in smi('-L').splitlines())))
print('DATA', DATA, '| BASE', BASE, '| ROWS', ROWS, '| GPUs', NG, flush=True)
print(smi('--query-gpu=name,memory.used,memory.total', '--format=csv'), flush=True)
ENV = dict(os.environ, HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', TOKENIZERS_PARALLELISM='false', PYTHONUNBUFFERED='1',
           NCCL_P2P_DISABLE='1', NCCL_IB_DISABLE='1')   # Kaggle T4×2 NCCL 멈춤 예방
fail = []
def run(args, hard_at, env=ENV, tag=''):
    proc = subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1, cwd=WORK, env=env)
    fired = []
    timer = threading.Timer(max(60.0, hard_at - time.time()), lambda: (fired.append(1), proc.kill())); timer.start()
    try:
        for line in proc.stdout:
            if 'Warning' in line and 'sib' not in line: continue
            print(tag + line, end='', flush=True)
        rc = proc.wait()
    finally:
        timer.cancel()
    return rc, bool(fired)
def score(adir, tag, deadline):
    tr = pd.read_csv(os.path.join(DATA, 'train.csv'), dtype={{'id': str}})
    if SMOKE_N: tr = tr.groupby('model', group_keys=False).head(SMOKE_N).reset_index(drop=True)
    order = np.argsort(-tr.text.fillna('').str.len().to_numpy(), kind='stable')
    procs = []
    for k in range(NG):
        tr.iloc[order[k::NG]][['id', 'text']].to_csv(f'{{KROOT}}/temp_texts_{{k}}.csv', index=False)
        lg = open(OUT / f'score_{{tag}}_{{k}}.log', 'w')
        procs.append((subprocess.Popen([sys.executable, 'sibscore.py', '--base', BASE, '--adapter_dir', str(adir), '--texts', f'{{KROOT}}/temp_texts_{{k}}.csv',
                                        '--out', str(OUT / f'score_{{tag}}_{{k}}.npz'), '--device', DEV, '--deadline', repr(deadline)],
                                       stdout=lg, stderr=subprocess.STDOUT, cwd=WORK, env=dict(ENV, CUDA_VISIBLE_DEVICES=str(k))), lg))
    for p, lg in procs:
        try:
            p.wait(timeout=max(60, deadline + 300 - time.time()))
        except subprocess.TimeoutExpired:
            p.kill(); p.wait()
        lg.close()
    for k in range(NG):
        print(''.join(tag + ' ' + l for l in open(OUT / f'score_{{tag}}_{{k}}.log') if l.startswith('[sibscore') or 'Error' in l), flush=True)
    rcs = [p.returncode for p, _ in procs]
    if any(rcs) or not all((OUT / f'score_{{tag}}_{{k}}.npz').exists() for k in range(NG)):
        fail.append(f'score {{tag}} rc {{rcs}}'); return
    parts = [dict(np.load(OUT / f'score_{{tag}}_{{k}}.npz', allow_pickle=False)) for k in range(NG)]
    cat = {{key: np.concatenate([q[key] for q in parts]) for key in ['ids', 'ok', 'ntok', 'mean_lp', 'sum_lp', 'feats']}}
    pos = {{s: i for i, s in enumerate(cat['ids'])}}; ix = np.array([pos[s] for s in tr.id])
    res = {{key: v[ix] for key, v in cat.items()}}; res['classes'] = parts[0]['classes']
    assert (res['ids'] == tr.id.to_numpy().astype('U')).all()
    np.savez(OUT / f'train_feats_{{tag}}.npz', **res)
    for k in range(NG):
        os.remove(OUT / f'score_{{tag}}_{{k}}.npz')
    y = tr.model.to_numpy(); fam = np.isin(y, CLASSES) & res['ok']
    acc = (np.asarray(CLASSES)[res['sum_lp'][fam].argmax(1)] == y[fam]).mean() if fam.any() else float('nan')
    print(f'train_feats_{{tag}}: rows {{len(tr)}}, ok {{int(res["ok"].sum())}}, family rows {{int(fam.sum())}}, LM argmax acc on family rows {{acc:.4f}} (head 없이, 참고)', flush=True)
# 1) sanpier 어댑터로 읽기(기준 · 재현), 약 7분
score(SDIR, 'sanpier', T_NB + 1.0 * 3600)
print(f'sanpier read done {{(time.time() - T_NB) / 3600:.3f}} h', flush=True)
# 2) sanpier 어댑터에서 이어 학습 (DDP 두 장), 스스로 멈춤 STOP_H
args = [sys.executable, '-m', 'torch.distributed.run', '--standalone', '--nproc_per_node', str(NG), 'sibtrain.py', '--base', BASE, '--rows', ROWS,
        '--out', str(OUT), '--classes', ','.join(CLASSES), '--init_adapter', SAN_AD, '--deadline', repr(T_NB + STOP_H * 3600)] + TRAIN_ARGS + SMOKE_ARGS
rc, killed = run(args, T_NB + (HARD_H - 0.4) * 3600)
print(f'train exit {{rc}}, killed {{killed}}, {{(time.time() - T_NB) / 3600:.3f}} h', flush=True)
if rc != 0 or killed or not (OUT / 'adapter.safetensors').exists():
    fail.append(f'train rc {{rc}} killed {{killed}}')
# 3) 우리 어댑터로 같은 읽기
if not (OUT / 'adapter.safetensors').exists():
    pass
else:
    score(OUT, 'ours', T_NB + (HARD_H - 0.1) * 3600)
print(f'notebook {{(time.time() - T_NB) / 3600:.3f}} h', flush=True)
for f in sorted(Path(WORK).rglob('*')):
    if f.is_file():
        print(f'  out {{f.relative_to(WORK)}} {{f.stat().st_size / 2**20:.1f}} MB', flush=True)
print(('== H12 FAIL: ' + '; '.join(fail) + ' ==') if fail else '== H12 P0 DONE ==', flush=True)
'''

FAMS = {'gpt': (['gpt-5.5', 'gpt-5.6-luna', 'gpt-5.6-sol', 'gpt-5.6-terra'], 'rows_gpt4.parquet')}
TRAIN_ARGS = ['--lr', '5e-5', '--epochs', '1', '--dev_n', '400', '--micro', '1', '--accum', '8']


def cell(src, kind='code'):
    lines = src.splitlines(keepends=True)
    c = {'cell_type': kind, 'metadata': {}, 'source': lines}
    if kind == 'code': c.update(execution_count=None, outputs=[])
    return c


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--fam', default='gpt'); ap.add_argument('--slug', default='ntl-v21-h12-gptp0'); a = ap.parse_args()
    classes, rows = FAMS[a.fam]
    slug = a.slug; kd = HERE / f'kernel_{slug.split("-")[-1]}'; kd.mkdir(exist_ok=True)
    md = (f'# v21-H12 P0: GPT sibling class-tagged LM, continued on new panels\n\nStarts from sanpier/ntl-classlm-gpt4 (Apache 2.0, adapter sha256 '
          f'{SAN_SHA[:12]}…) on Qwen3-4B-Base and continues the same discriminative training on complete four-way GPT panels from '
          'adisak/name-that-llm-generated-passages-18-models (CC BY 4.0), which the original 39 training datasets did not include. '
          'The 2,699 official train texts are read under every tag with both the original and the continued adapter.\n')
    nb = {'cells': [cell(md, 'markdown'), cell('%%writefile sibtrain.py\n' + (HERE / 'sibtrain.py').read_text()),
                    cell('%%writefile sibscore.py\n' + (HERE / 'sibscore.py').read_text()),
                    cell(RUN.format(stop_h=STOP_H, hard_h=HARD_H, rows=rows, classes=classes, san_sha=SAN_SHA, train_args=TRAIN_ARGS))],
          'metadata': {'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'}, 'language_info': {'name': 'python'}},
          'nbformat': 4, 'nbformat_minor': 4}
    (kd / f'{slug}.ipynb').write_text(json.dumps(nb, indent=1, ensure_ascii=False))
    meta = {'id': f'{OWNER}/{slug}', 'title': slug, 'code_file': f'{slug}.ipynb', 'language': 'python', 'kernel_type': 'notebook', 'is_private': True,
            'enable_gpu': True, 'enable_tpu': False, 'enable_internet': False, 'keywords': [], 'dataset_sources': [DATA_DS, SAN_DS], 'kernel_sources': [],
            'competition_sources': ['name-that-llm'], 'model_sources': [MODEL], 'machine_shape': 'NvidiaTeslaT4'}
    (kd / 'kernel-metadata.json').write_text(json.dumps(meta, indent=2))
    rec = {'slug': slug, 'sha256_ipynb': hashlib.sha256((kd / f'{slug}.ipynb').read_bytes()).hexdigest(), 'stop_h': STOP_H, 'hard_h': HARD_H, 'classes': classes}
    (kd / 'build_record.json').write_text(json.dumps(rec, indent=1)); print(json.dumps(rec))


if __name__ == '__main__':
    main()
