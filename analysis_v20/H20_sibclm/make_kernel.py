"""v20-H20 P0 커널 빌드(push · 데이터셋 올리기 없음).

    .venv/bin/python analysis_v20/H20_sibclm/make_kernel.py [--fam gem]

셀: (0) 설명, (1) %%writefile sibtrain.py, (2) %%writefile sibscore.py, (3) 실행 셀(경로 찾기 → torchrun 학습 → 두 장 train 2,699행 읽기 → 합침).
입력: 대회, 우리 `blkbeansoymilk/ntl-v20h20-data`(rows_gem.parquet), 모델 `qwen-lm/qwen-3/Transformers/4b-base/1`. 남의 학습 가중치 없음.
비공개, 인터넷 끔, T4×2, docker_image 고정 없음. 끝 표시 `== H20 P0 DONE`, 실패 `== H20 FAIL`.
"""
import argparse, hashlib, json
from pathlib import Path

HERE = Path(__file__).resolve().parent
OWNER = 'blkbeansoymilk'
DATA_DS = f'{OWNER}/ntl-v20h20-data'
MODEL = 'qwen-lm/qwen-3/Transformers/4b-base/1'
STOP_H, HARD_H = 6.0, 7.0

RUN = '''# === v20-H20 run cell (ours) ===
import glob, json, os, subprocess, sys, threading, time
from pathlib import Path
import numpy as np, pandas as pd
T_NB = time.time()
STOP_H, HARD_H, ROWS_NAME, CLASSES = {stop_h!r}, {hard_h!r}, {rows!r}, {classes!r}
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
# 1) 학습 (DDP 두 장), 스스로 멈춤 STOP_H
args = [sys.executable, '-m', 'torch.distributed.run', '--standalone', '--nproc_per_node', str(NG), 'sibtrain.py', '--base', BASE, '--rows', ROWS,
        '--out', str(OUT), '--classes', ','.join(CLASSES), '--deadline', repr(T_NB + STOP_H * 3600)] + SMOKE_ARGS
rc, killed = run(args, T_NB + (HARD_H - 0.5) * 3600)
print(f'train exit {{rc}}, killed {{killed}}, {{(time.time() - T_NB) / 3600:.3f}} h', flush=True)
if rc != 0 or killed or not (OUT / 'adapter.safetensors').exists():
    fail.append(f'train rc {{rc}} killed {{killed}}')
# 2) train 2,699행을 두 장에서 나눠 읽기
if not fail:
    tr = pd.read_csv(os.path.join(DATA, 'train.csv'), dtype={{'id': str}})
    if SMOKE_N: tr = tr.groupby('model', group_keys=False).head(SMOKE_N).reset_index(drop=True)
    order = np.argsort(-tr.text.fillna('').str.len().to_numpy(), kind='stable')
    procs = []
    for k in range(NG):
        tr.iloc[order[k::NG]][['id', 'text']].to_csv(f'{{KROOT}}/temp_texts_{{k}}.csv', index=False)
        lg = open(OUT / f'score_{{k}}.log', 'w')
        procs.append((subprocess.Popen([sys.executable, 'sibscore.py', '--base', BASE, '--adapter_dir', str(OUT), '--texts', f'{{KROOT}}/temp_texts_{{k}}.csv',
                                        '--out', str(OUT / f'score_{{k}}.npz'), '--device', DEV, '--deadline', repr(T_NB + (HARD_H - 0.15) * 3600)],
                                       stdout=lg, stderr=subprocess.STDOUT, cwd=WORK, env=dict(ENV, CUDA_VISIBLE_DEVICES=str(k))), lg))
    for p, lg in procs:
        try:
            p.wait(timeout=max(60, T_NB + (HARD_H - 0.1) * 3600 - time.time()))
        except subprocess.TimeoutExpired:
            p.kill(); p.wait()
        lg.close()
    for k in range(NG):
        print(''.join(l for l in open(OUT / f'score_{{k}}.log') if l.startswith('[sibscore')), flush=True)
    rcs = [p.returncode for p, _ in procs]
    if any(rcs) or not all((OUT / f'score_{{k}}.npz').exists() for k in range(NG)):
        fail.append(f'score rc {{rcs}}')
    else:
        parts = [dict(np.load(OUT / f'score_{{k}}.npz', allow_pickle=False)) for k in range(NG)]
        cat = {{key: np.concatenate([q[key] for q in parts]) for key in ['ids', 'ok', 'ntok', 'mean_lp', 'sum_lp', 'feats']}}
        pos = {{s: i for i, s in enumerate(cat['ids'])}}; ix = np.array([pos[s] for s in tr.id])
        res = {{key: v[ix] for key, v in cat.items()}}; res['classes'] = parts[0]['classes']
        assert (res['ids'] == tr.id.to_numpy().astype('U')).all()
        np.savez(OUT / 'train_feats.npz', **res)
        for k in range(NG):
            os.remove(OUT / f'score_{{k}}.npz')
        y = tr.model.to_numpy(); fam = np.isin(y, CLASSES) & res['ok']
        acc = (np.asarray(CLASSES)[res['sum_lp'][fam].argmax(1)] == y[fam]).mean() if fam.any() else float('nan')
        print(f'train_feats: rows {{len(tr)}}, ok {{int(res["ok"].sum())}}, family rows {{int(fam.sum())}}, LM argmax acc on family rows {{acc:.4f}} (head 없이, 참고)', flush=True)
print(f'notebook {{(time.time() - T_NB) / 3600:.3f}} h', flush=True)
for f in sorted(Path(WORK).rglob('*')):
    if f.is_file():
        print(f'  out {{f.relative_to(WORK)}} {{f.stat().st_size / 2**20:.1f}} MB', flush=True)
print(('== H20 FAIL: ' + '; '.join(fail) + ' ==') if fail else '== H20 P0 DONE ==', flush=True)
'''

FAMS = {'gem': (['gemini-3.1-pro-preview', 'gemini-3.6-flash', 'gemini-3.7-flash', 'gemini-3.8-flash'], 'rows_gem.parquet')}


def cell(src, kind='code'):
    lines = src.splitlines(keepends=True)
    c = {'cell_type': kind, 'metadata': {}, 'source': lines}
    if kind == 'code': c.update(execution_count=None, outputs=[])
    return c


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--fam', default='gem'); a = ap.parse_args()
    classes, rows = FAMS[a.fam]
    slug = f'ntl-v20-h20-{a.fam}p0'; kd = HERE / f'kernel_{a.fam}p0'; kd.mkdir(exist_ok=True)
    md = (f'# v20-H20 P0: class-tagged sibling LM for {", ".join(classes)}\n\nQwen3-4B-Base + LoRA r16 trained here from zero (discriminative CE over '
          'tag-conditioned likelihoods, within-source candidate classes), then the 2,699 official train texts are read under every tag. '
          'Recipe shape after sanpier\'s public class-tagged GPT sibling LM (notebook text, head.json, clm_member.py; Apache 2.0). '
          'No trained third-party weights.\n')
    nb = {'cells': [cell(md, 'markdown'), cell('%%writefile sibtrain.py\n' + (HERE / 'sibtrain.py').read_text()),
                    cell('%%writefile sibscore.py\n' + (HERE / 'sibscore.py').read_text()),
                    cell(RUN.format(stop_h=STOP_H, hard_h=HARD_H, rows=rows, classes=classes))],
          'metadata': {'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'}, 'language_info': {'name': 'python'}},
          'nbformat': 4, 'nbformat_minor': 4}
    (kd / f'{slug}.ipynb').write_text(json.dumps(nb, indent=1, ensure_ascii=False))
    meta = {'id': f'{OWNER}/{slug}', 'title': slug, 'code_file': f'{slug}.ipynb', 'language': 'python', 'kernel_type': 'notebook', 'is_private': True,
            'enable_gpu': True, 'enable_tpu': False, 'enable_internet': False, 'keywords': [], 'dataset_sources': [DATA_DS], 'kernel_sources': [],
            'competition_sources': ['name-that-llm'], 'model_sources': [MODEL], 'machine_shape': 'NvidiaTeslaT4'}
    (kd / 'kernel-metadata.json').write_text(json.dumps(meta, indent=2))
    rec = {'slug': slug, 'sha256_ipynb': hashlib.sha256((kd / f'{slug}.ipynb').read_bytes()).hexdigest(), 'stop_h': STOP_H, 'hard_h': HARD_H, 'classes': classes}
    (kd / 'build_record.json').write_text(json.dumps(rec, indent=1)); print(json.dumps(rec))


if __name__ == '__main__':
    main()
