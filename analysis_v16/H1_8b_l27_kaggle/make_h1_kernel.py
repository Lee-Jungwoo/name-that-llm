"""v16-H1: Kaggle 커널 판 k<n> 폴더(노트북 + kernel-metadata.json)를 만듭니다 (design.md 2.5·2.6).
판 k1은 kernel_sources 없음, k<n>(n ≥ 2)은 앞 판 k<n-1>의 출력을 입력으로 받아 이어 합니다.
노트북: wheel 설치(md5 대조) → 입력 연결(/tmp/h1root) → (k1만) 몸통 safetensors sha256 대조 → 앞 판 출력 복사 → torchrun 2프로세스 → 상태 표시.
사용: make_h1_kernel.py <n> <출력 폴더>   (예: make_h1_kernel.py 1 analysis_v16/H1_8b_l27_kaggle/kernel_k1)
"""
import json
import sys
from pathlib import Path

n, out = int(sys.argv[1]), Path(sys.argv[2])
assert n >= 1
OWNER = "blkbeansoymilk"
SLUG = f"ntl-v16h1-l27a-k{n}"
PREV = f"ntl-v16h1-l27a-k{n - 1}" if n > 1 else None
CODE_DS = f"{OWNER}/ntl-v16h1-code"
DATASETS = [f"{OWNER}/ntl-open-pool-20261118", CODE_DS, f"{OWNER}/ntl-v15-h3k-weights"]  # 마지막은 bitsandbytes wheel만 씀
MODELS = ["qwen-lm/qwen-3/Transformers/8b-base/1"]
KERNELS = [f"{OWNER}/{PREV}"] if PREV else []
STOP_H = 8.25
# v15-H3 설계 2.1절 (revision 49e3418f) safetensors sha256
SHA = {
    "model-00001-of-00005.safetensors": "9983f1b9ef2f60e7c3730d9bc11ada914e6ec630639b5b020a89bd158cd0446b",
    "model-00002-of-00005.safetensors": "9aa12339835bf7a093d3d0b0a0d2d77f8538301cfc7f8e7ec7a585858ebf7a1f",
    "model-00003-of-00005.safetensors": "c7dd5a191c8da555def0714550375b3c0117751add408fcdda0c2a79ac0186bc",
    "model-00004-of-00005.safetensors": "ad8b708792105133e03fe19e2d56c89c709f677f01285f8b3ede8947d59fd9fe",
    "model-00005-of-00005.safetensors": "fbf24915d47ea030bb68ab0b9488f4515a907185baa6dc26837c9c3f2326a550",
}
WHEEL_MD5 = "7b70f79244bb1624ebb12936b760d54e"  # out/v15/H3k/kds_md5.txt
for src in DATASETS + KERNELS:
    assert src.startswith(OWNER + "/"), src  # 우리 계정 것만 (사용자 결정 12-03/04/05)
assert MODELS == ["qwen-lm/qwen-3/Transformers/8b-base/1"]  # Qwen 공식 베이스만

MD = f"""**v16-H1 커널 판 k{n}**: Qwen3-8B-Base 앞 27층(L27A) nf4 LoRA 판독기를 풀 전체로 학습합니다(T4 두 장 데이터 병렬, fp16 + GradScaler).
판마다 {STOP_H}시간에 체크포인트를 남기고 멈추며, 다음 판이 이 판의 출력을 입력으로 받아 이어 합니다. 설계: `analysis_v16/H1_8b_l27_kaggle/design.md`.
입력은 우리 계정 데이터셋·커널 출력과 Qwen 공식 베이스뿐입니다. 남이 학습한 가중치는 없습니다."""

CELL = f'''import glob, hashlib, json, os, shutil, subprocess, sys, time
T_START = time.time()
PART, PREV, STOP_H = {n}, {PREV!r}, {STOP_H}
IN, W, R = "/kaggle/input", "/kaggle/working", "/tmp/h1root"
print(f"== H1 KERNEL START k{{PART}} == {{time.strftime('%F %T')}}", flush=True)


def md5(p):
    h = hashlib.md5()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def one(pattern):
    hits = sorted(glob.glob(pattern, recursive=True))
    assert len(hits) >= 1, f"없음: {{pattern}}"
    return hits[0]


# 1. bitsandbytes (PyPI 공식 wheel, 우리 데이터셋, md5 대조)
whl = one(f"{{IN}}/**/bitsandbytes-0.50.2-*.whl")
assert md5(whl) == {WHEEL_MD5!r}, "wheel md5가 다릅니다"
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-deps", "--no-index", whl], check=True)
import torch, transformers, bitsandbytes
print(f"torch {{torch.__version__}} transformers {{transformers.__version__}} bitsandbytes {{bitsandbytes.__version__}} | GPU {{torch.cuda.device_count()}}개 "
      + ", ".join(torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())), flush=True)

# 2. 입력 연결
base = os.path.dirname(one(f"{{IN}}/**/8b-base/**/model-00001-of-00005.safetensors"))
pool = one(f"{{IN}}/**/ntl_open_pool.parquet")
code = os.path.dirname(one(f"{{IN}}/**/ntl-v16h1-code/**/train_h1.py") if glob.glob(f"{{IN}}/**/ntl-v16h1-code/**/train_h1.py", recursive=True) else one(f"{{IN}}/**/train_h1.py"))
for rel, src in {{"data/open-pool/ntl_open_pool.parquet": pool, "analysis_v4/oof_v4.npz": f"{{code}}/oof_v4.npz",
                 "analysis_v10/oof_v10.npz": f"{{code}}/oof_v10.npz", "train_h1.py": f"{{code}}/train_h1.py"}}.items():
    os.makedirs(os.path.dirname(f"{{R}}/{{rel}}") or R, exist_ok=True)
    if not os.path.exists(f"{{R}}/{{rel}}"):
        os.symlink(src, f"{{R}}/{{rel}}")
print(f"몸통 {{base}} | 풀 {{pool}} | 코드 {{code}} (train_h1.py md5 {{md5(code + '/train_h1.py')}})", flush=True)

# 3. (k1만) 몸통 sha256 대조 (v15-H3 설계 2.1절, revision 49e3418f)
SHA = {json.dumps(SHA, indent=1)}
if PART == 1:
    bad = []
    for f, want in SHA.items():
        h = hashlib.sha256()
        with open(f"{{base}}/{{f}}", "rb") as fh:
            for b in iter(lambda: fh.read(1 << 24), b""):
                h.update(b)
        print(f"sha256 {{f}} {{h.hexdigest()}} -> {{h.hexdigest() == want}}", flush=True)
        if h.hexdigest() != want:
            bad.append(f)
    assert not bad, f"== H1 FAIL == 몸통 sha256이 공식 원본과 다릅니다 {{bad}}"
    print(f"몸통 sha256 5개 모두 같음 ({{time.time() - T_START:.0f}}초)", flush=True)

# 4. 앞 판 출력 이어 받기
os.makedirs(f"{{W}}/run", exist_ok=True)
os.makedirs(f"{{W}}/out", exist_ok=True)
if PREV:
    src = os.path.dirname(one(f"{{IN}}/**/{{PREV}}/**/run/probe.json") if glob.glob(f"{{IN}}/**/{{PREV}}/**/run/probe.json", recursive=True)
                          else one(f"{{IN}}/**/run/probe.json"))
    prev_root = os.path.dirname(src)
    for sub in ("run", "out"):
        for p in glob.glob(f"{{prev_root}}/{{sub}}/*"):
            shutil.copy2(p, f"{{W}}/{{sub}}/")
    for p in glob.glob(f"{{prev_root}}/*.log"):
        shutil.copy2(p, f"{{W}}/")
    if os.path.exists(f"{{W}}/out/h1_status.json"):
        print(f"앞 판 {{PREV}} 상태 {{open(f'{{W}}/out/h1_status.json').read()}}", flush=True)
        os.remove(f"{{W}}/out/h1_status.json")
    if os.path.exists(f"{{W}}/run/rank1.log"):
        os.replace(f"{{W}}/run/rank1.log", f"{{W}}/run/rank1_prev.log")
    print(f"앞 판 출력 복사: {{prev_root}} -> {{sorted(os.listdir(W + '/run'))}}", flush=True)

# 5. 학습 (torchrun, GPU마다 한 프로세스)
env = dict(os.environ, H1_ROOT=R, NTL_INPUT=IN, NTL_WORK=f"{{W}}/run", NTL_OUT=f"{{W}}/out", NTL_BASE_MODEL=base,
           NTL_STOP_AT=str(T_START + STOP_H * 3600), PYTHONUNBUFFERED="1", TOKENIZERS_PARALLELISM="false", OMP_NUM_THREADS="2")
ng = max(1, torch.cuda.device_count())
cmd = [sys.executable, "-W", "ignore", "-m", "torch.distributed.run", "--standalone", f"--nproc_per_node={{ng}}", f"{{R}}/train_h1.py", "--stage", "main", "--struct", "L27A"]
log = open(f"{{W}}/h1_k{{PART}}.log", "w")
p = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
for line in p.stdout:
    print(line, end="", flush=True)
    log.write(line)
rc = p.wait()
log.close()
st = json.load(open(f"{{W}}/out/h1_status.json")) if os.path.exists(f"{{W}}/out/h1_status.json") else {{"status": "fail"}}
print(f"== H1 KERNEL END k{{PART}} rc={{rc}} status={{st.get('status')}} == {{(time.time() - T_START) / 3600:.2f}}시간 | {{json.dumps(st, ensure_ascii=False)}}", flush=True)
if st.get("status") not in ("done", "stop"):
    print("== H1 FAIL == 상태가 done·stop이 아님 (fail / diverge / fp16: 다음 판을 띄우지 않음)", flush=True)
'''

nb = {"cells": [{"cell_type": "markdown", "metadata": {}, "source": MD.splitlines(True)},
                {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": CELL.splitlines(True)}],
      "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python"}},
      "nbformat": 4, "nbformat_minor": 4}
meta = {"id": f"{OWNER}/{SLUG}", "title": SLUG, "code_file": f"{SLUG}.ipynb", "language": "python", "kernel_type": "notebook",
        "is_private": True, "enable_gpu": True, "enable_tpu": False, "enable_internet": False, "keywords": ["gpu"],
        "dataset_sources": DATASETS, "kernel_sources": KERNELS, "competition_sources": ["name-that-llm"], "model_sources": MODELS,
        # v15-H3s(b′)와 같은 이미지 (torch 2.11.0+cu130, bitsandbytes 0.50.2 wheel이 T4 두 장에서 통과한 환경)
        "docker_image": "gcr.io/kaggle-private-byod/python@sha256:de153e6d303881930c51286216393d56f56b26458d0661350305a1e8144eea01",
        "machine_shape": "NvidiaTeslaT4"}
compile(CELL, "cell", "exec")
out.mkdir(parents=True, exist_ok=True)
json.dump(nb, open(out / f"{SLUG}.ipynb", "w"), ensure_ascii=False, indent=1)
json.dump(meta, open(out / "kernel-metadata.json", "w"), ensure_ascii=False, indent=2)
print(f"만듦: {out} ({SLUG}, kernel_sources {KERNELS}, 멈춤 {STOP_H}시간)")
