"""실험 14-H16 노트북·커널 폴더 생성 (design.md 10장).

만드는 것:
  analysis_v14/H16_lm_ratio/name_that_llm_v14_H16.ipynb   학습·점수 노트북 원본 (단계 STAGE = "p0" / "m1" / "m2")
  analysis_v14/H16_lm_ratio/kernel_{p0,m1,m2}/            Kaggle 커널 폴더 (ntl-v14h16-<단계>.ipynb + kernel-metadata.json)
노트북 셀: 0 머리말 | 1 설정(STAGE, 환경 변수) | 2 %%writefile h16_train.py (이 폴더 h16_train.py와 글자 하나까지 같음) | 3 제어(plan -> GPU마다 work -> merge).
커널 노트북은 원본과 셀 1의 STAGE 줄만 다릅니다(끝에 diff 출력).
메타데이터: 비공개, GPU(T4), 인터넷 끔, docker_image = H12 커널과 같은 고정 판, 모델 qwen-lm/qwen-3/Transformers/1.7b-base/1,
대회 name-that-llm, 데이터셋 blkbeansoymilk/ntl-v14h16-data. m1은 kernel_sources에 P0 커널(blkbeansoymilk/ntl-v14h16-p0, G E1 어댑터)을 넣습니다.
사용: .venv/bin/python -I analysis_v14/H16_lm_ratio/make_v14_H16.py
"""
import difflib
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SRC = (HERE / "h16_train.py").read_text(encoding="utf-8")
H12_META = json.loads((ROOT / "analysis_v14/H12_lora_s1b_clean/kernel_H12/kernel-metadata.json").read_text())

HEAD = """> **v14-H16 학습·점수 노트북 · 어려운 쌍 라벨별 Qwen3-1.7B-Base LoRA 언어 모델** · 실행 전

설계 `analysis_v14/H16_lm_ratio/design.md` 3장. 라벨마다 Qwen3-1.7B-Base에 LoRA를 붙여 다음 토큰 예측으로 학습하고(E1 풀 → E2 train fold),
train 2,699행의 글 토큰 평균 로그 우도 s_c(x)를 냅니다. 쌍 점수 z = 100·(s_a − s_b)와 재분배는 서버 CPU에서 합니다(`h16_eval.py`).

| 단계 | 내용 |
|---|---|
| p0 | 묶음 G(gemini-3.7·3.8-flash) seed 0: E1 + E1 점수 + E2 fold 5개 + E2 점수 |
| m1 | 묶음 F(fable·glm-5.3·flash) seed 0 같은 일 + E2 전체(F 3라벨, G 2라벨은 P0 E1 어댑터에서) |
| m2 | 묶음 G·F seed 1 (H16s): E1 + 점수 |

GPU가 2개면 라벨 작업을 두 GPU에 나눠 동시에 돌립니다(라벨별 계산은 같음). 셀 2의 코드는 `analysis_v14/H16_lm_ratio/h16_train.py`와 같습니다.
"""

CONF = """# 설정 (make_v14_H16.py가 커널마다 STAGE만 바꿈)
import os, time
STAGE = "{stage}"
WORK = os.environ.get("NTL_H16_WORK", "/kaggle/working")
os.environ.setdefault("NTL_H16_T0", str(time.time()))
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
print("v14-H16 단계", STAGE, "| 실행 폴더", WORK, flush=True)
"""

CTRL = r'''# 제어: plan(탐침·시간 추정) -> GPU마다 work를 따로 프로세스로 -> merge. 실패해도 예외를 내지 않고 표시만 찍음(출력은 남김).
import glob, json, os, subprocess, sys, time
PY = [sys.executable, "-u", os.path.join(WORK, "h16_train.py")]


def stream(args):
    p = subprocess.Popen(PY + args, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    for line in p.stdout:
        print(line, end="", flush=True)
    return p.wait()


def main_ctrl():
    t0 = time.time()
    rc = stream(["plan", "--stage", STAGE])
    if rc != 0:
        print(f"== H16 KERNEL FAIL {STAGE} == plan 종료 코드 {rc}", flush=True)
        return
    plan = json.load(open(os.path.join(WORK, "plan.json")))
    procs = []
    for i in range(plan["n_workers"]):
        env = dict(os.environ)
        if plan["n_workers"] > 1 or "CUDA_VISIBLE_DEVICES" not in env:
            env["CUDA_VISIBLE_DEVICES"] = str(i)
        f = open(os.path.join(WORK, f"log_work_{STAGE}_{i}.txt"), "w")
        procs.append((subprocess.Popen(PY + ["work", "--stage", STAGE, "--worker", str(i)], stdout=f, stderr=subprocess.STDOUT, env=env), f))
        print(f"일꾼 {i} 시작 (CUDA_VISIBLE_DEVICES={env['CUDA_VISIBLE_DEVICES']}): {[j[2] for j in plan['assign'][i]]}", flush=True)
    last = 0.0
    while any(p.poll() is None for p, _ in procs):
        time.sleep(5)
        if time.time() - last > 600:  # 10분마다 일꾼 로그 마지막 줄
            last = time.time()
            for i, _ in enumerate(procs):
                try:
                    tail = open(os.path.join(WORK, f"log_work_{STAGE}_{i}.txt")).read().strip().splitlines()[-1:]
                except OSError:
                    tail = []
                print(f"[{(time.time() - t0) / 60:.0f}분] 일꾼 {i}: {tail[0] if tail else ''}", flush=True)
    rcs = []
    for i, (p, f) in enumerate(procs):
        f.close()
        rcs.append(p.returncode)
        print(f"\n===== 일꾼 {i} 로그 (종료 코드 {p.returncode}) =====", flush=True)
        print(open(os.path.join(WORK, f"log_work_{STAGE}_{i}.txt")).read(), flush=True)
    if any(rcs):
        print(f"== H16 KERNEL FAIL {STAGE} == 일꾼 종료 코드 {rcs} (끝난 조각·어댑터는 출력에 남음, 다음 커널에서 이어 함)", flush=True)
        return
    rc = stream(["merge", "--stage", STAGE])
    if rc != 0:
        print(f"== H16 KERNEL FAIL {STAGE} == merge 종료 코드 {rc}", flush=True)
        return
    print(f"전체 {(time.time() - t0) / 3600:.2f}시간 | 출력:", sorted(os.path.relpath(p, WORK) for p in glob.glob(os.path.join(WORK, "**", "*"), recursive=True)
                                                       if os.path.isfile(p))[:60], flush=True)


main_ctrl()
'''


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text.splitlines(keepends=True)}


def code(text):
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": text.splitlines(keepends=True)}


def notebook(stage):
    cells = [md(HEAD), code(CONF.format(stage=stage)), code("%%writefile /kaggle/working/h16_train.py\n" + SRC), code(CTRL)]
    return {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                         "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}


def code_lines(nb):
    return [l for c in nb["cells"] if c["cell_type"] == "code" for l in "".join(c["source"]).splitlines()]


master = notebook("p0")
MP = HERE / "name_that_llm_v14_H16.ipynb"
MP.write_text(json.dumps(master, ensure_ascii=False, indent=1), encoding="utf-8")
assert "".join(master["cells"][2]["source"]).split("\n", 1)[1] == SRC
print(f"저장 {MP.relative_to(ROOT)} md5 {hashlib.md5(MP.read_bytes()).hexdigest()} | h16_train.py md5 {hashlib.md5(SRC.encode()).hexdigest()} "
      f"({len(SRC.splitlines())}줄, 셀 2와 같음)")
for stage in ("p0", "m1", "m2"):
    d = HERE / f"kernel_{stage}"
    d.mkdir(exist_ok=True)
    name = f"ntl-v14h16-{stage}"
    nb = notebook(stage)
    (d / f"{name}.ipynb").write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
    meta = {"id": f"blkbeansoymilk/{name}", "title": name, "code_file": f"{name}.ipynb", "language": "python", "kernel_type": "notebook",
            "is_private": True, "enable_gpu": True, "enable_tpu": False, "enable_internet": False, "keywords": ["gpu"],
            "dataset_sources": ["blkbeansoymilk/ntl-v14h16-data"],
            "kernel_sources": ["blkbeansoymilk/ntl-v14h16-p0"] if stage == "m1" else [],
            "competition_sources": ["name-that-llm"], "model_sources": ["qwen-lm/qwen-3/Transformers/1.7b-base/1"],
            "docker_image": H12_META["docker_image"], "machine_shape": H12_META["machine_shape"]}
    (d / "kernel-metadata.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    diff = [l for l in difflib.unified_diff(code_lines(master), code_lines(nb), lineterm="", n=0) if l[:1] in "+-" and l[:3] not in ("+++", "---")]
    print(f"커널 {d.relative_to(ROOT)}: {name}.ipynb, 메타데이터 is_private {meta['is_private']} enable_gpu {meta['enable_gpu']} "
          f"enable_internet {meta['enable_internet']} model {meta['model_sources']} kernel_sources {meta['kernel_sources']} | 원본과 코드 diff {diff}")
print("### H16 make 끝")
