"""실험 14-H23 Kaggle 커널 폴더 만들기 (design.md 5.1·6.1). 비공개, T4 2대(machine_shape NvidiaTeslaT4), 인터넷 없음.

커널 노트북은 학습 노트북(name_that_llm_v14_H23_train.ipynb)에서 h23_train.py가 쓰는 코드 셀 원문(h23_cells.json)과 h23_train.py를
/kaggle/working/h23/에 써 두고, 단계마다 h23_train.py를 하위 프로세스로 띄웁니다(출력은 단계별 로그 파일 + 노트북 출력).
  smoke : stage1b DDP 200스텝(deb_stop_steps, 주제 기록 50스텝마다로 스텝 시간) -> stage2 fold 0 20스텝(GPU 0) ‖ extract 512행(GPU 1).
          끝에 시간 추정(설계 5.1: 예상 합계가 4시간을 넘으면 본 커널을 내지 않음).        끝 표시 "== H23 SMOKE DONE =="
  p0b   : stage1b DDP 전체 -> stage2 fold 0 (GPU 0) ‖ extract (GPU 1).                          끝 표시 "== H23 P0B DONE =="
  main  : (입력 = p0b 커널 출력) H23 Stage 2 fold 1~4 + 전체(GPU 0, fold 0은 p0b 부분 파일) ‖ H23r fold 0~4(GPU 1, 하위 폴더 h23r/).
                                                                                                     끝 표시 "== H23 MAIN DONE =="
실패면 "== H23 FAIL ==" 뒤 예외(Traceback).
사용: .venv/bin/python analysis_v14/H23_topic_grl/make_kernel_H23.py smoke|p0b|main
"""
import ast, hashlib, json, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
KIND = sys.argv[1]
assert KIND in ("smoke", "p0b", "main"), KIND
NB = ROOT / "name_that_llm_v14_H23_train.ipynb"
RUNNER = HERE / "h23_train.py"
DATA_IN = "blkbeansoymilk/ntl-v14h23-in"
DS = {"smoke": [DATA_IN, "blkbeansoymilk/ntl-open-pool-20261118", "blkbeansoymilk/ntl-deberta-v11h4"],
      "p0b": [DATA_IN, "blkbeansoymilk/ntl-open-pool-20261118", "blkbeansoymilk/ntl-deberta-v11h4"],
      "main": [DATA_IN, "blkbeansoymilk/ntl-open-pool-20261118", "blkbeansoymilk/ntl-deberta-v11h4"]}
KS = {"smoke": [], "p0b": [], "main": ["blkbeansoymilk/ntl-v14h23-p0b"]}
DOCKER = "gcr.io/kaggle-private-byod/python@sha256:de153e6d303881930c51286216393d56f56b26458d0661350305a1e8144eea01"
DIR = HERE / {"smoke": "kernel_smoke", "p0b": "kernel_p0b", "main": "kernel_main"}[KIND]
SLUG = f"ntl-v14h23-{KIND}"

sys.path.insert(0, str(HERE))
import importlib.util  # noqa: E402
spec = importlib.util.spec_from_file_location("h23_train_mod", RUNNER)
# h23_train.py는 import 때 sys.argv[1]을 읽으므로 CELL_KEYS만 원문에서 꺼냄
src_runner = RUNNER.read_text(encoding="utf-8")
CELL_KEYS = ast.literal_eval(src_runner.split("CELL_KEYS = ", 1)[1].split("\n\n\n", 1)[0])
nb = json.load(open(NB, encoding="utf-8"))
code = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
cells = {}
for key, prefix in CELL_KEYS:
    hits = [s for s in code if s.startswith(prefix)]
    assert len(hits) == 1, (key, len(hits))
    cells[key] = hits[0]
nb_md5 = hashlib.md5(NB.read_bytes()).hexdigest()
runner_md5 = hashlib.md5(RUNNER.read_bytes()).hexdigest()

SETUP = f'''# v14-H23 {KIND} 커널 (make_kernel_H23.py가 만듦). 학습 노트북 md5 {nb_md5}, h23_train.py md5 {runner_md5}
import glob, json, os, shutil, subprocess, sys, threading, time
from pathlib import Path
T0 = time.time()
W = Path("/kaggle/working")
H = W / "h23"
H.mkdir(parents=True, exist_ok=True)
(H / "h23_cells.json").write_text({json.dumps(json.dumps(cells, ensure_ascii=False), ensure_ascii=False)}, encoding="utf-8")
(H / "h23_train.py").write_text({json.dumps(src_runner, ensure_ascii=False)}, encoding="utf-8")
_fr = glob.glob("/kaggle/input/**/oof_v4.npz", recursive=True)
assert len(_fr) == 1, _fr
os.environ.update(NTL_INPUT="/kaggle/input", NTL_WORK=str(W), H23_CELLS=str(H / "h23_cells.json"), NTL_FOLD_REF=_fr[0],
                  PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True", PYTHONUNBUFFERED="1", TOKENIZERS_PARALLELISM="false")
os.environ.pop("NTL_STOP_AT", None)
BASE = {{"use_lora": False, "ngram_train_weights": [12.0], "deb_grad_ckpt": True}}  # H4 실행 사본(make_deb_run.py)의 BASE
print(subprocess.run(["nvidia-smi", "--query-gpu=index,name,memory.total", "--format=csv"], capture_output=True, text=True).stdout, flush=True)
import torch
print("torch", torch.__version__, "| GPU", torch.cuda.device_count(), "개", flush=True)
print("입력:", sorted(set(str(Path(p).parent) for p in glob.glob("/kaggle/input/*/*"))), flush=True)
RC, WALL = {{}}, {{}}


def el():
    return f"{{(time.time() - T0) / 60:.1f}}분"


def launch(tag, args, cfg, env_extra=None, cwd=W):
    """h23_train.py를 하위 프로세스로. 출력은 cwd/h23_<tag>.log와 노트북 출력([tag] 접두)."""
    env = dict(os.environ, NTL_CFG=json.dumps({{**BASE, **cfg}}), **(env_extra or {{}}))
    env["NTL_WORK"] = str(cwd)
    cwd.mkdir(parents=True, exist_ok=True)
    log = open(cwd / f"h23_{{tag}}.log", "w", buffering=1)
    print(f"[{{el()}}] 시작 {{tag}}: {{' '.join(map(str, args))}} | NTL_CFG {{env['NTL_CFG']}} | {{env_extra or ''}}", flush=True)
    t_start = time.time()
    p = subprocess.Popen([str(a) for a in args], env=env, cwd=str(cwd), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)

    def pump():
        for line in p.stdout:
            log.write(line)
            if "Loading weights" not in line:
                print(f"[{{tag}}] {{line}}", end="", flush=True)
        p.wait()
        log.close()
        RC[tag] = p.returncode
        WALL[tag] = (time.time() - t_start) / 60
        print(f"[{{el()}}] 끝 {{tag}}: 종료 코드 {{p.returncode}}", flush=True)
    th = threading.Thread(target=pump)
    th.start()
    return th


PY = [sys.executable, "-u", str(H / "h23_train.py")]
DDP = [sys.executable, "-m", "torch.distributed.run", "--nproc_per_node", "2", "--master_port", "29571", str(H / "h23_train.py")]


def fail(msg):
    print("== H23 FAIL ==", msg, el(), flush=True)
    raise RuntimeError(msg)


def outputs():
    for p in sorted(W.rglob("*")):
        if p.is_file() and "h23/" not in str(p.relative_to(W)) + "/" and p.stat().st_size > 0:
            print(f"  {{p.relative_to(W)}}  {{p.stat().st_size:,}}B", flush=True)
'''

if KIND == "smoke":
    RUN = '''if torch.cuda.device_count() != 2:
    fail(f"GPU가 2대가 아님: {torch.cuda.device_count()}")
SM = {"deb_file_tag": "v14h23smk", "deb_stop_steps": 200, "deb_topic_log_every": 50}
launch("stage1b", DDP + ["stage1b"], SM).join()
if RC["stage1b"] != 0:
    fail("stage1b smoke")
t1 = launch("stage2", PY + ["stage2"], {**SM, "deb_topic_grl": False, "deb_run_folds": [0], "deb_skip_full": True, "deb_stop_steps": 20},
            {"CUDA_VISIBLE_DEVICES": "0"})
t2 = launch("extract", PY + ["extract"], SM, {"CUDA_VISIBLE_DEVICES": "1", "H23_EXTRACT_LIMIT": "512"})
t1.join(); t2.join()
s2log = (W / "h23_stage2.log").read_text()
if not ("deb_stop_steps 도달" in s2log and "fold 0가 시간 예산이나 NTL_STOP_AT에 걸려 끝나지 않았습니다" in s2log):
    fail("stage2 smoke: 20스텝 멈춤 줄이 없음")
if RC["extract"] != 0:
    fail("extract smoke")
# 시간 추정 (설계 5.1). 벽시계: WALL[tag] = 하위 프로세스 시작~끝(분)
import re
import pandas as pd
s1log = (W / "h23_stage1b.log").read_text()
tl = pd.read_csv(W / "deb_topic_v14h23smk.csv")
sec_step = float((tl.minutes.iloc[-1] - tl.minutes.iloc[0]) * 60 / (tl.step.iloc[-1] - tl.step.iloc[0]))
m0 = re.search(r"\\[deb-stage1\\] val 0/\\d+: loss ([\\d.]+), BA ([\\d.]+) \\(train loss [\\d.]+\\) \\| ([\\d.]+)분", s1log)
val_min = float(m0.group(3))
n_steps = int(re.search(r"\\[deb-stage1\\] 행 ([\\d,]+)개 \\| 스텝 (\\d+)", s1log).group(2))
m_stop = re.search(r"deb_stop_steps 도달, 200/\\d+ 스텝에서 중단 \\| ([\\d.]+)분", s1log)
train_part = float(m_stop.group(1))  # 0스텝 검증 + 200스텝
setup_min = WALL["stage1b"] - train_part  # 셀 exec·풀 읽기·토크나이즈·모델 읽기·저장
info = json.loads(re.findall(r"추출 정보: (\\{.*\\})", (W / "h23_extract.log").read_text())[-1])
mem = re.findall(r"rank (\\d) GPU 메모리 최대 ([\\d.]+)GiB", s1log + (W / "h23_stage1b_rank1.log").read_text())
s2 = re.search(r"\\[deb-stage2-fold0\\] 행 ([\\d,]+)개 \\| 스텝 (\\d+)", s2log)
s2_min = float(re.search(r"deb_stop_steps 도달, 20/\\d+ 스텝에서 중단 \\| ([\\d.]+)분", s2log).group(1))  # 0스텝 검증 + 20스텝
s2_steps = int(s2.group(2))
est = dict(stage1b_sec_per_step=sec_step, stage1b_steps=n_steps, stage1b_train_min=sec_step * n_steps / 60,
           val_min_each=val_min, val_count=8, val_total_min=val_min * 8, stage1b_setup_min=setup_min,
           stage2_fold0_min=WALL["stage2"] - s2_min + s2_min / 20 * s2_steps,  # 준비 + (0스텝 검증 + 스텝) 비례 (보수)
           extract_full_min=WALL["extract"] + info["probe_secs"] / 60 * (20000 / 512 - 1),
           gpu_peak_gib=mem, wall_min=WALL, smoke_total_min=(time.time() - T0) / 60)
est["total_p0b_min"] = est["stage1b_setup_min"] + est["stage1b_train_min"] + est["val_total_min"] + max(est["stage2_fold0_min"], est["extract_full_min"]) + 3
est["total_with_smoke_h"] = (est["total_p0b_min"] + est["smoke_total_min"]) / 60
json.dump(est, open(W / "h23_smoke_estimate.json", "w"), indent=1)
print("== H23 smoke 시간 추정 ==", json.dumps(est, ensure_ascii=False), flush=True)
outputs()
print("== H23 SMOKE DONE ==", el(), flush=True)
'''
elif KIND == "p0b":
    RUN = '''if torch.cuda.device_count() != 2:
    fail(f"GPU가 2대가 아님: {torch.cuda.device_count()}")
launch("stage1b", DDP + ["stage1b"], {}).join()
if RC["stage1b"] != 0:
    fail("stage1b")
t1 = launch("stage2", PY + ["stage2"], {"deb_topic_grl": False, "deb_run_folds": [0], "deb_skip_full": True}, {"CUDA_VISIBLE_DEVICES": "0"})
t2 = launch("extract", PY + ["extract"], {}, {"CUDA_VISIBLE_DEVICES": "1"})
t1.join(); t2.join()
if RC["stage2"] != 0 or RC["extract"] != 0:
    fail(f"stage2/extract 종료 코드 {RC}")
if not (W / "ntl_deb_v14h23_oof_partial.npz").exists():
    fail("fold 0 부분 OOF 없음")
outputs()
print("== H23 P0B DONE ==", el(), flush=True)
'''
else:
    RUN = '''_p = glob.glob("/kaggle/input/**/ntl_deb_v14h23_oof_partial.npz", recursive=True)
_s = glob.glob("/kaggle/input/**/ntl_deb_v14h23_stage1.pt", recursive=True)
assert len(_p) == 1 and len(_s) == 1, (_p, _s)
shutil.copy(_p[0], W / "ntl_deb_v14h23_oof_partial.npz")  # deb_cv 이어 하기: fold 0은 P0b 것
import numpy as np
print("P0b 부분 파일 done:", list(np.load(W / "ntl_deb_v14h23_oof_partial.npz")["done"]), "| Stage 1b", _s[0], flush=True)
t1 = launch("h23_stage2", PY + ["stage2"], {"deb_topic_grl": False}, {"CUDA_VISIBLE_DEVICES": "0"})
t2 = launch("h23r_stage2", PY + ["stage2"], {"deb_topic_grl": False, "deb_file_tag": "v14h23r", "deb_stage1_init": "ntl_deb_v14h23_stage1.pt",
                                             "deb_stage1b": False, "deb_skip_full": True}, {"CUDA_VISIBLE_DEVICES": "1"}, cwd=W / "h23r")
t1.join(); t2.join()
if RC["h23_stage2"] != 0 or RC["h23r_stage2"] != 0:
    fail(f"종료 코드 {RC}")
for f in (W / "ntl_deb_v14h23_oof.npz", W / "ntl_deb_v14h23_full.pt", W / "h23r" / "ntl_deb_v14h23r_oof.npz"):
    if not f.exists():
        fail(f"{f} 없음")
outputs()
print("== H23 MAIN DONE ==", el(), flush=True)
'''

out_nb = {"cells": [
    {"cell_type": "markdown", "metadata": {}, "source": [
        f"# v14-H23 {KIND} (비공개)\n", "\n",
        f"`analysis_v14/H23_topic_grl/make_kernel_H23.py {KIND}`가 만든 커널입니다. 학습 코드는 `name_that_llm_v14_H23_train.ipynb`(md5 `{nb_md5}`)의 셀과 "
        f"`h23_train.py`(md5 `{runner_md5}`)입니다. 설계: `analysis_v14/H23_topic_grl/design.md`.\n"]},
    {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": SETUP.splitlines(keepends=True)},
    {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": RUN.splitlines(keepends=True)},
], "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 4}
for c in out_nb["cells"]:
    if c["cell_type"] == "code":
        ast.parse("".join(c["source"]))
DIR.mkdir(parents=True, exist_ok=True)
(DIR / f"{SLUG}.ipynb").write_text(json.dumps(out_nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
meta = {"id": f"blkbeansoymilk/{SLUG}", "title": SLUG, "code_file": f"{SLUG}.ipynb", "language": "python", "kernel_type": "notebook",
        "is_private": True, "enable_gpu": True, "enable_tpu": False, "enable_internet": False, "keywords": ["gpu"],
        "dataset_sources": DS[KIND], "kernel_sources": KS[KIND], "competition_sources": ["name-that-llm"], "model_sources": [],
        "docker_image": DOCKER, "machine_shape": "NvidiaTeslaT4"}
(DIR / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
print(f"저장: {DIR.relative_to(ROOT)}/{SLUG}.ipynb ({(DIR / f'{SLUG}.ipynb').stat().st_size:,}B), kernel-metadata.json | 노트북 md5 {nb_md5} | h23_train.py md5 {runner_md5}")
