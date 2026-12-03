"""실험 14-H32 Kaggle 커널 폴더 만들기 (design.md 3.3, S3 스펙 1단계 3). 비공개, T4 2대(machine_shape NvidiaTeslaT4), 인터넷 없음.
틀: analysis_v14/H27_pool_iw/make_kernel_H27.py.

커널 노트북은 name_that_llm_v11_H4.ipynb에서 h32_gpu.py가 쓰는 코드 셀 원문(h32_cells.json)과 h32_gpu.py·h32_aug.py를
/kaggle/working/h32/에 써 두고, GPU마다 h32_gpu.py 하위 프로세스 하나(CUDA_VISIBLE_DEVICES)를 띄웁니다. 각자 군을 차례로 돕니다.
  GPU 0: C0:42 -> H32:42 -> C0r:42      GPU 1: C0:1042 -> H32:1042 -> H32sh:42   (설계 3.3)
  smoke : 위 군을 H32_SMOKE_STEPS=20으로 (학습 행을 20스텝 분량으로 줄이고 검증 중간 점은 64행, 마지막 예측은 540행 + 섞은 판).
          끝에 시간 추정 (P0 합계가 2.75시간을 넘으면 본 커널을 내지 않음).         끝 표시 "== H32 SMOKE DONE =="
  p0    : 전체. 멈춤 NTL_STOP_AT = 커널 시작 + 2.75시간 (끝난 군까지 저장). 끝에 merge -> /kaggle/working/h32_fold0_logits.npz.
                                                                                     끝 표시 "== H32 P0 DONE =="
실패면 "== H32 FAIL ==" 뒤 예외(Traceback).
입력: blkbeansoymilk/ntl-v14h32-in (Stage 1b 가중치, h32_aug.parquet, manifest.json, h32_folds.npz), blkbeansoymilk/ntl-deberta-v11h4
      (ntl_deb_base 구조, V11 OOF 대조용), 대회 데이터.
사용: .venv/bin/python analysis_v14/H32_sent_aug/make_kernel_H32.py smoke|p0
"""
import ast, hashlib, json, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
KIND = sys.argv[1]
assert KIND in ("smoke", "p0"), KIND
NB = ROOT / "name_that_llm_v11_H4.ipynb"
RUNNER, AUGPY = HERE / "h32_gpu.py", HERE / "h32_aug.py"
DS = ["blkbeansoymilk/ntl-v14h32-in", "blkbeansoymilk/ntl-deberta-v11h4"]
DOCKER = "gcr.io/kaggle-private-byod/python@sha256:de153e6d303881930c51286216393d56f56b26458d0661350305a1e8144eea01"
DIR = HERE / {"smoke": "kernel_smoke", "p0": "kernel_p0"}[KIND]
SLUG = f"ntl-v14h32-{KIND}"
GPU_ARMS = {0: ["C0:42", "H32:42", "C0r:42"], 1: ["C0:1042", "H32:1042", "H32sh:42"]}
FULL_STEPS = {"C0": 270, "H32": 764, "C0r": 810, "H32sh": 536}  # fold 0 (설계 3.1)
BUDGET_H = 2.75

src_runner = RUNNER.read_text(encoding="utf-8")
src_aug = AUGPY.read_text(encoding="utf-8")
CELL_KEYS = ast.literal_eval(src_runner.split("CELL_KEYS = ", 1)[1].split("\n\n", 1)[0])
nb = json.load(open(NB, encoding="utf-8"))
code = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
cells = {}
for key, prefix in CELL_KEYS:
    hits = [s for s in code if s.startswith(prefix)]
    assert len(hits) == 1, (key, len(hits))
    cells[key] = hits[0]
nb_md5 = hashlib.md5(NB.read_bytes()).hexdigest()
runner_md5 = hashlib.md5(RUNNER.read_bytes()).hexdigest()
aug_md5 = hashlib.md5(AUGPY.read_bytes()).hexdigest()

SETUP = f'''# v14-H32 {KIND} 커널 (make_kernel_H32.py가 만듦). 노트북 name_that_llm_v11_H4.ipynb md5 {nb_md5}, h32_gpu.py md5 {runner_md5}, h32_aug.py md5 {aug_md5}
import glob, json, os, shutil, subprocess, sys, threading, time
from pathlib import Path
T0 = time.time()
W = Path("/kaggle/working")
H = W / "h32"
H.mkdir(parents=True, exist_ok=True)
(H / "h32_cells.json").write_text({json.dumps(json.dumps(cells, ensure_ascii=False), ensure_ascii=False)}, encoding="utf-8")
(H / "h32_gpu.py").write_text({json.dumps(src_runner, ensure_ascii=False)}, encoding="utf-8")
(H / "h32_aug.py").write_text({json.dumps(src_aug, ensure_ascii=False)}, encoding="utf-8")


def one(pat):
    r = glob.glob("/kaggle/input/**/" + pat, recursive=True)
    assert len(r) == 1, (pat, r)
    return r[0]


_aug = one("h32_aug.parquet")
assert Path(_aug).with_name("manifest.json").exists()
_base = [str(Path(p).parent) for p in glob.glob("/kaggle/input/**/ntl_deb_base/config.json", recursive=True)]
assert len(_base) == 1, _base
os.environ.update(NTL_INPUT="/kaggle/input", H32_CELLS=str(H / "h32_cells.json"), NTL_FOLD_REF=one("h32_folds.npz"),
                  H32_STAGE1=one("ntl_deb_v11h4_stage1.pt"), H32_AUG_DIR=str(Path(_aug).parent), NTL_DEB_MODEL=_base[0],
                  H32_V11_OOF=one("ntl_deb_v11h4_oof.npz"),
                  PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True", PYTHONUNBUFFERED="1", TOKENIZERS_PARALLELISM="false")
os.environ.pop("NTL_STOP_AT", None)
os.environ.pop("H32_SMOKE_STEPS", None)
print(subprocess.run(["nvidia-smi", "--query-gpu=index,name,memory.total", "--format=csv"], capture_output=True, text=True).stdout, flush=True)
import torch
print("torch", torch.__version__, "| GPU", torch.cuda.device_count(), "개", flush=True)
print("입력:", sorted(set(str(Path(p).parent) for p in glob.glob("/kaggle/input/**/*", recursive=True) if Path(p).is_file()))[:40], flush=True)
print("경로:", {{k: os.environ[k] for k in ("NTL_FOLD_REF", "H32_STAGE1", "H32_AUG_DIR", "NTL_DEB_MODEL", "H32_V11_OOF")}}, flush=True)
RC, WALL = {{}}, {{}}
GPU_ARMS = {json.dumps(GPU_ARMS)}
FULL_STEPS = {json.dumps(FULL_STEPS)}


def el():
    return f"{{(time.time() - T0) / 60:.1f}}분"


def fail(msg):
    print("== H32 FAIL ==", msg, el(), flush=True)
    raise RuntimeError(msg)


def launch(tag, args, env_extra, cwd):
    """h32_gpu.py를 하위 프로세스로. 출력은 W/h32_<tag>.log와 노트북 출력([tag] 접두)."""
    env = dict(os.environ, **env_extra)
    env["NTL_WORK"] = str(cwd)
    cwd.mkdir(parents=True, exist_ok=True)
    log = open(W / f"h32_{{tag}}.log", "w", buffering=1)
    print(f"[{{el()}}] 시작 {{tag}}: {{' '.join(map(str, args))}} | {{env_extra}}", flush=True)
    t_start = time.time()
    p = subprocess.Popen([sys.executable, "-u", str(H / "h32_gpu.py")] + [str(a) for a in args], env=env, cwd=str(cwd),
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)

    def pump():
        for line in p.stdout:
            log.write(line)
            if "Loading weights" not in line:
                print(f"[{{tag}}] {{line}}", end="", flush=True)
        p.wait()
        log.close()
        RC[tag] = p.returncode
        WALL[tag] = (time.time() - t_start) / 60
        print(f"[{{el()}}] 끝 {{tag}}: 종료 코드 {{p.returncode}}, {{WALL[tag]:.1f}}분", flush=True)
    th = threading.Thread(target=pump)
    th.start()
    return th


def collect(dst):
    """GPU별 작업 폴더의 군 파일·곡선을 dst로 모으고 merge."""
    dst.mkdir(parents=True, exist_ok=True)
    for d in (W / "g0", W / "g1"):
        for f in sorted(d.glob("*")):
            if f.is_file() and (f.name.startswith("h32_") or f.name.startswith("deb_curve_")):
                shutil.copy(f, dst / f.name)
    r = subprocess.run([sys.executable, "-u", str(H / "h32_gpu.py"), "merge", str(dst)], capture_output=True, text=True)
    print(r.stdout + r.stderr, flush=True)
    if r.returncode != 0:
        fail("merge")


def outputs():
    for p in sorted(W.rglob("*")):
        if p.is_file() and "h32/" not in str(p.relative_to(W)) + "/" and p.stat().st_size > 0:
            print(f"  {{p.relative_to(W)}}  {{p.stat().st_size:,}}B", flush=True)
'''

if KIND == "smoke":
    RUN = '''if torch.cuda.device_count() != 2:
    fail(f"GPU가 2대가 아님: {torch.cuda.device_count()}")
SMK = {"H32_SMOKE_STEPS": "20"}
th = [launch(f"gpu{d}", ["p0"] + GPU_ARMS[str(d)], {**SMK, "CUDA_VISIBLE_DEVICES": str(d)}, W / f"g{d}") for d in (0, 1)]
for t in th:
    t.join()
if any(RC[f"gpu{d}"] != 0 for d in (0, 1)):
    fail(f"종료 코드 {RC}")
collect(W / "smoke")
# 시간 추정: 군마다 (학습 시간 − 중간 검증 몫) / smoke 스텝 = 스텝당 초 -> 전체 스텝 × 스텝당 초 + 검증 11번 + 예측 2번(원본·섞은 판, 각 540행)
est = {"gpu": {}, "wall_min": WALL}
for d in (0, 1):
    tot, arms = 0.0, {}
    for a in GPU_ARMS[str(d)]:
        name, seed = a.split(":")
        info = json.load(open(W / f"g{d}" / f"h32_{name}_{seed}_f0.json"))
        pred540 = info["predict_secs"]
        val_small = pred540 * 64 / 540
        n_val = len(info["curve"])
        sps = max(1e-3, (info["train_secs"] - n_val * val_small) / info["n_steps"])
        full = (FULL_STEPS[name] * sps + 11 * pred540 + 2 * pred540) / 60
        arms[a] = dict(sec_per_step=sps, smoke_steps=info["n_steps"], train_secs=info["train_secs"], predict540_secs=pred540, full_min=full,
                       gpu_peak_gib=info["gpu_peak_gib"], skipped=info["skipped"], overflow=info["overflow"])
        tot += full
    setup = WALL[f"gpu{d}"] - sum(json.load(open(W / f"g{d}" / f"h32_{a.split(':')[0]}_{a.split(':')[1]}_f0.json"))["train_secs"] / 60 +
                                  2 * json.load(open(W / f"g{d}" / f"h32_{a.split(':')[0]}_{a.split(':')[1]}_f0.json"))["predict_secs"] / 60
                                  for a in GPU_ARMS[str(d)])
    est["gpu"][d] = dict(arms=arms, setup_min=setup, total_min=setup + tot)
est["p0_kernel_min"] = max(v["total_min"] for v in est["gpu"].values()) + 3
est["p0_kernel_h"] = est["p0_kernel_min"] / 60
est["smoke_total_min"] = (time.time() - T0) / 60
est["over_budget"] = est["p0_kernel_h"] > 2.75
json.dump(est, open(W / "h32_smoke_estimate.json", "w"), indent=1)
print("== H32 smoke 시간 추정 ==", json.dumps(est, ensure_ascii=False), flush=True)
outputs()
print("== H32 SMOKE DONE ==", el(), flush=True)
'''
else:
    RUN = f'''if torch.cuda.device_count() != 2:
    fail(f"GPU가 2대가 아님: {{torch.cuda.device_count()}}")
STOP = T0 + {BUDGET_H} * 3600
print(f"멈춤 시각 NTL_STOP_AT = 시작 + {BUDGET_H}시간 = {{time.strftime('%F %T', time.gmtime(STOP))}} UTC", flush=True)
th = [launch(f"gpu{{d}}", ["p0"] + GPU_ARMS[str(d)], {{"NTL_STOP_AT": str(STOP), "CUDA_VISIBLE_DEVICES": str(d)}}, W / f"g{{d}}") for d in (0, 1)]
for t in th:
    t.join()
if any(RC[f"gpu{{d}}"] != 0 for d in (0, 1)):
    fail(f"종료 코드 {{RC}}")
collect(W)  # 받는 폴더(out/v14/H32/p0/)에 로짓·정보·로그가 한 층에 오게 작업 폴더 맨 위로 모음
import numpy as np
z = np.load(W / "h32_fold0_logits.npz")
need = ["C0_42", "H32_42", "C0_1042", "H32_1042"]
have = [k for k in z.files if not k.endswith("_shufval") and k not in ("ids", "y", "rows", "shufval_changed")]
print("끝난 군:", have, "| 판정 군 4개", "모두 있음" if all(k in have for k in need) else f"없음 {{[k for k in need if k not in have]}}", flush=True)
json.dump(dict(wall_min=WALL, rc=RC, total_min=(time.time() - T0) / 60, arms=have), open(W / "h32_kernel_time.json", "w"), indent=1)
outputs()
print("== H32 P0 DONE ==", el(), flush=True)
'''

out_nb = {"cells": [
    {"cell_type": "markdown", "metadata": {}, "source": [
        f"# v14-H32 {KIND} (비공개)\n", "\n",
        f"`analysis_v14/H32_sent_aug/make_kernel_H32.py {KIND}`가 만든 커널입니다. 학습 코드는 `name_that_llm_v11_H4.ipynb`(md5 `{nb_md5}`)의 셀과 "
        f"`h32_gpu.py`(md5 `{runner_md5}`)입니다. 설계: `analysis_v14/H32_sent_aug/design.md`.\n"]},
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
        "dataset_sources": DS, "kernel_sources": [], "competition_sources": ["name-that-llm"], "model_sources": [],
        "docker_image": DOCKER, "machine_shape": "NvidiaTeslaT4"}
(DIR / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
print(f"저장: {DIR.relative_to(ROOT)}/{SLUG}.ipynb ({(DIR / f'{SLUG}.ipynb').stat().st_size:,}B), kernel-metadata.json | 노트북 md5 {nb_md5} | "
      f"h32_gpu.py md5 {runner_md5} | h32_aug.py md5 {aug_md5}")
