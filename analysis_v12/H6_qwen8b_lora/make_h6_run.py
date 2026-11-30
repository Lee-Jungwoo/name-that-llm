"""v12-H6: 학습 노트북(name_that_llm_v12_H6.ipynb) -> Kaggle 실행 사본 (K1 Stage 1, K1b 이어 하기, K2 Stage 2).
analysis_v12/H4_lora_seed_avg/colab/make_lora_run.py의 kaggle 모드를 복사해 고쳤습니다(원본은 그대로).

공통(H4 kaggle 모드와 같음): n-gram 학습과 LoRA 셀 뒤의 모든 셀은 뺍니다. 맨 앞 셀에서 NTL_CFG를 넣습니다.
fold는 Kaggle 커널의 분할(analysis_v4/oof_v4.npz의 fold, 2,699자리)을 노트북에 넣어 같은지 출력하고 그 fold를 씁니다(T1).
모드:
- stage1 (K1): lora_fold_subset=[] (Stage 1만). 탐침 → Stage 1 → Stage 1 fold 0 BA. 끝에 Stage 1 표본의 지문 md5(T7용)를 저장하고
  끝 표시 줄을 출력합니다: "== H6 STAGE1 DONE ==" / "== H6 STAGE1 INCOMPLETE ==" (STAGE1 미완료) / "== H6 STAGE1 FAIL ==".
- stage1b (K1b): stage1과 같고, 맨 앞에서 입력(K1 출력)의 체크포인트·probe.json·검증 점 파일을 실행 폴더로 복사해 이어 합니다.
- stage2 (K2): Stage 1 가중치와 probe.json은 입력(K1 또는 K1b 출력)에서 읽습니다. 프로세스 두 개
  (GPU0: fold 0, 1, 2 / GPU1: fold 3, 4, full, CUDA_VISIBLE_DEVICES로 나눔. 두 번째는 첫 번째가 모델을 GPU에 올린 뒤 시작)
  → 합치기(merge_lora_pieces). GPU가 2장보다 적으면 같은 두 프로세스를 차례로 돌립니다. 프로세스 로그는 실행 폴더에 따로 남깁니다.
  끝 표시 줄 "== H6 STAGE2 DONE ==" / 실패 "== H6 STAGE2 FAIL ==".
CPU 점검 전용 장치: 환경 변수 NTL_H6_CPU_CHECK=1이면 8B config assert를 끕니다(Kaggle에서는 설정하지 않음).

사용: make_h6_run.py <학습 nb> <실행 사본 nb> stage1|stage1b|stage2
"""
import ast, json, sys
from pathlib import Path

import numpy as np

src, dst, MODE = sys.argv[1], sys.argv[2], sys.argv[3]
assert MODE in ("stage1", "stage1b", "stage2"), MODE
ROOT = Path(__file__).resolve().parents[2]
nb = json.load(open(src, encoding="utf-8"))
BASE = {"batch_size": 4, "grad_accum": 2, "ngram_train_weights": [12.0], "use_deberta": False}
if MODE.startswith("stage1"):
    BASE["lora_fold_subset"] = []  # Stage 1만
else:
    BASE["stage2_budget_h"] = 2.0  # K2만: 안전 장치(v9 1.0시간이면 P3에서 전체 676스텝이 닿을 수 있음). S2 허용 msg_2fb3894769ec. 학습 내용은 같음
SUBSETS = [[0, 1, 2], [3, 4, "full"]]


def rep(s, old, new, count=1):
    assert s.count(old) == count, (s.count(old), old[:60])
    return s.replace(old, new)


def code_cell(text):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": text.splitlines(keepends=True)}


CPU_HOOK = ('\nif os.environ.get("NTL_H6_CPU_CHECK") == "1":  # 실행 사본 전용: CPU 점검(작은 가짜 모델)에서만 8B config assert를 끔\n'
            '    def check_backbone_config(mc):\n'
            '        print(f"CPU 점검: 8B config assert 끔 (hidden_size {mc.hidden_size}, num_hidden_layers {mc.num_hidden_layers})")\n')

pre, run_cell = [], None  # pre: LoRA 실행 셀 앞의 코드 셀들
for c in nb["cells"]:
    s = "".join(c["source"])
    if c["cell_type"] != "code":
        continue
    if "drive.mount" in s or s.startswith("plt.rcParams.update") or s.startswith("# Colab 전용 준비"):
        continue
    if s.startswith("cv_folds = list("):
        z = np.load(ROOT / "analysis_v4/oof_v4.npz", allow_pickle=True)
        ref = "".join(map(str, z["fold"].astype(int)))
        assert len(ref) == 2699 and set(ref) == set("01234")
        s = rep(s, 'print(f"프롬프트 그룹 KFold BA: {quick_cv(cv_folds):.4f}")', f'''# 실행 사본 전용(v12-H6, Kaggle): fold는 Kaggle 커널의 분할(analysis_v4/oof_v4.npz의 fold, 아래 2,699자리)을 그대로 씁니다.
_ref = np.array(list("{ref}"), dtype=int)
assert len(_ref) == len(train)
_f = np.zeros(len(train), dtype=int)
for _k, (_, _b) in enumerate(cv_folds):
    _f[_b] = _k
print("StratifiedGroupKFold가 Kaggle 커널 분할과 같은가:", bool((_f == _ref).all()), "| scikit-learn", __import__("sklearn").__version__)
cv_folds = [(np.where(_ref != k)[0], np.where(_ref == k)[0]) for k in range(CFG["n_folds"])]
print(f"프롬프트 그룹 KFold BA: {{quick_cv(cv_folds):.4f}}")''')
    elif s.startswith("FUNCTION_WORDS = set("):
        s = s.split("class MultiViewVectorizer")[0]  # sample_pool까지만 (n-gram 학습은 뺌)
        assert "def sample_pool" in s
    elif s.startswith("import torch"):
        assert "def check_backbone_config" in s and "def merge_lora_pieces" in s
        s = s.rstrip("\n") + "\n" + CPU_HOOK
    elif s.startswith("holdout_idx = cv_folds[0][1]"):
        s = rep(s, "print(f\"device={device}, base={base_dir}, LoRA 실행={run_lora}\")",
                "print(f\"device={device}, base={base_dir}, LoRA 실행={run_lora}\")\n"
                "if device.type == \"cuda\":\n"
                "    print(\"GPU:\", torch.cuda.get_device_name(0), \"| capability\", torch.cuda.get_device_capability(0), \"| torch\", torch.__version__,\n"
                "          \"| transformers\", __import__(\"transformers\").__version__, \"| 정밀도\", \"bf16\" if torch.cuda.get_device_capability(0)[0] >= 8 else \"fp16 + GradScaler\",\n"
                "          \"| GPU 수\", torch.cuda.device_count())")
        run_cell = s
        break
    pre.append(s)
assert run_cell is not None and len(pre) == 5, len(pre)

PRELUDE = ("# Kaggle 실행 사본 전용(v12-H6 " + MODE + "): Colab 준비 셀이 하던 설정 덮어쓰기를 여기서 합니다.\n"
           "import os\n"
           f"os.environ[\"NTL_CFG\"] = {json.dumps(BASE)!r}\n"
           "os.environ[\"PYTORCH_CUDA_ALLOC_CONF\"] = \"expandable_segments:True\"\n")
cells = [code_cell(PRELUDE)] + [code_cell(s) for s in pre]

if MODE == "stage1b":
    cells.append(code_cell(
        "# 실행 사본 전용(v12-H6 K1b): 입력(K1 출력)의 체크포인트·탐침 결과·검증 점을 실행 폴더로 복사해 그 자리에서 이어 합니다.\n"
        "import shutil\n"
        "_ck = find_optional(STAGE1_CKPT)\n"
        "assert _ck is not None, f\"입력에 {STAGE1_CKPT}가 없습니다(이어 할 체크포인트 없음).\"\n"
        "assert find_optional(STAGE1_FILE) is None, f\"입력에 {STAGE1_FILE}가 이미 있습니다(Stage 1이 끝난 출력).\"\n"
        "for _name in [STAGE1_CKPT, PROBE_FILE, STAGE1_VAL_FILE]:\n"
        "    _p = find_optional(_name)\n"
        "    if _p is not None and not (WORK_DIR / _name).exists():\n"
        "        shutil.copy(_p, WORK_DIR / _name)\n"
        "        print(\"이어 하기 입력 복사:\", _p, \"->\", WORK_DIR / _name)\n"
        "_c = torch.load(WORK_DIR / STAGE1_CKPT, map_location=\"cpu\", weights_only=False)\n"
        "print(f\"이어 할 체크포인트: {_c['step']}/{_c['n_steps']} 스텝, 마이크로 배치 {_c.get('batch_size')} x 누적 {_c.get('grad_accum')}\")\n"
        "del _c\n"))

if MODE.startswith("stage1"):
    cells.append(code_cell(
        "# 실행 사본 전용(v12-H6 K1): Stage 2는 하지 않습니다(lora_fold_subset = []). 입력에 Stage 1 가중치가 있으면 멈춥니다.\n"
        "assert CFG[\"lora_fold_subset\"] == [], CFG[\"lora_fold_subset\"]\n"
        "assert find_optional(STAGE1_FILE) is None, f\"입력에 {STAGE1_FILE}가 이미 있습니다.\"\n"
        "assert CFG[\"lora_pool_mode\"] == \"sample\" and CFG[\"lora_pool_per_label\"] == 2500, (CFG[\"lora_pool_mode\"], CFG[\"lora_pool_per_label\"])\n"
        "print(\"== H6 " + MODE.upper() + " START ==\", \"| 실행 폴더\", WORK_DIR.resolve(), \"| 파일\", STAGE1_FILE, STAGE1_CKPT, PROBE_FILE,\n"
        "      \"| stage1_budget_h\", CFG[\"stage1_budget_h\"], \"| stage1_ckpt_min\", CFG[\"stage1_ckpt_min\"], \"|\", elapsed(), flush=True)\n"))
    cells.append(code_cell(run_cell))
    cells.append(code_cell(
        "# 실행 사본 전용(v12-H6 K1): T7용 Stage 1 표본 지문 md5 저장과 끝 표시 줄\n"
        "import hashlib\n"
        "if pool is not None:\n"
        "    print(\"[T7용] Stage 1 표본을 같은 규칙으로 다시 뽑아 지문 md5를 저장합니다(아래 두 줄은 위 Stage 1 데이터 줄과 같아야 함).\")\n"
        "    _lp, _ = lora_stage1_pool()\n"
        "    np.savez(WORK_DIR / f\"ntl_lora_{CFG['lora_file_tag']}_stage1_rows.npz\",\n"
        "             md5=np.array([hashlib.md5(t.encode()).hexdigest() for t in _lp.text], dtype=\"U32\"), label=_lp.model.map(L2I).values)\n"
        "    del _lp\n"
        "_val = [json.loads(l) for l in open(WORK_DIR / STAGE1_VAL_FILE)] if (WORK_DIR / STAGE1_VAL_FILE).exists() else []\n"
        "print(\"Stage 1 검증 점(fold 0):\", [(d[\"step\"], round(d[\"val_loss\"], 4), round(d[\"val_ba\"], 4)) for d in _val])\n"
        "print(\"실행 폴더 파일:\", sorted((p.name, p.stat().st_size) for p in WORK_DIR.iterdir() if p.is_file()))\n"
        "if (WORK_DIR / STAGE1_FILE).exists():\n"
        "    print(\"== H6 STAGE1 DONE ==\", STAGE1_FILE, elapsed(), flush=True)\n"
        "elif (WORK_DIR / STAGE1_CKPT).exists():\n"
        "    print(\"STAGE1 미완료: 체크포인트만 남김.\", \"== H6 STAGE1 INCOMPLETE ==\", elapsed(), flush=True)\n"
        "else:\n"
        "    print(\"== H6 STAGE1 FAIL ==\", \"Stage 1 가중치도 체크포인트도 없음(탐침 멈춤 등)\", elapsed(), flush=True)\n"))
else:
    worker_src = "\n\n".join([PRELUDE.replace('os.environ["NTL_CFG"] = ', '_unused = ')] + pre + [run_cell])
    cells.append(code_cell(
        "# 실행 사본 전용(v12-H6 K2): Stage 2를 프로세스 두 개로 나눠 돌립니다(GPU0: fold 0, 1, 2 / GPU1: fold 3, 4, full).\n"
        "# 두 프로세스는 위 셀들과 LoRA 실행 셀을 그대로 이은 스크립트를 돌리고, NTL_CFG의 lora_fold_subset만 다릅니다.\n"
        "import subprocess, sys\n"
        f"_WORKER_SRC = {worker_src!r}\n"
        f"_SUBSETS = {json.dumps(SUBSETS)}\n"
        "assert find_optional(STAGE1_FILE) is not None, f\"입력에 {STAGE1_FILE}가 없습니다(K1 출력을 kernel_sources로 붙였는지 확인).\"\n"
        "assert find_optional(PROBE_FILE) is not None, \"입력에 probe.json이 없습니다(K1 탐침 결과).\"\n"
        "assert not any(find_optional(f) for f in FOLD_FILES + [FULL_FILE]), \"입력에 이 태그의 fold 가중치가 이미 있습니다.\"\n"
        "print(\"Stage 1 가중치(입력):\", find_optional(STAGE1_FILE), \"| 탐침 결과:\", json.load(open(find_optional(PROBE_FILE))).get(\"chosen\"))\n"
        "_tmp = Path(os.environ.get(\"NTL_H6_TMP\", \"/kaggle/tmp\"))\n"
        "_tmp.mkdir(parents=True, exist_ok=True)\n"
        "_script = _tmp / \"h6_stage2_worker.py\"\n"
        "_script.write_text(_WORKER_SRC)\n"
        "try:\n"
        "    _n_gpu = len([l for l in subprocess.run([\"nvidia-smi\", \"-L\"], capture_output=True, text=True).stdout.splitlines() if l.startswith(\"GPU \")])\n"
        "except FileNotFoundError:\n"
        "    _n_gpu = 0\n"
        "print(\"GPU 수(nvidia-smi):\", _n_gpu, \"|\", \"병렬\" if _n_gpu >= 2 else \"순차\", flush=True)\n"
        "\n"
        "\n"
        "def _launch(i):\n"
        "    env = dict(os.environ)\n"
        "    env[\"NTL_CFG\"] = json.dumps({**json.loads(os.environ[\"NTL_CFG\"]), \"lora_fold_subset\": _SUBSETS[i]})\n"
        "    env[\"CUDA_VISIBLE_DEVICES\"] = str(i if _n_gpu >= 2 else 0)\n"
        "    log = open(WORK_DIR / f\"h6_stage2_gpu{i}.log\", \"w\")\n"
        "    print(f\"프로세스 {i} 시작: fold {_SUBSETS[i]}, CUDA_VISIBLE_DEVICES={env['CUDA_VISIBLE_DEVICES']}, 로그 {WORK_DIR / f'h6_stage2_gpu{i}.log'} | {elapsed()}\", flush=True)\n"
        "    return subprocess.Popen([sys.executable, \"-u\", str(_script)], env=env, stdout=log, stderr=subprocess.STDOUT, cwd=os.getcwd())\n"
        "\n"
        "\n"
        "def _tail(i, n=3):\n"
        "    p = WORK_DIR / f\"h6_stage2_gpu{i}.log\"\n"
        "    return p.read_text(errors=\"replace\").splitlines()[-n:] if p.exists() else []\n"
        "\n"
        "\n"
        "def _wait(procs, every_s=600):\n"
        "    last = time.time()\n"
        "    while any(p.poll() is None for p in procs.values()):\n"
        "        time.sleep(10)\n"
        "        if time.time() - last > every_s:\n"
        "            last = time.time()\n"
        "            for i in procs:\n"
        "                print(f\"[프로세스 {i}] {_tail(i, 1)} | {elapsed()}\", flush=True)\n"
        "\n"
        "\n"
        "_rc = {}\n"
        "if _n_gpu >= 2:\n"
        "    _procs = {0: _launch(0)}\n"
        "    _t = time.time()  # 모델 읽기가 겹치지 않게: 첫 프로세스가 모델을 GPU에 올린 뒤(\"T2 백본 config\" 줄) 2분 더 기다림. 최대 15분\n"
        "    while time.time() - _t < 900 and _procs[0].poll() is None and not any(\"T2 백본 config\" in l for l in _tail(0, 200)):\n"
        "        time.sleep(10)\n"
        "    time.sleep(120)\n"
        "    _procs[1] = _launch(1)\n"
        "    _wait(_procs)\n"
        "    _rc = {i: p.returncode for i, p in _procs.items()}\n"
        "else:\n"
        "    for i in range(2):\n"
        "        _p = _launch(i)\n"
        "        _wait({i: _p})\n"
        "        _rc[i] = _p.returncode\n"
        "for i in range(2):\n"
        "    print(f\"\\n==== 프로세스 {i} 로그 (fold {_SUBSETS[i]}, 종료 코드 {_rc[i]}) ====\")\n"
        "    print((WORK_DIR / f\"h6_stage2_gpu{i}.log\").read_text(errors=\"replace\"))\n"
        "if any(v != 0 for v in _rc.values()):\n"
        "    print(\"== H6 STAGE2 FAIL ==\", \"프로세스 종료 코드\", _rc, elapsed(), flush=True)\n"
        "    raise RuntimeError(f\"Stage 2 프로세스 실패: {_rc}\")\n"))
    cells.append(code_cell(
        "# 실행 사본 전용(v12-H6 K2): fold별 OOF 조각과 전체 학습 모델의 테스트 로짓을 합칩니다.\n"
        "lora_oof, lora_test = merge_lora_pieces()\n"
        "_z = np.load(WORK_DIR / LORA_OOF_FILE)\n"
        "print(\"OOF 파일:\", WORK_DIR / LORA_OOF_FILE, {k: _z[k].shape for k in _z.files})\n"
        "print(\"저장된 가중치:\", sorted(p.name for p in WORK_DIR.glob(\"ntl_lora_\" + CFG[\"lora_file_tag\"] + \"_*.pt\")))\n"
        "_want = set(FOLD_FILES + [FULL_FILE])\n"
        "if _want <= {p.name for p in WORK_DIR.iterdir()} and _z[\"oof\"].shape == (len(train), K):\n"
        "    print(\"== H6 STAGE2 DONE ==\", elapsed(), flush=True)\n"
        "else:\n"
        "    print(\"== H6 STAGE2 FAIL ==\", \"빠진 가중치\", sorted(_want - {p.name for p in WORK_DIR.iterdir()}), elapsed(), flush=True)\n"))

nb["cells"] = cells
for c in cells:
    ast.parse("".join(c["source"]))
    c["outputs"], c["execution_count"] = [], None
if MODE == "stage2":
    ast.parse(worker_src)
Path(dst).parent.mkdir(parents=True, exist_ok=True)
json.dump(nb, open(dst, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print(dst, len(cells), "cells", MODE, "NTL_CFG", BASE)
