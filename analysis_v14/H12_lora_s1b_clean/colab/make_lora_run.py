"""v14-H12: 학습 노트북(name_that_llm_v14_H12.ipynb) -> 군 하나(H12 | C0 | H12r)의 Colab 'LoRA만' 실행 사본.
analysis_v12/H4_lora_seed_avg/colab/make_lora_run.py를 복사해 고쳤습니다(원본은 그대로).

v12-H4 도구와 같은 것: n-gram 학습과 LoRA 셀 뒤의 모든 셀은 뺍니다(블렌드·게이트는 서버에서 저장된 OOF로 계산).
  fold는 analysis_v4/oof_v4.npz의 fold(= Kaggle 커널 분할)를 씁니다(T1 줄 출력). Colab 준비 셀에서 Open Pool을 받지 않습니다.
v14-H12에서 바뀐 것:
- 군마다 실행 사본 하나. NTL_CFG에 lora_file_tag, lora_stage1b_file, lora_stage2_seed, lora_test를 넣습니다(design 4.1·4.2).
    H12  : v14h12,   H12_train.parquet, seed 42, lora_test "full"  (fold 5개 + full)
    C0   : v14h12c0, C0_train.parquet,  seed 42, lora_test "folds" (fold 5개만)
    H12r : v14h12r,  H12_train.parquet, seed 43, lora_test "folds" (H12 Stage 1b 가중치를 ntl_lora_v14h12r_stage1b.pt로 입력에 둠 -> Stage 1b 건너뜀)
- 실행 폴더(NTL_WORK) /content/out/<군>. 입력: /content/data (대회 파일, lora_v9/ntl_lora_v9_stage1.pt, stage1b/*.parquet, h12r/).
- 실행 셀을 try로 감싸 실패하면 "== H12 FAIL == <tag>", 이어 할 수 있는 멈춤(NTL_STOP_AT·시간 예산)이면 "== H12 STOP == <tag>"를 찍습니다.
  끝 표시는 학습 노트북의 "== H12 TRAIN DONE <tag> ==".
- full은 NTL_STOP_AT까지 남은 시간이 NTL_FULL_MIN_LEFT_MIN(기본 45)분 이상일 때만 합니다(design 4.4). 아니면 fold 평균 test로 OOF를 저장하고
  "full 건너뜀"을 찍습니다(다음 VM에서 같은 사본을 다시 돌리면 끝난 fold는 건너뛰고 full만 함).
- full 전에 OOF npz를 한 번 저장합니다(test = fold 평균). full이 끝나면 같은 파일을 full test로 다시 저장합니다.
- H12r는 입력에 ntl_lora_v14h12r_stage1b.pt가 없으면 멈춥니다(Stage 1b를 다시 학습하지 않음).
- 노트북 메타데이터 ntl_h12에 군·NTL_CFG를 적습니다(smoke_cpu.py가 읽음).

- kaggle 모드(2026-12-03 추가, S1 조건부 Kaggle 전환): v12-H4 make_lora_run.py의 kaggle 모드와 같게
    fold는 oof_v4.npz의 fold 2,699자리를 사본에 넣고(T1 줄), 맨 앞 셀에서 NTL_CFG·PYTORCH_CUDA_ALLOC_CONF를 넣습니다. 실행 폴더 /kaggle/working.
    NTL_STOP_AT = 커널 시작 + 11.3시간(Kaggle 12시간 한도 전에 체크포인트를 남기고 멈춤).
    이어 하기: 입력(/kaggle/input)에 이 군 태그의 stage1b_ckpt·fold·full .pt가 있으면 /kaggle/working으로 복사(체크포인트가 있으면 같은 폴더의 curve_stage1b.csv도).

사용: make_lora_run.py <학습 nb> <실행 사본 nb> <H12|C0|H12r> ['<NTL_CFG 추가 JSON>'] [colab|kaggle]
예:   make_lora_run.py name_that_llm_v14_H12.ipynb out/v14/H12/run/v14h12_H12.ipynb H12
      make_lora_run.py name_that_llm_v14_H12.ipynb analysis_v14/H12_lora_s1b_clean/kernel_H12/ntl-v14h12-h12.ipynb H12 '{}' kaggle
"""
import ast, json, sys
from pathlib import Path

import numpy as np

src, dst, GROUP = sys.argv[1], sys.argv[2], sys.argv[3]
extra = json.loads(sys.argv[4]) if len(sys.argv) > 4 else {}
MODE = sys.argv[5] if len(sys.argv) > 5 else "colab"
assert MODE in ("colab", "kaggle"), MODE
KAGGLE = MODE == "kaggle"
ROOT = Path(__file__).resolve().parents[3]
GROUPS = {
    "H12": dict(lora_file_tag="v14h12", lora_stage1b_file="H12_train.parquet", lora_stage2_seed=42, lora_test="full"),
    "C0": dict(lora_file_tag="v14h12c0", lora_stage1b_file="C0_train.parquet", lora_stage2_seed=42, lora_test="folds"),
    "H12r": dict(lora_file_tag="v14h12r", lora_stage1b_file="H12_train.parquet", lora_stage2_seed=43, lora_test="folds"),
}
assert GROUP in GROUPS, GROUP
BASE = {"batch_size": 4, "grad_accum": 2, "ngram_train_weights": [12.0], "use_deberta": False}
CFGX = {**BASE, **GROUPS[GROUP], **extra}
TAG = CFGX["lora_file_tag"]
nb = json.load(open(src, encoding="utf-8"))


def rep(s, old, new, count=1):
    assert s.count(old) == count, (s.count(old), old[:60])
    return s.replace(old, new)


def code_cell(text):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": text.splitlines(keepends=True)}


cells, run_cell = [], None
for c in nb["cells"]:
    s = "".join(c["source"])
    if c["cell_type"] != "code":
        continue
    if "drive.mount" in s or s.startswith("plt.rcParams.update"):
        continue
    if s.startswith("# Colab 전용 준비"):
        s = rep(s, """NTL_CFG='{"batch_size": 4, "grad_accum": 2, "ngram_train_weights": [12.0], "use_deberta": false}'""",
                "NTL_CFG=" + repr(json.dumps(CFGX)))
        s = rep(s, 'NTL_WORK="/content/out",', f'NTL_WORK="/content/out/{GROUP}",  # v14-H12: 군마다 실행 폴더')
        s = rep(s, '    os.makedirs("/content/out", exist_ok=True)\n', f'    os.makedirs("/content/out/{GROUP}", exist_ok=True)\n')
        a = s.index("    # Open Pool: 공개 데이터셋이라")
        b = s.index('    print(f"Open Pool: {os.path.getsize(pool_file) / 1e6:.0f}MB")\n')
        b += len('    print(f"Open Pool: {os.path.getsize(pool_file) / 1e6:.0f}MB")\n')
        s = s[:a] + '    print("v14-H12 실행 사본: Open Pool을 받지 않습니다(v9 Stage 1 가중치 + Stage 1b 표본을 씀).")\n' + s[b:]
        a = s.index('    if os.path.exists("/content/out/ntl_lora_v9_stage1_ckpt.pt"):')
        s = s[:a] + ('    import glob as _glob\n'
                     f'    print("v14-H12 군 {GROUP} | 입력:", sorted(_glob.glob("/content/data/**/*.p*", recursive=True)))\n'
                     f'    print("실행 폴더 /content/out/{GROUP}:", sorted(os.listdir("/content/out/{GROUP}")))\n')
    elif s.startswith("cv_folds = list(") and KAGGLE:
        z = np.load(ROOT / "analysis_v4/oof_v4.npz", allow_pickle=True)
        ref = "".join(map(str, z["fold"].astype(int)))
        assert len(ref) == 2699 and set(ref) == set("01234")
        s = rep(s, 'print(f"프롬프트 그룹 KFold BA: {quick_cv(cv_folds):.4f}")', f'''# 실행 사본 전용(v14-H12, Kaggle): fold는 Kaggle 커널의 분할(analysis_v4/oof_v4.npz의 fold, 아래 2,699자리)을 그대로 씁니다.
_ref = np.array(list("{ref}"), dtype=int)
assert len(_ref) == len(train)
_f = np.zeros(len(train), dtype=int)
for _k, (_, _b) in enumerate(cv_folds):
    _f[_b] = _k
print("T1 StratifiedGroupKFold가 Kaggle 커널 분할과 같은가:", bool((_f == _ref).all()), "| scikit-learn", __import__("sklearn").__version__)
cv_folds = [(np.where(_ref != k)[0], np.where(_ref == k)[0]) for k in range(CFG["n_folds"])]
print(f"프롬프트 그룹 KFold BA: {{quick_cv(cv_folds):.4f}}")''')
    elif s.startswith("cv_folds = list("):
        s = rep(s, 'print(f"프롬프트 그룹 KFold BA: {quick_cv(cv_folds):.4f}")', '''# 실행 사본 전용: fold는 Kaggle 커널의 분할(oof_v4.npz의 fold)을 그대로 씁니다. scikit-learn 버전이 달라도 같은 분할이 됩니다.
_z = np.load(os.environ.get("NTL_FOLD_REF", "/content/run/oof_v4.npz"), allow_pickle=True)
assert (_z["y"] == y).all() and (_z["prompt_id"] == groups).all()
_f = np.zeros(len(train), dtype=int)
for _k, (_, _b) in enumerate(cv_folds):
    _f[_b] = _k
print("T1 StratifiedGroupKFold가 Kaggle 커널 분할과 같은가:", bool((_f == _z["fold"]).all()), "| scikit-learn", __import__("sklearn").__version__)
cv_folds = [(np.where(_z["fold"] != k)[0], np.where(_z["fold"] == k)[0]) for k in range(CFG["n_folds"])]
print(f"프롬프트 그룹 KFold BA: {quick_cv(cv_folds):.4f}")''')
    elif s.startswith("FUNCTION_WORDS = set("):
        s = s.split("class MultiViewVectorizer")[0]  # sample_pool까지만 (n-gram 학습은 뺌)
        assert "def sample_pool" in s
    elif s.startswith("holdout_idx = cv_folds[0][1]"):
        s = rep(s, "print(f\"device={device}, base={base_dir}, LoRA 실행={run_lora}\")",
                "print(f\"device={device}, base={base_dir}, LoRA 실행={run_lora}\")\n"
                "if device.type == \"cuda\":\n"
                "    print(\"GPU:\", torch.cuda.get_device_name(0), \"| capability\", torch.cuda.get_device_capability(0), \"| torch\", torch.__version__,\n"
                "          \"| transformers\", __import__(\"transformers\").__version__, \"| 정밀도\", \"bf16\" if torch.cuda.get_device_capability(0)[0] >= 8 else \"fp16 + GradScaler\")\n"
                "print(\"== H12 START ==\", CFG[\"lora_file_tag\"], \"| stage1b\", CFG[\"lora_stage1b_file\"], \"| stage2 seed\", CFG[\"lora_stage2_seed\"],\n"
                "      \"| lora_test\", CFG[\"lora_test\"], \"| CFG seed\", CFG[\"seed\"], \"| 실행 폴더\", WORK_DIR.resolve(), \"|\", elapsed(), flush=True)\n"
                "assert CFG[\"seed\"] == 42 and CFG[\"lora_stage1b_file\"], CFG\n"
                + ("assert find_optional(STAGE1B_FILE) is not None, f\"H12r: 입력에 {STAGE1B_FILE}(H12 Stage 1b 가중치 사본)가 없습니다.\"\n"
                   if GROUP == "H12r" else ""))
        # full 전에 OOF를 저장(test = fold 평균), full은 NTL_STOP_AT까지 남은 시간이 충분할 때만
        save_block = '''    fold_of = np.zeros(len(train), dtype=int)
    for k, (_, b) in enumerate(cv_folds):
        fold_of[b] = k
    np.savez(WORK_DIR / LORA_OOF_FILE, oof=lora_oof, test=lora_test, y=y, fold=fold_of,
             ids=train.id.astype(str).values.astype("U"), test_ids=test.id.astype(str).values.astype("U"))
'''
        assert s.count(save_block) == 1
        s = rep(s, '''    if CFG["lora_test"] == "full":
        lora_test = full_test_logits(model, tok, device)
''', '''    # 실행 사본 전용(v14-H12): full 전에 OOF를 저장(test = fold 평균). full은 NTL_STOP_AT까지 남은 시간이 충분할 때만(design 4.4)
''' + save_block + '''    print("저장(full 전, test = fold 평균):", WORK_DIR / LORA_OOF_FILE, "|", elapsed(), flush=True)
    _left_min = (float(os.environ.get("NTL_STOP_AT", "inf")) - time.time()) / 60
    _need_min = float(os.environ.get("NTL_FULL_MIN_LEFT_MIN", "45"))
    _full_saved = find_optional(FULL_FILE) is not None or (WORK_DIR / FULL_FILE).exists()  # 받아 둔 full 가중치가 있으면 불러오기만 하므로 건너뛰지 않음
    if CFG["lora_test"] == "full" and _left_min < _need_min and not _full_saved:
        print(f"full 건너뜀: NTL_STOP_AT까지 {_left_min:.0f}분 < {_need_min:.0f}분. 다음 VM에서 같은 사본을 다시 돌리면 full만 합니다.", flush=True)
        CFG["lora_test"] = "folds"
    if CFG["lora_test"] == "full":
        lora_test = full_test_logits(model, tok, device)
''')
        s = rep(s, 'print("LoRA를 건너뜁니다. GPU와 Qwen3 입력을 확인하세요. n-gram만으로 제출 파일을 만듭니다.")',
                'raise RuntimeError("LoRA를 돌리지 못했습니다(GPU 또는 Qwen3 입력 없음).")  # 실행 사본 전용(v14-H12)')
        body = "".join("    " + l if l.strip() else l for l in s.splitlines(keepends=True))
        run_cell = (f"# 실행 사본 전용(v14-H12): 실패·멈춤 표시를 찍기 위해 실행 셀을 try로 감쌌습니다(내용은 학습 노트북 셀과 같음).\n"
                    f"try:\n{body}"
                    "except BaseException as _e:\n"
                    "    _m = f\"{type(_e).__name__}: {_e}\"\n"
                    "    print(\"== H12 STOP ==\" if \"이어 합니다\" in _m else \"== H12 FAIL ==\", CFG[\"lora_file_tag\"], \"|\", _m, flush=True)\n"
                    "    raise\n")
        cells.append(code_cell(run_cell))
        break
    c["source"] = s.splitlines(keepends=True)
    cells.append(c)
assert run_cell is not None
if KAGGLE:
    cells.insert(0, code_cell(
        "# Kaggle 실행 사본 전용(v14-H12): Colab 준비 셀이 하던 설정 덮어쓰기를 여기서 합니다(학습 설정을 Colab 실행과 같게).\n"
        "import glob, os, shutil, time\n"
        f"os.environ[\"NTL_CFG\"] = {json.dumps(CFGX)!r}\n"
        "os.environ[\"PYTORCH_CUDA_ALLOC_CONF\"] = \"expandable_segments:True\"\n"
        "os.environ.setdefault(\"NTL_STOP_AT\", str(int(time.time() + 11.3 * 3600)))  # Kaggle 12시간 한도 전에 체크포인트를 남기고 멈춤\n"
        "os.environ.setdefault(\"NTL_FULL_MIN_LEFT_MIN\", \"45\")\n"
        f"_tag = {TAG!r}\n"
        "# 이어 하기: 입력에 이 태그의 체크포인트·fold·full 가중치가 있으면 실행 폴더로 복사(Stage 1b 가중치는 노트북이 입력에서 바로 찾음)\n"
        "for _k in [\"stage1b_ckpt\"] + [f\"fold{_i}\" for _i in range(5)] + [\"full\"]:\n"
        "    for _p in sorted(glob.glob(f\"/kaggle/input/**/ntl_lora_{_tag}_{_k}.pt\", recursive=True))[:1]:\n"
        "        shutil.copyfile(_p, f\"/kaggle/working/{os.path.basename(_p)}\")\n"
        "        print(\"이어 하기: 입력에서 복사\", _p, flush=True)\n"
        "        if _k == \"stage1b_ckpt\" and os.path.exists(os.path.join(os.path.dirname(_p), \"curve_stage1b.csv\")):\n"
        "            shutil.copyfile(os.path.join(os.path.dirname(_p), \"curve_stage1b.csv\"), \"/kaggle/working/curve_stage1b.csv\")\n"
        f"print(\"v14-H12 Kaggle 군 {GROUP} | 태그\", _tag, \"| NTL_STOP_AT\", os.environ[\"NTL_STOP_AT\"], \"| 입력:\",\n"
        "      sorted(os.path.basename(p) for p in glob.glob(\"/kaggle/input/**/*.p*\", recursive=True)), flush=True)\n"))
nb["cells"] = cells
for c in cells:
    ast.parse("".join(c["source"]))
    c["outputs"], c["execution_count"] = [], None
nb.setdefault("metadata", {})["ntl_h12"] = {"group": GROUP, "ntl_cfg": CFGX, "work": "/kaggle/working" if KAGGLE else f"/content/out/{GROUP}", "mode": MODE}
Path(dst).parent.mkdir(parents=True, exist_ok=True)
json.dump(nb, open(dst, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print(dst, len(cells), "cells | 군", GROUP, "|", MODE, "| NTL_CFG", CFGX)
