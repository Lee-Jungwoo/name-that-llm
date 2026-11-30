"""v12-H4: 학습 노트북(name_that_llm_v12_H4.ipynb) -> 'LoRA Stage 2만' 실행 사본. 시드 여러 개를 한 노트북에서 차례로 돌립니다.
analysis_v9/colab/make_lora_run.py를 복사해 고쳤습니다(원본은 그대로).

v9 도구와 같은 것: n-gram 학습과 LoRA 셀 뒤의 모든 셀은 뺍니다(블렌드·게이트는 서버에서 저장된 OOF로 계산).
v12-H4에서 바뀐 것:
- 시드마다 'LoRA 실행 셀'을 한 번씩 돌립니다. 그 앞에 시드 셀을 넣어 CFG의 lora_stage2_seed, lora_file_tag와
  파일 이름(FOLD_FILES, FULL_FILE, LORA_OOF_FILE)을 그 시드로 바꿉니다. CFG["seed"](42, fold 분할)는 바꾸지 않습니다.
  fold·full 가중치와 OOF npz는 학습이 끝나는 대로 실행 폴더에 저장되므로, 중간에 끊겨도 앞 시드의 결과는 남습니다.
- Stage 1은 하지 않습니다. 입력에 ntl_lora_v9_stage1.pt가 없거나, 새 태그의 fold 파일이 입력에 이미 있으면 멈춥니다.
- Colab: 준비 셀에서 Open Pool을 받지 않습니다. 실행 폴더는 시드마다 /content/out/s<seed> (빈 새 폴더).
  fold는 analysis_v4/oof_v4.npz의 fold(= Kaggle 커널 분할)를 씁니다(v9 도구와 같음).
- Kaggle: 실행 폴더는 /kaggle/working 하나입니다(태그가 달라 이름이 겹치지 않음. 받을 때 하위 폴더 문제를 피함).
  Kaggle에는 oof_v4.npz가 없으므로 그 fold(2,699자리 숫자)를 노트북에 넣어 같은지 출력하고 그 fold를 씁니다.

사용: make_lora_run.py <학습 nb> <실행 사본 nb> '<NTL_CFG 추가 JSON>' colab|kaggle <시드,시드,...>
예:   make_lora_run.py name_that_llm_v12_H4.ipynb out/v12/H4/run/v12h4_lora.ipynb '{}' kaggle 43,44
"""
import ast, json, sys
from pathlib import Path

import numpy as np

src, dst = sys.argv[1], sys.argv[2]
extra = json.loads(sys.argv[3]) if len(sys.argv) > 3 else {}
MODE = sys.argv[4] if len(sys.argv) > 4 else "colab"
SEEDS = [int(s) for s in (sys.argv[5] if len(sys.argv) > 5 else "43,44").split(",")]
assert MODE in ("colab", "kaggle"), MODE
KAGGLE = MODE == "kaggle"
ROOT = Path(__file__).resolve().parents[3]
nb = json.load(open(src, encoding="utf-8"))


def tag(seed):
    return f"v12h4_s{seed}"


BASE = {"batch_size": 4, "grad_accum": 2, "ngram_train_weights": [12.0], "use_deberta": False}
FIRST = {**BASE, "lora_stage2_seed": SEEDS[0], "lora_file_tag": tag(SEEDS[0]), **extra}  # 설계 3.2절 끝의 NTL_CFG


def rep(s, old, new, count=1):
    assert s.count(old) == count, (s.count(old), old[:60])
    return s.replace(old, new)


def code_cell(text):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": text.splitlines(keepends=True)}


cells, name_lines, run_cell = [], None, None
for c in nb["cells"]:
    s = "".join(c["source"])
    if c["cell_type"] != "code":
        continue
    if "drive.mount" in s or s.startswith("plt.rcParams.update"):
        continue
    if s.startswith("# Colab 전용 준비"):
        s = rep(s, """NTL_CFG='{"batch_size": 4, "grad_accum": 2, "ngram_train_weights": [12.0], "use_deberta": false}'""",
                "NTL_CFG=" + repr(json.dumps(FIRST)))
        # Open Pool은 받지 않음 (Stage 1을 하지 않음)
        a = s.index("    # Open Pool: 공개 데이터셋이라")
        b = s.index('    print(f"Open Pool: {os.path.getsize(pool_file) / 1e6:.0f}MB")\n')
        b += len('    print(f"Open Pool: {os.path.getsize(pool_file) / 1e6:.0f}MB")\n')
        s = s[:a] + '    print("v12-H4 실행 사본: Open Pool을 받지 않습니다(Stage 1을 하지 않고 v9 Stage 1 가중치를 씀).")\n' + s[b:]
        a = s.index('    if os.path.exists("/content/out/ntl_lora_v9_stage1_ckpt.pt"):')
        s = s[:a] + ('    import glob as _glob\n'
                     '    print("Stage 1 가중치(입력):", _glob.glob("/content/data/**/ntl_lora_v9_stage1.pt", recursive=True))\n')
    elif s.startswith("cv_folds = list(") and KAGGLE:
        z = np.load(ROOT / "analysis_v4/oof_v4.npz", allow_pickle=True)
        ref = "".join(map(str, z["fold"].astype(int)))
        assert len(ref) == 2699 and set(ref) == set("01234")
        s = rep(s, 'print(f"프롬프트 그룹 KFold BA: {quick_cv(cv_folds):.4f}")', f'''# 실행 사본 전용(v12-H4, Kaggle): fold는 Kaggle 커널의 분할(analysis_v4/oof_v4.npz의 fold, 아래 2,699자리)을 그대로 씁니다.
_ref = np.array(list("{ref}"), dtype=int)
assert len(_ref) == len(train)
_f = np.zeros(len(train), dtype=int)
for _k, (_, _b) in enumerate(cv_folds):
    _f[_b] = _k
print("StratifiedGroupKFold가 Kaggle 커널 분할과 같은가:", bool((_f == _ref).all()), "| scikit-learn", __import__("sklearn").__version__)
cv_folds = [(np.where(_ref != k)[0], np.where(_ref == k)[0]) for k in range(CFG["n_folds"])]
print(f"프롬프트 그룹 KFold BA: {{quick_cv(cv_folds):.4f}}")''')
    elif s.startswith("cv_folds = list("):
        s = rep(s, 'print(f"프롬프트 그룹 KFold BA: {quick_cv(cv_folds):.4f}")', '''# 실행 사본 전용: fold는 Kaggle 커널의 분할(oof_v4.npz의 fold)을 그대로 씁니다. scikit-learn 버전이 달라도 같은 분할이 됩니다.
_z = np.load(os.environ.get("NTL_FOLD_REF", "/content/run/oof_v4.npz"), allow_pickle=True)
assert (_z["y"] == y).all() and (_z["prompt_id"] == groups).all()
_f = np.zeros(len(train), dtype=int)
for _k, (_, _b) in enumerate(cv_folds):
    _f[_b] = _k
print("StratifiedGroupKFold가 Kaggle 커널 분할과 같은가:", bool((_f == _z["fold"]).all()), "| scikit-learn", __import__("sklearn").__version__)
cv_folds = [(np.where(_z["fold"] != k)[0], np.where(_z["fold"] == k)[0]) for k in range(CFG["n_folds"])]
print(f"프롬프트 그룹 KFold BA: {quick_cv(cv_folds):.4f}")''')
    elif s.startswith("FUNCTION_WORDS = set("):
        s = s.split("class MultiViewVectorizer")[0]  # sample_pool까지만 (n-gram 학습은 뺌)
        assert "def sample_pool" in s
    elif s.startswith("import torch"):
        name_lines = [l for l in s.splitlines() if l.startswith(("FOLD_FILES = ", "FULL_FILE = ", "LORA_OOF_FILE = "))]
        assert len(name_lines) == 3 and all("lora_file_tag" in l for l in name_lines), name_lines
    elif s.startswith("holdout_idx = cv_folds[0][1]"):
        s = rep(s, "print(f\"device={device}, base={base_dir}, LoRA 실행={run_lora}\")",
                "print(f\"device={device}, base={base_dir}, LoRA 실행={run_lora}\")\n"
                "if device.type == \"cuda\":\n"
                "    print(\"GPU:\", torch.cuda.get_device_name(0), \"| capability\", torch.cuda.get_device_capability(0), \"| torch\", torch.__version__,\n"
                "          \"| transformers\", __import__(\"transformers\").__version__, \"| 정밀도\", \"bf16\" if torch.cuda.get_device_capability(0)[0] >= 8 else \"fp16 + GradScaler\")")
        run_cell = s
        break
    c["source"] = s.splitlines(keepends=True)
    cells.append(c)
assert name_lines is not None and run_cell is not None

for i, seed in enumerate(SEEDS):
    work = (f'WORK_DIR = Path("/content/out/s{seed}")  # 시드마다 빈 새 실행 폴더\n'
            f'WORK_DIR.mkdir(parents=True, exist_ok=True)\n') if not KAGGLE else ""
    cells.append(code_cell(
        f"# 실행 사본 전용(v12-H4): Stage 2 시드 {seed}. CFG[\"seed\"](fold 분할)는 바꾸지 않습니다.\n"
        f"CFG.update(lora_stage2_seed={seed}, lora_file_tag={tag(seed)!r})\n"
        + "\n".join(name_lines) + "\n" + work +
        "assert CFG[\"seed\"] == 42, CFG[\"seed\"]\n"
        "assert find_optional(STAGE1_FILE) is not None, f\"입력에 {STAGE1_FILE}가 없습니다(Stage 1을 다시 학습하지 않음).\"\n"
        "assert not any(find_optional(f) for f in FOLD_FILES + [FULL_FILE]), \"입력에 이 태그의 가중치가 이미 있습니다.\"\n"
        "print(\"== SEED START ==\", CFG[\"lora_file_tag\"], \"| CFG seed\", CFG[\"seed\"], \"| lora_stage2_seed\", CFG[\"lora_stage2_seed\"],\n"
        "      \"| 실행 폴더\", WORK_DIR.resolve(), \"| 파일\", FOLD_FILES[0], FULL_FILE, LORA_OOF_FILE, \"|\", elapsed(), flush=True)\n"))
    done = (f'\n_z = np.load(WORK_DIR / LORA_OOF_FILE)\n'
            f'print("OOF 파일:", WORK_DIR / LORA_OOF_FILE, {{k: _z[k].shape for k in _z.files}})\n'
            f'print("저장된 가중치:", sorted(p.name for p in WORK_DIR.glob("ntl_lora_" + CFG["lora_file_tag"] + "_*.pt")))\n'
            f'print("== SEED DONE ==", CFG["lora_file_tag"], elapsed(), flush=True)\n')
    if i == len(SEEDS) - 1:
        done += 'print("== LORA RUN DONE ==", elapsed())\n'
    cells.append(code_cell(run_cell.rstrip("\n") + "\n" + done))
assert "".join(cells[-1]["source"]).rstrip().endswith('print("== LORA RUN DONE ==", elapsed())')
if KAGGLE:
    cells.insert(0, code_cell(
        "# Kaggle 실행 사본 전용: Colab 준비 셀이 하던 설정 덮어쓰기를 여기서 합니다(학습 설정을 Colab 실행과 같게).\n"
        "import os\n"
        f"os.environ[\"NTL_CFG\"] = {json.dumps(FIRST)!r}\n"
        "os.environ[\"PYTORCH_CUDA_ALLOC_CONF\"] = \"expandable_segments:True\"\n"))
nb["cells"] = cells
for c in cells:
    ast.parse("".join(c["source"]))
    c["outputs"], c["execution_count"] = [], None
Path(dst).parent.mkdir(parents=True, exist_ok=True)
json.dump(nb, open(dst, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print(dst, len(cells), "cells", MODE, "seeds", SEEDS, "NTL_CFG", FIRST)
