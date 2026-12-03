"""저장소 노트북(name_that_llm_v14_H22.ipynb) -> Colab용 실행 사본 out/v14/H22/run/s42.ipynb(seed 42, P0 = 본 학습), s142.ipynb(seed 142, H22s).
(analysis_v14/H9_pair_expert/colab/make_deb_run.py를 복사해 실행 사본 이름·seed 설정과 끝 표시 줄("== H22 TRAIN DONE ==")만 바꿨습니다.)
drive.mount 셀과 그림 셀만 빼고, fold는 Kaggle 커널의 분할(analysis_v4/oof_v4.npz의 fold)을 그대로 씁니다(T1 줄을 찍음).
사용: make_deb_run.py all                                                  # out/v14/H22/run/s42.ipynb, s142.ipynb
      make_deb_run.py <repo nb> <out nb> '<NTL_CFG 추가 JSON>' [<work dir>]   (추가 JSON은 점검용 덮어쓰기 등)
      make_deb_run.py <repo nb> <out nb> '<추가 JSON>' - kaggle              (Kaggle 커널용: Colab을 못 쓸 때)"""
import ast, json, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
BASE = {"use_lora": False, "ngram_train_weights": [12.0]}
RUNS = {"s42": {"h22_seed": 42}, "s142": {"h22_seed": 142}}  # 설계 5.1·5.4절 (나머지는 노트북 기본값)


def rep(s, old, new, count=1):
    assert s.count(old) == count, (s.count(old), old[:60])
    return s.replace(old, new)


def make(src, dst, extra, WORK=None, KAGGLE=False):
    nb = json.load(open(src, encoding="utf-8"))
    cells = []
    for c in nb["cells"]:
        s = "".join(c["source"])
        if c["cell_type"] != "code":
            continue
        if "drive.mount" in s or s.startswith("plt.rcParams.update"):
            continue
        if s.startswith("# Colab 전용 준비"):
            s = rep(s, """NTL_CFG='{"use_lora": false, "ngram_train_weights": [12.0]}'""", "NTL_CFG=" + repr(json.dumps({**BASE, **extra})))
            if WORK:
                s = rep(s, 'NTL_WORK="/content/out",', f'NTL_WORK={WORK!r},')
                s = rep(s, 'os.makedirs("/content/out", exist_ok=True)', f'os.makedirs({WORK!r}, exist_ok=True)')
        elif s.startswith("cv_folds = list(") and KAGGLE:
            pass
        elif s.startswith("cv_folds = list("):
            s = rep(s, 'print(f"프롬프트 그룹 KFold BA: {quick_cv(cv_folds):.4f}")', '''# 실행 사본 전용: fold는 Kaggle 커널의 분할(oof_v4.npz의 fold)을 그대로 씁니다. scikit-learn 버전이 달라도 같은 분할이 됩니다.
_z = np.load(os.environ.get("NTL_FOLD_REF", "/content/run/oof_v4.npz"), allow_pickle=True)
assert (_z["y"] == y).all() and (_z["prompt_id"] == groups).all()
_f = np.zeros(len(train), dtype=int)
for _k, (_, _b) in enumerate(cv_folds):
    _f[_b] = _k
print("T1 StratifiedGroupKFold가 Kaggle 커널 분할과 같은가:", bool((_f == _z["fold"]).all()), "| scikit-learn", __import__("sklearn").__version__)
cv_folds = [(np.where(_z["fold"] != k)[0], np.where(_z["fold"] == k)[0]) for k in range(CFG["n_folds"])]''')
            s = rep(s, 'print(f"일반 KFold BA        : {quick_cv(random_folds):.4f}")\n', '')  # 학습과 무관한 TF-IDF 점검 두 번은 뺌
        c["source"] = s.splitlines(keepends=True)
        cells.append(c)
    assert "== H22 TRAIN DONE ==" in "".join(cells[-1]["source"])
    if KAGGLE:
        first = {"cell_type": "code", "metadata": {}, "source": (
            "# Kaggle 실행 사본 전용: Colab 준비 셀이 하던 설정 덮어쓰기를 여기서 합니다.\n"
            "import os\n"
            f"os.environ[\"NTL_CFG\"] = {json.dumps({**BASE, **extra})!r}\n"
            "os.environ[\"PYTORCH_CUDA_ALLOC_CONF\"] = \"expandable_segments:True\"\n").splitlines(keepends=True)}
        cells.insert(0, first)
    nb["cells"] = cells
    for c in cells:
        ast.parse("".join(c["source"]))
        c["outputs"], c["execution_count"] = [], None
    Path(dst).parent.mkdir(parents=True, exist_ok=True)
    json.dump(nb, open(dst, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(dst, len(cells), "cells", {**BASE, **extra}, "work", WORK, "kaggle" if KAGGLE else "colab")


if __name__ == "__main__":
    if sys.argv[1] == "all":
        for name, extra in RUNS.items():
            make(ROOT / "name_that_llm_v14_H22.ipynb", ROOT / f"out/v14/H22/run/{name}.ipynb", extra)
    else:
        src, dst = sys.argv[1], sys.argv[2]
        extra = json.loads(sys.argv[3]) if len(sys.argv) > 3 else {}
        make(src, dst, extra, sys.argv[4] if len(sys.argv) > 4 and sys.argv[4] != "-" else None, len(sys.argv) > 5 and sys.argv[5] == "kaggle")
