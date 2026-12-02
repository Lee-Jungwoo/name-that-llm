"""저장소 노트북(name_that_llm_v14_H8.ipynb) -> Colab용 실행 사본 out/v14/H8/run/emb.ipynb.
(analysis_v14/H4_modernbert/colab/make_deb_run.py를 복사해 실행 사본을 하나(emb)로 줄이고, 끝 표시 줄을 "== H8 EMB DONE =="으로 바꿨습니다.
H8 노트북은 이미 학습 셀이 꺼져 있으므로 n-gram 셀 자르기·DeBERTa 셀 GPU 줄 넣기는 하지 않습니다.)
drive.mount 셀과 그림 셀만 빼고, fold는 Kaggle 커널의 분할(analysis_v4/oof_v4.npz의 fold)을 그대로 씁니다(T1 줄을 찍음. 임베딩에는 fold를 쓰지 않음).
사용: make_deb_run.py all                                                  # out/v14/H8/run/emb.ipynb
      make_deb_run.py <repo nb> <out nb> '<NTL_CFG 추가 JSON>' [<work dir>]   (추가 JSON은 점검용 덮어쓰기 등)
      make_deb_run.py <repo nb> <out nb> '<추가 JSON>' - kaggle              (Kaggle 커널용: Colab을 못 쓸 때)"""
import ast, json, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
BASE = {"use_lora": False, "ngram_train_weights": [12.0]}
RUNS = {"emb": {}}  # 설계 3.2절: 기본값 그대로 (h8_batch 64, 조각 20,000행, 시간 멈춤 2.3시간)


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
            s = rep(s, 'print(f"일반 KFold BA        : {quick_cv(random_folds):.4f}")\n', '')  # 임베딩만 하므로 TF-IDF 점검 두 번은 뺌
        c["source"] = s.splitlines(keepends=True)
        cells.append(c)
    assert "== H8 EMB DONE ==" in "".join(cells[-1]["source"])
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
            make(ROOT / "name_that_llm_v14_H8.ipynb", ROOT / f"out/v14/H8/run/{name}.ipynb", extra)
    else:
        src, dst = sys.argv[1], sys.argv[2]
        extra = json.loads(sys.argv[3]) if len(sys.argv) > 3 else {}
        make(src, dst, extra, sys.argv[4] if len(sys.argv) > 4 and sys.argv[4] != "-" else None, len(sys.argv) > 5 and sys.argv[5] == "kaggle")
