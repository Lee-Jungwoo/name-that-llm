"""v14-H41 공용: 노트북 셀 코드를 그대로 exec해 test 경로(블렌드 → 게이트 → G2 → Sinkhorn)를 계산합니다.

- 노트북: name_that_llm_v14_H41.ipynb (셀 24·26·30·32·34는 v11과 글자 그대로인지 확인)
- OOF: v11 커널 출력 out/v11/final_kernel_out/oof_v10.npz (ng_logits, lora_logits, deb_logits, y, ids)
- cv_folds: v11 커널이 저장한 fold(ntl_lora_v9_oof.npz 키 fold; 로컬 sklearn 분할은 커널과 달라 쓰지 않음).
"""
import ast
import contextlib
import io
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import balanced_accuracy_score

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
NB = ROOT / "name_that_llm_v14_H41.ipynb"
NB11 = ROOT / "name_that_llm_v11.ipynb"
V11_OUT = ROOT / "out/v11/final_kernel_out"
OUT = ROOT / "out/v14/H41"
PATH_CELLS = (24, 26, 30, 32)
T0 = time.time()


def cells_of(path):
    nb = json.load(open(path, encoding="utf-8"))
    return ["".join(c["source"]) for c in nb["cells"]]


SRC, SRC11 = cells_of(NB), cells_of(NB11)
for i in (14, 24, 26, 30, 32, 34):
    assert SRC[i] == SRC11[i], f"셀 {i}가 v11과 다릅니다."
assert SRC[24].startswith("import itertools") and SRC[26].startswith("from scipy.special import")
assert SRC[30].startswith("def topic_clusters(") and SRC[32].startswith("def sinkhorn_balance(")
assert SRC[34].startswith("submission = pd.DataFrame(")


def cfg_of(src):
    node = next(n for n in ast.parse(src[8]).body if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") == "CFG")
    return eval(compile(ast.Expression(node.value), "<cfg>", "eval"))


CFG = cfg_of(SRC)
_lab = ast.parse(SRC[8])
LABELS = next(eval(compile(ast.Expression(n.value), "<l>", "eval")) for n in _lab.body
              if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") == "LABELS")
L2I = {n: i for i, n in enumerate(LABELS)}
K = len(LABELS)


def load_base():
    train = pd.read_csv(ROOT / "data/name-that-llm/train.csv")
    train["text"] = train["text"].astype(str)
    y = train.model.map(L2I).values
    z = np.load(V11_OUT / "oof_v10.npz")
    zl = np.load(V11_OUT / "ntl_lora_v9_oof.npz")
    assert (z["ids"] == train.id.astype(str).values).all() and (z["y"] == y).all()
    assert (zl["ids"] == train.id.astype(str).values).all()
    # 로컬 sklearn의 StratifiedGroupKFold 분할이 커널과 달라서, 커널이 저장한 fold(셀 14 cv_folds)를 그대로 씁니다.
    fold = zl["fold"].astype(int)
    all_idx = np.arange(len(train))
    cv_folds = [(all_idx[fold != k], all_idx[fold == k]) for k in range(CFG["n_folds"])]
    g = train.prompt_id.values
    assert all(len(set(g[a]) & set(g[b])) == 0 for a, b in cv_folds), "저장 fold가 프롬프트 단위가 아닙니다."
    return dict(train=train, y=y, cv_folds=cv_folds, fold=fold, oof_ng=z["ng_logits"], lora_oof=z["lora_logits"],
                deb_oof=z["deb_logits"], v11_lora_test=zl["test"], v11_test_ids=zl["test_ids"])


def run_path(base, test, ng_test, lora_test, deb_test, work, cells=PATH_CELLS, src=SRC, cfg=None):
    """노트북 셀 24·26·30·32(·34)를 exec. 돌려줌: (ns, stdout). ns['final_lp']가 경로 끝 로그 점수."""
    work = Path(work)
    work.mkdir(parents=True, exist_ok=True)
    ns = dict(np=np, pd=pd, TfidfVectorizer=TfidfVectorizer, AgglomerativeClustering=AgglomerativeClustering,
              balanced_accuracy_score=balanced_accuracy_score, K=K, LABELS=LABELS, L2I=L2I,
              CFG=dict(cfg or CFG), train=base["train"], test=test, y=base["y"], cv_folds=base["cv_folds"],
              holdout_idx=base["cv_folds"][0][1], oof_ng=base["oof_ng"], lora_oof=base["lora_oof"],
              deb_oof=base["deb_oof"], ng_test=ng_test, lora_test=lora_test, deb_test=deb_test, WORK_DIR=work,
              elapsed=lambda: f"{(time.time() - T0) / 60:.1f}분")
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        for i in cells:
            exec(compile(src[i], f"<cell {i}>", "exec"), ns)
    return ns, buf.getvalue()


def bas(y, p, labels=None):
    """있는 라벨의 recall 평균 (balanced accuracy)."""
    labs = np.unique(y) if labels is None else labels
    return float(np.mean([(p[y == k] == k).mean() for k in labs]))
