"""실험 12-H7 공통 함수 (design.md 3장). h7_eval.py와 sim_h7.py가 함께 씁니다.

- 문체 통계량: analysis_v12/H3_gbdt_meta/h3_eval.py의 load_features_module, stylo_from_features, notebook_stylo_raw를
  옮겨 썼습니다(h3_eval.py는 import하면 인자 해석이 맨 위에서 돌므로 import하지 않습니다).
- 3-way 게이트: 회사 게이트(h1lib Blend.gate)와 같은 식. 세 라벨 TRIO = [claude-fable-5, glm-5.3, glm-5.3-flash].
  fold k마다 fold 밖 행 중 정답이 TRIO인 행으로 (문체 StandardScaler →) LogisticRegression(C, max_iter 3000) → fold k 행 spec.
- 적용: 노트북 apply_gate(lp, cols, spec_lp, alpha)와 같은 식(design 3.3). 회사 게이트 뒤 1순위가 TRIO인 행만.
"""
import ast
import importlib.util
import json
import re

import numpy as np
from scipy.special import log_softmax, logsumexp
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from h1lib import LABELS, ROOT

TRIO_NAMES = ["claude-fable-5", "glm-5.3", "glm-5.3-flash"]
TRIO = [LABELS.index(l) for l in TRIO_NAMES]
assert TRIO == [9, 15, 16]
OTHER = [i for i in range(len(LABELS)) if i not in TRIO]
ALPHA, C_FIX = 0.5, 1.0     # 설계 3.2·3.3 고정값
MODES = {"TRI_S": "로짓 9 + 문체 27", "TRI_L": "로짓 9", "STY": "문체 27"}


# ---------------------------------------------------------------- 문체 통계량 (h3_eval.py에서 옮김)
def load_features_module():
    spec = importlib.util.spec_from_file_location("intra_org_features", ROOT / "analysis_intra_org/features.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def stylo_from_features(texts, F):
    raw = np.array([[F.feats(t)[k] for k in F.FEATURES] for t in texts], dtype=np.float64)
    return np.log1p(np.clip(raw, 0, None)).astype(np.float32)


def notebook_stylo_raw():
    """name_that_llm_v11.ipynb 셀 16에서 stylo_feats·stylo_raw와 그 정규식·STYLO_FUNC 정의만 뽑아 exec."""
    nb = json.loads((ROOT / "name_that_llm_v11.ipynb").read_text(encoding="utf-8"))
    src = "".join(nb["cells"][16]["source"])
    tree = ast.parse(src)
    names = {"STYLO_FUNC", "SENT_RE", "WORD_RE", "CONTR_RE", "NOT_BUT_RE", "LY_RE"}
    keep = []
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in ("stylo_feats", "stylo_raw"):
            keep.append(node)
        elif isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id in names for t in node.targets):
            keep.append(node)
    got = {n.name if isinstance(n, ast.FunctionDef) else n.targets[0].id for n in keep}
    assert got == names | {"stylo_feats", "stylo_raw"}, f"셀 16에서 찾은 정의: {sorted(got)}"
    ns = dict(np=np, re=re)
    exec(compile(ast.Module(body=keep, type_ignores=[]), "v11_cell16", "exec"), ns)
    return ns["stylo_raw"]


def load_train_text(ids, y, pid):
    """data/train.csv(없으면 data/name-that-llm/train.csv)를 OOF ids 순서로 맞춘 DataFrame과 경로."""
    import pandas as pd
    csv = next(p for p in (ROOT / "data/train.csv", ROOT / "data/name-that-llm/train.csv") if p.exists())
    train = pd.read_csv(csv).set_index("id").loc[ids].reset_index()
    assert (train.model.map(LABELS.index).values == y).all() and (train.prompt_id.values == pid).all()
    return train, csv


# ---------------------------------------------------------------- 3-way 게이트 (설계 3.1~3.3)
def logit_feats(L):
    """분기 log 확률 9개: ng → lora → deb 순서로 TRIO 세 열 (회사 게이트 gate_features와 같은 방식, 원값)."""
    return np.hstack([L[k][:, TRIO] for k in ("ng", "lora", "deb")]).astype(np.float64)


def trio_spec(L, S, y, folds, pid, mode="TRI_S", C=C_FIX):
    """fold k마다 fold 밖 TRIO 정답 행으로 표준화(문체만)·LR 학습 → fold k 행 predict_log_proba.
    반환 dict: spec (N × 3), leak (fold별 학습 행·예측 행 prompt_id 교집합 수), n_train (fold별 학습 행 수),
    coef (fold별 LR coef_, 3 × 입력 수)."""
    lg = logit_feats(L)
    st = S.astype(np.float64)
    N = len(y)
    spec = np.zeros((N, 3))
    leak, n_train, coef = [], [], []
    for a, b in folds:
        rows = a[np.isin(y[a], TRIO)]
        if mode == "TRI_L":
            Xtr, Xte = lg[rows], lg[b]
        else:
            sc = StandardScaler().fit(st[rows])
            if mode == "TRI_S":
                Xtr, Xte = np.hstack([lg[rows], sc.transform(st[rows])]), np.hstack([lg[b], sc.transform(st[b])])
            elif mode == "STY":
                Xtr, Xte = sc.transform(st[rows]), sc.transform(st[b])
            else:
                raise ValueError(mode)
        m = LogisticRegression(C=C, max_iter=3000).fit(Xtr, np.searchsorted(TRIO, y[rows]))
        assert list(m.classes_) == [0, 1, 2]
        spec[b] = m.predict_log_proba(Xte)
        leak.append(len(set(pid[rows]) & set(pid[b])))
        n_train.append(len(rows))
        coef.append(m.coef_.copy())
    return dict(spec=spec, leak=leak, n_train=n_train, coef=coef)


def apply_trio(G, spec, alpha=ALPHA):
    """설계 3.3 (노트북 apply_gate와 같은 식): 회사 게이트 뒤 G에서 1순위가 TRIO인 행만, 세 라벨 질량은 그대로 두고
    세 라벨 안 분포를 spec 쪽으로 alpha만큼 옮김."""
    out = G.copy()
    sub = G[:, TRIO]
    mass = logsumexp(sub, axis=1, keepdims=True)
    new = log_softmax((1 - alpha) * (sub - mass) + alpha * spec, axis=1) + mass
    out[:, TRIO] = np.where(np.isin(G.argmax(1), TRIO)[:, None], new, sub)
    return out
