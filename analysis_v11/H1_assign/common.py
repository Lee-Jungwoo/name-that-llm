"""실험 11-H1 공통 코드 (design.md 2·3장).

- v10 블렌드 + 회사 게이트 OOF 점수 G (analysis_hard_pairs/length_diag.py 앞부분과 같은 계산). 재현 확인: argmax BA 0.6387.
- v10 노트북 셀 30(topic_clusters, center_by_cluster)과 셀 32(sinkhorn_balance)의 함수를 노트북에서 그대로 읽어 씁니다.
- 할당 변형 함수(assign_by_cluster 등)는 노트북 새 셀과 같은 파일(assign_cell.py)에서 읽습니다.
"""
import ast
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.special import log_softmax, logsumexp
from sklearn.cluster import AgglomerativeClustering
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score as sk_bas

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
LABELS = ["gpt-5.5", "gpt-5.6-luna", "gpt-5.6-sol", "gpt-5.6-terra", "gpt-6-astra",
          "gemini-3.1-pro-preview", "gemini-3.6-flash", "gemini-3.7-flash", "gemini-3.8-flash",
          "claude-fable-5", "claude-opus-4-6", "claude-opus-4-8", "claude-opus-5", "claude-sonnet-5",
          "qwen3.8-max", "glm-5.3", "glm-5.3-flash", "kimi-k3"]
K = len(LABELS)
IX = {l: i for i, l in enumerate(LABELS)}
FAMILIES = {p: [i for i, l in enumerate(LABELS) if l.startswith(p)] for p in ("gpt", "gemini", "claude", "glm")}
GATE_ALPHA = dict(gpt=0.75, gemini=0.25, claude=0.5, glm=1.0)
FIXED = dict(lora=0.6, deb=0.2, ng=0.2)
GRID = (0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1, 1.5, 2, 3)

# v10 노트북 CFG(셀 8)의 후처리 값
CENTER_STRENGTH, CLUSTER_DISTANCE = 0.5, 0.9
SINKHORN = dict(rho=0.35, n_iter=10, damping=0.5)
SINKHORN_MIN_ROWS = 200

# 할당 상수 (design.md 3장, 고정)
ASSIGN_CFG = dict(use_assign=True, assign_variant="V1", assign_min_size=2, assign_v3_min_size=6,
                  assign_v3_max_size=18, assign_v3_max_dist=0.8, assign_soft_iters=50, assign_soft_mix=0.5)
VARIANTS = ("V1", "V2", "V3", "V4", "V5", "V6")


def bas(y_true, y_pred):
    """balanced accuracy (sklearn과 같은 값: y_true에 있는 클래스의 recall 평균). bootstrap용으로 빠르게."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    sup = np.bincount(y_true, minlength=K)
    hit = np.bincount(y_true[y_true == y_pred], minlength=K)
    m = sup > 0
    return float(np.mean(hit[m] / sup[m]))


# ---------------------------------------------------------------- 노트북 함수 그대로 읽기
def _exec_defs(src, names, ns):
    tree = ast.parse(src)
    keep = [n for n in tree.body if isinstance(n, (ast.Import, ast.ImportFrom))
            or (isinstance(n, ast.FunctionDef) and (names is None or n.name in names))
            or (isinstance(n, ast.Assign) and names is None
                and all(isinstance(t, ast.Name) and t.id.isupper() for t in n.targets))]
    exec(compile(ast.Module(body=keep, type_ignores=[]), "<cell>", "exec"), ns)


NS = dict(np=np, pd=pd, TfidfVectorizer=TfidfVectorizer, AgglomerativeClustering=AgglomerativeClustering, K=K)
_nb = json.load(open(ROOT / "name_that_llm_v10.ipynb", encoding="utf-8"))
_c30, _c32 = ("".join(_nb["cells"][i]["source"]) for i in (30, 32))
assert _c30.startswith("def topic_clusters(") and _c32.startswith("def sinkhorn_balance(")
_exec_defs(_c30, {"topic_clusters", "center_by_cluster"}, NS)
_exec_defs(_c32, {"sinkhorn_balance"}, NS)
ASSIGN_CELL_SRC = (HERE / "assign_cell.py").read_text(encoding="utf-8")
_exec_defs(ASSIGN_CELL_SRC, None, NS)
topic_clusters, center_by_cluster, sinkhorn_balance = NS["topic_clusters"], NS["center_by_cluster"], NS["sinkhorn_balance"]
assign_by_cluster, hungarian_capped, capped_sinkhorn = NS["assign_by_cluster"], NS["hungarian_capped"], NS["capped_sinkhorn"]


# ---------------------------------------------------------------- v10 블렌드 + 게이트 OOF
def _lsm(x, t):
    x = x / t
    return x - logsumexp(x, axis=1, keepdims=True)


def load_oof():
    """반환: G (게이트 뒤 점수, 노트북 test_lp와 같은 형태 = 정규화 안 된 블렌드), y, train(DataFrame, OOF 순서)."""
    v4 = np.load(ROOT / "analysis_v4/oof_v4.npz", allow_pickle=True)
    y, fold = v4["y"], v4["fold"]
    folds = [(np.where(fold != k)[0], np.where(fold == k)[0]) for k in range(5)]
    z = np.load(ROOT / "analysis_v10/oof_v10.npz", allow_pickle=True)
    assert (z["y"] == y).all()

    def best_t(s):
        return GRID[int(np.argmin([-_lsm(s, t)[np.arange(len(y)), y].mean() for t in GRID]))]

    L = {k: _lsm(z[f"{k}_logits"], best_t(z[f"{k}_logits"])) for k in ("ng", "lora", "deb")}
    out = sum(FIXED[k] * L[k] for k in FIXED)
    for name, cols in FAMILIES.items():
        feat = np.hstack([L[k][:, cols] for k in ("ng", "lora", "deb")])
        spec = np.zeros((len(y), len(cols)))
        for a, b in folds:
            r = a[np.isin(y[a], cols)]
            spec[b] = LogisticRegression(C=1.0, max_iter=3000).fit(
                feat[r], np.searchsorted(cols, y[r])).predict_log_proba(feat[b])
        sub = out[:, cols]
        mass = logsumexp(sub, axis=1, keepdims=True)
        new = log_softmax((1 - GATE_ALPHA[name]) * (sub - mass) + GATE_ALPHA[name] * spec, axis=1) + mass
        out[:, cols] = np.where(np.isin(out.argmax(1), cols)[:, None], new, sub)
    csv = next(p for p in (ROOT / "data/train.csv", ROOT / "data/name-that-llm/train.csv") if p.exists())
    train = pd.read_csv(csv).set_index("id").loc[z["ids"]].reset_index()
    assert (train.model.map(IX).values == y).all()
    return out, y, train


# ---------------------------------------------------------------- 기준과 변형
def base_lp(G, clusters):
    """BASE = v10 test 후처리: 묶음 크기 2~18 중심화 0.5 -> Sinkhorn(지문 200개 이상일 때)."""
    lp = center_by_cluster(G, clusters, CENTER_STRENGTH)
    if len(G) >= SINKHORN_MIN_ROWS:
        lp = sinkhorn_balance(lp, SINKHORN["rho"], SINKHORN["n_iter"], SINKHORN["damping"])
    return lp


def variant_pred(variant, B, G, clusters, texts):
    cfg = dict(ASSIGN_CFG, assign_variant=variant)
    return assign_by_cluster(B, G, clusters, texts, cfg)[0].argmax(1)


def s1_hungarian(S, groups):
    """S1 방식(참고): 행마다 log 정규화한 S로 묶음마다 scipy 직사각 Hungarian을 그대로, 18 초과 묶음의 남는 행은 S의 argmax.
    (18 초과 묶음에서 어느 행이 할당되는지는 행 정규화에 따라 달라집니다. S1 계산과 같게 정규화합니다.)"""
    S = S - logsumexp(S, axis=1, keepdims=True)
    pred = S.argmax(1).copy()
    for g in np.unique(groups):
        idx = np.where(groups == g)[0]
        r, c = linear_sum_assignment(-S[idx])
        pred[idx[r]] = c
    return pred


# ---------------------------------------------------------------- 빠른 군집 (시뮬레이션 전용)
def fast_clusters(texts, distance):
    """topic_clusters와 같은 분할을 빠르게: 희소 TF-IDF로 코사인 거리(float64)를 직접 계산해 precomputed 평균 연결.
    topic_clusters는 밀집 행렬을 scipy pdist(cosine)에 넘겨 2,699행에 약 90초가 걸립니다. 같은 분할인지는 sim.py가 확인합니다."""
    if len(texts) < 2:
        return np.zeros(len(texts), dtype=int)
    X = TfidfVectorizer(stop_words="english", sublinear_tf=True, dtype=np.float32).fit_transform(texts).astype(np.float64)
    nrm = np.sqrt(np.asarray(X.multiply(X).sum(1))).ravel()
    S = (X @ X.T).toarray() / np.outer(nrm, nrm)
    D = np.clip(1.0 - S, 0.0, 2.0)
    np.fill_diagonal(D, 0.0)
    D = (D + D.T) / 2
    return AgglomerativeClustering(n_clusters=None, metric="precomputed", linkage="average",
                                   distance_threshold=distance).fit_predict(D)


def same_partition(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return len(a) == len(b) and pd.crosstab(a, b).astype(bool).sum(1).max() == 1 and \
        pd.crosstab(a, b).astype(bool).sum(0).max() == 1
