"""실험 12-H9 데이터 점검 D3 (판정에 안 씀): 목표 3쌍(+ fable-5·GLM 2쌍)의 이진 TF-IDF+LR train 전이 AUC와
같은 프롬프트 짝 정확도를 H4 풀(11/18, P0 뒤 230,950행) vs H9 풀(out/v12/H9/ntl_pool_v12h9.parquet)로 잽니다.

계산은 S5 analysis_v12/AUG_pairs/audit_v12_public_and_filters.py의 binary_transfer_one을 그대로 복사했습니다
(word 1-2gram + char_wb 2-5gram TF-IDF, LogisticRegression C=4 class_weight balanced, 풀로 학습 -> train 2,699행의 두 라벨로 AUC,
짝 정확도 = 같은 prompt_id에서 s(A) > s(B)인 비율).

사용: .venv/bin/python -I analysis_v12/H9_clean_pool_s1b/d3_transfer_h9.py
"""
import json, re, time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
PAIRS = [("gemini-3.7-flash", "gemini-3.8-flash", "목표"), ("glm-5.3", "glm-5.3-flash", "목표"), ("gpt-5.5", "kimi-k3", "목표"),
         ("claude-fable-5", "glm-5.3-flash", "부"), ("claude-fable-5", "glm-5.3", "부")]


def binary_transfer_one(train_df, model_a, model_b, df_tr):  # S5 audit_v12_public_and_filters.py 234~254줄 그대로
    t_sub = train_df[train_df["model"].isin([model_a, model_b])].reset_index(drop=True)
    y_te = (t_sub["model"] == model_a).astype(int).values
    d = df_tr[df_tr["model"].isin([model_a, model_b])].reset_index(drop=True)
    n_a = int((d["model"] == model_a).sum())
    n_b = int((d["model"] == model_b).sum())
    if n_a < 20 or n_b < 20:
        return {"n_a": n_a, "n_b": n_b, "train_auc": None, "train_pair_acc": None}
    vw = TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=200_000, sublinear_tf=True)
    vc = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=5, max_features=300_000, sublinear_tf=True)
    X_tr = sp.hstack([vw.fit_transform(d["text"]), vc.fit_transform(d["text"])], format="csr")
    X_te = sp.hstack([vw.transform(t_sub["text"]), vc.transform(t_sub["text"])], format="csr")
    y_tr = (d["model"] == model_a).astype(int).values
    clf = LogisticRegression(C=4.0, max_iter=3000, class_weight="balanced")
    clf.fit(X_tr, y_tr)
    s_te = clf.decision_function(X_te)
    auc = float(roc_auc_score(y_te, s_te))
    t_sub["_s"] = s_te
    piv = t_sub.pivot_table(index="prompt_id", columns="model", values="_s", aggfunc="first").dropna()
    p_acc = float(np.mean(piv[model_a] > piv[model_b]))
    return {"n_a": n_a, "n_b": n_b, "train_auc": round(auc, 4), "train_pair_acc": round(p_acc, 4)}


def main():
    t0 = time.time()
    print("=== 실험 12-H9 D3 전이 AUC (H4 풀 vs H9 풀) ===", flush=True)
    train = pd.read_csv(ROOT / "data/name-that-llm/train.csv")
    train["text"] = train["text"].astype(str)
    labs = set(train.model)
    norm = lambda s: re.sub(r"\W+", " ", s.lower()).strip()
    raw = pd.read_parquet(ROOT / "data/open-pool/ntl_open_pool.parquet", columns=["text", "model", "prompt_group"])
    raw = raw[raw.model.isin(labs)]
    raw = raw[~raw.text.astype(str).map(norm).isin(set(train.text.map(norm)))]
    tail = raw.prompt_group.fillna("").astype(str).str.split(":").str[-1]
    h4 = raw[~tail.isin(set(train.prompt_id.astype(str))).values][["text", "model"]].reset_index(drop=True)
    h9 = pd.read_parquet(ROOT / "out/v12/H9/ntl_pool_v12h9.parquet", columns=["text", "model"])
    print(f"H4 풀 {len(h4):,}행, H9 풀 {len(h9):,}행", flush=True)
    res = []
    print(f"\n| 쌍 | 역할 | H4 n(A/B) | H4 전이 AUC | H4 짝 정확도 | H9 n(A/B) | H9 전이 AUC | H9 짝 정확도 | Δ AUC | Δ 짝 |", flush=True)
    print("|---|---|---|:-:|:-:|---|:-:|:-:|:-:|:-:|", flush=True)
    for a, b, role in PAIRS:
        r4 = binary_transfer_one(train, a, b, h4)
        r9 = binary_transfer_one(train, a, b, h9)
        res.append({"pair": f"{a} · {b}", "role": role, "H4": r4, "H9": r9})
        print(f"| {a} · {b} | {role} | {r4['n_a']:,}/{r4['n_b']:,} | {r4['train_auc']:.4f} | {r4['train_pair_acc']:.4f} | "
              f"{r9['n_a']:,}/{r9['n_b']:,} | {r9['train_auc']:.4f} | {r9['train_pair_acc']:.4f} | "
              f"{r9['train_auc'] - r4['train_auc']:+.4f} | {r9['train_pair_acc'] - r4['train_pair_acc']:+.4f} |", flush=True)
    (ROOT / "out/v12/H9/d3_transfer.json").write_text(json.dumps(res, ensure_ascii=False, indent=1))
    print(f"\n저장: out/v12/H9/d3_transfer.json | {time.time() - t0:.0f}초", flush=True)
    print("== H9 D3 DONE ==", flush=True)


if __name__ == "__main__":
    main()
