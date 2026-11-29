"""신규 공개 데이터셋 2종(c0nn1e, markbarney) 품질·중복·누수·n-gram 인식률 점검 스크립트.

대상 데이터셋(기존 파일 수정 없이 data/aug_pairs/ 아래 새 폴더에 다운로드):
1. c0nn1e/ntl-gemini-37-38-flash-matched-pairs (2026-11-29, CC BY-SA 4.0)
   -> data/aug_pairs/c0nn1e_gemini_37_38/generations.csv
2. markbarney/ntl-matched-passages-five-models-1k (2026-11-26, 편집물 CC BY 4.0)
   -> data/aug_pairs/markbarney_five_models_1k/passages.csv

출력:
- 표준 출력 (호출 시 out/aug_pairs/quality_check.log로 저장)
- out/aug_pairs/quality_check.json (모든 핵심 지표 JSON)

실행:
  .venv/bin/python -I -W ignore analysis_v11/AUG_pairs/check_public_aug.py | tee out/aug_pairs/quality_check.log
"""
from __future__ import annotations

import json
import os
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "analysis_corpus"))
import common  # noqa: E402

LABELS = common.LABELS
L2I = common.L2I
STYLO_NAMES = common.STYLO_NAMES

C0NN1E_CSV = ROOT / "data/aug_pairs/c0nn1e_gemini_37_38/generations.csv"
MARKBARNEY_CSV = ROOT / "data/aug_pairs/markbarney_five_models_1k/passages.csv"
TRAIN_CSV = ROOT / "data/name-that-llm/train.csv"
POOL18_PQ = ROOT / "data/open-pool/ntl_open_pool.parquet"
POOL25_PQ = ROOT / "out/pool_new_20261125/ntl_open_pool.parquet"
OUT_JSON = ROOT / "out/aug_pairs/quality_check.json"

HYPHEN_WORD_RE = re.compile(r"[A-Za-z]-[A-Za-z]")
END_PUNCT_RE = re.compile(r'[.!?]["”’\')\]]*\s*$')
FIRST_I_RE = re.compile(r"\b(I|I'm|I've|I'd|I'll|me|my)\b")
FIRST_WE_RE = re.compile(r"\b(we|our|us|ours|ourselves)\b", re.I)
DIGIT_RE = re.compile(r"\d")

FUNCTION_WORDS = set("""a an the and or but if while although because as so than that which who whom whose this these
those it its they them their he him his she her we us our you your i me my of in on at by for with from to into over
under about between through during not no nor is are was were be been being has have had do does did will would can
could may might must shall should very more most such only own same just also""".split())


def to_shape(s: str) -> str:
    return re.sub(r"[^\W\d_]+", lambda m: "X" if m[0].isupper() else "x", s)


def to_function(s: str) -> str:
    return " ".join(
        w.lower() if w.lower() in FUNCTION_WORDS or not w.isalnum() else "_"
        for w in re.findall(r"\w+|[^\w\s]", s)
    )


def word_8grams(text: str) -> set[str]:
    toks = re.findall(r"[a-z0-9]+", text.lower())
    if len(toks) < 8:
        return set()
    return {" ".join(toks[i:i + 8]) for i in range(len(toks) - 7)}


def rss_gb() -> float:
    try:
        for line in open("/proc/self/status"):
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) / 2**20
    except OSError:
        pass
    return 0.0


def build_4view_matrix(train_texts: list[str], extra_texts_dict: dict[str, list[str]]):
    """저장소 v5~v10 n-gram 분기와 동일한 4-view TF-IDF(char, word, shape, func)를 train에만 fit."""
    views = [
        ("char", None, dict(analyzer="char", ngram_range=(3, 5), max_features=250_000, lowercase=False, min_df=2, sublinear_tf=True), 1.0),
        ("word", None, dict(analyzer="word", token_pattern=r"\w+|[^\w\s]", ngram_range=(1, 2), max_features=150_000, lowercase=False, min_df=2, sublinear_tf=True), 0.7),
        ("shape", to_shape, dict(analyzer="char", ngram_range=(2, 6), max_features=60_000, lowercase=False, min_df=2, sublinear_tf=True), 0.5),
        ("func", to_function, dict(analyzer="word", token_pattern=r"\S+", ngram_range=(1, 3), max_features=50_000, lowercase=False, min_df=2, sublinear_tf=True), 0.5),
    ]
    tr_blocks = []
    ex_blocks = {k: [] for k in extra_texts_dict}
    for _, fn, kw, w in views:
        vec = TfidfVectorizer(**kw)
        tr_in = [fn(t) for t in train_texts] if fn else train_texts
        tr_blocks.append(vec.fit_transform(tr_in) * w)
        for k, texts in extra_texts_dict.items():
            ex_in = [fn(t) for t in texts] if fn else texts
            ex_blocks[k].append(vec.transform(ex_in) * w)
    X_tr = sp.hstack(tr_blocks, format="csr")
    X_ex = {k: sp.hstack(v, format="csr") for k, v in ex_blocks.items()}
    return X_tr, X_ex


def hygiene_stats(texts: pd.Series) -> dict:
    n = len(texts)
    s = texts.fillna("").astype(str)
    empty = int((s.str.strip() == "").sum())
    ws = s.str.split().str.len()
    out_range = int(((ws < 36) | (ws > 275)).sum())
    has_nl = int(s.str.contains(r"\n", regex=True).sum())
    has_blank = int(s.str.contains(r"\n\s*\n", regex=True).sum())
    refusal = int(s.map(lambda x: bool(common.REFUSAL_RE.search(x))).sum())
    markdown = int(s.map(lambda x: bool(common.MARKDOWN_RE.search(x))).sum())
    bad_end = int((~s.map(lambda x: bool(END_PUNCT_RE.search(x)))).sum())
    return dict(
        n=n, empty=empty, out_range_36_275=out_range,
        has_newline=has_nl, has_blank_line=has_blank,
        refusal=refusal, markdown=markdown, bad_end_punct=bad_end,
    )


def marker_summary(texts: pd.Series) -> dict:
    s = texts.fillna("").astype(str).tolist()
    n = len(s)
    if n == 0:
        return {}
    ws = np.array([len(t.split()) for t in s], dtype=float)
    F = np.array([common.stylo_feats(t) for t in s], dtype=float)
    df_f = pd.DataFrame(F, columns=STYLO_NAMES)
    return {
        "n": n,
        "ws_mean": round(float(ws.mean()), 2),
        "ws_median": round(float(np.median(ws)), 1),
        "ws_p25": round(float(np.percentile(ws, 25)), 1),
        "ws_p75": round(float(np.percentile(ws, 75)), 1),
        "ws_min": int(ws.min()),
        "ws_max": int(ws.max()),
        "sent_len_mean": round(float(df_f["sent_len_mean"].mean()), 2),
        "word_len_mean": round(float(df_f["word_len_mean"].mean()), 3),
        "long_word_ratio": round(float(df_f["long_word_ratio"].mean()), 4),
        "comma_per100": round(float(df_f["comma"].mean()), 2),
        "func_ratio": round(float(df_f["func_ratio"].mean()), 4),
        "df_em_dash": round(float(np.mean(["—" in t for t in s])), 4),
        "df_spaced_em_dash": round(float(np.mean([" — " in t for t in s])), 4),
        "df_en_dash": round(float(np.mean(["–" in t for t in s])), 4),
        "df_hyphen_word": round(float(np.mean([bool(HYPHEN_WORD_RE.search(t)) for t in s])), 4),
        "df_straight_apos": round(float(np.mean(["'" in t for t in s])), 4),
        "df_curly_apos": round(float(np.mean(["’" in t for t in s])), 4),
        "df_curly_dq": round(float(np.mean([("“" in t or "”" in t) for t in s])), 4),
        "df_straight_dq": round(float(np.mean(['"' in t for t in s])), 4),
        "df_colon": round(float(np.mean([":" in t for t in s])), 4),
        "df_semicolon": round(float(np.mean([";" in t for t in s])), 4),
        "df_paren": round(float(np.mean(["(" in t for t in s])), 4),
        "df_first_I": round(float(np.mean([bool(FIRST_I_RE.search(t)) for t in s])), 4),
        "df_first_we": round(float(np.mean([bool(FIRST_WE_RE.search(t)) for t in s])), 4),
        "df_digit": round(float(np.mean([bool(DIGIT_RE.search(t)) for t in s])), 4),
        "df_end_punct": round(float(np.mean([bool(END_PUNCT_RE.search(t)) for t in s])), 4),
    }


def stylo_drift_auc(train_texts: list[str], new_texts: list[str]) -> float:
    rng = np.random.default_rng(0)
    if len(new_texts) > 2000:
        idx = rng.choice(len(new_texts), 2000, replace=False)
        new_sub = [new_texts[i] for i in idx]
    else:
        new_sub = new_texts
    F_tr = np.array([common.stylo_feats(t) for t in train_texts], dtype=float)
    F_nw = np.array([common.stylo_feats(t) for t in new_sub], dtype=float)
    X = np.vstack([F_tr, F_nw])
    y = np.r_[np.zeros(len(F_tr)), np.ones(len(F_nw))]
    clf = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000, class_weight="balanced"))
    p = cross_val_predict(clf, X, y, cv=StratifiedKFold(5, shuffle=True, random_state=0), method="predict_proba")[:, 1]
    return round(float(roc_auc_score(y, p)), 4)


def pair_stats(df: pd.DataFrame, model_a: str, model_b: str, pid_col: str, scores: np.ndarray | None = None) -> dict:
    """같은 프롬프트 짝(model_a vs model_b) 길이·문체 dz·쌍 AUC·짝 정확도 계산."""
    sub = df[df["model"].isin([model_a, model_b])].copy()
    sub["_row"] = np.arange(len(sub)) if scores is None else sub.index
    # pivot first row per (pid, model)
    piv_idx = sub.pivot_table(index=pid_col, columns="model", values="_row", aggfunc="first").dropna()
    if len(piv_idx) == 0:
        return {"n_pairs": 0}
    ia = piv_idx[model_a].astype(int).values
    ib = piv_idx[model_b].astype(int).values
    ta = df.loc[ia, "text"].tolist()
    tb = df.loc[ib, "text"].tolist()
    Fa = np.array([common.stylo_feats(t) for t in ta], dtype=float)
    Fb = np.array([common.stylo_feats(t) for t in tb], dtype=float)
    wa = np.array([len(t.split()) for t in ta], dtype=float)
    wb = np.array([len(t.split()) for t in tb], dtype=float)

    def dz(a, b):
        d = a - b
        sd = float(d.std(ddof=1)) if len(d) > 1 else 0.0
        return round(float(d.mean() / sd), 4) if sd > 1e-12 else 0.0

    out = {
        "n_pairs": int(len(piv_idx)),
        "ws_a_mean": round(float(wa.mean()), 2),
        "ws_b_mean": round(float(wb.mean()), 2),
        "ws_dz": dz(wa, wb),
        "a_longer_rate": round(float(np.mean(wa > wb)), 4),
        "ratio_b_over_a_median": round(float(np.median(wb / np.maximum(wa, 1.0))), 4),
        "sent_len_dz": dz(Fa[:, 2], Fb[:, 2]),
        "word_len_dz": dz(Fa[:, 4], Fb[:, 4]),
        "long_word_dz": dz(Fa[:, 5], Fb[:, 5]),
        "em_dash_dz": dz(Fa[:, 8], Fb[:, 8]),
        "hyphen_a_df": round(float(np.mean([bool(HYPHEN_WORD_RE.search(t)) for t in ta])), 4),
        "hyphen_b_df": round(float(np.mean([bool(HYPHEN_WORD_RE.search(t)) for t in tb])), 4),
    }
    if scores is not None:
        sa = scores[ia, L2I[model_a]] - scores[ia, L2I[model_b]]
        sb = scores[ib, L2I[model_a]] - scores[ib, L2I[model_b]]
        y_bin = np.r_[np.ones(len(sa)), np.zeros(len(sb))]
        s_bin = np.r_[sa, sb]
        out["pair_auc_train_svc"] = round(float(roc_auc_score(y_bin, s_bin)), 4)
        out["pair_acc_train_svc"] = round(float(np.mean(sa > sb)), 4)
    return out


def binary_transfer_test(train_df: pd.DataFrame, model_a: str, model_b: str, datasets: dict[str, pd.DataFrame]) -> dict:
    """각 외부 학습 데이터(단독 또는 결합)로 이진 TF-IDF+LR(08_hard_pairs.md 5.4절 방식)을 학습해 train.csv 전이 AUC 측정."""
    t_sub = train_df[train_df["model"].isin([model_a, model_b])].reset_index(drop=True)
    y_te = (t_sub["model"] == model_a).astype(int).values
    res = {}
    for name, df_tr in datasets.items():
        d = df_tr[df_tr["model"].isin([model_a, model_b])].reset_index(drop=True)
        n_a = int((d["model"] == model_a).sum())
        n_b = int((d["model"] == model_b).sum())
        if n_a < 20 or n_b < 20:
            res[name] = {"n_a": n_a, "n_b": n_b, "train_auc": None}
            continue
        vw = TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=200_000, sublinear_tf=True)
        vc = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=5, max_features=300_000, sublinear_tf=True)
        X_tr = sp.hstack([vw.fit_transform(d["text"]), vc.fit_transform(d["text"])], format="csr")
        X_te = sp.hstack([vw.transform(t_sub["text"]), vc.transform(t_sub["text"])], format="csr")
        y_tr = (d["model"] == model_a).astype(int).values
        clf = LogisticRegression(C=4.0, max_iter=3000, class_weight="balanced")
        clf.fit(X_tr, y_tr)
        s_te = clf.decision_function(X_te)
        auc = float(roc_auc_score(y_te, s_te))
        # same-prompt pair accuracy on train
        t_sub["_s"] = s_te
        piv = t_sub.pivot_table(index="prompt_id", columns="model", values="_s", aggfunc="first").dropna()
        p_acc = float(np.mean(piv[model_a] > piv[model_b]))
        res[name] = {"n_a": n_a, "n_b": n_b, "train_auc": round(auc, 4), "train_pair_acc": round(p_acc, 4)}
    return res


def main():
    t0 = time.time()
    print("=== S5 신규 공개 데이터셋 품질·중복·누수 점검 ===", flush=True)
    results = {}

    # 1. 로드
    train = pd.read_csv(TRAIN_CSV)
    train["text"] = train["text"].astype(str)
    train["norm"] = train["text"].map(common.norm)

    c0 = pd.read_csv(C0NN1E_CSV)
    c0["text"] = c0["text"].fillna("").astype(str)
    c0["norm"] = c0["text"].map(common.norm)

    mb = pd.read_csv(MARKBARNEY_CSV)
    mb["text"] = mb["text"].fillna("").astype(str)
    mb["norm"] = mb["text"].map(common.norm)

    pool18 = pd.read_parquet(POOL18_PQ, columns=["id", "text", "model", "prompt_canon", "match_weight", "flag_kb_proxy_after_ruling"])
    pool18["text"] = pool18["text"].fillna("").astype(str)
    pool18["norm"] = pool18["text"].map(common.norm)

    pool25 = pd.read_parquet(POOL25_PQ, columns=["id", "text", "model", "prompt_canon", "match_weight", "flag_kb_proxy_after_ruling", "source_dataset"])
    pool25["text"] = pool25["text"].fillna("").astype(str)
    pool25["norm"] = pool25["text"].map(common.norm)

    print(f"로드 완료 ({time.time()-t0:.1f}s, RSS={rss_gb():.2f}GB): "
          f"train={len(train):,}, c0nn1e={len(c0):,}, markbarney={len(mb):,}, "
          f"pool18={len(pool18):,}, pool25={len(pool25):,}", flush=True)

    # 2. 기본 구성 및 형식(hygiene) 점검
    print("\n--- 1) 기본 구성 및 형식 점검 ---")
    hygiene = {
        "train": hygiene_stats(train["text"]),
        "c0nn1e_all": hygiene_stats(c0["text"]),
        "c0nn1e_clean_pair": hygiene_stats(c0[c0["clean_pair"] == True]["text"]),
        "markbarney_all": hygiene_stats(mb["text"]),
    }
    for k, v in hygiene.items():
        print(f"  {k:20s}: {v}")
    results["hygiene"] = hygiene

    # served_model 일치 점검
    c0_mismatch = int((c0["model"] != c0["model_version"]).sum())
    mb_mismatch = int((mb["requested_model"] != mb["served_model"]).sum())
    print(f"  served_model 불일치: c0nn1e={c0_mismatch}, markbarney={mb_mismatch}")
    results["served_model_mismatch"] = {"c0nn1e": c0_mismatch, "markbarney": mb_mismatch}

    # 3. 중복 및 누수 점검
    print("\n--- 2) 정확 중복 및 거의 중복(near-duplicate)·누수 점검 ---")
    tr_norms = set(train["norm"])
    p18_norms = set(pool18["norm"])
    p25_norms = set(pool25["norm"])
    c0_norms = set(c0["norm"])
    mb_norms = set(mb["norm"])

    # word 8-gram 인덱스 (train 전체 + pool25의 대상 6라벨)
    target6 = ["gemini-3.7-flash", "gemini-3.8-flash", "glm-5.3", "glm-5.3-flash", "kimi-k3", "qwen3.8-max"]
    tr_8g_to_rows = defaultdict(set)
    for idx, txt in enumerate(train["text"]):
        for g in word_8grams(txt):
            tr_8g_to_rows[g].add(idx)

    p25_t6 = pool25[pool25["model"].isin(target6)].reset_index(drop=True)
    p25_8g_to_rows = defaultdict(set)
    for idx, txt in enumerate(p25_t6["text"]):
        for g in word_8grams(txt):
            p25_8g_to_rows[g].add(idx)

    def eightgram_overlap(texts: list[str], index_map: dict) -> dict:
        ge1 = ge2 = ge5 = 0
        max_shared = 0
        for txt in texts:
            cnt = Counter()
            for g in word_8grams(txt):
                if g in index_map:
                    for r in index_map[g]:
                        cnt[r] += 1
            m = max(cnt.values()) if cnt else 0
            if m >= 1:
                ge1 += 1
            if m >= 2:
                ge2 += 1
            if m >= 5:
                ge5 += 1
            if m > max_shared:
                max_shared = m
        return {"ge1_8gram": ge1, "ge2_8gram": ge2, "ge5_8gram": ge5, "max_shared_8gram": max_shared}

    # h3_pool.py / leak_check.py와 동일한 내용어 TF-IDF 누수 공간
    vec_lk = TfidfVectorizer(lowercase=True, stop_words="english", token_pattern=r"[a-z]{3,}", sublinear_tf=True, min_df=2, dtype=np.float32)
    p18_clean = pool18[(pool18["model"].isin(LABELS)) & (~pool18["norm"].isin(tr_norms))]
    vec_lk.fit(pd.concat([train["text"], p18_clean["text"]]))
    Xt_lk = vec_lk.transform(train["text"])
    pids = np.array(sorted(train["prompt_id"].unique()))
    pidx = np.searchsorted(pids, train["prompt_id"].values)
    sums = np.zeros((len(pids), Xt_lk.shape[1]), dtype=np.float32)
    for i in range(0, Xt_lk.shape[0], 300):
        np.add.at(sums, pidx[i:i + 300], Xt_lk[i:i + 300].toarray())
    unit = lambda a: a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-9)
    C_tr = unit(sums)
    own = []
    for i in range(0, Xt_lk.shape[0], 300):
        Xd = Xt_lk[i:i + 300].toarray()
        own.append(np.einsum("ij,ij->i", Xd, unit(sums[pidx[i:i + 300]] - Xd)))
    own = np.concatenate(own)
    tau1 = float(np.percentile(own, 1))
    tau5 = float(np.percentile(own, 5))
    print(f"  내용어 TF-IDF 누수 임계값(train + pool18 어휘): tau1={tau1:.4f}, tau5={tau5:.4f}", flush=True)

    # Open Pool v17 prompt_canon & (prompt_canon, model) 집합
    p25_prompts = set(pool25["prompt_canon"].dropna().astype(str)) - {""}
    p25_cells = set(zip(pool25["prompt_canon"].astype(str), pool25["model"].astype(str)))

    dedup_res = {"tau1": round(tau1, 4), "tau5": round(tau5, 4)}
    for name, df in [("c0nn1e", c0), ("markbarney", mb)]:
        X_lk = vec_lk.transform(df["text"])
        # train prompt centroid similarity
        sim_pc = np.asarray(X_lk @ C_tr.T, dtype=np.float32).max(axis=1)
        # train individual passage cosine similarity (chunked)
        sim_tr = np.zeros(len(df), dtype=np.float32)
        for i in range(0, len(df), 1000):
            s_blk = (X_lk[i:i + 1000] @ Xt_lk.T).toarray()
            sim_tr[i:i + 1000] = s_blk.max(axis=1)

        in_tr_exact = int(df["norm"].isin(tr_norms).sum())
        in_p18_exact = int(df["norm"].isin(p18_norms).sum())
        in_p25_exact = int(df["norm"].isin(p25_norms).sum())
        internal_dup = int(len(df) - df["norm"].nunique())
        other_norms = mb_norms if name == "c0nn1e" else c0_norms
        cross_dup = int(df["norm"].isin(other_norms).sum())

        ov_tr = eightgram_overlap(df["text"].tolist(), tr_8g_to_rows)
        ov_p25 = eightgram_overlap(df["text"].tolist(), p25_8g_to_rows)

        # prompt & cell overlap with pool25
        u_prompts = set(df["prompt_id"].dropna().astype(str))
        p_in_p25 = len(u_prompts & p25_prompts)
        cells = list(zip(df["prompt_id"].astype(str), df["model"].astype(str)))
        cell_already_in_p25 = sum(1 for c in cells if c in p25_cells)

        # per-label cell overlap
        cell_by_lab = {}
        for lab, g in df.groupby("model"):
            c_list = list(zip(g["prompt_id"].astype(str), g["model"].astype(str)))
            cell_by_lab[lab] = {
                "rows": len(g),
                "cell_in_pool25": sum(1 for c in c_list if c in p25_cells),
                "cell_new_vs_pool25": sum(1 for c in c_list if c not in p25_cells),
            }

        info = {
            "rows": len(df),
            "unique_prompts": len(u_prompts),
            "prompts_in_pool25": p_in_p25,
            "prompts_new_vs_pool25": len(u_prompts) - p_in_p25,
            "cells_already_in_pool25": cell_already_in_p25,
            "cells_new_vs_pool25": len(df) - cell_already_in_p25,
            "cell_by_label": cell_by_lab,
            "exact_dup_train": in_tr_exact,
            "exact_dup_pool18": in_p18_exact,
            "exact_dup_pool25": in_p25_exact,
            "internal_exact_dup": internal_dup,
            "cross_exact_dup_between_new": cross_dup,
            "train_8gram": ov_tr,
            "pool25_target6_8gram": ov_p25,
            "max_sim_train_prompt_max": round(float(sim_pc.max()), 4),
            "max_sim_train_prompt_p99": round(float(np.percentile(sim_pc, 99)), 4),
            "sim_train_prompt_ge_tau1": int((sim_pc >= tau1).sum()),
            "sim_train_prompt_ge_tau5": int((sim_pc >= tau5).sum()),
            "max_cos_train_passage_max": round(float(sim_tr.max()), 4),
            "cos_train_passage_ge_030": int((sim_tr >= 0.30).sum()),
            "cos_train_passage_ge_050": int((sim_tr >= 0.50).sum()),
        }
        dedup_res[name] = info
        print(f"  [{name}] rows={len(df):,}, prompts={len(u_prompts):,} (in_p25={p_in_p25:,}), "
              f"cells_new_vs_p25={len(df)-cell_already_in_p25:,}/{len(df):,}")
        print(f"    exact dup: train={in_tr_exact}, pool18={in_p18_exact}, pool25={in_p25_exact}, "
              f"internal={internal_dup}, cross={cross_dup}")
        print(f"    8-gram vs train: {ov_tr} | vs pool25(6 labels): {ov_p25}")
        print(f"    content-word sim vs train prompts: max={sim_pc.max():.4f}, p99={np.percentile(sim_pc,99):.4f}, "
              f">=tau1({tau1:.3f})={int((sim_pc>=tau1).sum())}, >=tau5({tau5:.3f})={int((sim_pc>=tau5).sum())}")
        print(f"    content-word cos vs train passages: max={sim_tr.max():.4f}, >=0.30={int((sim_tr>=0.30).sum())}, >=0.50={int((sim_tr>=0.50).sum())}")

    # Open Pool v17 기준 같은 누수 지표(비교용: target 6개 라벨)
    p25_t6_sample = p25_t6[~p25_t6["norm"].isin(tr_norms)].reset_index(drop=True)
    X_p25_lk = vec_lk.transform(p25_t6_sample["text"])
    sim_p25_pc = np.asarray(X_p25_lk @ C_tr.T, dtype=np.float32).max(axis=1)
    dedup_res["pool25_target6_ref"] = {
        "rows": len(p25_t6_sample),
        "sim_train_prompt_ge_tau1": int((sim_p25_pc >= tau1).sum()),
        "sim_train_prompt_ge_tau1_rate": round(float((sim_p25_pc >= tau1).mean()), 4),
        "sim_train_prompt_ge_tau5": int((sim_p25_pc >= tau5).sum()),
        "sim_train_prompt_ge_tau5_rate": round(float((sim_p25_pc >= tau5).mean()), 4),
    }
    print(f"  [비교: pool25 target6] >=tau1 비율={(sim_p25_pc>=tau1).mean():.4f}, >=tau5 비율={(sim_p25_pc>=tau5).mean():.4f}")

    # 18-모델 완전 패널 수 변화 계산 (Open Pool v17 vs +c0nn1e(clean) vs +markbarney vs +both)
    base_p_labs = pool25[pool25["prompt_canon"].fillna("").astype(str) != ""].groupby("prompt_canon")["model"].apply(set).to_dict()
    def count_panels(extra_dfs):
        d = {k: set(v) for k, v in base_p_labs.items()}
        for edf in extra_dfs:
            for pid, m in zip(edf["prompt_id"].astype(str), edf["model"].astype(str)):
                if pid:
                    d.setdefault(pid, set()).add(m)
        lens = [len(v) for v in d.values()]
        return {
            "total_prompts": len(d),
            "all_18": sum(1 for x in lens if x == 18),
            "ge_15": sum(1 for x in lens if x >= 15),
        }
    c0_clean = c0[c0["clean_pair"] == True].reset_index(drop=True)
    panel_stats = {
        "pool25_only": count_panels([]),
        "pool25_plus_c0nn1e_clean": count_panels([c0_clean]),
        "pool25_plus_markbarney": count_panels([mb]),
        "pool25_plus_both": count_panels([c0_clean, mb]),
    }
    print(f"  18-모델 패널 완성도: {panel_stats}", flush=True)
    dedup_res["panel_completion"] = panel_stats
    results["dedup_and_leak"] = dedup_res

    # 4. 길이 및 문체 표지 비교 (train vs pool25 vs c0nn1e vs markbarney)
    print("\n--- 3) 길이 및 문체 표지 비교 ---")
    style_comp = {}
    for lab in target6:
        tr_sub = train[train["model"] == lab]
        p25_sub = pool25[(pool25["model"] == lab) & (~pool25["norm"].isin(tr_norms))]
        entry = {
            "train": marker_summary(tr_sub["text"]),
            "pool25": marker_summary(p25_sub["text"]),
        }
        if lab in ("gemini-3.7-flash", "gemini-3.8-flash"):
            c_all = c0[c0["model"] == lab]
            c_cln = c0_clean[c0_clean["model"] == lab]
            entry["c0nn1e_all"] = marker_summary(c_all["text"])
            entry["c0nn1e_clean"] = marker_summary(c_cln["text"])
            entry["drift_auc_train_vs_c0nn1e_all"] = stylo_drift_auc(tr_sub["text"].tolist(), c_all["text"].tolist())
            entry["drift_auc_train_vs_c0nn1e_clean"] = stylo_drift_auc(tr_sub["text"].tolist(), c_cln["text"].tolist())
        if lab in set(mb["model"]):
            m_sub = mb[mb["model"] == lab]
            entry["markbarney"] = marker_summary(m_sub["text"])
            entry["drift_auc_train_vs_markbarney"] = stylo_drift_auc(tr_sub["text"].tolist(), m_sub["text"].tolist())
        entry["drift_auc_train_vs_pool25"] = stylo_drift_auc(tr_sub["text"].tolist(), p25_sub["text"].tolist())
        style_comp[lab] = entry
        print(f"  [{lab}]")
        for src in ("train", "pool25", "c0nn1e_all", "c0nn1e_clean", "markbarney"):
            if src in entry:
                e = entry[src]
                print(f"    {src:14s} (n={e['n']:5d}): ws={e['ws_mean']:5.1f} (med {e['ws_median']:5.1f}), "
                      f"sl={e['sent_len_mean']:4.1f}, wl={e['word_len_mean']:.2f}, "
                      f"em—={e['df_em_dash']:.3f}, sp—={e['df_spaced_em_dash']:.3f}, "
                      f"hyph={e['df_hyphen_word']:.3f}, '={e['df_straight_apos']:.3f}, ’={e['df_curly_apos']:.3f}, "
                      f":={e['df_colon']:.3f}, (={e['df_paren']:.3f}")
        drifts = {k: v for k, v in entry.items() if k.startswith("drift_auc")}
        print(f"    stylo drift AUC (train vs source): {drifts}", flush=True)
    results["style_comparison"] = style_comp

    # 5. train-only 18-class 4-view TF-IDF + LinearSVC (및 LR 교차검증) 인식률 점검
    print("\n--- 4) train 학습 18-클래스 n-gram 인식률 (fidelity check) ---")
    # Open Pool v17에서 대상 6라벨 각 최대 3000개 표본(비교 기준)
    rng = np.random.default_rng(42)
    p25_eval_parts = []
    for lab in target6:
        g = pool25[(pool25["model"] == lab) & (~pool25["norm"].isin(tr_norms))]
        k = min(3000, len(g))
        p25_eval_parts.append(g.iloc[rng.choice(len(g), k, replace=False)])
    p25_eval = pd.concat(p25_eval_parts, ignore_index=True)

    X_tr_4v, X_ex_4v = build_4view_matrix(
        train["text"].tolist(),
        {
            "c0nn1e": c0["text"].tolist(),
            "markbarney": mb["text"].tolist(),
            "pool25_t6": p25_eval["text"].tolist(),
        },
    )
    y_tr = np.array([L2I[m] for m in train["model"]])

    # 5-fold StratifiedGroupKFold (prompt_id 기준) train OOF
    sgkf = StratifiedGroupKFold(n_splits=5)
    oof_scores_svc = np.zeros((len(train), len(LABELS)), dtype=np.float64)
    for tr_i, va_i in sgkf.split(X_tr_4v, y_tr, groups=train["prompt_id"]):
        clf = LinearSVC(C=0.1, random_state=0)
        clf.fit(X_tr_4v[tr_i], y_tr[tr_i])
        oof_scores_svc[va_i] = clf.decision_function(X_tr_4v[va_i])
    oof_pred_svc = oof_scores_svc.argmax(axis=1)
    tr_ba_svc = float(balanced_accuracy_score(y_tr, oof_pred_svc))
    tr_rec_svc = {lab: float(np.mean(oof_pred_svc[y_tr == L2I[lab]] == L2I[lab])) for lab in LABELS}
    print(f"  train-only 4-view LinearSVC(C=0.1) 5-fold OOF BA: {tr_ba_svc:.4f}", flush=True)

    # train 전체 fit 후 신규 데이터셋 및 pool25_t6 점수 산출
    clf_full = LinearSVC(C=0.1, random_state=0).fit(X_tr_4v, y_tr)
    sc_c0 = clf_full.decision_function(X_ex_4v["c0nn1e"])
    sc_mb = clf_full.decision_function(X_ex_4v["markbarney"])
    sc_p25 = clf_full.decision_function(X_ex_4v["pool25_t6"])

    # 교차검증용: Open Pool v14 방식의 word(1,2)+char_wb(2,5) LogisticRegression
    vw_lr = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=100_000, sublinear_tf=True, lowercase=False)
    vc_lr = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=3, max_features=200_000, sublinear_tf=True, lowercase=False)
    X_tr_lr = sp.hstack([vw_lr.fit_transform(train["text"]), vc_lr.fit_transform(train["text"])], format="csr")
    oof_pred_lr = np.zeros(len(train), dtype=int)
    for tr_i, va_i in sgkf.split(X_tr_lr, y_tr, groups=train["prompt_id"]):
        lr = LogisticRegression(C=2.0, max_iter=2000).fit(X_tr_lr[tr_i], y_tr[tr_i])
        oof_pred_lr[va_i] = lr.predict(X_tr_lr[va_i])
    tr_ba_lr = float(balanced_accuracy_score(y_tr, oof_pred_lr))
    tr_rec_lr = {lab: float(np.mean(oof_pred_lr[y_tr == L2I[lab]] == L2I[lab])) for lab in LABELS}
    lr_full = LogisticRegression(C=2.0, max_iter=2000).fit(X_tr_lr, y_tr)
    pr_c0_lr = lr_full.predict(sp.hstack([vw_lr.transform(c0["text"]), vc_lr.transform(c0["text"])], format="csr"))
    pr_mb_lr = lr_full.predict(sp.hstack([vw_lr.transform(mb["text"]), vc_lr.transform(mb["text"])], format="csr"))
    pr_p25_lr = lr_full.predict(sp.hstack([vw_lr.transform(p25_eval["text"]), vc_lr.transform(p25_eval["text"])], format="csr"))
    print(f"  train-only word+char LR(C=2.0) 5-fold OOF BA: {tr_ba_lr:.4f}", flush=True)

    def eval_recognition(df: pd.DataFrame, svc_scores: np.ndarray, lr_preds: np.ndarray, mask: np.ndarray | None = None) -> dict:
        out = {}
        svc_preds = svc_scores.argmax(axis=1)
        sub_idx = np.arange(len(df)) if mask is None else np.where(mask)[0]
        for lab in sorted(df.iloc[sub_idx]["model"].unique()):
            m = sub_idx[df.iloc[sub_idx]["model"].values == lab]
            if len(m) == 0:
                continue
            li = L2I[lab]
            rec_svc = float(np.mean(svc_preds[m] == li))
            rec_lr = float(np.mean(lr_preds[m] == li))
            top3 = [(LABELS[k], round(v / len(m), 4)) for k, v in Counter(svc_preds[m]).most_common(4)]
            out[lab] = {
                "n": int(len(m)),
                "train_oof_svc": round(tr_rec_svc[lab], 4),
                "rec_svc": round(rec_svc, 4),
                "fidelity_svc": round(rec_svc / max(tr_rec_svc[lab], 1e-6), 3),
                "train_oof_lr": round(tr_rec_lr[lab], 4),
                "rec_lr": round(rec_lr, 4),
                "fidelity_lr": round(rec_lr / max(tr_rec_lr[lab], 1e-6), 3),
                "top_preds_svc": top3,
            }
        return out

    recog = {
        "train_oof_ba_svc": round(tr_ba_svc, 4),
        "train_oof_ba_lr": round(tr_ba_lr, 4),
        "train_oof_recall_svc": {k: round(v, 4) for k, v in tr_rec_svc.items() if k in target6},
        "pool25_t6": eval_recognition(p25_eval, sc_p25, pr_p25_lr),
        "c0nn1e_all": eval_recognition(c0, sc_c0, pr_c0_lr),
        "c0nn1e_clean_pair": eval_recognition(c0, sc_c0, pr_c0_lr, (c0["clean_pair"] == True).values),
        "c0nn1e_has_em_dash": eval_recognition(c0, sc_c0, pr_c0_lr, (c0["has_em_dash"] == True).values),
        "markbarney_all": eval_recognition(mb, sc_mb, pr_mb_lr),
        "markbarney_no_em_dash_37": eval_recognition(
            mb, sc_mb, pr_mb_lr,
            ((mb["model"] == "gemini-3.7-flash") & (~mb["text"].str.contains("—", regex=False))).values,
        ),
    }
    for group_name in ("pool25_t6", "c0nn1e_all", "c0nn1e_clean_pair", "c0nn1e_has_em_dash", "markbarney_all", "markbarney_no_em_dash_37"):
        print(f"  [{group_name}]")
        for lab, d in recog[group_name].items():
            print(f"    {lab:20s} (n={d['n']:4d}): SVC={d['rec_svc']:.3f} (train={d['train_oof_svc']:.3f}, ratio={d['fidelity_svc']:.2f}) | "
                  f"LR={d['rec_lr']:.3f} (train={d['train_oof_lr']:.3f}, ratio={d['fidelity_lr']:.2f}) | top={d['top_preds_svc']}")
    results["ngram_recognition"] = recog

    # 6. 같은 프롬프트 짝(matched-pair) 분석
    print("\n--- 5) 같은 프롬프트 짝 분석 ---")
    pairs_out = {
        "train_gemini_37_38": pair_stats(train, "gemini-3.7-flash", "gemini-3.8-flash", "prompt_id", oof_scores_svc),
        "c0nn1e_all_gemini_37_38": pair_stats(c0, "gemini-3.7-flash", "gemini-3.8-flash", "prompt_id", sc_c0),
        "c0nn1e_clean_gemini_37_38": pair_stats(c0_clean, "gemini-3.7-flash", "gemini-3.8-flash", "prompt_id", sc_c0[(c0["clean_pair"] == True).values]),
        "train_glm_53_flash": pair_stats(train, "glm-5.3", "glm-5.3-flash", "prompt_id", oof_scores_svc),
        "markbarney_glm_53_flash": pair_stats(mb, "glm-5.3", "glm-5.3-flash", "prompt_id", sc_mb),
    }
    for k, v in pairs_out.items():
        print(f"  {k:28s}: {v}")
    results["matched_pairs"] = pairs_out

    # 7. 이진 TF-IDF+LR train 전이 실험 (가벼운 CPU 사전 점검)
    print("\n--- 6) 이진 TF-IDF+LR train 전이 AUC 비교 (사전 점검) ---")
    p25_clean = pool25[(pool25["model"].isin(LABELS)) & (~pool25["norm"].isin(tr_norms))].reset_index(drop=True)
    c0_no_em = c0[(c0["format_ok"] == True) & (~c0["has_em_dash"])].reset_index(drop=True)
    mb_g37_no_em = mb[(mb["model"] == "gemini-3.7-flash") & (~mb["text"].str.contains("—", regex=False))]

    transfer = {}
    transfer["gemini_37_38"] = binary_transfer_test(
        train, "gemini-3.7-flash", "gemini-3.8-flash",
        {
            "pool25_only": p25_clean,
            "c0nn1e_all_only": c0,
            "c0nn1e_clean_pair_only": c0_clean,
            "pool25_plus_c0nn1e_clean": pd.concat([p25_clean[["text", "model"]], c0_clean[["text", "model"]]], ignore_index=True),
            "pool25_plus_c0nn1e_no_em_plus_mb37_no_em": pd.concat([p25_clean[["text", "model"]], c0_no_em[["text", "model"]], mb_g37_no_em[["text", "model"]]], ignore_index=True),
        },
    )
    transfer["glm_53_flash"] = binary_transfer_test(
        train, "glm-5.3", "glm-5.3-flash",
        {
            "pool25_only": p25_clean,
            "markbarney_only": mb,
            "pool25_plus_markbarney": pd.concat([p25_clean[["text", "model"]], mb[["text", "model"]]], ignore_index=True),
        },
    )
    transfer["gpt55_kimi_k3"] = binary_transfer_test(
        train, "gpt-5.5", "kimi-k3",
        {
            "pool25_only": p25_clean,
            "pool25_plus_markbarney_kimi": pd.concat([p25_clean[["text", "model"]], mb[mb["model"] == "kimi-k3"][["text", "model"]]], ignore_index=True),
        },
    )
    transfer["fable5_glm53"] = binary_transfer_test(
        train, "claude-fable-5", "glm-5.3",
        {
            "pool25_only": p25_clean,
            "pool25_plus_markbarney_glm53": pd.concat([p25_clean[["text", "model"]], mb[mb["model"] == "glm-5.3"][["text", "model"]]], ignore_index=True),
        },
    )
    for pair_k, d in transfer.items():
        print(f"  [{pair_k}]")
        for cfg_k, v in d.items():
            print(f"    {cfg_k:42s}: {v}")
    results["binary_transfer_tfidf_lr"] = transfer

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(results, ensure_ascii=False, indent=2))
    print(f"\n완료: {time.time()-t0:.1f}s, RSS={rss_gb():.2f}GB -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
