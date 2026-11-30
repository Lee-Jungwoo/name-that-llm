"""S5 v12: 신규 공개 데이터(colajia Vertex Gemini Aug, Open Pool v18) 품질 점검 및
c0nn1e / markbarney / colajia train 분포 맞춤 필터 비교 스크립트.

원칙:
- 기존 파일 수정·덮어쓰기 금지 (출력은 out/aug_pairs/, data/aug_pairs/filtered_v12/ 아래 새 파일만).
- 필터 설계 시 라벨 누수 방지: 문체 propensity 필터(F6)는 라벨 없이 train(전체) vs pool25(전체) 27개 문체 피처로만 학습.
- 1GB 이상 작업이므로 반드시 expq를 통해 실행.
"""
from __future__ import annotations

import gc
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

TRAIN_CSV = ROOT / "data/name-that-llm/train.csv"
POOL18_PQ = ROOT / "data/open-pool/ntl_open_pool.parquet"
POOL25_PQ = ROOT / "out/pool_new_20261125/ntl_open_pool.parquet"
POOL30_PQ = ROOT / "data/aug_pairs/open_pool_20261130/ntl_open_pool.parquet"
C0NN1E_CSV = ROOT / "data/aug_pairs/c0nn1e_gemini_37_38/generations.csv"
MARKBARNEY_CSV = ROOT / "data/aug_pairs/markbarney_five_models_1k/passages.csv"
COLAJIA_PQ = ROOT / "data/aug_pairs/colajia_vertex_gemini_aug/synth_gemini_aug.parquet"

OUT_JSON = ROOT / "out/aug_pairs/v12_public_filter_audit.json"
OUT_FILTERED_DIR = ROOT / "data/aug_pairs/filtered_v12"

HYPHEN_WORD_RE = re.compile(r"[A-Za-z]-[A-Za-z]")
END_PUNCT_RE = re.compile(r'[.!?]["”’\')\]]*\s*$')
FIRST_I_RE = re.compile(r"\b(I|I'm|I've|I'd|I'll|me|my)\b")
FIRST_WE_RE = re.compile(r"\b(we|our|us|ours|ourselves)\b", re.I)
DIGIT_RE = re.compile(r"\d")
SLASH_RE = re.compile(r"/")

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


def hygiene_flags(texts: pd.Series) -> pd.DataFrame:
    s = texts.fillna("").astype(str)
    ws = s.str.split().str.len()
    return pd.DataFrame({
        "n_words": ws,
        "empty": s.str.strip() == "",
        "in_36_275": (ws >= 36) & (ws <= 275),
        "in_45_220": (ws >= 45) & (ws <= 220),
        "has_newline": s.str.contains(r"\n", regex=True),
        "refusal": s.map(lambda x: bool(common.REFUSAL_RE.search(x))),
        "markdown": s.map(lambda x: bool(common.MARKDOWN_RE.search(x))),
        "end_punct_ok": s.map(lambda x: bool(END_PUNCT_RE.search(x))),
        "has_em_dash": s.str.contains("—", regex=False),
        "has_spaced_em_dash": s.str.contains(" — ", regex=False),
        "has_straight_dq": s.str.contains('"', regex=False),
        "has_paren": s.str.contains("(", regex=False),
        "has_slash": s.str.contains("/", regex=False),
        "has_digit": s.map(lambda x: bool(DIGIT_RE.search(x))),
        "has_hyphen_word": s.map(lambda x: bool(HYPHEN_WORD_RE.search(x))),
        "has_we": s.map(lambda x: bool(FIRST_WE_RE.search(x))),
    }, index=texts.index)


def hygiene_summary(fl: pd.DataFrame) -> dict:
    return {
        "n": int(len(fl)),
        "empty": int(fl["empty"].sum()),
        "out_range_36_275": int((~fl["in_36_275"]).sum()),
        "has_newline": int(fl["has_newline"].sum()),
        "refusal": int(fl["refusal"].sum()),
        "markdown": int(fl["markdown"].sum()),
        "bad_end_punct": int((~fl["end_punct_ok"]).sum()),
        "em_dash_rate": round(float(fl["has_em_dash"].mean()), 4),
    }


def marker_summary(texts: pd.Series, F_pre: np.ndarray | None = None) -> dict:
    s = texts.fillna("").astype(str).tolist()
    n = len(s)
    if n == 0:
        return {}
    ws = np.array([len(t.split()) for t in s], dtype=float)
    F = F_pre if F_pre is not None else np.array([common.stylo_feats(t) for t in s], dtype=float)
    df_f = pd.DataFrame(F, columns=STYLO_NAMES)
    return {
        "n": n,
        "ws_mean": round(float(ws.mean()), 2),
        "ws_median": round(float(np.median(ws)), 1),
        "sent_len_mean": round(float(df_f["sent_len_mean"].mean()), 2),
        "word_len_mean": round(float(df_f["word_len_mean"].mean()), 3),
        "long_word_ratio": round(float(df_f["long_word_ratio"].mean()), 4),
        "df_em_dash": round(float(np.mean(["—" in t for t in s])), 4),
        "df_spaced_em_dash": round(float(np.mean([" — " in t for t in s])), 4),
        "df_hyphen_word": round(float(np.mean([bool(HYPHEN_WORD_RE.search(t)) for t in s])), 4),
        "df_straight_apos": round(float(np.mean(["'" in t for t in s])), 4),
        "df_curly_apos": round(float(np.mean(["’" in t for t in s])), 4),
        "df_straight_dq": round(float(np.mean(['"' in t for t in s])), 4),
        "df_colon": round(float(np.mean([":" in t for t in s])), 4),
        "df_semicolon": round(float(np.mean([";" in t for t in s])), 4),
        "df_paren": round(float(np.mean(["(" in t for t in s])), 4),
        "df_digit": round(float(np.mean([bool(DIGIT_RE.search(t)) for t in s])), 4),
        "df_we": round(float(np.mean([bool(FIRST_WE_RE.search(t)) for t in s])), 4),
    }


def stylo_drift_auc_from_F(F_tr: np.ndarray, F_nw: np.ndarray) -> float | None:
    if len(F_nw) < 20:
        return None
    rng = np.random.default_rng(0)
    if len(F_nw) > 2000:
        idx = rng.choice(len(F_nw), 2000, replace=False)
        F_nw = F_nw[idx]
    X = np.vstack([F_tr, F_nw])
    y = np.r_[np.zeros(len(F_tr)), np.ones(len(F_nw))]
    clf = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000, class_weight="balanced"))
    p = cross_val_predict(clf, X, y, cv=StratifiedKFold(5, shuffle=True, random_state=0), method="predict_proba")[:, 1]
    return round(float(roc_auc_score(y, p)), 4)


def build_4view_matrix(train_texts: list[str], extra_texts_dict: dict[str, list[str]]):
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


def pair_stats(df: pd.DataFrame, model_a: str, model_b: str, pid_col: str, F_mat: np.ndarray, scores: np.ndarray | None = None) -> dict:
    sub = df[df["model"].isin([model_a, model_b])].copy()
    sub["_row"] = np.arange(len(df))[df["model"].isin([model_a, model_b]).values]
    piv = sub.pivot_table(index=pid_col, columns="model", values="_row", aggfunc="first").dropna()
    if len(piv) < 10:
        return {"n_pairs": int(len(piv))}
    ia = piv[model_a].astype(int).values
    ib = piv[model_b].astype(int).values
    ta = df["text"].iloc[ia].tolist()
    tb = df["text"].iloc[ib].tolist()
    Fa = F_mat[ia]
    Fb = F_mat[ib]
    wa = np.array([len(t.split()) for t in ta], dtype=float)
    wb = np.array([len(t.split()) for t in tb], dtype=float)

    def dz(a, b):
        d = a - b
        sd = float(d.std(ddof=1)) if len(d) > 1 else 0.0
        return round(float(d.mean() / sd), 4) if sd > 1e-12 else 0.0

    out = {
        "n_pairs": int(len(piv)),
        "ws_a_mean": round(float(wa.mean()), 2),
        "ws_b_mean": round(float(wb.mean()), 2),
        "ws_dz": dz(wa, wb),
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


def binary_transfer_one(train_df: pd.DataFrame, model_a: str, model_b: str, df_tr: pd.DataFrame) -> dict:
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
    print("=== S5 v12 신규 공개 데이터(colajia, Open Pool v18) 점검 및 필터 분석 ===", flush=True)
    results = {}

    # 1. 로드
    train = pd.read_csv(TRAIN_CSV)
    train["text"] = train["text"].astype(str)
    train["norm"] = train["text"].map(common.norm)
    tr_norms = set(train["norm"])

    c0 = pd.read_csv(C0NN1E_CSV)
    c0["text"] = c0["text"].fillna("").astype(str)
    c0["norm"] = c0["text"].map(common.norm)

    mb = pd.read_csv(MARKBARNEY_CSV)
    mb["text"] = mb["text"].fillna("").astype(str)
    mb["norm"] = mb["text"].map(common.norm)

    cj = pd.read_parquet(COLAJIA_PQ)
    cj["text"] = cj["text"].fillna("").astype(str)
    cj["norm"] = cj["text"].map(common.norm)

    pool18 = pd.read_parquet(POOL18_PQ, columns=["text", "model"])
    pool18["text"] = pool18["text"].fillna("").astype(str)
    pool18["norm"] = pool18["text"].map(common.norm)
    p18_norms = set(pool18["norm"])

    # 누수 TF-IDF 어휘 공간(h3_pool.py / 09_aug_pairs.md와 100% 동일: train + pool18)
    vec_lk = TfidfVectorizer(lowercase=True, stop_words="english", token_pattern=r"[a-z]{3,}", sublinear_tf=True, min_df=2, dtype=np.float32)
    p18_clean_txt = pool18.loc[(pool18["model"].isin(LABELS)) & (~pool18["norm"].isin(tr_norms)), "text"]
    vec_lk.fit(pd.concat([train["text"], p18_clean_txt]))
    del pool18, p18_clean_txt
    gc.collect()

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
    print(f"누수 공간 구축 완료 ({time.time()-t0:.1f}s, RSS={rss_gb():.2f}GB): tau1={tau1:.4f}, tau5={tau5:.4f}", flush=True)

    # 각 신규 데이터셋별 누수 점수 계산
    def compute_leak_cols(df: pd.DataFrame) -> pd.DataFrame:
        X = vec_lk.transform(df["text"])
        sim_pc = np.asarray(X @ C_tr.T, dtype=np.float32).max(axis=1)
        sim_tr = np.zeros(len(df), dtype=np.float32)
        for i in range(0, len(df), 1000):
            sim_tr[i:i + 1000] = (X[i:i + 1000] @ Xt_lk.T).toarray().max(axis=1)
        df = df.copy()
        df["sim_train_prompt"] = sim_pc
        df["max_cos_train"] = sim_tr
        return df

    c0 = compute_leak_cols(c0)
    mb = compute_leak_cols(mb)
    cj = compute_leak_cols(cj)
    del vec_lk, Xt_lk, C_tr, sums, own
    gc.collect()

    # pool25 / pool30 로드 (필요한 열만)
    pool25 = pd.read_parquet(POOL25_PQ, columns=["text", "model", "source_dataset", "gen_reasoning", "match_weight", "max_sim_train_prompt", "max_cos_train"])
    pool25["text"] = pool25["text"].fillna("").astype(str)
    pool25["norm"] = pool25["text"].map(common.norm)
    p25_norms = set(pool25["norm"])
    p25_clean = pool25[(pool25["model"].isin(LABELS)) & (~pool25["norm"].isin(tr_norms))].reset_index(drop=True)

    pool30 = pd.read_parquet(POOL30_PQ, columns=["text", "model", "source_dataset", "gen_reasoning", "match_weight", "max_sim_train_prompt", "max_cos_train"])
    pool30["text"] = pool30["text"].fillna("").astype(str)
    pool30["norm"] = pool30["text"].map(common.norm)
    p30_norms = set(pool30["norm"])
    p30_clean = pool30[(pool30["model"].isin(LABELS)) & (~pool30["norm"].isin(tr_norms))].reset_index(drop=True)
    del pool25, pool30
    gc.collect()

    print(f"데이터 로드 완료 ({time.time()-t0:.1f}s, RSS={rss_gb():.2f}GB): "
          f"train={len(train):,}, c0={len(c0):,}, mb={len(mb):,}, cj={len(cj):,}, "
          f"p25_clean={len(p25_clean):,}, p30_clean={len(p30_clean):,}", flush=True)

    # 2. 문체 피처 및 라벨-무관(label-agnostic) train propensity 모델 학습
    # train(전체 2699행) vs pool25(무작위 18,000행, 라벨당 1,000행) 27개 문체 피처만 사용 -> A/B 라벨 누수 0!
    F_tr = np.array([common.stylo_feats(t) for t in train["text"]], dtype=np.float32)
    F_c0 = np.array([common.stylo_feats(t) for t in c0["text"]], dtype=np.float32)
    F_mb = np.array([common.stylo_feats(t) for t in mb["text"]], dtype=np.float32)
    F_cj = np.array([common.stylo_feats(t) for t in cj["text"]], dtype=np.float32)

    rng = np.random.default_rng(42)
    p25_prop_parts = []
    for lab in LABELS:
        g = p25_clean[p25_clean["model"] == lab]
        k = min(1000, len(g))
        p25_prop_parts.append(g.iloc[rng.choice(len(g), k, replace=False)]["text"].tolist())
    p25_prop_texts = [t for sub in p25_prop_parts for t in sub]
    F_p25_prop = np.array([common.stylo_feats(t) for t in p25_prop_texts], dtype=np.float32)

    X_prop = np.vstack([F_tr, F_p25_prop])
    y_prop = np.r_[np.ones(len(F_tr)), np.zeros(len(F_p25_prop))]
    prop_clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.2, max_iter=2000, class_weight="balanced"))
    prop_oof = cross_val_predict(prop_clf, X_prop, y_prop, cv=StratifiedKFold(5, shuffle=True, random_state=0), method="predict_proba")[:, 1]
    prop_auc = float(roc_auc_score(y_prop, prop_oof))
    prop_clf.fit(X_prop, y_prop)

    c0["stylo_p_train"] = prop_clf.predict_proba(F_c0)[:, 1]
    mb["stylo_p_train"] = prop_clf.predict_proba(F_mb)[:, 1]
    cj["stylo_p_train"] = prop_clf.predict_proba(F_cj)[:, 1]
    print(f"라벨-무관 문체 propensity 모델 AUC(train vs pool25): {prop_auc:.4f}", flush=True)
    results["global_stylo_propensity_auc"] = round(prop_auc, 4)

    # 3. hygiene 플래그 계산
    fl_c0 = hygiene_flags(c0["text"])
    fl_mb = hygiene_flags(mb["text"])
    fl_cj = hygiene_flags(cj["text"])

    # 4. colajia 전체 품질·중복·누수 점검 (09 문서 4장 동일 양식)
    print("\n--- [1] colajia/ntllm-vertex-gemini-aug (2026-11-30, CC0-1.0) 품질·중복·누수 점검 ---", flush=True)
    c0_norms = set(c0["norm"])
    mb_norms = set(mb["norm"])

    tr_8g = defaultdict(set)
    for idx, txt in enumerate(train["text"]):
        for g in word_8grams(txt):
            tr_8g[g].add(idx)

    p30_gem = p30_clean[p30_clean["model"].isin(["gemini-3.7-flash", "gemini-3.8-flash", "gemini-3.1-pro-preview"])].reset_index(drop=True)
    p30_8g = defaultdict(set)
    for idx, txt in enumerate(p30_gem["text"]):
        for g in word_8grams(txt):
            p30_8g[g].add(idx)

    def eightgram_ov(texts: list[str], idx_map: dict) -> dict:
        ge1 = ge2 = ge5 = max_s = 0
        for txt in texts:
            cnt = Counter()
            for g in word_8grams(txt):
                if g in idx_map:
                    for r in idx_map[g]:
                        cnt[r] += 1
            m = max(cnt.values()) if cnt else 0
            if m >= 1: ge1 += 1
            if m >= 2: ge2 += 1
            if m >= 5: ge5 += 1
            if m > max_s: max_s = m
        return {"ge1_8gram": ge1, "ge2_8gram": ge2, "ge5_8gram": ge5, "max_shared_8gram": max_s}

    cj_dedup = {
        "rows": int(len(cj)),
        "unique_prompts": int(cj["prompt_id"].nunique()),
        "exact_dup_train": int(cj["norm"].isin(tr_norms).sum()),
        "exact_dup_pool18": int(cj["norm"].isin(p18_norms).sum()),
        "exact_dup_pool25": int(cj["norm"].isin(p25_norms).sum()),
        "exact_dup_pool30": int(cj["norm"].isin(p30_norms).sum()),
        "exact_dup_c0nn1e": int(cj["norm"].isin(c0_norms).sum()),
        "exact_dup_markbarney": int(cj["norm"].isin(mb_norms).sum()),
        "internal_exact_dup": int(len(cj) - cj["norm"].nunique()),
        "train_8gram": eightgram_ov(cj["text"].tolist(), tr_8g),
        "pool30_gemini_8gram": eightgram_ov(cj["text"].tolist(), p30_8g),
        "sim_train_prompt_max": round(float(cj["sim_train_prompt"].max()), 4),
        "sim_train_prompt_p99": round(float(np.percentile(cj["sim_train_prompt"], 99)), 4),
        "sim_train_prompt_ge_tau1": int((cj["sim_train_prompt"] >= tau1).sum()),
        "sim_train_prompt_ge_tau1_rate": round(float((cj["sim_train_prompt"] >= tau1).mean()), 4),
        "sim_train_prompt_ge_tau5": int((cj["sim_train_prompt"] >= tau5).sum()),
        "max_cos_train_max": round(float(cj["max_cos_train"].max()), 4),
        "cos_train_ge_030": int((cj["max_cos_train"] >= 0.30).sum()),
        "cos_train_ge_050": int((cj["max_cos_train"] >= 0.50).sum()),
    }
    cj_hyg = {
        "all": hygiene_summary(fl_cj),
        "by_model": {m: hygiene_summary(fl_cj[cj["model"] == m]) for m in sorted(cj["model"].unique())},
        "by_register": {r: hygiene_summary(fl_cj[cj["register"] == r]) for r in sorted(cj["register"].unique())},
    }
    print("  colajia hygiene all:", cj_hyg["all"])
    print("  colajia dedup/leak:", cj_dedup, flush=True)
    results["colajia_hygiene"] = cj_hyg
    results["colajia_dedup_leak"] = cj_dedup
    del p30_8g, p30_gem
    gc.collect()

    # 5. train-only 18-class 4-view LinearSVC + word+char LR (충실도 점검)
    print("\n--- [2] train-only 18-클래스 n-gram 인식률 (4-view SVC & word+char LR) ---", flush=True)
    X_tr_4v, X_ex_4v = build_4view_matrix(
        train["text"].tolist(),
        {"c0nn1e": c0["text"].tolist(), "markbarney": mb["text"].tolist(), "colajia": cj["text"].tolist()},
    )
    y_tr = np.array([L2I[m] for m in train["model"]])
    sgkf = StratifiedGroupKFold(n_splits=5)
    oof_scores_svc = np.zeros((len(train), len(LABELS)), dtype=np.float64)
    for tr_i, va_i in sgkf.split(X_tr_4v, y_tr, groups=train["prompt_id"]):
        clf = LinearSVC(C=0.1, random_state=0).fit(X_tr_4v[tr_i], y_tr[tr_i])
        oof_scores_svc[va_i] = clf.decision_function(X_tr_4v[va_i])
    oof_pred_svc = oof_scores_svc.argmax(axis=1)
    tr_rec_svc = {lab: float(np.mean(oof_pred_svc[y_tr == L2I[lab]] == L2I[lab])) for lab in LABELS}
    clf_full = LinearSVC(C=0.1, random_state=0).fit(X_tr_4v, y_tr)
    sc_c0 = clf_full.decision_function(X_ex_4v["c0nn1e"])
    sc_mb = clf_full.decision_function(X_ex_4v["markbarney"])
    sc_cj = clf_full.decision_function(X_ex_4v["colajia"])
    del X_tr_4v, X_ex_4v
    gc.collect()

    vw_lr = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=100_000, sublinear_tf=True, lowercase=False)
    vc_lr = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=3, max_features=200_000, sublinear_tf=True, lowercase=False)
    X_tr_lr = sp.hstack([vw_lr.fit_transform(train["text"]), vc_lr.fit_transform(train["text"])], format="csr")
    oof_pred_lr = np.zeros(len(train), dtype=int)
    for tr_i, va_i in sgkf.split(X_tr_lr, y_tr, groups=train["prompt_id"]):
        lr = LogisticRegression(C=2.0, max_iter=2000).fit(X_tr_lr[tr_i], y_tr[tr_i])
        oof_pred_lr[va_i] = lr.predict(X_tr_lr[va_i])
    tr_rec_lr = {lab: float(np.mean(oof_pred_lr[y_tr == L2I[lab]] == L2I[lab])) for lab in LABELS}
    lr_full = LogisticRegression(C=2.0, max_iter=2000).fit(X_tr_lr, y_tr)
    pr_c0_lr = lr_full.predict(sp.hstack([vw_lr.transform(c0["text"]), vc_lr.transform(c0["text"])], format="csr"))
    pr_mb_lr = lr_full.predict(sp.hstack([vw_lr.transform(mb["text"]), vc_lr.transform(mb["text"])], format="csr"))
    pr_cj_lr = lr_full.predict(sp.hstack([vw_lr.transform(cj["text"]), vc_lr.transform(cj["text"])], format="csr"))
    del X_tr_lr, vw_lr, vc_lr, lr_full, clf_full
    gc.collect()

    def eval_subset_metrics(df: pd.DataFrame, F_mat: np.ndarray, svc_sc: np.ndarray, lr_pr: np.ndarray, mask: np.ndarray, lab: str) -> dict:
        idx = np.where(mask & (df["model"].values == lab))[0]
        if len(idx) == 0:
            return {"n": 0}
        li = L2I[lab]
        svc_preds = svc_sc[idx].argmax(axis=1)
        rec_svc = float(np.mean(svc_preds == li))
        rec_lr = float(np.mean(lr_pr[idx] == li))
        F_tr_lab = F_tr[train["model"].values == lab]
        d_auc = stylo_drift_auc_from_F(F_tr_lab, F_mat[idx])
        top3 = [(LABELS[k], round(v / len(idx), 4)) for k, v in Counter(svc_preds).most_common(3)]
        ws = df["text"].iloc[idx].str.split().str.len()
        em = df["text"].iloc[idx].str.contains("—", regex=False).mean()
        return {
            "n": int(len(idx)),
            "ws_mean": round(float(ws.mean()), 1),
            "ws_med": round(float(ws.median()), 1),
            "em_rate": round(float(em), 4),
            "drift_auc": d_auc,
            "rec_svc": round(rec_svc, 4),
            "fid_svc": round(rec_svc / max(tr_rec_svc[lab], 1e-6), 3),
            "rec_lr": round(rec_lr, 4),
            "fid_lr": round(rec_lr / max(tr_rec_lr[lab], 1e-6), 3),
            "top3_svc": top3,
        }

    # colajia 상세: 모델별 + register별 + length_tier별 + matched-pair
    cj_style = {}
    for lab in ["gemini-3.7-flash", "gemini-3.8-flash", "gemini-3.1-pro-preview"]:
        m_all = np.ones(len(cj), dtype=bool)
        m_noem = (~fl_cj["has_em_dash"].values) & fl_cj["in_36_275"].values & (cj["sim_train_prompt"].values < tau1) & (cj["max_cos_train"].values < 0.30)
        cj_style[lab] = {
            "all": eval_subset_metrics(cj, F_cj, sc_cj, pr_cj_lr, m_all, lab),
            "clean_no_em": eval_subset_metrics(cj, F_cj, sc_cj, pr_cj_lr, m_noem, lab),
            "markers_all": marker_summary(cj.loc[cj["model"] == lab, "text"], F_cj[cj["model"].values == lab]),
            "by_register": {
                reg: eval_subset_metrics(cj, F_cj, sc_cj, pr_cj_lr, (cj["register"].values == reg) & m_noem, lab)
                for reg in sorted(cj["register"].unique())
            },
            "by_length_tier": {
                lt: eval_subset_metrics(cj, F_cj, sc_cj, pr_cj_lr, (cj["length_tier"].values == lt) & m_noem, lab)
                for lt in ["short", "medium", "long"]
            },
        }
        print(f"  [colajia {lab}] all={cj_style[lab]['all']}")
        print(f"  [colajia {lab}] clean={cj_style[lab]['clean_no_em']}")
        for reg, rv in cj_style[lab]["by_register"].items():
            print(f"    reg={reg:22s}: n={rv['n']:3d}, drift={rv.get('drift_auc')}, fid_svc={rv.get('fid_svc')}, fid_lr={rv.get('fid_lr')}")
    cj_pairs = {
        "all": pair_stats(cj, "gemini-3.7-flash", "gemini-3.8-flash", "prompt_id", F_cj, sc_cj),
        "clean_no_em": pair_stats(
            cj[(~fl_cj["has_em_dash"]) & fl_cj["in_36_275"] & (cj["sim_train_prompt"] < tau1) & (cj["max_cos_train"] < 0.30)].reset_index(drop=True),
            "gemini-3.7-flash", "gemini-3.8-flash", "prompt_id",
            F_cj[(~fl_cj["has_em_dash"].values) & fl_cj["in_36_275"].values & (cj["sim_train_prompt"].values < tau1) & (cj["max_cos_train"].values < 0.30)],
            sc_cj[(~fl_cj["has_em_dash"].values) & fl_cj["in_36_275"].values & (cj["sim_train_prompt"].values < tau1) & (cj["max_cos_train"].values < 0.30)],
        ),
    }
    print("  [colajia matched pairs 3.7 vs 3.8]:", cj_pairs, flush=True)
    results["colajia_detail"] = cj_style
    results["colajia_pairs"] = cj_pairs

    # 6. 체계적 train 분포 맞춤 필터 표: c0nn1e, markbarney, colajia
    print("\n--- [3] train 분포 맞춤 필터 비교표 (c0nn1e, colajia, markbarney) ---", flush=True)

    def make_prop_mask(df: pd.DataFrame, base_mask: np.ndarray, keep_frac: float) -> np.ndarray:
        """각 모델 안에서 라벨-무관 stylo_p_train 상위 keep_frac 유지 (동일 비율 유지로 클래스 불균형 왜곡 방지)."""
        out = np.zeros(len(df), dtype=bool)
        for lab in df["model"].unique():
            m = base_mask & (df["model"].values == lab)
            if m.sum() == 0:
                continue
            thr = np.quantile(df.loc[m, "stylo_p_train"].values, 1.0 - keep_frac)
            out |= m & (df["stylo_p_train"].values >= thr)
        return out

    # --- c0nn1e 필터 사다리 ---
    c0_f1 = (c0["format_ok"].values == True) & fl_c0["in_36_275"].values & (~fl_c0["has_newline"].values) & (~fl_c0["refusal"].values) & (~fl_c0["markdown"].values) & fl_c0["end_punct_ok"].values & (c0["sim_train_prompt"].values < tau1) & (c0["max_cos_train"].values < 0.30)
    c0_f2 = c0_f1 & (~fl_c0["has_em_dash"].values)
    c0_f2p = c0_f1 & (c0["clean_pair"].values == True)
    c0_f3 = c0_f2 & (~fl_c0["has_paren"].values) & (~fl_c0["has_slash"].values) & (~fl_c0["has_straight_dq"].values) & (~fl_c0["has_digit"].values)
    c0_f4 = c0_f3 & (~fl_c0["has_hyphen_word"].values)
    c0_f5_new = c0_f2 & c0["batch"].isin(["pilot", "batch1"]).values
    c0_f5_b2 = c0_f2 & (c0["batch"].values == "batch2")
    c0_f6_70 = make_prop_mask(c0, c0_f2, 0.70)
    c0_f6_50 = make_prop_mask(c0, c0_f2, 0.50)
    c0_f7_len = c0_f2 & fl_c0["in_45_220"].values

    c0_filters = {
        "F0_raw": np.ones(len(c0), dtype=bool),
        "F1_hygiene_leak": c0_f1,
        "F2_no_em": c0_f2,
        "F2p_clean_pair": c0_f2p,
        "F3_typo_clean": c0_f3,
        "F4_typo_no_hyphen": c0_f4,
        "F5_new_prompts_only": c0_f5_new,
        "F5b_batch2_only": c0_f5_b2,
        "F6_stylo_prop70": c0_f6_70,
        "F6b_stylo_prop50": c0_f6_50,
        "F7_len_45_220": c0_f7_len,
    }
    p25_g3738 = p25_clean[p25_clean["model"].isin(["gemini-3.7-flash", "gemini-3.8-flash"])][["text", "model"]]
    base_g3738 = binary_transfer_one(train, "gemini-3.7-flash", "gemini-3.8-flash", p25_g3738)
    print(f"  [기준 pool25 gemini-3.7·3.8]: {base_g3738}", flush=True)

    c0_table = {}
    for fname, mask in c0_filters.items():
        m37 = eval_subset_metrics(c0, F_c0, sc_c0, pr_c0_lr, mask, "gemini-3.7-flash")
        m38 = eval_subset_metrics(c0, F_c0, sc_c0, pr_c0_lr, mask, "gemini-3.8-flash")
        sub_df = c0.loc[mask, ["text", "model"]]
        tr_alone = binary_transfer_one(train, "gemini-3.7-flash", "gemini-3.8-flash", sub_df)
        tr_plus = binary_transfer_one(train, "gemini-3.7-flash", "gemini-3.8-flash", pd.concat([p25_g3738, sub_df], ignore_index=True))
        c0_table[fname] = {
            "g37": m37, "g38": m38,
            "transfer_alone": tr_alone,
            "transfer_plus_pool25": tr_plus,
        }
        print(f"  [c0nn1e {fname:20s}] n={m37['n']:4d}/{m38['n']:4d} | "
              f"drift={m37['drift_auc']}/{m38['drift_auc']} | "
              f"fid_svc={m37['fid_svc']}/{m38['fid_svc']} | "
              f"alone_auc={tr_alone['train_auc']} | +p25_auc={tr_plus['train_auc']} (acc={tr_plus['train_pair_acc']})", flush=True)
    results["c0nn1e_filter_table"] = c0_table

    # --- colajia 필터 사다리 ---
    cj_f1 = fl_cj["in_36_275"].values & (~fl_cj["has_newline"].values) & (~fl_cj["refusal"].values) & (~fl_cj["markdown"].values) & fl_cj["end_punct_ok"].values & (cj["sim_train_prompt"].values < tau1) & (cj["max_cos_train"].values < 0.30)
    cj_f2 = cj_f1 & (~fl_cj["has_em_dash"].values)
    cj_f3 = cj_f2 & (~fl_cj["has_paren"].values) & (~fl_cj["has_slash"].values) & (~fl_cj["has_straight_dq"].values) & (~fl_cj["has_digit"].values)
    cj_f6_70 = make_prop_mask(cj, cj_f2, 0.70)
    cj_f6_50 = make_prop_mask(cj, cj_f2, 0.50)
    cj_no_poetic = cj_f2 & (~cj["register"].isin(["poetic_science", "literary_vignette"]).values)
    cj_poetic_only = cj_f2 & cj["register"].isin(["poetic_science", "literary_vignette"]).values

    cj_filters = {
        "F0_raw": np.ones(len(cj), dtype=bool),
        "F1_hygiene_leak": cj_f1,
        "F2_no_em": cj_f2,
        "F3_typo_clean": cj_f3,
        "F6_stylo_prop70": cj_f6_70,
        "F6b_stylo_prop50": cj_f6_50,
        "F_non_poetic_regs": cj_no_poetic,
        "F_poetic_regs": cj_poetic_only,
    }
    cj_table = {}
    for fname, mask in cj_filters.items():
        m37 = eval_subset_metrics(cj, F_cj, sc_cj, pr_cj_lr, mask, "gemini-3.7-flash")
        m38 = eval_subset_metrics(cj, F_cj, sc_cj, pr_cj_lr, mask, "gemini-3.8-flash")
        sub_df = cj.loc[mask, ["text", "model"]]
        tr_alone = binary_transfer_one(train, "gemini-3.7-flash", "gemini-3.8-flash", sub_df)
        tr_plus = binary_transfer_one(train, "gemini-3.7-flash", "gemini-3.8-flash", pd.concat([p25_g3738, sub_df], ignore_index=True))
        cj_table[fname] = {
            "g37": m37, "g38": m38,
            "transfer_alone": tr_alone,
            "transfer_plus_pool25": tr_plus,
        }
        print(f"  [colajia {fname:19s}] n={m37['n']:4d}/{m38['n']:4d} | "
              f"drift={m37['drift_auc']}/{m38['drift_auc']} | "
              f"fid_svc={m37['fid_svc']}/{m38['fid_svc']} | "
              f"alone_auc={tr_alone['train_auc']} | +p25_auc={tr_plus['train_auc']} (acc={tr_plus['train_pair_acc']})", flush=True)
    results["colajia_filter_table"] = cj_table

    # --- markbarney 필터 사다리 (라벨별 + 쌍 전이) ---
    mb_f1 = fl_mb["in_36_275"].values & (~fl_mb["has_newline"].values) & (~fl_mb["refusal"].values) & (~fl_mb["markdown"].values) & fl_mb["end_punct_ok"].values & (mb["sim_train_prompt"].values < tau1) & (mb["max_cos_train"].values < 0.30)
    mb_f2 = mb_f1 & (~((mb["model"].values == "gemini-3.7-flash") & fl_mb["has_em_dash"].values))
    # F3: train 희귀 아티팩트 제거 (paren, slash 제거 + 비-GLM은 straight_dq/digit 제거, GLM은 spaced em dash 제거)
    is_glm = mb["model"].isin(["glm-5.3", "glm-5.3-flash"]).values
    mb_f3 = mb_f2 & (~fl_mb["has_paren"].values) & (~fl_mb["has_slash"].values) & (
        (is_glm & (~fl_mb["has_spaced_em_dash"].values)) | ((~is_glm) & (~fl_mb["has_straight_dq"].values) & (~fl_mb["has_digit"].values))
    )
    mb_f6_70 = make_prop_mask(mb, mb_f2, 0.70)
    mb_f6_50 = make_prop_mask(mb, mb_f2, 0.50)

    mb_filters = {
        "F0_raw": np.ones(len(mb), dtype=bool),
        "F1_hygiene_leak": mb_f1,
        "F2_no_em_37": mb_f2,
        "F3_typo_clean": mb_f3,
        "F6_stylo_prop70": mb_f6_70,
        "F6b_stylo_prop50": mb_f6_50,
    }
    mb_table = {}
    for lab in ["gemini-3.7-flash", "kimi-k3", "qwen3.8-max", "glm-5.3", "glm-5.3-flash"]:
        mb_table[lab] = {}
        print(f"  [markbarney {lab}]")
        for fname, mask in mb_filters.items():
            m = eval_subset_metrics(mb, F_mb, sc_mb, pr_mb_lr, mask, lab)
            mb_table[lab][fname] = m
            print(f"    {fname:18s}: n={m['n']:4d} | drift={m.get('drift_auc')} | fid_svc={m.get('fid_svc')} | fid_lr={m.get('fid_lr')} | em={m.get('em_rate')}")
    results["markbarney_filter_table"] = mb_table

    # markbarney 쌍별 전이 AUC 비교 (F0 / F2 / F3 / F6_70)
    mb_pair_transfers = {}
    pair_specs = [
        ("gemini_37_38_mb37", "gemini-3.7-flash", "gemini-3.8-flash", ["gemini-3.7-flash"]),
        ("gpt55_kimi_k3", "gpt-5.5", "kimi-k3", ["kimi-k3"]),
        ("fable5_glm53", "claude-fable-5", "glm-5.3", ["glm-5.3"]),
        ("glm53_flash_both", "glm-5.3", "glm-5.3-flash", ["glm-5.3", "glm-5.3-flash"]),
        ("glm53_flash_only53", "glm-5.3", "glm-5.3-flash", ["glm-5.3"]),
    ]
    for pname, ma, mb_lab, add_labs in pair_specs:
        p25_pair = p25_clean[p25_clean["model"].isin([ma, mb_lab])][["text", "model"]]
        res_p = {"pool25_only": binary_transfer_one(train, ma, mb_lab, p25_pair)}
        for fname in ("F0_raw", "F2_no_em_37", "F3_typo_clean", "F6_stylo_prop70"):
            mask = mb_filters[fname] & mb["model"].isin(add_labs).values
            comb = pd.concat([p25_pair, mb.loc[mask, ["text", "model"]]], ignore_index=True)
            res_p["p25_plus_" + fname] = binary_transfer_one(train, ma, mb_lab, comb)
            if len(add_labs) == 2:
                res_p["alone_" + fname] = binary_transfer_one(train, ma, mb_lab, mb.loc[mask, ["text", "model"]])
        mb_pair_transfers[pname] = res_p
        print(f"  [mb pair transfer {pname}]: {res_p}", flush=True)
    results["markbarney_pair_transfers"] = mb_pair_transfers

    # 7. 종합 결합 전이 점검 (gemini-3.7·3.8: pool25 / pool30 + colajia + markbarney + 필터 조합)
    print("\n--- [4] 종합 결합 & Open Pool v18 분포 필터 전이 AUC 점검 ---", flush=True)
    comb_transfer = {}
    p30_g3738 = p30_clean[p30_clean["model"].isin(["gemini-3.7-flash", "gemini-3.8-flash"])][["text", "model"]]
    mb37_f2 = mb.loc[mb_f2 & (mb["model"] == "gemini-3.7-flash"), ["text", "model"]]
    mb37_f3 = mb.loc[mb_f3 & (mb["model"] == "gemini-3.7-flash"), ["text", "model"]]
    c0_f2_df = c0.loc[c0_f2, ["text", "model"]]
    c0_f3_df = c0.loc[c0_f3, ["text", "model"]]
    cj_f2_df = cj.loc[cj_f2 & cj["model"].isin(["gemini-3.7-flash", "gemini-3.8-flash"]), ["text", "model"]]
    cj_f3_df = cj.loc[cj_f3 & cj["model"].isin(["gemini-3.7-flash", "gemini-3.8-flash"]), ["text", "model"]]
    cj_f2_37 = cj.loc[cj_f2 & (cj["model"] == "gemini-3.7-flash"), ["text", "model"]]

    g3738_combos = {
        "pool25_only": p25_g3738,
        "pool30_v18_only": p30_g3738,
        "pool25 + c0_F2 + mb37_F2": pd.concat([p25_g3738, c0_f2_df, mb37_f2], ignore_index=True),
        "pool25 + c0_F3 + mb37_F3": pd.concat([p25_g3738, c0_f3_df, mb37_f3], ignore_index=True),
        "pool25 + cj_F2": pd.concat([p25_g3738, cj_f2_df], ignore_index=True),
        "pool30 + cj_F2": pd.concat([p30_g3738, cj_f2_df], ignore_index=True),
        "pool30 + cj_F2_37only + mb37_F2": pd.concat([p30_g3738, cj_f2_37, mb37_f2], ignore_index=True),
        "pool25 + c0_F2 + mb37_F2 + cj_F2": pd.concat([p25_g3738, c0_f2_df, mb37_f2, cj_f2_df], ignore_index=True),
        "pool25 + c0_F3 + mb37_F3 + cj_F3": pd.concat([p25_g3738, c0_f3_df, mb37_f3, cj_f3_df], ignore_index=True),
        "c0_F2 + mb37_F2 + cj_F2 (new_only)": pd.concat([c0_f2_df, mb37_f2, cj_f2_df], ignore_index=True),
    }
    comb_transfer["gemini_37_38"] = {}
    for cname, cdf in g3738_combos.items():
        r = binary_transfer_one(train, "gemini-3.7-flash", "gemini-3.8-flash", cdf)
        comb_transfer["gemini_37_38"][cname] = r
        print(f"  [3.7·3.8 {cname:38s}] {r}", flush=True)

    # Open Pool v18 자체의 reasoning / fidelity 소스 필터가 train 전이 AUC를 얼마나 올리는지 점검 (난제 쌍 3종)
    # 1) gpt-5.5 vs kimi-k3: all pool30 vs kimi reasoning==high + markbarney kimi
    p30_gk = p30_clean[p30_clean["model"].isin(["gpt-5.5", "kimi-k3"])]
    kimi_hi = p30_gk[(p30_gk["model"] == "gpt-5.5") | ((p30_gk["model"] == "kimi-k3") & (p30_gk["gen_reasoning"] == "high"))]
    mb_kimi_f2 = mb.loc[mb_f2 & (mb["model"] == "kimi-k3"), ["text", "model"]]
    comb_transfer["gpt55_kimi_k3_pool30_filter"] = {
        "pool30_all": binary_transfer_one(train, "gpt-5.5", "kimi-k3", p30_gk[["text", "model"]]),
        "pool30_kimi_high_only": binary_transfer_one(train, "gpt-5.5", "kimi-k3", kimi_hi[["text", "model"]]),
        "pool30_kimi_high + mb_kimi_F2": binary_transfer_one(train, "gpt-5.5", "kimi-k3", pd.concat([kimi_hi[["text", "model"]], mb_kimi_f2], ignore_index=True)),
        "pool30_all + mb_kimi_F2": binary_transfer_one(train, "gpt-5.5", "kimi-k3", pd.concat([p30_gk[["text", "model"]], mb_kimi_f2], ignore_index=True)),
    }
    print("  [gpt55·kimi pool30 filter]:", comb_transfer["gpt55_kimi_k3_pool30_filter"], flush=True)

    # 2) glm-5.3 vs glm-5.3-flash: all pool30 vs drop low-fid sources vs reasoning==default vs typo-clean
    p30_glm = p30_clean[p30_clean["model"].isin(["glm-5.3", "glm-5.3-flash"])].copy()
    bad_glm_src = {"kilupy/ntl-18-model-corpus", "hansamaqht/name-that-llm-glm-extra"}
    p30_glm_nobad = p30_glm[~p30_glm["source_dataset"].isin(bad_glm_src)]
    p30_glm_def = p30_glm_nobad[p30_glm_nobad["gen_reasoning"].isin(["default", "unknown"])]
    p30_glm_def_strict = p30_glm_nobad[p30_glm_nobad["gen_reasoning"] == "default"]
    comb_transfer["glm53_flash_pool30_filter"] = {
        "pool30_all": binary_transfer_one(train, "glm-5.3", "glm-5.3-flash", p30_glm[["text", "model"]]),
        "pool30_drop_kilupy_hansa": binary_transfer_one(train, "glm-5.3", "glm-5.3-flash", p30_glm_nobad[["text", "model"]]),
        "pool30_default_or_unk": binary_transfer_one(train, "glm-5.3", "glm-5.3-flash", p30_glm_def[["text", "model"]]),
        "pool30_default_only": binary_transfer_one(train, "glm-5.3", "glm-5.3-flash", p30_glm_def_strict[["text", "model"]]),
    }
    print("  [glm53·flash pool30 filter]:", comb_transfer["glm53_flash_pool30_filter"], flush=True)

    # 3) fable-5 vs glm-5.3 / glm-5.3-flash
    p30_fg53 = p30_clean[p30_clean["model"].isin(["claude-fable-5", "glm-5.3"])]
    p30_fg53_nobad = p30_fg53[~p30_fg53["source_dataset"].isin(bad_glm_src)]
    p30_fg53_def = p30_fg53_nobad[(p30_fg53_nobad["model"] == "claude-fable-5") | (p30_fg53_nobad["gen_reasoning"] == "default")]
    comb_transfer["fable5_glm53_pool30_filter"] = {
        "pool30_all": binary_transfer_one(train, "claude-fable-5", "glm-5.3", p30_fg53[["text", "model"]]),
        "pool30_drop_bad_glm": binary_transfer_one(train, "claude-fable-5", "glm-5.3", p30_fg53_nobad[["text", "model"]]),
        "pool30_glm_default_only": binary_transfer_one(train, "claude-fable-5", "glm-5.3", p30_fg53_def[["text", "model"]]),
    }
    print("  [fable5·glm53 pool30 filter]:", comb_transfer["fable5_glm53_pool30_filter"], flush=True)
    results["combined_and_pool30_transfers"] = comb_transfer

    # 8. 정제된 부분집합 parquet 저장 (새 디렉터리 data/aug_pairs/filtered_v12/)
    OUT_FILTERED_DIR.mkdir(parents=True, exist_ok=True)
    c0_out = c0.loc[c0_f2, ["id", "prompt_id", "batch", "model", "text", "n_words", "clean_pair", "sim_train_prompt", "max_cos_train", "stylo_p_train"]].copy()
    c0_out["pass_f3_typo"] = c0_f3[c0_f2]
    c0_out["pass_f6_prop70"] = c0_f6_70[c0_f2]
    c0_out.to_parquet(OUT_FILTERED_DIR / "c0nn1e_f2_filtered.parquet", index=False)

    cj_out = cj.loc[cj_f2, ["id", "prompt_id", "model", "text", "word_count", "register", "length_tier", "sim_train_prompt", "max_cos_train", "stylo_p_train"]].copy()
    cj_out["pass_f3_typo"] = cj_f3[cj_f2]
    cj_out["pass_f6_prop70"] = cj_f6_70[cj_f2]
    cj_out.to_parquet(OUT_FILTERED_DIR / "colajia_f2_filtered.parquet", index=False)

    # markbarney는 glm-5.3-flash 제외 권장(표지 포함)
    mb_keep = mb_f2 & (mb["model"].values != "glm-5.3-flash")
    mb_out = mb.loc[mb_keep, ["id", "prompt_id", "model", "text", "words", "reasoning_setting", "temperature", "sim_train_prompt", "max_cos_train", "stylo_p_train"]].copy()
    mb_out["pass_f3_typo"] = mb_f3[mb_keep]
    mb_out["pass_f6_prop70"] = mb_f6_70[mb_keep]
    mb_out.to_parquet(OUT_FILTERED_DIR / "markbarney_4labels_f2_filtered.parquet", index=False)

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(results, ensure_ascii=False, indent=2))
    print(f"\n저장 완료: {OUT_JSON} 및 {OUT_FILTERED_DIR}/ ({time.time()-t0:.1f}s, RSS={rss_gb():.2f}GB)", flush=True)
    print("== S5_V12_AUDIT_DONE ==", flush=True)


if __name__ == "__main__":
    main()
