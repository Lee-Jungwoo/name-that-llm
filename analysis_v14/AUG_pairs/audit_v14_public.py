"""S5 v14: 2026-11-30 이후 신규 공개 데이터셋 품질·누수·필터·전이 AUC 종합 점검.

대상:
1. adisak/kimi-k3-reasoning-passages (2026-12-02, CC BY 4.0, 4,516행: high 2,258 + low 2,258, Moonshot AI)
2. colajia/ntllm-vertex-gemini-aug v2 (2026-12-02, CC0-1.0, 5,597행: v1 3,498 + 신규 batch v2 2,099)

출력:
- data/aug_pairs/filtered_v14/adisak_kimi_k3_f2_filtered.parquet
- data/aug_pairs/filtered_v14/colajia_v2_f2_filtered.parquet
- out/aug_pairs/v14_public_audit.json

주의: Open Pool(>1GB) 로드하므로 반드시 expq로 제출.
"""
from __future__ import annotations

import gc
import json
import re
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "analysis_corpus"))
sys.path.insert(0, str(ROOT))
import common  # noqa: E402
from analysis_v12.AUG_pairs.eval_generated import (  # noqa: E402
    binary_transfer,
    build_4view,
    drift_auc,
    marker_summary,
    to_function,
    to_shape,
)
from analysis_v12.AUG_pairs.compare_nim_configs import pair_dz  # noqa: E402

LABELS = common.LABELS
L2I = common.L2I

END_PUNCT_RE = re.compile(r'[.!?]["”’\')\]]*\s*$')
MARKDOWN_RE = re.compile(r"(^|\n)\s*(#{1,6}\s|[-*+]\s|\d+\.\s|```|\*\*[^*\n]+\*\*)")
REFUSAL_RE = re.compile(r"\b(I cannot|I can't|I'm sorry|As an AI|I am unable to)\b", re.I)

OUT_DIR = ROOT / "data/aug_pairs/filtered_v14"
OUT_JSON = ROOT / "out/aug_pairs/v14_public_audit.json"


def hygiene_flags(texts: list[str]) -> pd.DataFrame:
    rows = []
    for s in texts:
        s = str(s or "").strip()
        ws = len(s.split())
        rows.append(
            {
                "n_words_calc": ws,
                "empty": ws == 0,
                "len_out": not (36 <= ws <= 275),
                "has_nl": "\n" in s,
                "has_refusal": bool(REFUSAL_RE.search(s)),
                "has_md": bool(MARKDOWN_RE.search(s)),
                "bad_end": not bool(END_PUNCT_RE.search(s)),
                "has_em": "—" in s,
                "has_spaced_em": " — " in s,
                "has_paren": "(" in s,
                "has_slash": "/" in s,
                "has_dquote": '"' in s,
                "has_digit": any(ch.isdigit() for ch in s),
            }
        )
    df = pd.DataFrame(rows)
    df["format_ok"] = (~df["empty"]) & (~df["len_out"]) & (~df["has_nl"]) & (~df["has_refusal"]) & (~df["has_md"]) & (~df["bad_end"])
    return df


def word_8grams(norm_text: str) -> set[tuple[str, ...]]:
    toks = norm_text.split()
    if len(toks) < 8:
        return set()
    return {tuple(toks[i : i + 8]) for i in range(len(toks) - 7)}


def main():
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("=== S5 v14 신규 공개 데이터(adisak kimi-k3, colajia v2) 종합 점검 ===", flush=True)

    # 1. train & 기존 풀 로드
    train = pd.read_csv(ROOT / "data/name-that-llm/train.csv")
    train["text"] = train["text"].astype(str)
    train["norm"] = train["text"].map(common.norm)
    tr_norms = set(train["norm"])
    tr_8g = set()
    for nt in train["norm"]:
        tr_8g.update(word_8grams(nt))

    pool18 = pd.read_parquet(ROOT / "data/open-pool/ntl_open_pool.parquet", columns=["text", "model"])
    pool18["text"] = pool18["text"].fillna("").astype(str)
    pool18["norm"] = pool18["text"].map(common.norm)
    p18_norms = set(pool18["norm"])

    # 누수 공간 (train + pool18, tau1=0.1840, tau5=0.2617)
    vec_lk = TfidfVectorizer(lowercase=True, stop_words="english", token_pattern=r"[a-z]{3,}", sublinear_tf=True, min_df=2, dtype=np.float32)
    vec_lk.fit(pd.concat([train["text"], pool18.loc[(pool18["model"].isin(LABELS)) & (~pool18["norm"].isin(tr_norms)), "text"]]))
    del pool18
    gc.collect()

    Xt_lk = vec_lk.transform(train["text"])
    pids = np.array(sorted(train["prompt_id"].unique()))
    pidx = np.searchsorted(pids, train["prompt_id"].values)
    sums = np.zeros((len(pids), Xt_lk.shape[1]), dtype=np.float32)
    for i in range(0, Xt_lk.shape[0], 300):
        np.add.at(sums, pidx[i : i + 300], Xt_lk[i : i + 300].toarray())
    C_tr = sums / np.maximum(np.linalg.norm(sums, axis=1, keepdims=True), 1e-9)

    # pool25 & pool30 로드
    pool25 = pd.read_parquet(ROOT / "out/pool_new_20261125/ntl_open_pool.parquet", columns=["text", "model"])
    pool25["text"] = pool25["text"].fillna("").astype(str)
    pool25["norm"] = pool25["text"].map(common.norm)
    p25_norms = set(pool25["norm"])
    p25_clean = pool25[(pool25["model"].isin(LABELS)) & (~pool25["norm"].isin(tr_norms))][["text", "model"]].reset_index(drop=True)
    del pool25
    gc.collect()

    pool30 = pd.read_parquet(
        ROOT / "data/aug_pairs/open_pool_20261130/ntl_open_pool.parquet",
        columns=["text", "model", "prompt_canon", "source_dataset", "gen_reasoning"],
    )
    pool30["text"] = pool30["text"].fillna("").astype(str)
    pool30["norm"] = pool30["text"].map(common.norm)
    p30_norms = set(pool30["norm"])
    p30_clean = pool30[(pool30["model"].isin(LABELS)) & (~pool30["norm"].isin(tr_norms))].reset_index(drop=True)
    del pool30
    gc.collect()

    # 기존 v12 정제 파일 norms
    mb_f2 = pd.read_parquet(ROOT / "data/aug_pairs/filtered_v12/markbarney_4labels_f2_filtered.parquet")
    c0_f2 = pd.read_parquet(ROOT / "data/aug_pairs/filtered_v12/c0nn1e_f2_filtered.parquet")
    cj1_f2 = pd.read_parquet(ROOT / "data/aug_pairs/filtered_v12/colajia_f2_filtered.parquet")
    mb_raw = pd.read_csv(ROOT / "data/aug_pairs/markbarney_five_models_1k/passages.csv", usecols=["text"])
    mb_norms = set(mb_raw["text"].astype(str).map(common.norm))
    del mb_raw

    # 라벨-무관 stylo_p_train 분류기 (docs/10과 동일)
    F_tr = np.array([common.stylo_feats(t) for t in train["text"]], dtype=np.float32)
    rng = np.random.default_rng(42)
    p25_prop_texts = []
    for l in LABELS:
        g = p25_clean[p25_clean["model"] == l]
        p25_prop_texts.extend(g.iloc[rng.choice(len(g), min(1000, len(g)), replace=False)]["text"].tolist())
    F_p25_prop = np.array([common.stylo_feats(t) for t in p25_prop_texts], dtype=np.float32)
    prop_clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.2, max_iter=2000, class_weight="balanced"))
    prop_clf.fit(np.vstack([F_tr, F_p25_prop]), np.r_[np.ones(len(F_tr)), np.zeros(len(F_p25_prop))])
    del F_tr, F_p25_prop, p25_prop_texts
    gc.collect()

    # train-only 18-class SVC & LR 학습 (충실도 점검용)
    print("[1/4] train-only 18-class SVC & LR 학습 중...", flush=True)
    y_tr = np.array([L2I[m] for m in train["model"]])
    sgkf = StratifiedGroupKFold(n_splits=5)

    # 4-view vectorizer는 train으로만 fit (docs/09, docs/10과 완전 동일 설정)
    def fit_4view_train(tr_texts: list[str]):
        specs = [
            (None, dict(analyzer="char", ngram_range=(3, 5), max_features=250_000, lowercase=False, min_df=2, sublinear_tf=True), 1.0),
            (None, dict(analyzer="word", token_pattern=r"\w+|[^\w\s]", ngram_range=(1, 2), max_features=150_000, lowercase=False, min_df=2, sublinear_tf=True), 0.7),
            (to_shape, dict(analyzer="char", ngram_range=(2, 6), max_features=60_000, lowercase=False, min_df=2, sublinear_tf=True), 0.5),
            (to_function, dict(analyzer="word", token_pattern=r"\S+", ngram_range=(1, 3), max_features=50_000, lowercase=False, min_df=2, sublinear_tf=True), 0.5),
        ]
        vecs = []
        blocks = []
        for fn, kw, w in specs:
            v = TfidfVectorizer(**kw)
            blocks.append(v.fit_transform([fn(t) for t in tr_texts] if fn else tr_texts) * w)
            vecs.append((fn, v, w))
        return vecs, sp.hstack(blocks, format="csr")

    def transform_4view(vecs, texts: list[str]):
        blocks = [v.transform([fn(t) for t in texts] if fn else texts) * w for fn, v, w in vecs]
        return sp.hstack(blocks, format="csr")

    vecs_4v, X_tr_4v = fit_4view_train(train["text"].tolist())
    oof_svc = np.zeros((len(train), len(LABELS)))
    for ti, vi in sgkf.split(X_tr_4v, y_tr, groups=train["prompt_id"]):
        oof_svc[vi] = LinearSVC(C=0.1, random_state=0).fit(X_tr_4v[ti], y_tr[ti]).decision_function(X_tr_4v[vi])
    tr_rec_svc = {LABELS[i]: float(np.mean(oof_svc.argmax(axis=1)[y_tr == i] == i)) for i in range(len(LABELS))}
    svc_full = LinearSVC(C=0.1, random_state=0).fit(X_tr_4v, y_tr)

    vw = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=100_000, sublinear_tf=True, lowercase=False)
    vc = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=3, max_features=200_000, sublinear_tf=True, lowercase=False)
    X_tr_lr = sp.hstack([vw.fit_transform(train["text"]), vc.fit_transform(train["text"])], format="csr")
    oof_lr = np.zeros(len(train), dtype=int)
    for ti, vi in sgkf.split(X_tr_lr, y_tr, groups=train["prompt_id"]):
        oof_lr[vi] = LogisticRegression(C=2.0, max_iter=2000).fit(X_tr_lr[ti], y_tr[ti]).predict(X_tr_lr[vi])
    tr_rec_lr = {LABELS[i]: float(np.mean(oof_lr[y_tr == i] == i)) for i in range(len(LABELS))}
    lr_full = LogisticRegression(C=2.0, max_iter=2000).fit(X_tr_lr, y_tr)
    del X_tr_4v, X_tr_lr
    gc.collect()

    def score_df(df_in: pd.DataFrame, name: str):
        df = df_in.copy()
        df["text"] = df["text"].fillna("").astype(str)
        df["norm"] = df["text"].map(common.norm)
        hy = hygiene_flags(df["text"].tolist())
        for c in hy.columns:
            df[c] = hy[c].values

        X_lk = vec_lk.transform(df["text"])
        df["sim_train_prompt"] = np.asarray(X_lk @ C_tr.T, dtype=np.float32).max(axis=1)
        df["max_cos_train"] = (X_lk @ Xt_lk.T).toarray().max(axis=1)

        ov8 = [len(word_8grams(nt) & tr_8g) for nt in df["norm"]]
        df["ov8_train"] = ov8

        F_ev = np.array([common.stylo_feats(t) for t in df["text"]], dtype=np.float32)
        df["stylo_p_train"] = prop_clf.predict_proba(F_ev)[:, 1]

        X_ev_4v = transform_4view(vecs_4v, df["text"].tolist())
        df["pred_svc"] = svc_full.decision_function(X_ev_4v).argmax(axis=1)
        X_ev_lr = sp.hstack([vw.transform(df["text"]), vc.transform(df["text"])], format="csr")
        df["pred_lr"] = lr_full.predict(X_ev_lr)

        dedup_info = {
            "rows": int(len(df)),
            "format_ok": int(df["format_ok"].sum()),
            "len_out": int(df["len_out"].sum()),
            "has_nl": int(df["has_nl"].sum()),
            "has_refusal": int(df["has_refusal"].sum()),
            "has_md": int(df["has_md"].sum()),
            "bad_end": int(df["bad_end"].sum()),
            "dup_internal": int(df["norm"].duplicated().sum()),
            "dup_train": int(df["norm"].isin(tr_norms).sum()),
            "dup_pool18": int(df["norm"].isin(p18_norms).sum()),
            "dup_pool25": int(df["norm"].isin(p25_norms).sum()),
            "dup_pool30": int(df["norm"].isin(p30_norms).sum()),
            "dup_markbarney": int(df["norm"].isin(mb_norms).sum()),
            "ov8_ge1": int((df["ov8_train"] >= 1).sum()),
            "ov8_ge2": int((df["ov8_train"] >= 2).sum()),
            "ov8_max": int(df["ov8_train"].max()) if len(df) else 0,
            "sim_ge_tau1": int((df["sim_train_prompt"] >= 0.1840).sum()),
            "sim_ge_tau5": int((df["sim_train_prompt"] >= 0.2617).sum()),
            "sim_max": round(float(df["sim_train_prompt"].max()), 4) if len(df) else 0.0,
            "cos_ge_030": int((df["max_cos_train"] >= 0.30).sum()),
            "cos_max": round(float(df["max_cos_train"].max()), 4) if len(df) else 0.0,
        }
        print(f"  [{name}] {dedup_info}", flush=True)
        return df, dedup_info

    def eval_subset(sub: pd.DataFrame, lab: str) -> dict:
        li = L2I[lab]
        tr_texts = train.loc[train["model"] == lab, "text"].tolist()
        n = len(sub)
        if n == 0:
            return {"n": 0}
        rec_s = float(np.mean(sub["pred_svc"].values == li))
        rec_l = float(np.mean(sub["pred_lr"].values == li))
        return {
            "n": int(n),
            "drift_auc": drift_auc(tr_texts, sub["text"].tolist()),
            "rec_svc": round(rec_s, 4),
            "fid_svc": round(rec_s / tr_rec_svc[lab], 3),
            "rec_lr": round(rec_l, 4),
            "fid_lr": round(rec_l / tr_rec_lr[lab], 3),
            "top4_svc": [(LABELS[k], round(v / n, 4)) for k, v in Counter(sub["pred_svc"].values).most_common(4)],
            "markers": marker_summary(sub["text"].tolist()),
        }

    # =========================================================================
    # 2. adisak/kimi-k3-reasoning-passages 점검
    # =========================================================================
    print("\n[2/4] adisak/kimi-k3-reasoning-passages 점검 중...", flush=True)
    ak_raw = pd.read_parquet(ROOT / "data/aug_pairs/adisak_kimi_k3_reasoning/kimi_k3_reasoning_passages.parquet")
    ak, ak_dedup = score_df(ak_raw, "adisak_kimi_k3")

    ak["pass_f1"] = (
        ak["format_ok"]
        & (~ak["norm"].duplicated())
        & (~ak["norm"].isin(tr_norms))
        & (~ak["norm"].isin(p30_norms))
        & (~ak["norm"].isin(mb_norms))
        & (ak["sim_train_prompt"] < 0.1840)
        & (ak["max_cos_train"] < 0.30)
    )
    # 비-GLM/비-Gemini(kimi-k3)에 대한 F2 = F1, F3 = F2 + no '(', '/', '"', digit
    ak["pass_f2"] = ak["pass_f1"]
    ak["pass_f3_typo"] = ak["pass_f2"] & (~ak["has_paren"]) & (~ak["has_slash"]) & (~ak["has_dquote"]) & (~ak["has_digit"])
    ak["pass_f6_prop70"] = False
    ak["pass_f6b_prop50"] = False
    for eff in ["high", "low"]:
        m = ak["pass_f2"] & (ak["reasoning_effort"] == eff)
        if m.sum() > 0:
            q30 = float(np.quantile(ak.loc[m, "stylo_p_train"], 0.30))
            q50 = float(np.quantile(ak.loc[m, "stylo_p_train"], 0.50))
            ak.loc[m, "pass_f6_prop70"] = ak.loc[m, "stylo_p_train"] >= q30
            ak.loc[m, "pass_f6b_prop50"] = ak.loc[m, "stylo_p_train"] >= q50

    ak_f2 = ak[ak["pass_f2"]].reset_index(drop=True)
    ak_save_cols = [
        "id", "pair_id", "model", "provider", "reasoning_effort", "domain", "topic",
        "target_words", "text", "n_words", "sim_train_prompt", "max_cos_train",
        "stylo_p_train", "pass_f3_typo", "pass_f6_prop70", "pass_f6b_prop50",
    ]
    ak_f2[ak_save_cols].to_parquet(OUT_DIR / "adisak_kimi_k3_f2_filtered.parquet", index=False)

    ak_metrics = {}
    for eff in ["high", "low"]:
        g = ak[ak["reasoning_effort"] == eff]
        ak_metrics[f"{eff}_F0_raw"] = eval_subset(g, "kimi-k3")
        ak_metrics[f"{eff}_F2"] = eval_subset(g[g["pass_f2"]], "kimi-k3")
        ak_metrics[f"{eff}_F3_typo"] = eval_subset(g[g["pass_f3_typo"]], "kimi-k3")
        ak_metrics[f"{eff}_F6_prop70"] = eval_subset(g[g["pass_f6_prop70"]], "kimi-k3")
        ak_metrics[f"{eff}_F6b_prop50"] = eval_subset(g[g["pass_f6b_prop50"]], "kimi-k3")
    for k, v in ak_metrics.items():
        print(f"  [adisak {k:18s}] n={v['n']:4d} | drift={v['drift_auc']} | fid_svc={v['fid_svc']} | fid_lr={v['fid_lr']}", flush=True)

    # high vs low paired dz
    piv_hi = ak[ak["reasoning_effort"] == "high"].set_index("pair_id")["text"]
    piv_lo = ak[ak["reasoning_effort"] == "low"].set_index("pair_id")["text"]
    common_pids = sorted(set(piv_hi.index) & set(piv_lo.index))
    ak_pair_dz = pair_dz([piv_hi.loc[p] for p in common_pids], [piv_lo.loc[p] for p in common_pids])

    # gpt-5.5 vs kimi-k3 이진 전이 AUC
    p30_kimi_hi = p30_clean[(p30_clean["model"] != "kimi-k3") | (p30_clean["gen_reasoning"] == "high")][["text", "model"]]
    mb_kimi_f2 = mb_f2[mb_f2["model"] == "kimi-k3"][["text", "model"]]
    ak_hi_f2 = ak[(ak["reasoning_effort"] == "high") & ak["pass_f2"]][["text", "model"]]
    ak_hi_f3 = ak[(ak["reasoning_effort"] == "high") & ak["pass_f3_typo"]][["text", "model"]]
    ak_hi_f6 = ak[(ak["reasoning_effort"] == "high") & ak["pass_f6_prop70"]][["text", "model"]]
    ak_hi_f6b = ak[(ak["reasoning_effort"] == "high") & ak["pass_f6b_prop50"]][["text", "model"]]
    ak_lo_f2 = ak[(ak["reasoning_effort"] == "low") & ak["pass_f2"]][["text", "model"]]
    ak_all_f2 = ak[ak["pass_f2"]][["text", "model"]]

    kimi_transfers = {
        "pool30_full": binary_transfer(train, "gpt-5.5", "kimi-k3", p30_clean[["text", "model"]]),
        "pool30_kimi_high_only": binary_transfer(train, "gpt-5.5", "kimi-k3", p30_kimi_hi),
        "pool30_hi_plus_mb_F2": binary_transfer(train, "gpt-5.5", "kimi-k3", pd.concat([p30_kimi_hi, mb_kimi_f2], ignore_index=True)),
        "pool30_hi_plus_adisak_hi_F2": binary_transfer(train, "gpt-5.5", "kimi-k3", pd.concat([p30_kimi_hi, ak_hi_f2], ignore_index=True)),
        "pool30_hi_plus_mb_plus_adisak_hi_F2": binary_transfer(train, "gpt-5.5", "kimi-k3", pd.concat([p30_kimi_hi, mb_kimi_f2, ak_hi_f2], ignore_index=True)),
        "pool30_hi_plus_mb_plus_adisak_hi_F3": binary_transfer(train, "gpt-5.5", "kimi-k3", pd.concat([p30_kimi_hi, mb_kimi_f2, ak_hi_f3], ignore_index=True)),
        "pool30_hi_plus_mb_plus_adisak_hi_F6_70": binary_transfer(train, "gpt-5.5", "kimi-k3", pd.concat([p30_kimi_hi, mb_kimi_f2, ak_hi_f6], ignore_index=True)),
        "pool30_hi_plus_mb_plus_adisak_hi_F6b_50": binary_transfer(train, "gpt-5.5", "kimi-k3", pd.concat([p30_kimi_hi, mb_kimi_f2, ak_hi_f6b], ignore_index=True)),
        "pool30_hi_plus_mb_plus_adisak_lo_F2_negctrl": binary_transfer(train, "gpt-5.5", "kimi-k3", pd.concat([p30_kimi_hi, mb_kimi_f2, ak_lo_f2], ignore_index=True)),
        "pool30_hi_plus_mb_plus_adisak_all_F2": binary_transfer(train, "gpt-5.5", "kimi-k3", pd.concat([p30_kimi_hi, mb_kimi_f2, ak_all_f2], ignore_index=True)),
        "pool30_full_plus_adisak_hi_F2": binary_transfer(train, "gpt-5.5", "kimi-k3", pd.concat([p30_clean[["text", "model"]], ak_hi_f2], ignore_index=True)),
    }
    print("  [transfer gpt-5.5 vs kimi-k3]")
    for k, v in kimi_transfers.items():
        print(f"    {k:44s}: {v}", flush=True)

    # =========================================================================
    # 3. colajia/ntllm-vertex-gemini-aug v2 점검 (batch v1 vs v2)
    # =========================================================================
    print("\n[3/4] colajia/ntllm-vertex-gemini-aug v2 점검 중...", flush=True)
    cj_raw = pd.read_parquet(ROOT / "data/aug_pairs/colajia_vertex_gemini_aug_v2/synth_gemini_aug_v2.parquet")
    cj1_norms = set(cj_raw[cj_raw["batch"] == "v1"]["text"].astype(str).map(common.norm))
    cj_v2_only = cj_raw[cj_raw["batch"] == "v2"].reset_index(drop=True)
    cj2, cj2_dedup = score_df(cj_v2_only, "colajia_batch_v2")
    cj2_dedup["dup_colajia_v1"] = int(cj2["norm"].isin(cj1_norms).sum())

    cj2["pass_f1"] = (
        cj2["format_ok"]
        & (~cj2["norm"].duplicated())
        & (~cj2["norm"].isin(tr_norms))
        & (~cj2["norm"].isin(p30_norms))
        & (~cj2["norm"].isin(cj1_norms))
        & (cj2["sim_train_prompt"] < 0.1840)
        & (cj2["max_cos_train"] < 0.30)
    )
    cj2["pass_f2"] = cj2["pass_f1"] & (~cj2["has_em"])
    cj2["pass_f3_typo"] = cj2["pass_f2"] & (~cj2["has_paren"]) & (~cj2["has_slash"]) & (~cj2["has_dquote"]) & (~cj2["has_digit"])
    cj2["pass_f6_prop70"] = False
    cj2["pass_f6b_prop50"] = False
    for mlab in cj2["model"].unique():
        m = cj2["pass_f2"] & (cj2["model"] == mlab)
        if m.sum() > 0:
            q30 = float(np.quantile(cj2.loc[m, "stylo_p_train"], 0.30))
            q50 = float(np.quantile(cj2.loc[m, "stylo_p_train"], 0.50))
            cj2.loc[m, "pass_f6_prop70"] = cj2.loc[m, "stylo_p_train"] >= q30
            cj2.loc[m, "pass_f6b_prop50"] = cj2.loc[m, "stylo_p_train"] >= q50

    cj2_f2 = cj2[cj2["pass_f2"]].reset_index(drop=True)
    cj2_save_cols = [
        "id", "prompt_id", "text", "model", "word_count", "register", "length_tier", "batch",
        "sim_train_prompt", "max_cos_train", "stylo_p_train", "pass_f3_typo", "pass_f6_prop70", "pass_f6b_prop50",
    ]
    cj2_f2[cj2_save_cols].to_parquet(OUT_DIR / "colajia_v2_f2_filtered.parquet", index=False)

    cj2_metrics = {}
    for mlab in ["gemini-3.7-flash", "gemini-3.8-flash", "gemini-3.1-pro-preview"]:
        g = cj2[cj2["model"] == mlab]
        for fname, col in [("F0_raw", None), ("F2", "pass_f2"), ("F3_typo", "pass_f3_typo"), ("F6_prop70", "pass_f6_prop70"), ("F6b_prop50", "pass_f6b_prop50")]:
            sub = g if col is None else g[g[col]]
            cj2_metrics[f"{mlab}_{fname}"] = eval_subset(sub, mlab)
            v = cj2_metrics[f"{mlab}_{fname}"]
            print(f"  [colajia_v2 {mlab:22s} {fname:10s}] n={v['n']:4d} | drift={v['drift_auc']} | fid_svc={v['fid_svc']} | fid_lr={v['fid_lr']}", flush=True)

    # colajia v2 matched pair dz (3.7 vs 3.8)
    cj2_37 = cj2_f2[cj2_f2["model"] == "gemini-3.7-flash"].set_index("prompt_id")["text"]
    cj2_38 = cj2_f2[cj2_f2["model"] == "gemini-3.8-flash"].set_index("prompt_id")["text"]
    cp = sorted(set(cj2_37.index) & set(cj2_38.index))
    cj2_pair_dz = pair_dz([cj2_37.loc[p] for p in cp], [cj2_38.loc[p] for p in cp])

    # gemini-3.7 vs 3.8 이진 전이 AUC
    mb37_f2 = mb_f2[mb_f2["model"] == "gemini-3.7-flash"][["text", "model"]]
    cj1_37_f2 = cj1_f2[cj1_f2["model"] == "gemini-3.7-flash"][["text", "model"]]
    cj2_37_f2 = cj2_f2[cj2_f2["model"] == "gemini-3.7-flash"][["text", "model"]]
    cj2_both_f2 = cj2_f2[cj2_f2["model"].isin(["gemini-3.7-flash", "gemini-3.8-flash"])][["text", "model"]]
    cj2_both_f6 = cj2_f2[cj2_f2["pass_f6_prop70"] & cj2_f2["model"].isin(["gemini-3.7-flash", "gemini-3.8-flash"])][["text", "model"]]
    cj2_37_f6 = cj2_f2[cj2_f2["pass_f6_prop70"] & (cj2_f2["model"] == "gemini-3.7-flash")][["text", "model"]]

    g37_transfers = {
        "pool30_only": binary_transfer(train, "gemini-3.7-flash", "gemini-3.8-flash", p30_clean[["text", "model"]]),
        "colajia_v2_both_F2_alone": binary_transfer(train, "gemini-3.7-flash", "gemini-3.8-flash", cj2_both_f2),
        "pool30_plus_cj2_both_F2": binary_transfer(train, "gemini-3.7-flash", "gemini-3.8-flash", pd.concat([p30_clean[["text", "model"]], cj2_both_f2], ignore_index=True)),
        "pool30_plus_cj2_both_F6": binary_transfer(train, "gemini-3.7-flash", "gemini-3.8-flash", pd.concat([p30_clean[["text", "model"]], cj2_both_f6], ignore_index=True)),
        "pool30_plus_cj2_37only_F2": binary_transfer(train, "gemini-3.7-flash", "gemini-3.8-flash", pd.concat([p30_clean[["text", "model"]], cj2_37_f2], ignore_index=True)),
        "pool30_plus_cj2_37only_F6": binary_transfer(train, "gemini-3.7-flash", "gemini-3.8-flash", pd.concat([p30_clean[["text", "model"]], cj2_37_f6], ignore_index=True)),
        "pool30_plus_cj1_37_mb37_v12best": binary_transfer(train, "gemini-3.7-flash", "gemini-3.8-flash", pd.concat([p30_clean[["text", "model"]], cj1_37_f2, mb37_f2], ignore_index=True)),
        "pool30_plus_cj1_cj2_37_mb37": binary_transfer(train, "gemini-3.7-flash", "gemini-3.8-flash", pd.concat([p30_clean[["text", "model"]], cj1_37_f2, cj2_37_f2, mb37_f2], ignore_index=True)),
        "pool30_plus_cj2_both_mb37": binary_transfer(train, "gemini-3.7-flash", "gemini-3.8-flash", pd.concat([p30_clean[["text", "model"]], cj2_both_f2, mb37_f2], ignore_index=True)),
    }
    print("  [transfer gemini-3.7 vs 3.8]")
    for k, v in g37_transfers.items():
        print(f"    {k:44s}: {v}", flush=True)

    # =========================================================================
    # 4. H9 교훈 점검: 제공처 균형 짝(same-prompt matched pairs) 기준선 비교
    # =========================================================================
    print("\n[4/4] 같은 프롬프트 짝(matched-pair) 전용 전이 AUC 점검...", flush=True)
    # Open Pool v18에서 같은 prompt_canon에 두 모델이 모두 있는 짝만 추출
    matched_stats = {}
    for pair_name, a, b in [
        ("gemini_37_38", "gemini-3.7-flash", "gemini-3.8-flash"),
        ("glm_53_flash", "glm-5.3", "glm-5.3-flash"),
        ("fable_glm53", "claude-fable-5", "glm-5.3"),
        ("fable_glm53flash", "claude-fable-5", "glm-5.3-flash"),
        ("gpt55_kimi", "gpt-5.5", "kimi-k3"),
    ]:
        sub = p30_clean[p30_clean["model"].isin([a, b]) & (p30_clean["prompt_canon"].fillna("") != "")].copy()
        if pair_name == "gpt55_kimi":
            sub = sub[(sub["model"] != "kimi-k3") | (sub["gen_reasoning"] == "high")]
        pa_pids = set(sub[sub["model"] == a]["prompt_canon"])
        pb_pids = set(sub[sub["model"] == b]["prompt_canon"])
        both_pids = pa_pids & pb_pids
        sub_m = sub[sub["prompt_canon"].isin(both_pids)].drop_duplicates(["prompt_canon", "model"])[["text", "model"]]
        # 같은 소스(same-source) matched pair만
        sub_ss = sub.copy()
        sub_ss["ps"] = sub_ss["prompt_canon"].astype(str) + "||" + sub_ss["source_dataset"].astype(str)
        pa_ps = set(sub_ss[sub_ss["model"] == a]["ps"])
        pb_ps = set(sub_ss[sub_ss["model"] == b]["ps"])
        both_ps = pa_ps & pb_ps
        sub_ssm = sub_ss[sub_ss["ps"].isin(both_ps)].drop_duplicates(["ps", "model"])[["text", "model"]]
        matched_stats[pair_name] = {
            "n_matched_prompts": int(len(both_pids)),
            "matched_prompt_transfer": binary_transfer(train, a, b, sub_m) if len(both_pids) >= 50 else None,
            "n_same_source_matched": int(len(both_ps)),
            "same_source_matched_transfer": binary_transfer(train, a, b, sub_ssm) if len(both_ps) >= 50 else None,
        }
        print(f"  [matched {pair_name:18s}] both_prompts={len(both_pids):5d} {matched_stats[pair_name]['matched_prompt_transfer']} | same_src={len(both_ps):5d} {matched_stats[pair_name]['same_source_matched_transfer']}", flush=True)

    out = {
        "adisak_kimi_k3": {
            "dedup_leak": ak_dedup,
            "metrics": ak_metrics,
            "high_vs_low_pair_dz": ak_pair_dz,
            "transfers_gpt55_kimi": kimi_transfers,
            "output_parquet": "data/aug_pairs/filtered_v14/adisak_kimi_k3_f2_filtered.parquet",
        },
        "colajia_v2": {
            "dedup_leak": cj2_dedup,
            "metrics": cj2_metrics,
            "pair_dz_37_38": cj2_pair_dz,
            "transfers_g37_38": g37_transfers,
            "output_parquet": "data/aug_pairs/filtered_v14/colajia_v2_f2_filtered.parquet",
        },
        "matched_pair_baselines_pool30": matched_stats,
        "elapsed_s": round(time.time() - t0, 1),
    }
    OUT_JSON.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n완료 ({time.time()-t0:.1f}s) -> {OUT_JSON}")
    print("== S5_V14_PUBLIC_AUDIT_DONE ==", flush=True)


if __name__ == "__main__":
    main()
