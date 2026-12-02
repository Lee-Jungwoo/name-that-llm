"""S5 v14: ystsuji/ntl-stage1-pool-union-meta (2026-12-02, CC BY-SA 4.0) 신규 행 전수 품질·누수·전이 AUC 점검.

대상(pool_origin 중 Open Pool v16 외 신규 출처 3종, 총 72,829행):
1. claude_code_gen (15,113행: claude-fable-5 3,020 + opus-4-6/4-8/5 + sonnet-5, Claude Code --effort high)
2. nlm_pool_v5 (22,584행 중 pool30 미포함 신규 행: glm-5.3, glm-5.3-flash, gemini-3.7/3.8, gpt-5.5, kimi-k3 등)
3. openai_codex_gen (35,132행: gpt-5.6-luna/sol/terra + gpt-6-astra, Codex)

출력:
- data/aug_pairs/filtered_v14/ystsuji_claude_code_f2_filtered.parquet
- data/aug_pairs/filtered_v14/ystsuji_nlm_v5_novel_f2_filtered.parquet
- data/aug_pairs/filtered_v14/ystsuji_openai_codex_f2_filtered.parquet
- out/aug_pairs/v14_ystsuji_audit.json

주의: pool30 + 72k행 처리(>1GB) -> 반드시 expq로 제출.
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
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "analysis_corpus"))
sys.path.insert(0, str(ROOT))
import common  # noqa: E402
from analysis_v12.AUG_pairs.eval_generated import (  # noqa: E402
    binary_transfer,
    drift_auc,
    marker_summary,
    to_function,
    to_shape,
)

LABELS = common.LABELS
L2I = common.L2I
END_PUNCT_RE = re.compile(r'[.!?]["”’\')\]]*\s*$')
MARKDOWN_RE = re.compile(r"(^|\n)\s*(#{1,6}\s|[-*+]\s|\d+\.\s|```|\*\*[^*\n]+\*\*)")
REFUSAL_RE = re.compile(r"\b(I cannot|I can't|I'm sorry|As an AI|I am unable to)\b", re.I)

OUT_DIR = ROOT / "data/aug_pairs/filtered_v14"
OUT_JSON = ROOT / "out/aug_pairs/v14_ystsuji_audit.json"

LOW_FID_BY_MODEL = {
    "gemini-3.7-flash": {"prvsiyan/prvsiyans-extended-name-that-llm-dataset"},
    "gemini-3.8-flash": {"adurey/ntl-proxy-gen-20261031", "bingli283/ntl-gen-pilot-v1", "kilupy/ntl-18-model-corpus"},
    "glm-5.3": {"kilupy/ntl-18-model-corpus", "hansamaqht/name-that-llm-glm-extra"},
    "glm-5.3-flash": {"kilupy/ntl-18-model-corpus", "hansamaqht/name-that-llm-glm-extra"},
    "claude-fable-5": {"bingli283/ntl-gen-pilot-v1"},
    "gpt-5.5": {"kilupy/ntl-18-model-corpus"},
    "kimi-k3": {"kilupy/ntl-18-model-corpus"},
}


def hygiene_flags(texts: list[str]) -> pd.DataFrame:
    rows = []
    for s in texts:
        s = str(s or "").strip()
        ws = len(s.split())
        rows.append(
            {
                "n_words_calc": ws,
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
    df["format_ok"] = (~df["len_out"]) & (~df["has_nl"]) & (~df["has_refusal"]) & (~df["has_md"]) & (~df["bad_end"])
    return df


def main():
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("=== S5 v14 ystsuji/ntl-stage1-pool-union-meta 신규 행 종합 점검 ===", flush=True)

    train = pd.read_csv(ROOT / "data/name-that-llm/train.csv")
    train["text"] = train["text"].astype(str)
    train["norm"] = train["text"].map(common.norm)
    tr_norms = set(train["norm"])

    # 누수 공간 (train + pool18)
    pool18 = pd.read_parquet(ROOT / "data/open-pool/ntl_open_pool.parquet", columns=["text", "model"])
    pool18["text"] = pool18["text"].fillna("").astype(str)
    pool18["norm"] = pool18["text"].map(common.norm)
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

    # pool30 및 기존 외부 데이터 norms
    pool30 = pd.read_parquet(
        ROOT / "data/aug_pairs/open_pool_20261130/ntl_open_pool.parquet",
        columns=[
            "text", "model", "prompt_canon", "source_dataset", "gen_reasoning",
            "max_sim_train_prompt", "max_cos_train", "flag_near_train_prompt", "flag_train_prompt_regen",
        ],
    )
    pool30["text"] = pool30["text"].fillna("").astype(str)
    pool30["norm"] = pool30["text"].map(common.norm)
    p30_norms = set(pool30["norm"])
    p30_valid = pool30[(pool30["model"].isin(LABELS)) & (~pool30["norm"].isin(tr_norms))].reset_index(drop=True)
    del pool30
    gc.collect()

    # 기존 외부 파일 norms (중복 차단)
    extra_norms = set()
    for p, col in [
        (ROOT / "data/aug_pairs/markbarney_five_models_1k/passages.csv", "text"),
        (ROOT / "data/aug_pairs/c0nn1e_gemini_37_38/generations.csv", "text"),
        (ROOT / "data/aug_pairs/adisak_kimi_k3_reasoning/kimi_k3_reasoning_passages.parquet", "text"),
    ]:
        if p.exists():
            d = pd.read_csv(p, usecols=[col]) if p.suffix == ".csv" else pd.read_parquet(p, columns=[col])
            extra_norms.update(d[col].fillna("").astype(str).map(common.norm))

    # 라벨-무관 stylo_p_train 분류기
    print("[1/4] stylo_p_train 및 train-only 18-class SVC/LR 학습 중...", flush=True)
    F_tr = np.array([common.stylo_feats(t) for t in train["text"]], dtype=np.float32)
    rng = np.random.default_rng(42)
    prop_texts = []
    for l in LABELS:
        g = p30_valid[p30_valid["model"] == l]
        prop_texts.extend(g.iloc[rng.choice(len(g), min(1000, len(g)), replace=False)]["text"].tolist())
    F_p_sub = np.array([common.stylo_feats(t) for t in prop_texts], dtype=np.float32)
    prop_clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.2, max_iter=2000, class_weight="balanced"))
    prop_clf.fit(np.vstack([F_tr, F_p_sub]), np.r_[np.ones(len(F_tr)), np.zeros(len(F_p_sub))])
    del F_tr, F_p_sub, prop_texts
    gc.collect()

    # train-only 4-view SVC + LR
    y_tr = np.array([L2I[m] for m in train["model"]])
    sgkf = StratifiedGroupKFold(n_splits=5)
    specs = [
        (None, dict(analyzer="char", ngram_range=(3, 5), max_features=250_000, lowercase=False, min_df=2, sublinear_tf=True), 1.0),
        (None, dict(analyzer="word", token_pattern=r"\w+|[^\w\s]", ngram_range=(1, 2), max_features=150_000, lowercase=False, min_df=2, sublinear_tf=True), 0.7),
        (to_shape, dict(analyzer="char", ngram_range=(2, 6), max_features=60_000, lowercase=False, min_df=2, sublinear_tf=True), 0.5),
        (to_function, dict(analyzer="word", token_pattern=r"\S+", ngram_range=(1, 3), max_features=50_000, lowercase=False, min_df=2, sublinear_tf=True), 0.5),
    ]
    vecs_4v = []
    blocks_tr = []
    for fn, kw, w in specs:
        v = TfidfVectorizer(**kw)
        blocks_tr.append(v.fit_transform([fn(t) for t in train["text"]] if fn else train["text"]) * w)
        vecs_4v.append((fn, v, w))
    X_tr_4v = sp.hstack(blocks_tr, format="csr")
    oof_svc = np.zeros((len(train), len(LABELS)))
    for ti, vi in sgkf.split(X_tr_4v, y_tr, groups=train["prompt_id"]):
        oof_svc[vi] = LinearSVC(C=0.1, random_state=0).fit(X_tr_4v[ti], y_tr[ti]).decision_function(X_tr_4v[vi])
    tr_rec_svc = {LABELS[i]: float(np.mean(oof_svc.argmax(axis=1)[y_tr == i] == i)) for i in range(len(LABELS))}
    svc_full = LinearSVC(C=0.1, random_state=0).fit(X_tr_4v, y_tr)
    del X_tr_4v, blocks_tr
    gc.collect()

    vw = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=100_000, sublinear_tf=True, lowercase=False)
    vc = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=3, max_features=200_000, sublinear_tf=True, lowercase=False)
    X_tr_lr = sp.hstack([vw.fit_transform(train["text"]), vc.fit_transform(train["text"])], format="csr")
    oof_lr = np.zeros(len(train), dtype=int)
    for ti, vi in sgkf.split(X_tr_lr, y_tr, groups=train["prompt_id"]):
        oof_lr[vi] = LogisticRegression(C=2.0, max_iter=2000).fit(X_tr_lr[ti], y_tr[ti]).predict(X_tr_lr[vi])
    tr_rec_lr = {LABELS[i]: float(np.mean(oof_lr[y_tr == i] == i)) for i in range(len(LABELS))}
    lr_full = LogisticRegression(C=2.0, max_iter=2000).fit(X_tr_lr, y_tr)
    del X_tr_lr
    gc.collect()

    # ystsuji 로드 (신규 origin 3종만)
    print("\n[2/4] ystsuji 신규 3종 로드 및 중복·누수·충실도 점수화 중...", flush=True)
    y_cols = [
        "id", "text", "model", "lab", "n_words", "pool_origin", "source", "pool_license",
        "prompt_canon", "gen_reasoning", "gen_route", "gen_served_model", "gen_date",
        "flag_kb_proxy_after_ruling", "flag_gemini37_routing_risk",
    ]
    ys_all = pd.read_parquet(ROOT / "data/aug_pairs/ystsuji_pool_union/ntl_stage1_pool_union.parquet", columns=y_cols)
    ys = ys_all[ys_all["pool_origin"].isin(["claude_code_gen", "nlm_pool_v5", "openai_codex_gen"])].copy().reset_index(drop=True)
    del ys_all
    gc.collect()

    ys["text"] = ys["text"].fillna("").astype(str)
    ys["norm"] = ys["text"].map(common.norm)
    ys["dup_train"] = ys["norm"].isin(tr_norms)
    ys["dup_pool30"] = ys["norm"].isin(p30_norms)
    ys["dup_extra"] = ys["norm"].isin(extra_norms)
    ys["dup_internal"] = ys["norm"].duplicated()

    origin_dedup = {}
    for orig, g in ys.groupby("pool_origin"):
        novel_mask = (~g["dup_train"]) & (~g["dup_pool30"]) & (~g["dup_extra"]) & (~g["dup_internal"])
        origin_dedup[orig] = {
            "raw_rows": int(len(g)),
            "dup_train": int(g["dup_train"].sum()),
            "dup_pool30": int(g["dup_pool30"].sum()),
            "dup_extra": int(g["dup_extra"].sum()),
            "novel_rows": int(novel_mask.sum()),
            "novel_by_model": g.loc[novel_mask, "model"].value_counts().to_dict(),
        }
        print(f"  [origin={orig}] raw={len(g)}, dup_pool30={int(g['dup_pool30'].sum())}, dup_extra={int(g['dup_extra'].sum())}, novel={int(novel_mask.sum())}", flush=True)

    ys_nov = ys[(~ys["dup_train"]) & (~ys["dup_pool30"]) & (~ys["dup_extra"]) & (~ys["dup_internal"])].copy().reset_index(drop=True)
    del ys
    gc.collect()

    # 위생·누수·stylo·SVC/LR 청크 처리(메모리 절감)
    hy = hygiene_flags(ys_nov["text"].tolist())
    for c in hy.columns:
        ys_nov[c] = hy[c].values

    n_nov = len(ys_nov)
    sim_arr = np.zeros(n_nov, dtype=np.float32)
    cos_arr = np.zeros(n_nov, dtype=np.float32)
    stylo_arr = np.zeros(n_nov, dtype=np.float32)
    pred_svc = np.zeros(n_nov, dtype=np.int32)
    pred_lr = np.zeros(n_nov, dtype=np.int32)

    chunk = 8000
    for st in range(0, n_nov, chunk):
        ed = min(st + chunk, n_nov)
        texts_c = ys_nov["text"].iloc[st:ed].tolist()
        X_lk = vec_lk.transform(texts_c)
        sim_arr[st:ed] = np.asarray(X_lk @ C_tr.T, dtype=np.float32).max(axis=1)
        cos_arr[st:ed] = (X_lk @ Xt_lk.T).toarray().max(axis=1)
        F_c = np.array([common.stylo_feats(t) for t in texts_c], dtype=np.float32)
        stylo_arr[st:ed] = prop_clf.predict_proba(F_c)[:, 1]
        X_4v = sp.hstack([v.transform([fn(t) for t in texts_c] if fn else texts_c) * w for fn, v, w in vecs_4v], format="csr")
        pred_svc[st:ed] = svc_full.decision_function(X_4v).argmax(axis=1)
        X_lr = sp.hstack([vw.transform(texts_c), vc.transform(texts_c)], format="csr")
        pred_lr[st:ed] = lr_full.predict(X_lr)
        del X_lk, F_c, X_4v, X_lr
        gc.collect()

    ys_nov["sim_train_prompt"] = sim_arr
    ys_nov["max_cos_train"] = cos_arr
    ys_nov["stylo_p_train"] = stylo_arr
    ys_nov["pred_svc"] = pred_svc
    ys_nov["pred_lr"] = pred_lr

    # F2 필터 (형식 + 누수 + Gemini em dash 제외)
    is_gem = ys_nov["model"].str.startswith("gemini-")
    is_glm = ys_nov["model"].isin(["glm-5.3", "glm-5.3-flash"])
    ys_nov["pass_f2"] = (
        ys_nov["format_ok"]
        & (ys_nov["sim_train_prompt"] < 0.1840)
        & (ys_nov["max_cos_train"] < 0.30)
        & (~(is_gem & ys_nov["has_em"]))
    )
    ys_nov["pass_f3_typo"] = ys_nov["pass_f2"] & np.where(
        is_glm,
        (~ys_nov["has_paren"]) & (~ys_nov["has_slash"]) & (~ys_nov["has_spaced_em"]),
        (~ys_nov["has_paren"]) & (~ys_nov["has_slash"]) & (~ys_nov["has_dquote"]) & (~ys_nov["has_digit"]),
    )
    ys_nov["pass_f6_prop70"] = False
    ys_nov["pass_f6b_prop50"] = False
    for (orig, mlab), idx in ys_nov[ys_nov["pass_f2"]].groupby(["pool_origin", "model"]).groups.items():
        vals = ys_nov.loc[idx, "stylo_p_train"].values
        if len(vals) >= 10:
            ys_nov.loc[idx, "pass_f6_prop70"] = vals >= float(np.quantile(vals, 0.30))
            ys_nov.loc[idx, "pass_f6b_prop50"] = vals >= float(np.quantile(vals, 0.50))

    # 정제 parquet 저장 (origin별 3파일)
    save_cols = [
        "id", "prompt_canon", "model", "lab", "text", "n_words_calc",
        "pool_origin", "source", "pool_license", "gen_reasoning", "gen_route", "gen_served_model",
        "sim_train_prompt", "max_cos_train", "stylo_p_train",
        "pass_f3_typo", "pass_f6_prop70", "pass_f6b_prop50",
    ]
    for orig, fname in [
        ("claude_code_gen", "ystsuji_claude_code_f2_filtered.parquet"),
        ("nlm_pool_v5", "ystsuji_nlm_v5_novel_f2_filtered.parquet"),
        ("openai_codex_gen", "ystsuji_openai_codex_f2_filtered.parquet"),
    ]:
        sub_s = ys_nov[(ys_nov["pool_origin"] == orig) & ys_nov["pass_f2"]][save_cols].reset_index(drop=True)
        sub_s.to_parquet(OUT_DIR / fname, index=False)
        print(f"  저장: {fname} (rows={len(sub_s)})", flush=True)

    # =========================================================================
    # 3. 모델·출처별 문체/충실도/드리프트 평가
    # =========================================================================
    print("\n[3/4] 출처·라벨별 충실도 및 drift AUC 평가 중...", flush=True)
    def eval_group(sub: pd.DataFrame, lab: str) -> dict:
        if len(sub) < 20:
            return {"n": int(len(sub))}
        li = L2I[lab]
        tr_texts = train.loc[train["model"] == lab, "text"].tolist()
        rec_s = float(np.mean(sub["pred_svc"].values == li))
        rec_l = float(np.mean(sub["pred_lr"].values == li))
        return {
            "n": int(len(sub)),
            "drift_auc": drift_auc(tr_texts, sub["text"].tolist()),
            "rec_svc": round(rec_s, 4),
            "fid_svc": round(rec_s / tr_rec_svc[lab], 3),
            "rec_lr": round(rec_l, 4),
            "fid_lr": round(rec_l / tr_rec_lr[lab], 3),
            "top3_svc": [(LABELS[k], round(v / len(sub), 4)) for k, v in Counter(sub["pred_svc"].values).most_common(3)],
            "markers": marker_summary(sub["text"].tolist()),
        }

    metrics_by_origin = {}
    for orig in ["claude_code_gen", "nlm_pool_v5", "openai_codex_gen"]:
        metrics_by_origin[orig] = {}
        g_o = ys_nov[(ys_nov["pool_origin"] == orig) & ys_nov["pass_f2"]]
        for mlab in sorted(g_o["model"].unique()):
            gm = g_o[g_o["model"] == mlab]
            if len(gm) < 50:
                continue
            metrics_by_origin[orig][mlab] = {
                "F2": eval_group(gm, mlab),
                "F3_typo": eval_group(gm[gm["pass_f3_typo"]], mlab),
                "F6_prop70": eval_group(gm[gm["pass_f6_prop70"]], mlab),
            }
            v2 = metrics_by_origin[orig][mlab]["F2"]
            v6 = metrics_by_origin[orig][mlab]["F6_prop70"]
            print(f"  [{orig:16s} | {mlab:20s}] F2 n={v2['n']:4d} drift={v2.get('drift_auc')} fid_svc={v2.get('fid_svc')} fid_lr={v2.get('fid_lr')} | F6 drift={v6.get('drift_auc')} fid_svc={v6.get('fid_svc')}", flush=True)

    # nlm_pool_v5 핵심 라벨의 source별 분해 (n>=100)
    nlm_by_src = {}
    g_nlm = ys_nov[(ys_nov["pool_origin"] == "nlm_pool_v5") & ys_nov["pass_f2"]]
    for mlab in ["glm-5.3", "glm-5.3-flash", "gemini-3.7-flash", "claude-fable-5", "gpt-5.5", "kimi-k3"]:
        nlm_by_src[mlab] = {}
        gm = g_nlm[g_nlm["model"] == mlab]
        for src, gs in gm.groupby("source"):
            if len(gs) >= 80:
                nlm_by_src[mlab][src] = eval_group(gs, mlab)
                r = nlm_by_src[mlab][src]
                print(f"    [nlm_v5 src | {mlab:16s} | {src:45s}] n={r['n']:4d} drift={r.get('drift_auc')} fid_svc={r.get('fid_svc')}", flush=True)

    # =========================================================================
    # 4. 이진 TF-IDF+LR train 전이 쌍 AUC 점검 (핵심 난제 쌍 + Claude/GPT 형제)
    # =========================================================================
    print("\n[4/4] 이진 TF-IDF+LR train 전이 쌍 AUC 비교 중...", flush=True)
    # pool30 엄격 정제 기준선 (v14 matched_pairs와 동일)
    bad_mask = np.zeros(len(p30_valid), dtype=bool)
    for m, bad_srcs in LOW_FID_BY_MODEL.items():
        bad_mask |= (p30_valid["model"] == m) & (p30_valid["source_dataset"].isin(bad_srcs))
    leak_ok = (
        (p30_valid["max_sim_train_prompt"].fillna(0.0) < 0.1840)
        & (p30_valid["max_cos_train"].fillna(0.0) < 0.30)
        & (~p30_valid["flag_near_train_prompt"].fillna(False).astype(bool))
        & (~p30_valid["flag_train_prompt_regen"].fillna(False).astype(bool))
    )
    p30_cln = p30_valid[(~bad_mask) & leak_ok][["text", "model", "gen_reasoning"]].reset_index(drop=True)
    p30_raw = p30_valid[["text", "model"]].reset_index(drop=True)

    cc_f2 = ys_nov[(ys_nov["pool_origin"] == "claude_code_gen") & ys_nov["pass_f2"]]
    nlm_f2 = ys_nov[(ys_nov["pool_origin"] == "nlm_pool_v5") & ys_nov["pass_f2"]]
    # nlm_pool_v5 중 prvsiyan 제외 정제본
    nlm_f2_noprv = nlm_f2[~nlm_f2["source"].str.contains("prvsiyan", case=False, na=False)]
    codex_f2 = ys_nov[(ys_nov["pool_origin"] == "openai_codex_gen") & ys_nov["pass_f2"]]

    transfers = {}

    # (A) claude-fable-5 vs glm-5.3
    cc_fab = cc_f2[cc_f2["model"] == "claude-fable-5"]
    nlm_g53 = nlm_f2_noprv[nlm_f2_noprv["model"] == "glm-5.3"]
    transfers["fable_glm53"] = {
        "pool30_raw": binary_transfer(train, "claude-fable-5", "glm-5.3", p30_raw),
        "pool30_clean": binary_transfer(train, "claude-fable-5", "glm-5.3", p30_cln),
        "pool30_clean_plus_cc_fable_F2": binary_transfer(train, "claude-fable-5", "glm-5.3", pd.concat([p30_cln[["text", "model"]], cc_fab[["text", "model"]]], ignore_index=True)),
        "pool30_clean_plus_cc_fable_F3": binary_transfer(train, "claude-fable-5", "glm-5.3", pd.concat([p30_cln[["text", "model"]], cc_fab[cc_fab["pass_f3_typo"]][["text", "model"]]], ignore_index=True)),
        "pool30_clean_plus_cc_fable_F6": binary_transfer(train, "claude-fable-5", "glm-5.3", pd.concat([p30_cln[["text", "model"]], cc_fab[cc_fab["pass_f6_prop70"]][["text", "model"]]], ignore_index=True)),
        "pool30_clean_plus_nlm_g53_F2": binary_transfer(train, "claude-fable-5", "glm-5.3", pd.concat([p30_cln[["text", "model"]], nlm_g53[["text", "model"]]], ignore_index=True)),
        "pool30_clean_plus_cc_fab_plus_nlm_g53": binary_transfer(train, "claude-fable-5", "glm-5.3", pd.concat([p30_cln[["text", "model"]], cc_fab[["text", "model"]], nlm_g53[["text", "model"]]], ignore_index=True)),
        "pool30_raw_plus_cc_fable_F2": binary_transfer(train, "claude-fable-5", "glm-5.3", pd.concat([p30_raw, cc_fab[["text", "model"]]], ignore_index=True)),
    }

    # (B) claude-fable-5 vs glm-5.3-flash
    nlm_fl = nlm_f2_noprv[nlm_f2_noprv["model"] == "glm-5.3-flash"]
    transfers["fable_glm53flash"] = {
        "pool30_raw": binary_transfer(train, "claude-fable-5", "glm-5.3-flash", p30_raw),
        "pool30_clean": binary_transfer(train, "claude-fable-5", "glm-5.3-flash", p30_cln),
        "pool30_clean_plus_cc_fable_F2": binary_transfer(train, "claude-fable-5", "glm-5.3-flash", pd.concat([p30_cln[["text", "model"]], cc_fab[["text", "model"]]], ignore_index=True)),
        "pool30_clean_plus_cc_fable_F6": binary_transfer(train, "claude-fable-5", "glm-5.3-flash", pd.concat([p30_cln[["text", "model"]], cc_fab[cc_fab["pass_f6_prop70"]][["text", "model"]]], ignore_index=True)),
        "pool30_clean_plus_nlm_fl_F2": binary_transfer(train, "claude-fable-5", "glm-5.3-flash", pd.concat([p30_cln[["text", "model"]], nlm_fl[["text", "model"]]], ignore_index=True)),
        "pool30_clean_plus_cc_fab_plus_nlm_fl": binary_transfer(train, "claude-fable-5", "glm-5.3-flash", pd.concat([p30_cln[["text", "model"]], cc_fab[["text", "model"]], nlm_fl[["text", "model"]]], ignore_index=True)),
        "pool30_raw_plus_cc_fable_F2": binary_transfer(train, "claude-fable-5", "glm-5.3-flash", pd.concat([p30_raw, cc_fab[["text", "model"]]], ignore_index=True)),
    }

    # (C) glm-5.3 vs glm-5.3-flash
    p30_nolow = p30_cln[~((p30_cln["model"] == "glm-5.3") & (p30_cln["gen_reasoning"] == "low"))][["text", "model"]]
    nlm_glm = nlm_f2_noprv[nlm_f2_noprv["model"].isin(["glm-5.3", "glm-5.3-flash"])]
    transfers["glm_53_flash"] = {
        "pool30_raw": binary_transfer(train, "glm-5.3", "glm-5.3-flash", p30_raw),
        "pool30_clean_nolow": binary_transfer(train, "glm-5.3", "glm-5.3-flash", p30_nolow),
        "pool30_nolow_plus_nlm_glm_F2": binary_transfer(train, "glm-5.3", "glm-5.3-flash", pd.concat([p30_nolow, nlm_glm[["text", "model"]]], ignore_index=True)),
        "pool30_nolow_plus_nlm_glm_F6": binary_transfer(train, "glm-5.3", "glm-5.3-flash", pd.concat([p30_nolow, nlm_glm[nlm_glm["pass_f6_prop70"]][["text", "model"]]], ignore_index=True)),
    }

    # (D) gemini-3.7 vs 3.8 (nlm_v5 3.7/3.8)
    nlm_g37 = nlm_f2_noprv[nlm_f2_noprv["model"] == "gemini-3.7-flash"]
    nlm_gem = nlm_f2_noprv[nlm_f2_noprv["model"].isin(["gemini-3.7-flash", "gemini-3.8-flash"])]
    transfers["gemini_37_38"] = {
        "pool30_clean": binary_transfer(train, "gemini-3.7-flash", "gemini-3.8-flash", p30_cln),
        "pool30_clean_plus_nlm_37_F2": binary_transfer(train, "gemini-3.7-flash", "gemini-3.8-flash", pd.concat([p30_cln[["text", "model"]], nlm_g37[["text", "model"]]], ignore_index=True)),
        "pool30_clean_plus_nlm_both_F2": binary_transfer(train, "gemini-3.7-flash", "gemini-3.8-flash", pd.concat([p30_cln[["text", "model"]], nlm_gem[["text", "model"]]], ignore_index=True)),
    }

    # (E) Claude Opus 형제 (claude_code_gen) & GPT-5.6 형제 (openai_codex_gen)
    for pname, a, b, add_df in [
        ("opus_46_48", "claude-opus-4-6", "claude-opus-4-8", cc_f2),
        ("opus_48_5", "claude-opus-4-8", "claude-opus-5", cc_f2),
        ("gpt56_luna_sol", "gpt-5.6-luna", "gpt-5.6-sol", codex_f2),
        ("gpt56_luna_terra", "gpt-5.6-luna", "gpt-5.6-terra", codex_f2),
        ("gpt56_sol_terra", "gpt-5.6-sol", "gpt-5.6-terra", codex_f2),
    ]:
        sub_add = add_df[add_df["model"].isin([a, b])]
        transfers[pname] = {
            "pool30_clean": binary_transfer(train, a, b, p30_cln),
            "pool30_clean_plus_F2": binary_transfer(train, a, b, pd.concat([p30_cln[["text", "model"]], sub_add[["text", "model"]]], ignore_index=True)),
            "pool30_clean_plus_F6": binary_transfer(train, a, b, pd.concat([p30_cln[["text", "model"]], sub_add[sub_add["pass_f6_prop70"]][["text", "model"]]], ignore_index=True)),
        }

    for pk, d in transfers.items():
        print(f"  [transfer {pk}]")
        for k, v in d.items():
            print(f"    {k:40s}: {v}", flush=True)

    out = {
        "origin_dedup": origin_dedup,
        "metrics_by_origin": metrics_by_origin,
        "nlm_v5_by_source": nlm_by_src,
        "transfers": transfers,
        "output_parquets": {
            "claude_code_gen": "data/aug_pairs/filtered_v14/ystsuji_claude_code_f2_filtered.parquet",
            "nlm_pool_v5": "data/aug_pairs/filtered_v14/ystsuji_nlm_v5_novel_f2_filtered.parquet",
            "openai_codex_gen": "data/aug_pairs/filtered_v14/ystsuji_openai_codex_f2_filtered.parquet",
        },
        "elapsed_s": round(time.time() - t0, 1),
    }
    OUT_JSON.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n완료 ({time.time()-t0:.1f}s) -> {OUT_JSON}")
    print("== S5_V14_YSTSUJI_AUDIT_DONE ==", flush=True)


if __name__ == "__main__":
    main()
