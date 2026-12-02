"""S5 v14: NVIDIA NIM z-ai/glm-5.3-flash v12(519행) + v14(잔여 3자 짝 316건) 통합 정제·품질·전이 AUC 평가.

출력:
- data/aug_pairs/gen_glm-5_3-flash/nim_glm53flash_v14_clean.parquet (기존 v12 파일 덮어쓰기 금지 -> 새 파일!)
- out/aug_pairs/v14_nim_eval.json

주의: pool25/pool30 로드(>1GB) -> 반드시 expq로 제출.
"""
from __future__ import annotations

import gc
import json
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
from analysis_v12.AUG_pairs.eval_generated import binary_transfer, build_4view, drift_auc, marker_summary  # noqa: E402
from analysis_v12.AUG_pairs.compare_nim_configs import pair_dz  # noqa: E402

LABELS = common.LABELS
L2I = common.L2I
BAD_GLM_SOURCES = {"kilupy/ntl-18-model-corpus", "hansamaqht/name-that-llm-glm-extra"}

INPUT_FILES = [
    ROOT / "data/aug_pairs/gen_glm-5_3-flash/cmp_nim_glm53flash_t10_p095_n30.parquet",
    ROOT / "data/aug_pairs/gen_glm-5_3-flash/pilot_nim_glm53flash_t10_p095_n150.parquet",
    ROOT / "data/aug_pairs/gen_glm-5_3-flash/scale_nim_glm53flash_t10_p095_n655.parquet",
    ROOT / "data/aug_pairs/gen_glm-5_3-flash/v14_nim_glm53flash_t1t3_n316.parquet",
]
OUT_PARQUET = ROOT / "data/aug_pairs/gen_glm-5_3-flash/nim_glm53flash_v14_clean.parquet"
OUT_JSON = ROOT / "out/aug_pairs/v14_nim_eval.json"


def main():
    t0 = time.time()
    print("=== S5 v14 NVIDIA NIM glm-5.3-flash v12+v14 통합 품질·전이 평가 ===", flush=True)

    train = pd.read_csv(ROOT / "data/name-that-llm/train.csv")
    train["text"] = train["text"].astype(str)
    train["norm"] = train["text"].map(common.norm)
    tr_norms = set(train["norm"])
    lab = "glm-5.3-flash"
    li = L2I[lab]
    tr_flash = train.loc[train["model"] == lab, "text"].tolist()

    parts = []
    for p in INPUT_FILES:
        if p.exists():
            d = pd.read_parquet(p)
            d["batch_file"] = p.name
            parts.append(d)
    raw = pd.concat(parts, ignore_index=True)
    raw["text"] = raw["text"].fillna("").astype(str)
    raw["norm"] = raw["text"].map(common.norm)
    status_counts = raw["status"].value_counts().to_dict()
    df = raw[(raw["status"] == "ok") & (raw["format_ok"] == True)].copy()
    df = df.drop_duplicates("prompt_canon").drop_duplicates("norm").reset_index(drop=True)
    print(f"원본 시도={len(raw)}, status={status_counts}, 중복 제거·format_ok={len(df)}", flush=True)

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
    X_nim_lk = vec_lk.transform(df["text"])
    df["sim_train_prompt"] = np.asarray(X_nim_lk @ C_tr.T, dtype=np.float32).max(axis=1)
    df["max_cos_train"] = (X_nim_lk @ Xt_lk.T).toarray().max(axis=1)
    del vec_lk, Xt_lk, C_tr, sums, X_nim_lk
    gc.collect()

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

    exact_dup_tr = int(df["norm"].isin(tr_norms).sum())
    exact_dup_p25 = int(df["norm"].isin(p25_norms).sum())
    exact_dup_p30 = int(df["norm"].isin(p30_norms).sum())
    leak_tau1 = int((df["sim_train_prompt"] >= 0.1840).sum())
    leak_cos030 = int((df["max_cos_train"] >= 0.30).sum())

    df = df[
        (~df["norm"].isin(tr_norms))
        & (~df["norm"].isin(p30_norms))
        & (df["sim_train_prompt"] < 0.1840)
        & (df["max_cos_train"] < 0.30)
    ].reset_index(drop=True)

    # 라벨-무관 stylo_p_train 및 F3/F6 필터
    F_tr = np.array([common.stylo_feats(t) for t in train["text"]], dtype=np.float32)
    rng = np.random.default_rng(42)
    p25_prop_texts = []
    for l in LABELS:
        g = p25_clean[p25_clean["model"] == l]
        p25_prop_texts.extend(g.iloc[rng.choice(len(g), min(1000, len(g)), replace=False)]["text"].tolist())
    F_p25_prop = np.array([common.stylo_feats(t) for t in p25_prop_texts], dtype=np.float32)
    prop_clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.2, max_iter=2000, class_weight="balanced"))
    prop_clf.fit(np.vstack([F_tr, F_p25_prop]), np.r_[np.ones(len(F_tr)), np.zeros(len(F_p25_prop))])
    F_nim = np.array([common.stylo_feats(t) for t in df["text"]], dtype=np.float32)
    df["stylo_p_train"] = prop_clf.predict_proba(F_nim)[:, 1]
    df["pass_f3_typo"] = (
        (~df["text"].str.contains("(", regex=False))
        & (~df["text"].str.contains("/", regex=False))
        & (~df["text"].str.contains(" — ", regex=False))
    )
    df["pass_f6_prop70"] = df["stylo_p_train"].values >= float(np.quantile(df["stylo_p_train"].values, 0.30))
    df["pass_f6b_prop50"] = df["stylo_p_train"].values >= float(np.quantile(df["stylo_p_train"].values, 0.50))

    save_cols = [
        "id", "prompt_canon", "base_prompt", "target_words", "model", "requested_model",
        "served_model", "provider", "temperature", "top_p", "reasoning_setting", "batch_file",
        "text", "n_words", "format_ok", "has_em_dash", "prompt_tokens", "completion_tokens",
        "reasoning_tokens", "latency_s", "timestamp_utc",
        "sim_train_prompt", "max_cos_train", "stylo_p_train",
        "pass_f3_typo", "pass_f6_prop70", "pass_f6b_prop50",
    ]
    df[save_cols].to_parquet(OUT_PARQUET, index=False)
    print(f"정제 parquet 저장 완료: {OUT_PARQUET} (rows={len(df)})", flush=True)

    # train-only 4-view SVC + LR 충실도
    y_tr = np.array([L2I[m] for m in train["model"]])
    sgkf = StratifiedGroupKFold(n_splits=5)
    X_tr_4v, X_ev_4v = build_4view(train["text"].tolist(), df["text"].tolist())
    oof_svc = np.zeros((len(train), len(LABELS)))
    for ti, vi in sgkf.split(X_tr_4v, y_tr, groups=train["prompt_id"]):
        oof_svc[vi] = LinearSVC(C=0.1, random_state=0).fit(X_tr_4v[ti], y_tr[ti]).decision_function(X_tr_4v[vi])
    tr_rec_svc = float(np.mean(oof_svc.argmax(axis=1)[y_tr == li] == li))
    preds_svc = LinearSVC(C=0.1, random_state=0).fit(X_tr_4v, y_tr).decision_function(X_ev_4v).argmax(axis=1)
    del X_tr_4v, X_ev_4v
    gc.collect()

    vw = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=100_000, sublinear_tf=True, lowercase=False)
    vc = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=3, max_features=200_000, sublinear_tf=True, lowercase=False)
    X_tr_lr = sp.hstack([vw.fit_transform(train["text"]), vc.fit_transform(train["text"])], format="csr")
    oof_lr = np.zeros(len(train), dtype=int)
    for ti, vi in sgkf.split(X_tr_lr, y_tr, groups=train["prompt_id"]):
        oof_lr[vi] = LogisticRegression(C=2.0, max_iter=2000).fit(X_tr_lr[ti], y_tr[ti]).predict(X_tr_lr[vi])
    tr_rec_lr = float(np.mean(oof_lr[y_tr == li] == li))
    preds_lr = LogisticRegression(C=2.0, max_iter=2000).fit(X_tr_lr, y_tr).predict(
        sp.hstack([vw.transform(df["text"]), vc.transform(df["text"])], format="csr")
    )

    subsets = {
        "all_clean": np.ones(len(df), dtype=bool),
        "v14_new_only": (df["batch_file"] == "v14_nim_glm53flash_t1t3_n316.parquet").values,
        "F3_typo_clean": df["pass_f3_typo"].values,
        "F6_stylo_prop70": df["pass_f6_prop70"].values,
        "F6b_stylo_prop50": df["pass_f6b_prop50"].values,
    }
    sub_metrics = {}
    for sname, m in subsets.items():
        sub = df[m]
        rec_s = float(np.mean(preds_svc[m] == li))
        fam_s = float(np.mean(np.isin(preds_svc[m], [L2I["glm-5.3"], li])))
        rec_l = float(np.mean(preds_lr[m] == li))
        sub_metrics[sname] = {
            "n": int(len(sub)),
            "drift_auc": drift_auc(tr_flash, sub["text"].tolist()),
            "rec_svc": round(rec_s, 4),
            "fid_svc": round(rec_s / tr_rec_svc, 3),
            "fam_glm_svc": round(fam_s, 4),
            "rec_lr": round(rec_l, 4),
            "fid_lr": round(rec_l / tr_rec_lr, 3),
            "top4_svc": [(LABELS[k], round(v / len(sub), 4)) for k, v in Counter(preds_svc[m]).most_common(4)],
            "markers": marker_summary(sub["text"].tolist()),
        }
        print(f"  [{sname:16s}] n={len(sub):4d} | drift={sub_metrics[sname]['drift_auc']} | fid_svc={sub_metrics[sname]['fid_svc']} (fam={fam_s:.3f}) | fid_lr={sub_metrics[sname]['fid_lr']}", flush=True)

    # 같은 프롬프트 짝 dz (고충실도 glm-5.3 대비)
    nim_pids = set(df["prompt_canon"].astype(str))
    p30_g53 = p30_clean[(p30_clean["model"] == "glm-5.3") & (~p30_clean["source_dataset"].isin(BAD_GLM_SOURCES)) & (p30_clean["prompt_canon"].astype(str).isin(nim_pids))]
    ref_g53 = {}
    for _, r in p30_g53.iterrows():
        ref_g53.setdefault(str(r["prompt_canon"]), str(r["text"]))
    pa, pb = [], []
    for _, r in df.iterrows():
        pid = str(r["prompt_canon"])
        if pid in ref_g53:
            pa.append(ref_g53[pid])
            pb.append(str(r["text"]))
    p_dz = pair_dz(pa, pb)
    print(f"  [짝 분석 vs ref glm-5.3] {p_dz}", flush=True)

    # 이진 TF-IDF+LR train 전이 AUC
    p30_glm_nobad = p30_clean[~p30_clean["source_dataset"].isin(BAD_GLM_SOURCES)][["text", "model"]]
    p30_glm_nolow = p30_clean[(~p30_clean["source_dataset"].isin(BAD_GLM_SOURCES)) & (~((p30_clean["model"] == "glm-5.3") & (p30_clean["gen_reasoning"] == "low")))][["text", "model"]]

    transfers = {
        "glm_53_vs_flash": {
            "pool25_only": binary_transfer(train, "glm-5.3", "glm-5.3-flash", p25_clean),
            "pool30_nobad_only": binary_transfer(train, "glm-5.3", "glm-5.3-flash", p30_glm_nobad),
            "pool25_plus_nim14_all": binary_transfer(train, "glm-5.3", "glm-5.3-flash", pd.concat([p25_clean, df[["text", "model"]]], ignore_index=True)),
            "pool25_plus_nim14_F3": binary_transfer(train, "glm-5.3", "glm-5.3-flash", pd.concat([p25_clean, df[df["pass_f3_typo"]][["text", "model"]]], ignore_index=True)),
            "pool25_plus_nim14_F6_70": binary_transfer(train, "glm-5.3", "glm-5.3-flash", pd.concat([p25_clean, df[df["pass_f6_prop70"]][["text", "model"]]], ignore_index=True)),
            "pool25_plus_nim14_F6b_50": binary_transfer(train, "glm-5.3", "glm-5.3-flash", pd.concat([p25_clean, df[df["pass_f6b_prop50"]][["text", "model"]]], ignore_index=True)),
            "pool30_nobad_plus_nim14_F3": binary_transfer(train, "glm-5.3", "glm-5.3-flash", pd.concat([p30_glm_nobad, df[df["pass_f3_typo"]][["text", "model"]]], ignore_index=True)),
            "pool30_nobad_plus_nim14_F6_70": binary_transfer(train, "glm-5.3", "glm-5.3-flash", pd.concat([p30_glm_nobad, df[df["pass_f6_prop70"]][["text", "model"]]], ignore_index=True)),
            "pool30_nolow_plus_nim14_F6_70": binary_transfer(train, "glm-5.3", "glm-5.3-flash", pd.concat([p30_glm_nolow, df[df["pass_f6_prop70"]][["text", "model"]]], ignore_index=True)),
        },
        "fable_5_vs_flash": {
            "pool25_only": binary_transfer(train, "claude-fable-5", "glm-5.3-flash", p25_clean),
            "pool30_nobad_only": binary_transfer(train, "claude-fable-5", "glm-5.3-flash", p30_glm_nobad),
            "pool25_plus_nim14_all": binary_transfer(train, "claude-fable-5", "glm-5.3-flash", pd.concat([p25_clean, df[["text", "model"]]], ignore_index=True)),
            "pool25_plus_nim14_F3": binary_transfer(train, "claude-fable-5", "glm-5.3-flash", pd.concat([p25_clean, df[df["pass_f3_typo"]][["text", "model"]]], ignore_index=True)),
            "pool25_plus_nim14_F6_70": binary_transfer(train, "claude-fable-5", "glm-5.3-flash", pd.concat([p25_clean, df[df["pass_f6_prop70"]][["text", "model"]]], ignore_index=True)),
            "pool30_nobad_plus_nim14_F3": binary_transfer(train, "claude-fable-5", "glm-5.3-flash", pd.concat([p30_glm_nobad, df[df["pass_f3_typo"]][["text", "model"]]], ignore_index=True)),
        },
    }
    for pk, d in transfers.items():
        print(f"  [transfer {pk}]")
        for k, v in d.items():
            print(f"    {k:34s}: {v}", flush=True)

    out = {
        "input_files": [p.name for p in INPUT_FILES if p.exists()],
        "raw_attempted": int(len(raw)),
        "status_counts": status_counts,
        "clean_rows": int(len(df)),
        "batch_counts": df["batch_file"].value_counts().to_dict(),
        "served_models": df["served_model"].value_counts().to_dict(),
        "dedup_leak": {
            "exact_dup_train": exact_dup_tr,
            "exact_dup_pool25": exact_dup_p25,
            "exact_dup_pool30": exact_dup_p30,
            "sim_train_prompt_ge_tau1": leak_tau1,
            "cos_train_ge_030": leak_cos030,
        },
        "subsets": sub_metrics,
        "matched_pair_dz_vs_glm53": p_dz,
        "transfers": transfers,
        "output_parquet": str(OUT_PARQUET.relative_to(ROOT)),
        "elapsed_s": round(time.time() - t0, 1),
    }
    OUT_JSON.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"완료 ({time.time()-t0:.1f}s) -> {OUT_JSON}")
    print("== S5_V14_NIM_EVAL_DONE ==", flush=True)


if __name__ == "__main__":
    main()
