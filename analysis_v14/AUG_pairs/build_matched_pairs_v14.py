"""S5 v14: 제공처·충실도 정제 + 같은 프롬프트 짝(matched-pair) 구축 및 전이 AUC 검증.

목적:
12-H9 기각 교훈("고드리프트·편측 출처 추가가 recall 하락 유발")을 반영해,
Open Pool v18 + 검증된 외부 데이터(c0nn1e, markbarney, adisak kimi high, NIM glm-5.3-flash)에서
- 저충실도 소스(fidelity_ratio < 0.55: kilupy/ntl-18-model-corpus, hansamaqht, prvsiyan 3.7, adurey/bingli 3.8 등) 제거
- 5개 난제 쌍 각각의 (a) 정제 전체 풀, (b) 같은 프롬프트 균형 짝, (c) F3_typo / F6_prop70 정제 짝의
  이진 TF-IDF+LR train 전이 쌍 AUC 및 짝 정확도를 체계적으로 비교한다.
- 기준보다 전이 AUC가 확실히 오르는 정제 짝 parquet를 data/aug_pairs/matched_v14/ 에 저장한다.

주의: pool30 로드(>1GB) -> 반드시 expq로 제출.
"""
from __future__ import annotations

import gc
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "analysis_corpus"))
sys.path.insert(0, str(ROOT))
import common  # noqa: E402
from analysis_v12.AUG_pairs.eval_generated import binary_transfer, drift_auc  # noqa: E402

LABELS = common.LABELS
OUT_DIR = ROOT / "data/aug_pairs/matched_v14"
OUT_JSON = ROOT / "out/aug_pairs/v14_matched_pairs_eval.json"

# Open Pool v18 fidelity_by_source.csv 기반 저충실도 소스(모델별)
LOW_FID_BY_MODEL = {
    "gemini-3.7-flash": {"prvsiyan/prvsiyans-extended-name-that-llm-dataset"},
    "gemini-3.8-flash": {"adurey/ntl-proxy-gen-20261031", "bingli283/ntl-gen-pilot-v1", "kilupy/ntl-18-model-corpus"},
    "glm-5.3": {"kilupy/ntl-18-model-corpus", "hansamaqht/name-that-llm-glm-extra"},
    "glm-5.3-flash": {"kilupy/ntl-18-model-corpus", "hansamaqht/name-that-llm-glm-extra"},
    "claude-fable-5": {"bingli283/ntl-gen-pilot-v1"},
    "gpt-5.5": {"kilupy/ntl-18-model-corpus"},
    "kimi-k3": {"kilupy/ntl-18-model-corpus"},
}


def add_typo_flags(df: pd.DataFrame) -> pd.DataFrame:
    s = df["text"].astype(str)
    is_glm = df["model"].isin(["glm-5.3", "glm-5.3-flash"])
    no_paren = ~s.str.contains("(", regex=False)
    no_slash = ~s.str.contains("/", regex=False)
    no_spaced_em = ~s.str.contains(" — ", regex=False)
    no_dq = ~s.str.contains('"', regex=False)
    no_dig = ~s.str.contains(r"\d", regex=True)
    df["pass_f3_typo"] = np.where(
        is_glm,
        no_paren & no_slash & no_spaced_em,
        no_paren & no_slash & no_dq & no_dig,
    )
    return df


def make_matched_pairs(df: pd.DataFrame, a: str, b: str, same_source: bool = False) -> pd.DataFrame:
    sub = df[df["model"].isin([a, b]) & (df["prompt_canon"].fillna("").astype(str) != "")].copy()
    if same_source:
        sub["_key"] = sub["prompt_canon"].astype(str) + "||" + sub["source_dataset"].astype(str)
    else:
        sub["_key"] = sub["prompt_canon"].astype(str)
    ka = set(sub.loc[sub["model"] == a, "_key"])
    kb = set(sub.loc[sub["model"] == b, "_key"])
    both = ka & kb
    out = sub[sub["_key"].isin(both)].sort_values("stylo_p_train", ascending=False).drop_duplicates(["_key", "model"]).drop(columns=["_key"]).reset_index(drop=True)
    return out


def main():
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("=== S5 v14 정제 풀 + 같은 프롬프트 짝 구축 및 전이 AUC 점검 ===", flush=True)

    train = pd.read_csv(ROOT / "data/name-that-llm/train.csv")
    train["text"] = train["text"].astype(str)
    train["norm"] = train["text"].map(common.norm)
    tr_norms = set(train["norm"])

    # Open Pool v18 로드 + 기본 누수 필터
    p30 = pd.read_parquet(
        ROOT / "data/aug_pairs/open_pool_20261130/ntl_open_pool.parquet",
        columns=[
            "id", "text", "model", "prompt_canon", "source_dataset", "gen_reasoning",
            "max_sim_train_prompt", "max_cos_train", "flag_near_train_prompt", "flag_train_prompt_regen",
        ],
    )
    p30["text"] = p30["text"].fillna("").astype(str)
    p30["norm"] = p30["text"].map(common.norm)
    p30 = p30[(p30["model"].isin(LABELS)) & (~p30["norm"].isin(tr_norms))].reset_index(drop=True)

    # 라벨-무관 stylo_p_train 분류기 학습 (train vs pool30 균형 표본)
    print("[1/3] 라벨-무관 stylo_p_train 계산 중...", flush=True)
    F_tr = np.array([common.stylo_feats(t) for t in train["text"]], dtype=np.float32)
    rng = np.random.default_rng(42)
    prop_texts = []
    for l in LABELS:
        g = p30[p30["model"] == l]
        prop_texts.extend(g.iloc[rng.choice(len(g), min(1000, len(g)), replace=False)]["text"].tolist())
    F_pool_sub = np.array([common.stylo_feats(t) for t in prop_texts], dtype=np.float32)
    prop_clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.2, max_iter=2000, class_weight="balanced"))
    prop_clf.fit(np.vstack([F_tr, F_pool_sub]), np.r_[np.ones(len(F_tr)), np.zeros(len(F_pool_sub))])
    del F_tr, F_pool_sub, prop_texts
    gc.collect()

    target_models = {"gemini-3.7-flash", "gemini-3.8-flash", "glm-5.3", "glm-5.3-flash", "claude-fable-5", "gpt-5.5", "kimi-k3"}
    p30_t = p30[p30["model"].isin(target_models)].copy().reset_index(drop=True)
    del p30
    gc.collect()

    F_t = np.array([common.stylo_feats(t) for t in p30_t["text"]], dtype=np.float32)
    p30_t["stylo_p_train"] = prop_clf.predict_proba(F_t)[:, 1]
    del F_t
    gc.collect()
    p30_t = add_typo_flags(p30_t)

    # 모델별 저충실도 소스 제거 + 누수 엄격 정제 마스크
    bad_mask = np.zeros(len(p30_t), dtype=bool)
    for m, bad_srcs in LOW_FID_BY_MODEL.items():
        bad_mask |= (p30_t["model"] == m) & (p30_t["source_dataset"].isin(bad_srcs))
    leak_ok = (
        (p30_t["max_sim_train_prompt"].fillna(0.0) < 0.1840)
        & (p30_t["max_cos_train"].fillna(0.0) < 0.30)
        & (~p30_t["flag_near_train_prompt"].fillna(False).astype(bool))
        & (~p30_t["flag_train_prompt_regen"].fillna(False).astype(bool))
    )
    p30_clean = p30_t[(~bad_mask) & leak_ok].copy().reset_index(drop=True)
    # kimi-k3는 high만 유지한 버전
    p30_clean_khigh = p30_clean[(p30_clean["model"] != "kimi-k3") | (p30_clean["gen_reasoning"] == "high")].copy().reset_index(drop=True)

    # 외부 검증 데이터 로드 (markbarney F2, adisak kimi high F2, NIM v12 clean)
    mb_f2 = pd.read_parquet(ROOT / "data/aug_pairs/filtered_v12/markbarney_4labels_f2_filtered.parquet")
    mb_f2["source_dataset"] = "markbarney/five_models_1k"
    mb_f2["prompt_canon"] = mb_f2["prompt_id"].astype(str) if "prompt_id" in mb_f2.columns else mb_f2["prompt_canon"].astype(str)
    mb_f2 = add_typo_flags(mb_f2)

    ak_f2 = pd.read_parquet(ROOT / "data/aug_pairs/filtered_v14/adisak_kimi_k3_f2_filtered.parquet")
    ak_hi = ak_f2[ak_f2["reasoning_effort"] == "high"].copy()
    ak_hi["source_dataset"] = "adisak/kimi-k3-reasoning-passages"
    ak_hi["prompt_canon"] = ""

    nim_v12 = pd.read_parquet(ROOT / "data/aug_pairs/gen_glm-5_3-flash/nim_glm53flash_v12_clean.parquet")
    nim_v12["source_dataset"] = "nvidia_nim_v12"

    results = {}

    # =========================================================================
    # 쌍 1: gemini-3.7-flash · gemini-3.8-flash (colajia 제외! 저드리프트 중심)
    # =========================================================================
    print("\n[2/3] 5개 난제 쌍 정제·짝 전이 AUC 비교 중...", flush=True)
    g_raw = p30_t[p30_t["model"].isin(["gemini-3.7-flash", "gemini-3.8-flash"])]
    g_cln = p30_clean[p30_clean["model"].isin(["gemini-3.7-flash", "gemini-3.8-flash"])]
    mb_37 = mb_f2[mb_f2["model"] == "gemini-3.7-flash"]
    g_cln_mb = pd.concat([g_cln[["prompt_canon", "source_dataset", "model", "text", "stylo_p_train", "pass_f3_typo"]],
                          mb_37[["prompt_canon", "source_dataset", "model", "text", "stylo_p_train", "pass_f3_typo"]]], ignore_index=True)

    g_mp = make_matched_pairs(g_cln_mb, "gemini-3.7-flash", "gemini-3.8-flash", same_source=False)
    g_mp_ss = make_matched_pairs(g_cln, "gemini-3.7-flash", "gemini-3.8-flash", same_source=True)
    g_mp_f3 = make_matched_pairs(g_cln_mb[g_cln_mb["pass_f3_typo"]], "gemini-3.7-flash", "gemini-3.8-flash", same_source=False)
    # 라벨별 stylo_p_train 상위 70% 후 matched pair
    g_f6_parts = []
    for m in ["gemini-3.7-flash", "gemini-3.8-flash"]:
        sub = g_cln_mb[g_cln_mb["model"] == m]
        g_f6_parts.append(sub[sub["stylo_p_train"] >= np.quantile(sub["stylo_p_train"], 0.30)])
    g_f6_df = pd.concat(g_f6_parts, ignore_index=True)
    g_mp_f6 = make_matched_pairs(g_f6_df, "gemini-3.7-flash", "gemini-3.8-flash", same_source=False)

    results["gemini_37_38"] = {
        "pool30_raw": binary_transfer(train, "gemini-3.7-flash", "gemini-3.8-flash", g_raw),
        "pool30_clean_nobad_leak": binary_transfer(train, "gemini-3.7-flash", "gemini-3.8-flash", g_cln),
        "pool30_clean_plus_mb37": binary_transfer(train, "gemini-3.7-flash", "gemini-3.8-flash", g_cln_mb),
        "matched_clean_plus_mb37": binary_transfer(train, "gemini-3.7-flash", "gemini-3.8-flash", g_mp),
        "matched_same_source_clean": binary_transfer(train, "gemini-3.7-flash", "gemini-3.8-flash", g_mp_ss),
        "matched_F3_typo": binary_transfer(train, "gemini-3.7-flash", "gemini-3.8-flash", g_mp_f3),
        "matched_F6_prop70": binary_transfer(train, "gemini-3.7-flash", "gemini-3.8-flash", g_mp_f6),
        "pool30_clean_plus_mb37_F6_prop70": binary_transfer(train, "gemini-3.7-flash", "gemini-3.8-flash", g_f6_df),
    }
    g_mp.to_parquet(OUT_DIR / "pair_gemini37_38_matched_clean.parquet", index=False)

    # =========================================================================
    # 쌍 2: glm-5.3 · glm-5.3-flash
    # =========================================================================
    glm_raw = p30_t[p30_t["model"].isin(["glm-5.3", "glm-5.3-flash"])]
    glm_cln = p30_clean[p30_clean["model"].isin(["glm-5.3", "glm-5.3-flash"])]
    # glm-5.3 reasoning='low' 제외 실험 (fidelity_by_reasoning에서 default 0.86 vs low 0.68)
    glm_nolow = glm_cln[~((glm_cln["model"] == "glm-5.3") & (glm_cln["gen_reasoning"] == "low"))]
    glm_mp = make_matched_pairs(glm_cln, "glm-5.3", "glm-5.3-flash", same_source=False)
    glm_mp_ss = make_matched_pairs(glm_cln, "glm-5.3", "glm-5.3-flash", same_source=True)
    glm_mp_nolow = make_matched_pairs(glm_nolow, "glm-5.3", "glm-5.3-flash", same_source=False)
    glm_mp_f3 = make_matched_pairs(glm_cln[glm_cln["pass_f3_typo"]], "glm-5.3", "glm-5.3-flash", same_source=False)
    glm_cln_nim_f6 = pd.concat([glm_cln[["text", "model"]], nim_v12[nim_v12["pass_f6_prop70"]][["text", "model"]]], ignore_index=True)
    glm_nolow_nim_f6 = pd.concat([glm_nolow[["text", "model"]], nim_v12[nim_v12["pass_f6_prop70"]][["text", "model"]]], ignore_index=True)

    results["glm_53_flash"] = {
        "pool30_raw": binary_transfer(train, "glm-5.3", "glm-5.3-flash", glm_raw),
        "pool30_clean": binary_transfer(train, "glm-5.3", "glm-5.3-flash", glm_cln),
        "pool30_clean_nolow_g53": binary_transfer(train, "glm-5.3", "glm-5.3-flash", glm_nolow),
        "matched_clean": binary_transfer(train, "glm-5.3", "glm-5.3-flash", glm_mp),
        "matched_same_source_clean": binary_transfer(train, "glm-5.3", "glm-5.3-flash", glm_mp_ss),
        "matched_nolow_g53": binary_transfer(train, "glm-5.3", "glm-5.3-flash", glm_mp_nolow),
        "matched_F3_typo": binary_transfer(train, "glm-5.3", "glm-5.3-flash", glm_mp_f3),
        "pool30_clean_plus_nim12_F6": binary_transfer(train, "glm-5.3", "glm-5.3-flash", glm_cln_nim_f6),
        "pool30_nolow_plus_nim12_F6": binary_transfer(train, "glm-5.3", "glm-5.3-flash", glm_nolow_nim_f6),
    }
    glm_mp.to_parquet(OUT_DIR / "pair_glm53_flash_matched_clean.parquet", index=False)

    # =========================================================================
    # 쌍 3: claude-fable-5 · glm-5.3
    # =========================================================================
    fg53_raw = p30_t[p30_t["model"].isin(["claude-fable-5", "glm-5.3"])]
    fg53_cln = p30_clean[p30_clean["model"].isin(["claude-fable-5", "glm-5.3"])]
    fg53_nokilupy = fg53_cln[fg53_cln["source_dataset"] != "kilupy/ntl-claude-family-passages"]
    fg53_mp = make_matched_pairs(fg53_cln, "claude-fable-5", "glm-5.3", same_source=False)
    fg53_mp_ss = make_matched_pairs(fg53_cln, "claude-fable-5", "glm-5.3", same_source=True)
    fg53_mp_f3 = make_matched_pairs(fg53_cln[fg53_cln["pass_f3_typo"]], "claude-fable-5", "glm-5.3", same_source=False)
    mb_g53 = mb_f2[mb_f2["model"] == "glm-5.3"]
    fg53_cln_mb = pd.concat([fg53_cln[["text", "model"]], mb_g53[["text", "model"]]], ignore_index=True)

    results["fable_glm53"] = {
        "pool30_raw": binary_transfer(train, "claude-fable-5", "glm-5.3", fg53_raw),
        "pool30_clean": binary_transfer(train, "claude-fable-5", "glm-5.3", fg53_cln),
        "pool30_clean_no_kilupy_claude": binary_transfer(train, "claude-fable-5", "glm-5.3", fg53_nokilupy),
        "pool30_clean_plus_mb_g53": binary_transfer(train, "claude-fable-5", "glm-5.3", fg53_cln_mb),
        "matched_clean": binary_transfer(train, "claude-fable-5", "glm-5.3", fg53_mp),
        "matched_same_source_clean": binary_transfer(train, "claude-fable-5", "glm-5.3", fg53_mp_ss),
        "matched_F3_typo": binary_transfer(train, "claude-fable-5", "glm-5.3", fg53_mp_f3),
    }
    fg53_mp.to_parquet(OUT_DIR / "pair_fable_glm53_matched_clean.parquet", index=False)

    # =========================================================================
    # 쌍 4: claude-fable-5 · glm-5.3-flash
    # =========================================================================
    fgfl_raw = p30_t[p30_t["model"].isin(["claude-fable-5", "glm-5.3-flash"])]
    fgfl_cln = p30_clean[p30_clean["model"].isin(["claude-fable-5", "glm-5.3-flash"])]
    fgfl_nokilupy = fgfl_cln[fgfl_cln["source_dataset"] != "kilupy/ntl-claude-family-passages"]
    fgfl_mp = make_matched_pairs(fgfl_cln, "claude-fable-5", "glm-5.3-flash", same_source=False)
    fgfl_mp_ss = make_matched_pairs(fgfl_cln, "claude-fable-5", "glm-5.3-flash", same_source=True)
    fgfl_mp_f3 = make_matched_pairs(fgfl_cln[fgfl_cln["pass_f3_typo"]], "claude-fable-5", "glm-5.3-flash", same_source=False)
    fgfl_cln_nim_f3 = pd.concat([fgfl_cln[["text", "model"]], nim_v12[nim_v12["pass_f3_typo"]][["text", "model"]]], ignore_index=True)

    results["fable_glm53flash"] = {
        "pool30_raw": binary_transfer(train, "claude-fable-5", "glm-5.3-flash", fgfl_raw),
        "pool30_clean": binary_transfer(train, "claude-fable-5", "glm-5.3-flash", fgfl_cln),
        "pool30_clean_no_kilupy_claude": binary_transfer(train, "claude-fable-5", "glm-5.3-flash", fgfl_nokilupy),
        "pool30_clean_plus_nim12_F3": binary_transfer(train, "claude-fable-5", "glm-5.3-flash", fgfl_cln_nim_f3),
        "matched_clean": binary_transfer(train, "claude-fable-5", "glm-5.3-flash", fgfl_mp),
        "matched_same_source_clean": binary_transfer(train, "claude-fable-5", "glm-5.3-flash", fgfl_mp_ss),
        "matched_F3_typo": binary_transfer(train, "claude-fable-5", "glm-5.3-flash", fgfl_mp_f3),
    }
    fgfl_mp.to_parquet(OUT_DIR / "pair_fable_glm53flash_matched_clean.parquet", index=False)

    # =========================================================================
    # 쌍 5: gpt-5.5 · kimi-k3 (pool30 clean high + markbarney + adisak high)
    # =========================================================================
    gk_raw = p30_t[p30_t["model"].isin(["gpt-5.5", "kimi-k3"])]
    gk_cln = p30_clean_khigh[p30_clean_khigh["model"].isin(["gpt-5.5", "kimi-k3"])]
    mb_kimi = mb_f2[mb_f2["model"] == "kimi-k3"]
    gk_full_v14 = pd.concat([
        gk_cln[["prompt_canon", "source_dataset", "model", "text", "stylo_p_train", "pass_f3_typo"]],
        mb_kimi[["prompt_canon", "source_dataset", "model", "text", "stylo_p_train", "pass_f3_typo"]],
        ak_hi[["prompt_canon", "source_dataset", "model", "text", "stylo_p_train", "pass_f3_typo"]],
    ], ignore_index=True)
    gk_mp = make_matched_pairs(
        pd.concat([gk_cln[["prompt_canon", "source_dataset", "model", "text", "stylo_p_train", "pass_f3_typo"]],
                   mb_kimi[["prompt_canon", "source_dataset", "model", "text", "stylo_p_train", "pass_f3_typo"]]], ignore_index=True),
        "gpt-5.5", "kimi-k3", same_source=False,
    )
    results["gpt55_kimi"] = {
        "pool30_raw": binary_transfer(train, "gpt-5.5", "kimi-k3", gk_raw),
        "pool30_clean_kimi_high": binary_transfer(train, "gpt-5.5", "kimi-k3", gk_cln),
        "pool30_clean_plus_mb_plus_adisak_hi_F2": binary_transfer(train, "gpt-5.5", "kimi-k3", gk_full_v14),
        "pool30_clean_plus_mb_plus_adisak_hi_F3": binary_transfer(train, "gpt-5.5", "kimi-k3", gk_full_v14[gk_full_v14["pass_f3_typo"]]),
        "matched_clean_plus_mb": binary_transfer(train, "gpt-5.5", "kimi-k3", gk_mp),
    }
    gk_full_v14.to_parquet(OUT_DIR / "pair_gpt55_kimi_v14_clean.parquet", index=False)

    print("\n[3/3] 요약 출력:", flush=True)
    for pk, d in results.items():
        print(f"=== {pk} ===")
        for k, v in d.items():
            print(f"  {k:42s}: {v}", flush=True)

    OUT_JSON.write_text(json.dumps({"results": results, "elapsed_s": round(time.time() - t0, 1)}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n완료 ({time.time()-t0:.1f}s) -> {OUT_JSON}")
    print("== S5_V14_MATCHED_PAIRS_DONE ==", flush=True)


if __name__ == "__main__":
    main()
