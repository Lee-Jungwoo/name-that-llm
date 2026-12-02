"""S5 v14 최종 결합 레시피 검증: 순수 고품질 증강 조합의 5개 난제 쌍 전이 AUC 최종 확인.

구성:
- pool30 엄격 정제 (저충실도 소스 제거 + 누수 필터 + glm-5.3 low 제거 + kimi-k3 high만)
- 신규 검증 완료 고품질 증강만 투입:
  1. claude-fable-5: ystsuji claude_code_gen F2 (2,785행, F6 1,949행)
  2. glm-5.3: ystsuji maniceet F2 (1,694행) + markbarney F2 (898행)
  3. glm-5.3-flash: ystsuji maniceet F2 (2,680행) + NIM v14 F6_prop70 (576행) / v12 F6 (363행)
  4. gemini-3.7-flash: markbarney 3.7 F2 (785행; colajia·nlm_v5 3.7 제외!)
  5. kimi-k3: adisak high F2 (2,097행) + markbarney F2 (905행)
- 또한 ystsuji claude-fable-5(2,785) + pool30 clean glm-5.3/flash의 신규 3자 짝(triples) parquet도 저장한다.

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

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "analysis_corpus"))
sys.path.insert(0, str(ROOT))
import common  # noqa: E402
from analysis_v12.AUG_pairs.eval_generated import binary_transfer  # noqa: E402

LABELS = common.LABELS
OUT_JSON = ROOT / "out/aug_pairs/v14_combined_recipes_eval.json"
OUT_TRIPLES = ROOT / "data/aug_pairs/matched_v14/triples_fable_glm53_flash_v14.parquet"

LOW_FID_BY_MODEL = {
    "gemini-3.7-flash": {"prvsiyan/prvsiyans-extended-name-that-llm-dataset"},
    "gemini-3.8-flash": {"adurey/ntl-proxy-gen-20261031", "bingli283/ntl-gen-pilot-v1", "kilupy/ntl-18-model-corpus"},
    "glm-5.3": {"kilupy/ntl-18-model-corpus", "hansamaqht/name-that-llm-glm-extra"},
    "glm-5.3-flash": {"kilupy/ntl-18-model-corpus", "hansamaqht/name-that-llm-glm-extra"},
    "claude-fable-5": {"bingli283/ntl-gen-pilot-v1"},
    "gpt-5.5": {"kilupy/ntl-18-model-corpus"},
    "kimi-k3": {"kilupy/ntl-18-model-corpus"},
}


def main():
    t0 = time.time()
    print("=== S5 v14 최종 결합 레시피 전이 AUC 검증 ===", flush=True)

    train = pd.read_csv(ROOT / "data/name-that-llm/train.csv")
    train["text"] = train["text"].astype(str)
    train["norm"] = train["text"].map(common.norm)
    tr_norms = set(train["norm"])

    p30 = pd.read_parquet(
        ROOT / "data/aug_pairs/open_pool_20261130/ntl_open_pool.parquet",
        columns=[
            "text", "model", "prompt_canon", "source_dataset", "gen_reasoning",
            "max_sim_train_prompt", "max_cos_train", "flag_near_train_prompt", "flag_train_prompt_regen",
        ],
    )
    p30["text"] = p30["text"].fillna("").astype(str)
    p30["norm"] = p30["text"].map(common.norm)
    p30 = p30[(p30["model"].isin(LABELS)) & (~p30["norm"].isin(tr_norms))].reset_index(drop=True)

    bad_mask = np.zeros(len(p30), dtype=bool)
    for m, bad_srcs in LOW_FID_BY_MODEL.items():
        bad_mask |= (p30["model"] == m) & (p30["source_dataset"].isin(bad_srcs))
    leak_ok = (
        (p30["max_sim_train_prompt"].fillna(0.0) < 0.1840)
        & (p30["max_cos_train"].fillna(0.0) < 0.30)
        & (~p30["flag_near_train_prompt"].fillna(False).astype(bool))
        & (~p30["flag_train_prompt_regen"].fillna(False).astype(bool))
    )
    p30_cln = p30[(~bad_mask) & leak_ok].copy().reset_index(drop=True)
    p30_nolow = p30_cln[~((p30_cln["model"] == "glm-5.3") & (p30_cln["gen_reasoning"] == "low"))].copy()
    p30_khigh = p30_cln[(p30_cln["model"] != "kimi-k3") | (p30_cln["gen_reasoning"] == "high")].copy()

    # 검증된 신규 증강 로드
    cc = pd.read_parquet(ROOT / "data/aug_pairs/filtered_v14/ystsuji_claude_code_f2_filtered.parquet")
    cc_fab = cc[cc["model"] == "claude-fable-5"].copy()
    man = pd.read_parquet(ROOT / "data/aug_pairs/filtered_v14/ystsuji_maniceet_glm_f2_filtered.parquet")
    man_g53 = man[man["model"] == "glm-5.3"].copy()
    man_fl = man[man["model"] == "glm-5.3-flash"].copy()
    mb = pd.read_parquet(ROOT / "data/aug_pairs/filtered_v12/markbarney_4labels_f2_filtered.parquet")
    mb_g53 = mb[mb["model"] == "glm-5.3"].copy()
    mb_37 = mb[mb["model"] == "gemini-3.7-flash"].copy()
    mb_kimi = mb[mb["model"] == "kimi-k3"].copy()
    ak = pd.read_parquet(ROOT / "data/aug_pairs/filtered_v14/adisak_kimi_k3_f2_filtered.parquet")
    ak_hi = ak[ak["reasoning_effort"] == "high"].copy()
    nim12 = pd.read_parquet(ROOT / "data/aug_pairs/gen_glm-5_3-flash/nim_glm53flash_v12_clean.parquet")
    nim14 = pd.read_parquet(ROOT / "data/aug_pairs/gen_glm-5_3-flash/nim_glm53flash_v14_clean.parquet")

    # 신규 3자 짝(fable-5 + glm-5.3 + glm-5.3-flash) 구축 저장 (pool30_nolow + cc_fab + nim14)
    p30_glm_tri = p30_nolow[p30_nolow["model"].isin(["claude-fable-5", "glm-5.3", "glm-5.3-flash"])][["prompt_canon", "source_dataset", "model", "text"]].copy()
    cc_fab_tri = cc_fab[["prompt_canon", "source", "model", "text"]].rename(columns={"source": "source_dataset"})
    nim14_tri = nim14[nim14["pass_f6_prop70"]][["prompt_canon", "provider", "model", "text"]].rename(columns={"provider": "source_dataset"})
    tri_all = pd.concat([p30_glm_tri, cc_fab_tri, nim14_tri], ignore_index=True)
    tri_all = tri_all[tri_all["prompt_canon"].fillna("").astype(str) != ""]
    p_fab = set(tri_all[tri_all["model"] == "claude-fable-5"]["prompt_canon"])
    p_g53 = set(tri_all[tri_all["model"] == "glm-5.3"]["prompt_canon"])
    p_fl = set(tri_all[tri_all["model"] == "glm-5.3-flash"]["prompt_canon"])
    tri_pids = p_fab & p_g53 & p_fl
    tri_df = tri_all[tri_all["prompt_canon"].isin(tri_pids)].drop_duplicates(["prompt_canon", "model"]).reset_index(drop=True)
    tri_df.to_parquet(OUT_TRIPLES, index=False)
    print(f"신규 통합 3자 짝 저장: {OUT_TRIPLES} (triples={len(tri_pids)}, rows={len(tri_df)})", flush=True)

    # 최종 결합 레시피 전이 AUC 비교
    res = {
        "glm_53_flash": {
            "pool30_raw": binary_transfer(train, "glm-5.3", "glm-5.3-flash", p30[["text", "model"]]),
            "pool30_nolow": binary_transfer(train, "glm-5.3", "glm-5.3-flash", p30_nolow[["text", "model"]]),
            "pool30_nolow_plus_maniceet_F2": binary_transfer(train, "glm-5.3", "glm-5.3-flash", pd.concat([p30_nolow[["text", "model"]], man[["text", "model"]]], ignore_index=True)),
            "pool30_nolow_plus_maniceet_plus_nim12F6": binary_transfer(train, "glm-5.3", "glm-5.3-flash", pd.concat([p30_nolow[["text", "model"]], man[["text", "model"]], nim12[nim12["pass_f6_prop70"]][["text", "model"]]], ignore_index=True)),
            "pool30_nolow_plus_maniceet_plus_nim14F6": binary_transfer(train, "glm-5.3", "glm-5.3-flash", pd.concat([p30_nolow[["text", "model"]], man[["text", "model"]], nim14[nim14["pass_f6_prop70"]][["text", "model"]]], ignore_index=True)),
            "pool30_nolow_plus_maniceet_plus_mbg53_plus_nim12F6": binary_transfer(train, "glm-5.3", "glm-5.3-flash", pd.concat([p30_nolow[["text", "model"]], man[["text", "model"]], mb_g53[["text", "model"]], nim12[nim12["pass_f6_prop70"]][["text", "model"]]], ignore_index=True)),
        },
        "fable_glm53": {
            "pool30_raw": binary_transfer(train, "claude-fable-5", "glm-5.3", p30[["text", "model"]]),
            "pool30_nolow": binary_transfer(train, "claude-fable-5", "glm-5.3", p30_nolow[["text", "model"]]),
            "pool30_nolow_plus_ccfab_plus_manG53": binary_transfer(train, "claude-fable-5", "glm-5.3", pd.concat([p30_nolow[["text", "model"]], cc_fab[["text", "model"]], man_g53[["text", "model"]]], ignore_index=True)),
            "pool30_nolow_plus_ccfab_plus_manG53_plus_mbG53": binary_transfer(train, "claude-fable-5", "glm-5.3", pd.concat([p30_nolow[["text", "model"]], cc_fab[["text", "model"]], man_g53[["text", "model"]], mb_g53[["text", "model"]]], ignore_index=True)),
            "triples_only_fable_glm53": binary_transfer(train, "claude-fable-5", "glm-5.3", tri_df[["text", "model"]]),
        },
        "fable_glm53flash": {
            "pool30_raw": binary_transfer(train, "claude-fable-5", "glm-5.3-flash", p30[["text", "model"]]),
            "pool30_clean": binary_transfer(train, "claude-fable-5", "glm-5.3-flash", p30_cln[["text", "model"]]),
            "pool30_clean_plus_ccfab_plus_manFl": binary_transfer(train, "claude-fable-5", "glm-5.3-flash", pd.concat([p30_cln[["text", "model"]], cc_fab[["text", "model"]], man_fl[["text", "model"]]], ignore_index=True)),
            "pool30_clean_plus_ccfab_plus_manFl_plus_nim14F6": binary_transfer(train, "claude-fable-5", "glm-5.3-flash", pd.concat([p30_cln[["text", "model"]], cc_fab[["text", "model"]], man_fl[["text", "model"]], nim14[nim14["pass_f6_prop70"]][["text", "model"]]], ignore_index=True)),
            "triples_only_fable_flash": binary_transfer(train, "claude-fable-5", "glm-5.3-flash", tri_df[["text", "model"]]),
        },
        "gpt55_kimi": {
            "pool30_raw": binary_transfer(train, "gpt-5.5", "kimi-k3", p30[["text", "model"]]),
            "pool30_khigh_plus_mb_plus_adisak_F2": binary_transfer(train, "gpt-5.5", "kimi-k3", pd.concat([p30_khigh[["text", "model"]], mb_kimi[["text", "model"]], ak_hi[["text", "model"]]], ignore_index=True)),
        },
        "gemini_37_38": {
            "pool30_raw": binary_transfer(train, "gemini-3.7-flash", "gemini-3.8-flash", p30[["text", "model"]]),
            "pool30_clean_plus_mb37_nocolajia": binary_transfer(train, "gemini-3.7-flash", "gemini-3.8-flash", pd.concat([p30_cln[["text", "model"]], mb_37[["text", "model"]]], ignore_index=True)),
        },
    }

    for pk, d in res.items():
        print(f"\n=== {pk} ===")
        for k, v in d.items():
            print(f"  {k:52s}: {v}", flush=True)

    OUT_JSON.write_text(json.dumps({"triples_count": int(len(tri_pids)), "results": res, "elapsed_s": round(time.time() - t0, 1)}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n완료 ({time.time()-t0:.1f}s) -> {OUT_JSON}")
    print("== S5_V14_COMBINED_RECIPES_DONE ==", flush=True)


if __name__ == "__main__":
    main()
