"""S5 v14: 동일 제공처·동일 프롬프트 짝 생성용 누수-안전 프롬프트 세트 준비.

원칙:
- train.csv 지문·프롬프트 절대 미사용.
- Open Pool v18 공개 프롬프트 중 엄격 누수 필터(sim < 0.14, cos < 0.25, flag=False) 통과 프롬프트만.
- 생성할 쌍의 두 모델이 모두 같은 prompt_canon·target_words·user_message를 쓰도록 고정.
"""
from __future__ import annotations

import sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from analysis_v12.AUG_pairs.prepare_pilot_prompts import clean_base_prompt, format_user_message, sample_target_words

POOL30_PQ = ROOT / "data/aug_pairs/open_pool_20261130/ntl_open_pool.parquet"
PROMPTS_PQ = ROOT / "data/aug_pairs/open_pool_20261130/prompts.parquet"
OUT_DIR = ROOT / "data/aug_pairs/prompts_v14"
BAD_GLM = {"kilupy/ntl-18-model-corpus", "hansamaqht/name-that-llm-glm-extra"}


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    pr = pd.read_parquet(PROMPTS_PQ)
    pr["base_prompt"] = pr["prompt_text"].map(clean_base_prompt)
    pr = pr[pr["base_prompt"].str.len() >= 25].drop_duplicates("prompt_canon").reset_index(drop=True)

    meta = pd.read_parquet(
        POOL30_PQ,
        columns=[
            "prompt_canon", "model", "source_dataset", "gen_reasoning",
            "max_sim_train_prompt", "max_cos_train", "flag_near_train_prompt", "flag_train_prompt_regen",
        ],
    )
    meta = meta[meta["prompt_canon"].fillna("").astype(str) != ""].copy()
    p_leak = meta.groupby("prompt_canon").agg(
        max_sim=("max_sim_train_prompt", "max"),
        max_cos=("max_cos_train", "max"),
        near_flag=("flag_near_train_prompt", "max"),
        regen_flag=("flag_train_prompt_regen", "max"),
    )
    safe = set(
        p_leak[
            (p_leak["max_sim"].fillna(1.0) < 0.14)
            & (p_leak["max_cos"].fillna(1.0) < 0.25)
            & (~p_leak["near_flag"].fillna(False).astype(bool))
            & (~p_leak["regen_flag"].fillna(False).astype(bool))
        ].index
    )
    pr_safe = pr[pr["prompt_canon"].isin(safe)].copy()
    has_m = {m: set(g["prompt_canon"]) for m, g in meta.groupby("model")}
    has_fable_good = set(
        meta[
            (meta["model"] == "claude-fable-5")
            & (~meta["source_dataset"].isin({"bingli283/ntl-gen-pilot-v1", "kilupy/ntl-claude-family-passages"}))
        ]["prompt_canon"]
    )
    has_glm53_good = set(
        meta[
            (meta["model"] == "glm-5.3")
            & (~meta["source_dataset"].isin(BAD_GLM))
            & (meta["gen_reasoning"] != "low")
        ]["prompt_canon"]
    )
    has_flash_good = set(
        meta[
            (meta["model"] == "glm-5.3-flash")
            & (~meta["source_dataset"].isin(BAD_GLM))
        ]["prompt_canon"]
    )

    def save_set(name: str, pids: set[str], max_n: int, seed: int):
        sub = pr_safe[pr_safe["prompt_canon"].isin(pids)].copy()
        rng = np.random.default_rng(seed)
        sub = sub.iloc[rng.permutation(len(sub))].head(max_n).reset_index(drop=True)
        sub["target_words"] = sample_target_words(len(sub), seed=seed + 17)
        sub["user_message"] = [format_user_message(bp, tw) for bp, tw in zip(sub["base_prompt"], sub["target_words"])]
        out = OUT_DIR / f"{name}.parquet"
        sub[["prompt_canon", "base_prompt", "target_words", "user_message", "panel_labels"]].to_parquet(out, index=False)
        print(f"저장: {out.name:42s} rows={len(sub)}")

    # 1) GLM 2종 동일 제공처 짝 (기존 고충실도 claude-fable-5 보유, glm-5.3·flash 미보유 → 3자 짝)
    cand_glm = has_fable_good - has_m.get("glm-5.3", set()) - has_m.get("glm-5.3-flash", set())
    save_set("prompts_glm_pair_with_fable_v14", cand_glm, max_n=1500, seed=1401)

    # 2) Gemini 3.7 + 3.8 동일 제공처 짝 (둘 다 미보유 프롬프트 우선)
    cand_gem = set(pr_safe["prompt_canon"]) - has_m.get("gemini-3.7-flash", set()) - has_m.get("gemini-3.8-flash", set())
    if len(cand_gem) < 1500:
        cand_gem |= set(pr_safe["prompt_canon"]) - has_m.get("gemini-3.7-flash", set())
    save_set("prompts_g37_g38_matched_v14", cand_gem, max_n=1500, seed=1402)

    # 3) claude-fable-5 보강 (기존 고충실도 glm-5.3 + flash 모두 보유, fable-5 미보유 → 3자 짝)
    cand_fable = (has_glm53_good & has_flash_good) - has_m.get("claude-fable-5", set())
    save_set("prompts_fable_with_glm_v14", cand_fable, max_n=1000, seed=1403)


if __name__ == "__main__":
    main()
