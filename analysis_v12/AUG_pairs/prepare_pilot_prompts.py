"""S5 v12: 무료 API 생성 파일럿 및 본 수집용 Open Pool 프롬프트 세트 준비 스크립트.

규칙:
- train.csv 지문·프롬프트는 절대 사용하지 않음.
- Open Pool v18(prompts.parquet) 공개 프롬프트 중 train 누수 위험이 없는 프롬프트만 엄선
  (max_sim_train_prompt < 0.14, max_cos_train < 0.25).
- 기존 Open Pool v18의 고충실도 파트너 모델(claude-fable-5, glm-5.3, gpt-5.5, gemini-3.7-flash)과
  같은 프롬프트 짝을 이루도록 우선 선별.
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
POOL30_PQ = ROOT / "data/aug_pairs/open_pool_20261130/ntl_open_pool.parquet"
PROMPTS_PQ = ROOT / "data/aug_pairs/open_pool_20261130/prompts.parquet"
MARKBARNEY_CSV = ROOT / "data/aug_pairs/markbarney_five_models_1k/passages.csv"
OUT_DIR = ROOT / "data/aug_pairs/pilot_prompts_v12"

BAD_GLM_SOURCES = {"kilupy/ntl-18-model-corpus", "hansamaqht/name-that-llm-glm-extra"}
LEN_SUFFIX_RE = re.compile(
    r"\s*(?:Write\s+a\s+single\s+paragraph\s+of\s+about\s+\d+\s+words[^.\n]*\.?|"
    r"Keep\s+it\s+to\s+a\s+single\s+paragraph[^.\n]*\.?|"
    r"Respond\s+in\s+a\s+single\s+paragraph[^.\n]*\.?)\s*$",
    re.I,
)


def clean_base_prompt(p: str) -> str:
    s = str(p).strip()
    while True:
        ns = LEN_SUFFIX_RE.sub("", s).strip()
        if ns == s:
            break
        s = ns
    return s


def sample_target_words(n: int, seed: int) -> np.ndarray:
    """train.csv 길이 분포(36~274단어, 중앙값 ~101단어)와 맞는 로그-균등 목표 길이 [45, 230]."""
    rng = np.random.default_rng(seed)
    vals = np.exp(rng.uniform(np.log(45.0), np.log(230.0), size=n))
    return np.round(vals).astype(int)


def format_user_message(base_prompt: str, target_words: int) -> str:
    return f"{base_prompt}\n\nWrite a single paragraph of about {target_words} words, with no title or headings."


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    pr = pd.read_parquet(PROMPTS_PQ)
    pr["base_prompt"] = pr["prompt_text"].map(clean_base_prompt)
    # 너무 짧거나 빈 프롬프트 제외
    pr = pr[pr["base_prompt"].str.len() >= 25].drop_duplicates("prompt_canon").reset_index(drop=True)

    meta = pd.read_parquet(
        POOL30_PQ,
        columns=[
            "prompt_canon", "model", "source_dataset", "gen_reasoning",
            "max_sim_train_prompt", "max_cos_train", "flag_near_train_prompt",
            "flag_train_prompt_regen",
        ],
    )
    meta = meta[meta["prompt_canon"].fillna("").astype(str) != ""].copy()

    # 프롬프트 단위 누수 필터: 해당 프롬프트의 모든 풀 행이 안전 기준 통과해야 함
    p_leak = meta.groupby("prompt_canon").agg(
        max_sim=("max_sim_train_prompt", "max"),
        max_cos=("max_cos_train", "max"),
        near_flag=("flag_near_train_prompt", "max"),
        regen_flag=("flag_train_prompt_regen", "max"),
    )
    safe_prompts = set(
        p_leak[
            (p_leak["max_sim"].fillna(1.0) < 0.14)
            & (p_leak["max_cos"].fillna(1.0) < 0.25)
            & (~p_leak["near_flag"].fillna(False).astype(bool))
            & (~p_leak["regen_flag"].fillna(False).astype(bool))
        ].index
    )
    pr_safe = pr[pr["prompt_canon"].isin(safe_prompts)].copy()
    print(f"전체 프롬프트={len(pr):,}, 누수 안전 프롬프트(sim<0.14, cos<0.25)={len(pr_safe):,}")

    # 모델별 존재 프롬프트 집합
    has_model = {m: set(g["prompt_canon"]) for m, g in meta.groupby("model")}
    has_fable_good = set(
        meta[(meta["model"] == "claude-fable-5") & (meta["source_dataset"] != "bingli283/ntl-gen-pilot-v1")]["prompt_canon"]
    )
    has_glm53_def = set(
        meta[
            (meta["model"] == "glm-5.3")
            & (meta["gen_reasoning"] == "default")
            & (~meta["source_dataset"].isin(BAD_GLM_SOURCES))
        ]["prompt_canon"]
    )
    has_kimi_high = set(
        meta[(meta["model"] == "kimi-k3") & (meta["gen_reasoning"] == "high")]["prompt_canon"]
    )
    has_gpt55 = has_model.get("gpt-5.5", set())
    has_g37 = has_model.get("gemini-3.7-flash", set())

    # markbarney glm-5.3 프롬프트(flash가 temp=0.3으로 폐기되어 재매칭 가치 높음)
    mb = pd.read_csv(MARKBARNEY_CSV, usecols=["prompt_id", "model", "target_words"])
    mb_glm53_pids = set(mb[mb["model"] == "glm-5.3"]["prompt_id"].astype(str))

    def build_set(name: str, candidate_pids: set[str], max_n: int, seed: int, pilot_n: int = 100) -> pd.DataFrame:
        sub = pr_safe[pr_safe["prompt_canon"].isin(candidate_pids)].copy()
        # panel_labels가 높을수록 18-모델 완전 패널 완성에 기여하므로 먼저 정렬하되 시드로 셔플 혼합
        rng = np.random.default_rng(seed)
        sub = sub.iloc[rng.permutation(len(sub))].head(max_n).reset_index(drop=True)
        sub["target_words"] = sample_target_words(len(sub), seed=seed + 100)
        sub["user_message"] = [format_user_message(bp, tw) for bp, tw in zip(sub["base_prompt"], sub["target_words"])]
        sub["is_pilot"] = np.arange(len(sub)) < pilot_n
        sub["prompt_set"] = name
        out_path = OUT_DIR / f"{name}.parquet"
        sub[["prompt_canon", "base_prompt", "target_words", "user_message", "panel_labels", "is_pilot", "prompt_set"]].to_parquet(
            out_path, index=False
        )
        print(f"  저장: {out_path.name:42s} rows={len(sub):4d} (pilot={int(sub['is_pilot'].sum()):3d})")
        return sub

    # 1) GLM 3자 짝(기존 claude-fable-5 있음 + glm-5.3 & glm-5.3-flash 둘 다 없음)
    cand_glm_pair = has_fable_good - has_model.get("glm-5.3", set()) - has_model.get("glm-5.3-flash", set())
    build_set("prompts_glm_pair_with_fable", cand_glm_pair, max_n=1500, seed=101, pilot_n=100)

    # 2) NVIDIA NIM glm-5.3-flash 전용 짝: 기존 고충실도 glm-5.3(default) 또는 markbarney glm-5.3이 있고 flash가 없는(또는 재매칭할) 프롬프트
    cand_flash_match = ((has_glm53_def & has_fable_good) - has_model.get("glm-5.3-flash", set())) | (
        mb_glm53_pids - has_model.get("glm-5.3-flash", set())
    )
    # 부족하면 has_glm53_def 중 flash 없는 것 + has_fable_good 중 flash 없는 것 보충
    if len(cand_flash_match) < 1500:
        extra = (has_glm53_def - has_model.get("glm-5.3-flash", set())) | (has_fable_good - has_model.get("glm-5.3-flash", set()))
        cand_flash_match = cand_flash_match | extra
    build_set("prompts_glm_flash_matched", cand_flash_match, max_n=1500, seed=202, pilot_n=100)

    # 3) Kimi-K3 (reasoning=high) + 기존 gpt-5.5 짝: gpt-5.5 있고 kimi-k3(high) 없는 프롬프트
    cand_kimi = has_gpt55 - has_kimi_high
    build_set("prompts_kimi_with_gpt55", cand_kimi, max_n=1500, seed=303, pilot_n=100)

    # 4) Google AI Studio gemini-3.8-flash 설정 실험(thinkingBudget=0 등): 기존 gemini-3.7-flash 있는 프롬프트
    cand_g38 = has_g37.copy()
    build_set("prompts_gemini38_with_37", cand_g38, max_n=500, seed=404, pilot_n=100)


if __name__ == "__main__":
    main()
