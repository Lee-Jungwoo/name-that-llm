"""실험 14-H13 E1(풀 단계) 학습 행 고정 (S2, design.md 3.3절). CPU, 약 1분, 메모리 약 3GB.

규칙 (S5 v14 최종 레시피, analysis_v14/AUG_pairs/eval_v14_combined_recipes.py와 같은 정제):
  P  = Open Pool 11/30 판(pool30) 세 라벨, train 정규화 중복 제거, 모델별 저충실도 출처 제거, 누수 엄격 제거
       (max_sim_train_prompt < 0.1840, max_cos_train < 0.30, flag_near_train_prompt·flag_train_prompt_regen 아님),
       glm-5.3 gen_reasoning == "low" 제거 (= S5 p30_nolow). 추가로 v9 규칙: prompt_group 끝 id가 train prompt_id인 행 제거.
  CC = ystsuji Claude Code claude-fable-5 F2 2,785행. MAN = ystsuji maniceet glm-5.3 1,694 + glm-5.3-flash 2,680 (F2).
  TRI = data/aug_pairs/matched_v14/triples_fable_glm53_flash_v14.parquet (4,838 프롬프트 × 3라벨, NIM flash F6 30행 포함).
  E1 = TRI ∪ P ∪ CC ∪ MAN. NIM glm-5.3-flash는 TRI 안 30행만 (S5: maniceet와 NIM을 함께 넣으면 쌍 AUC 하락).
  중복: 정규화 텍스트(common.norm) 기준 첫 행만 남김(TRI 행 우선). train 정규화 텍스트와 같은 행은 뺌.
  unit: TRI 행은 프롬프트(prompt_canon)마다 unit 하나(3행), 나머지는 행마다 unit 하나.
저장: out/v14/H13/data/e1_rows.parquet (열 text, model, y3, unit, is_triple, origin, prompt_canon, norm_sha1). md5는 로그에.
"""
import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "analysis_corpus"))
import common  # noqa: E402

T3 = ["claude-fable-5", "glm-5.3", "glm-5.3-flash"]
LOW_FID = {"glm-5.3": {"kilupy/ntl-18-model-corpus", "hansamaqht/name-that-llm-glm-extra"},
           "glm-5.3-flash": {"kilupy/ntl-18-model-corpus", "hansamaqht/name-that-llm-glm-extra"},
           "claude-fable-5": {"bingli283/ntl-gen-pilot-v1"}}
OUT = ROOT / "out/v14/H13/data/e1_rows.parquet"

train = pd.read_csv(ROOT / "data/name-that-llm/train.csv")
tr_norm = set(train["text"].astype(str).map(common.norm))
tr_pid = set(train["prompt_id"].astype(str))

p = pd.read_parquet(ROOT / "data/aug_pairs/open_pool_20261130/ntl_open_pool.parquet",
                    columns=["text", "model", "prompt_canon", "prompt_group", "source_dataset", "gen_reasoning", "max_sim_train_prompt",
                             "max_cos_train", "flag_near_train_prompt", "flag_train_prompt_regen"])
p = p[p["model"].isin(T3)].copy()
p["text"] = p["text"].fillna("").astype(str)
p["norm"] = p["text"].map(common.norm)
n0 = p["model"].value_counts().reindex(T3).tolist()
bad = np.zeros(len(p), bool)
for m, s in LOW_FID.items():
    bad |= (p["model"] == m).values & p["source_dataset"].isin(s).values
leak_ok = ((p["max_sim_train_prompt"].fillna(0.0) < 0.1840) & (p["max_cos_train"].fillna(0.0) < 0.30)
           & ~p["flag_near_train_prompt"].fillna(False).astype(bool) & ~p["flag_train_prompt_regen"].fillna(False).astype(bool)).values
low = ((p["model"] == "glm-5.3") & (p["gen_reasoning"] == "low")).values
trdup = p["norm"].isin(tr_norm).values
pid = p["prompt_group"].fillna("").astype(str).str.split(":").str[-1].isin(tr_pid).values
print(f"pool30 세 라벨 {n0} | train 정규화 중복 {trdup.sum()} | 저충실도 출처 {bad.sum()} | 누수 엄격 {(~leak_ok).sum()} | "
      f"glm-5.3 low {low.sum()} | v9 train prompt id {pid.sum()}")
P = p[~trdup & ~bad & leak_ok & ~low].copy()
print(f"  S5 p30_nolow 세 라벨: {P['model'].value_counts().reindex(T3).tolist()} (S5 JSON: fable 11,781 / glm-5.3 9,328 / flash 11,463)")
P = P[~P["prompt_group"].fillna("").astype(str).str.split(":").str[-1].isin(tr_pid).values]
P["origin"] = "pool30"

cc = pd.read_parquet(ROOT / "data/aug_pairs/filtered_v14/ystsuji_claude_code_f2_filtered.parquet")
cc = cc[cc["model"] == "claude-fable-5"].assign(origin="cc_fable")
man = pd.read_parquet(ROOT / "data/aug_pairs/filtered_v14/ystsuji_maniceet_glm_f2_filtered.parquet").assign(origin="maniceet")
tri = pd.read_parquet(ROOT / "data/aug_pairs/matched_v14/triples_fable_glm53_flash_v14.parquet")
tri["origin"] = np.where(tri["source_dataset"] == "self/claude-code-cli", "cc_fable",
                         np.where(tri["source_dataset"] == "nvidia_nim", "nim_f6", "pool30"))
tri["is_triple"] = True
cols = ["text", "model", "prompt_canon", "origin"]
rest = pd.concat([P[cols], cc[cols], man[cols]], ignore_index=True).assign(is_triple=False)
allr = pd.concat([tri[cols + ["is_triple"]], rest], ignore_index=True)
allr["text"] = allr["text"].astype(str)
allr["norm"] = allr["text"].map(common.norm)
n_tr = int(allr["norm"].isin(tr_norm).sum())
allr = allr[~allr["norm"].isin(tr_norm)]
nb = len(allr)
allr = allr.drop_duplicates("norm", keep="first").reset_index(drop=True)
print(f"합치기: train 정규화 중복 {n_tr}행 뺌, 서로 중복 {nb - len(allr)}행 뺌")
assert allr["is_triple"].sum() == 14514, allr["is_triple"].sum()
assert (allr["text"].str.strip() != "").all()
allr["y3"] = allr["model"].map({m: i for i, m in enumerate(T3)}).astype(int)
tri_key = allr["prompt_canon"].where(allr["is_triple"], None)
codes = {k: i for i, k in enumerate(pd.unique(tri_key[allr["is_triple"]]))}
unit = np.where(allr["is_triple"], tri_key.map(codes).fillna(-1).astype(int), -1)
nxt = len(codes)
unit[unit < 0] = np.arange(nxt, nxt + (unit < 0).sum())
allr["unit"] = unit
assert (allr[allr["is_triple"]].groupby("unit")["y3"].apply(lambda s: sorted(s) == [0, 1, 2])).all()
allr["norm_sha1"] = allr["norm"].map(lambda s: hashlib.sha1(s.encode()).hexdigest())
out = allr[["text", "model", "y3", "unit", "is_triple", "origin", "prompt_canon", "norm_sha1"]]
OUT.parent.mkdir(parents=True, exist_ok=True)
out.to_parquet(OUT, index=False)
print("\n라벨 × 출처 (행 수):")
print(pd.crosstab(out["model"], [out["is_triple"], out["origin"]], margins=True).to_string())
cnt = out["y3"].value_counts().sort_index().values
w = len(out) / 3 / cnt
print(f"\nE1 {len(out):,}행, unit {out['unit'].nunique():,}개 (3자 짝 {len(codes):,}) | 라벨별 {cnt.tolist()} | "
      f"라벨 균형 행 가중치 {np.round(w, 4).tolist()} | 프롬프트 수(라벨별) "
      f"{[int(out[out.y3 == k]['prompt_canon'].nunique()) for k in range(3)]}")
print(f"저장 {OUT} md5 {hashlib.md5(OUT.read_bytes()).hexdigest()}")
