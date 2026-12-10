"""v20-H2 (b): Open Pool 판 20 중 공개 칸 학습 풀이 안 본 행. CPU, 1분 안쪽.

- q14v5 학습 풀 = dhruvtibarewal/nlm-matched-clean `nlm_pool_v5.parquet`(119,899행, Fully Reproducible 노트북 셀 15).
- native Q8 외부 풀 = stage7_expansion_v1: 앞 풀(비공개) + `nlm_pool_v2.parquet` 새 행(stage7_protocol.merge_external). 앞 풀은 알 수 없음 → nlm_pool_v2·v5와의 겹침만 셈(하한).
- 텍스트 키 = stage7_protocol.canonical_text(NFKC, 공백 접기, casefold)의 sha256.
출력: 표준 출력(로그), out/v20/H2/pool20_unseen.parquet(판 20 중 nlm_pool_v5에 없는 행의 키·model·source 열)
"""
import hashlib
import unicodedata
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]


def key(t):
    return hashlib.sha256(" ".join(unicodedata.normalize("NFKC", str(t)).split()).casefold().encode()).hexdigest()


def main():
    p20 = pd.read_parquet(ROOT / "out/v20/T/pool20/ntl_open_pool.parquet")
    print("pool v20 rows", len(p20), "cols", list(p20.columns)[:20])
    v5 = pd.read_parquet(ROOT / "data/nlm-matched-clean/nlm_pool_v5.parquet")
    v2 = pd.read_parquet(ROOT / "data/nlm-matched-clean/nlm_pool_v2.parquet")
    tr = pd.read_csv(ROOT / "data/name-that-llm/train.csv")
    print("nlm_pool_v5 rows", len(v5), "cols", list(v5.columns), "| nlm_pool_v2 rows", len(v2), "cols", list(v2.columns))
    k20 = p20.text.map(key)
    k5, k2, ktr = set(v5.text.map(key)), set(v2.text.map(key)), set(tr.text.map(key))
    flag = p20.flag_train_prompt_regen.astype(bool) if "flag_train_prompt_regen" in p20 else pd.Series(False, index=p20.index)
    in5, in2, intr = k20.isin(k5), k20.isin(k2), k20.isin(ktr)
    print(f"pool v20: in nlm_pool_v5 {int(in5.sum())} | in nlm_pool_v2 {int(in2.sum())} | in train.csv {int(intr.sum())} | flag_train_prompt_regen {int(flag.sum())}")
    unseen = ~in5 & ~intr
    print(f"pool v20 not in nlm_pool_v5 and not train: {int(unseen.sum())} | also not flag_train_prompt_regen: {int((unseen & ~flag).sum())}")
    print(f"pool v20 not in nlm_pool_v2/v5 and not train (native lower bound of unseen): {int((~in5 & ~in2 & ~intr).sum())}")
    for col in ("source", "src", "generator", "origin"):
        if col in p20.columns:
            print(f"unseen by {col} (top 15):")
            print(p20.loc[unseen & ~flag, col].value_counts().head(15).to_string())
            break
    print("unseen per model:")
    print(p20.loc[unseen & ~flag, "model"].value_counts().to_string())
    out = ROOT / "out/v20/H2/pool20_unseen.parquet"
    keep = [c for c in ("model", "source", "src", "match_weight") if c in p20.columns]
    p20.loc[unseen & ~flag, keep].assign(key=k20[unseen & ~flag]).to_parquet(out)
    print("saved", out)


if __name__ == "__main__":
    main()


def breakdown():
    """판 20 안 본 행의 출처·train 가까움(closest-first 재료) 분포."""
    p20 = pd.read_parquet(ROOT / "out/v20/T/pool20/ntl_open_pool.parquet",
                          columns=["text", "source_dataset", "max_cos_train", "max_sim_train_prompt", "flag_near_train_prompt", "flag_kb_proxy"])
    v5 = set(pd.read_parquet(ROOT / "data/nlm-matched-clean/nlm_pool_v5.parquet").text.map(key))
    un = ~p20.text.map(key).isin(v5)
    u = p20[un]
    print("unseen by source_dataset (top 15):")
    print(u.source_dataset.value_counts().head(15).to_string())
    print("ystsuji rows in v20 (any):", int(p20.source_dataset.astype(str).str.contains("ystsuji").sum()))
    print("unseen max_cos_train >= 0.3 (nlm_pool_v5 filter would drop):", int((u.max_cos_train >= 0.3).sum()))
    print("unseen flag_near_train_prompt:", int(u.flag_near_train_prompt.astype(bool).sum()), "| flag_kb_proxy:", int(u.flag_kb_proxy.astype(bool).sum()))
    q = u.max_sim_train_prompt.quantile([0.5, 0.75, 0.9, 0.95]).round(3).to_dict()
    print("unseen max_sim_train_prompt quantiles:", q, "| seen:", p20[~un].max_sim_train_prompt.quantile([0.5, 0.75, 0.9, 0.95]).round(3).to_dict())


if __name__ == "__main__" and __import__("os").environ.get("H2_BREAKDOWN"):
    breakdown()
