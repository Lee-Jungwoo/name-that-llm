"""실험 14-H22 S2 길이 점검 (design.md 3.2절 입력 길이를 정하려고). DeBERTa-v3 토크나이저(v11-H4 kaggle_ds)로
train 2,699행과 짝 파일 4개 지문의 토큰 수(특수 토큰 없이)를 세고, 지문당 상한별 잘린 비율과 짝 입력 길이를 적습니다.
사용: nice -n 10 out/v11/H4/smoke/venv/bin/python -I -W ignore analysis_v14/H22_pair_xenc/s2_tok.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
tok = AutoTokenizer.from_pretrained(str(ROOT / "out/v11/H4/kaggle_ds/ntl_deb_base"))
csv = next(p for p in (ROOT / "data/train.csv", ROOT / "data/name-that-llm/train.csv") if p.exists())
tr = pd.read_csv(csv)


def ntok(texts):
    return np.array([len(x) for x in tok(list(texts), add_special_tokens=False)["input_ids"]])


def rep(name, n):
    q = np.percentile(n, [50, 90, 95, 99])
    print(f"{name}: {len(n)}개 | 토큰 중앙값 {q[0]:.0f}, 90% {q[1]:.0f}, 95% {q[2]:.0f}, 99% {q[3]:.0f}, 최대 {n.max()} | "
          + ", ".join(f"> {c} 비율 {np.mean(n > c):.3f}" for c in (192, 254, 320, 384)), flush=True)


rep("train", ntok(tr.text))
MD = ROOT / "data/aug_pairs/matched_v14"
for f in ("pair_gemini37_38_matched_clean", "pair_glm53_flash_matched_clean", "pair_fable_glm53_matched_clean",
          "pair_fable_glm53flash_matched_clean", "triples_fable_glm53_flash_v14"):
    d = pd.read_parquet(MD / f"{f}.parquet", columns=["prompt_canon", "model", "text"])
    n = ntok(d.text)
    rep(f, n)
    d["n"] = n
    s = d.groupby("prompt_canon").n.apply(lambda v: v.iloc[:2].sum())
    print(f"   짝 두 지문 합(앞 둘) 중앙값 {s.median():.0f}, 90% {s.quantile(.9):.0f}, > 509 비율 {np.mean(s > 509):.3f}, "
          f"> 640 비율 {np.mean(s > 640):.3f}", flush=True)
