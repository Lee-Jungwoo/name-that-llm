# S2 계산 (v14-H6 design.md 1장·4.2절): Gemma-4-E4B 토크나이저로 지문 길이와 P0 Stage 1 표본 크기를 잽니다.
# Stage 1 표본은 v9 노트북 sample_pool(라벨당 2,500, seed 42, match_weight 비례 비복원) + train 프롬프트 id 행 제외 규칙 그대로입니다.
# 실행: /home/linux/jw/venv-ntl/bin/python analysis_v14/H6_gemma_lora/s2_tok_len.py
import re, numpy as np, pandas as pd
from transformers import AutoTokenizer

LABELS = ["gpt-5.5", "gpt-5.6-luna", "gpt-5.6-sol", "gpt-5.6-terra", "gpt-6-astra",
          "gemini-3.1-pro-preview", "gemini-3.6-flash", "gemini-3.7-flash", "gemini-3.8-flash",
          "claude-fable-5", "claude-opus-4-6", "claude-opus-4-8", "claude-opus-5", "claude-sonnet-5",
          "qwen3.8-max", "glm-5.3", "glm-5.3-flash", "kimi-k3"]
tok = AutoTokenizer.from_pretrained(__import__("os").environ.get("NTL_BASE_MODEL", "/home/linux/jw/models/gemma-4-E4B"))
print("tokenizer", type(tok).__name__, "vocab", len(tok), "bos", tok.bos_token, tok.bos_token_id, "pad", tok.pad_token, tok.pad_token_id,
      "eos", tok.eos_token, tok.eos_token_id)
print("기본 특수 토큰 예:", tok("Hello world")["input_ids"], "| add_special_tokens=False:", tok("Hello world", add_special_tokens=False)["input_ids"])
sep = tok("\n\n", add_special_tokens=False)["input_ids"]
print("ECHO_SEP 토큰:", sep)

train = pd.read_csv("data/name-that-llm/train.csv"); train["text"] = train.text.astype(str)
test = pd.read_csv("data/name-that-llm/test.csv"); test["text"] = test.text.fillna("").astype(str)
print("train", train.shape, "test", test.shape)
pool = pd.read_parquet("data/open-pool/ntl_open_pool.parquet", columns=["text", "model", "match_weight", "prompt_group"])
pool = pool[pool.model.isin(LABELS)].reset_index(drop=True)
norm = lambda s: re.sub(r"\W+", " ", s.lower()).strip()
pool = pool[~pool.text.map(norm).isin(set(train.text.map(norm)))].reset_index(drop=True)
print("Open Pool", len(pool))
rng = np.random.default_rng(42)
picks = []
for _, g in pool.groupby("model"):
    w = g.match_weight.fillna(0).to_numpy(dtype=float)
    k = min(2500, int((w > 0).sum()))
    picks.append(g.index.to_numpy()[rng.choice(len(g), k, replace=False, p=w / w.sum())])
lp = pool.loc[np.concatenate(picks)].reset_index(drop=True)
tail = lp.prompt_group.fillna("").astype(str).str.split(":").str[-1]
drop = tail.isin(set(train.prompt_id.astype(str)))
lp = lp[~drop.values].reset_index(drop=True)
print(f"Stage 1 표본: 뺀 행 {int(drop.sum())}, 남은 행 {len(lp):,}, 라벨별 최소 {lp.model.value_counts().min()} 최대 {lp.model.value_counts().max()}")


def lens(texts):
    out = []
    for i in range(0, len(texts), 5000):
        out += [len(x) for x in tok(list(texts[i:i + 5000]), add_special_tokens=False)["input_ids"]]
    return np.array(out)


for name, texts in [("train", train.text.values), ("test", test.text.values), ("Stage 1 표본", lp.text.values)]:
    L = lens(texts)
    echo = 1 + 2 * np.minimum(L, 384) + len(sep)  # BOS + 지문 + 빈 줄 + 지문 (max_len 384로 자른 뒤)
    print(f"{name}: n {len(L):,} | 토큰 평균 {L.mean():.1f} 중앙값 {np.median(L):.0f} 99% {np.percentile(L, 99):.0f} 최대 {L.max()} | "
          f"384 넘는 행 {(L > 384).mean():.4%} | echo 뒤(BOS 포함) 평균 {echo.mean():.1f} 최대 {echo.max()} | echo 토큰 합 {echo.sum():,}")
