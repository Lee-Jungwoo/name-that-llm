"""실험 v18-H1 design.md 2장 재료(기록): Mistral-Nemo-Base-2407 토크나이저로 지문 길이를 셉니다(가중치 없음).
train 2,699행 + test + Stage 1 풀 230,950행 전체(train 프롬프트 id 뺌은 하지 않음, 기록용). 사본당 383토큰 넘는 지문 수, 평균 토큰 수.
사용: <python> -I tok_stats.py <nemo 토크나이저 폴더>"""
import sys, time
from pathlib import Path
import numpy as np, pandas as pd
from transformers import AutoTokenizer
ROOT = Path(__file__).resolve().parents[2]
t0 = time.time()
tr = pd.read_csv(ROOT / "data/name-that-llm/train.csv")
te = pd.read_csv(ROOT / "data/name-that-llm/test.csv")
pool = pd.read_parquet(ROOT / "data/open-pool/ntl_open_pool.parquet", columns=["text"])
sets = {"train": tr["text"].tolist(), "test": te["text"].tolist(), "pool": pool["text"].tolist()}
tok = AutoTokenizer.from_pretrained(sys.argv[1])
sep = tok("\n\n", add_special_tokens=False)["input_ids"]
print(f"[nemo] {type(tok).__name__} vocab {len(tok)} bos {tok.bos_token}={tok.bos_token_id} eos {tok.eos_token}={tok.eos_token_id} "
      f"pad {tok.pad_token}={tok.pad_token_id} | '\\n\\n' -> {sep} | 'Hello world' -> {tok('Hello world', add_special_tokens=False)['input_ids']}", flush=True)
for k, texts in sets.items():
    L = []
    for i in range(0, len(texts), 20000):
        L += [len(x) for x in tok(texts[i:i + 20000], add_special_tokens=False)["input_ids"]]
    L = np.array(L)
    print(f"[nemo] {k}: {len(L):,}행 | 평균 {L.mean():.1f} 중앙 {np.median(L):.0f} p95 {np.percentile(L, 95):.0f} 최대 {L.max()} | "
          f"> 383토큰 {int((L > 383).sum()):,}행 ({(L > 383).mean():.4%}) | echo 입력 평균 {np.minimum(L, 383).mean() * 2 + 1 + len(sep):.1f}토큰 | {time.time() - t0:.0f}초", flush=True)
print("### V18H1 SMOKE 끝", flush=True)
