"""실험 v16-H6 design.md 3장 재료: Mistral-7B-v0.3 토크나이저와 Qwen3-8B-Base 토크나이저로 지문 길이를 셉니다(가중치 없음).
train 2,699행 + test + Stage 1 풀 230,950행(train 프롬프트 id 86행 뺌은 하지 않고 전체로 셈, 기록용). 사본당 383토큰 넘는 지문 수, 평균 토큰 수.
사용: <python> -I tok_stats.py <mistral 토크나이저 폴더> <qwen 토크나이저 폴더>"""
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
for name, d in (("mistral", sys.argv[1]), ("qwen", sys.argv[2])):
    tok = AutoTokenizer.from_pretrained(d)
    sep = tok("\n\n", add_special_tokens=False)["input_ids"]
    print(f"[{name}] {type(tok).__name__} vocab {len(tok)} bos {tok.bos_token}={tok.bos_token_id} eos {tok.eos_token}={tok.eos_token_id} "
          f"pad {tok.pad_token}={tok.pad_token_id} | '\\n\\n' -> {sep} {tok.convert_ids_to_tokens(sep)} | 'Hello world' -> "
          f"{tok('Hello world', add_special_tokens=False)['input_ids']} / special {tok('Hello world')['input_ids']}", flush=True)
    for k, texts in sets.items():
        L = []
        for i in range(0, len(texts), 20000):
            L += [len(x) for x in tok(texts[i:i + 20000], add_special_tokens=False)["input_ids"]]
        L = np.array(L)
        print(f"[{name}] {k}: {len(L):,}행 | 평균 {L.mean():.1f} 중앙 {np.median(L):.0f} p95 {np.percentile(L, 95):.0f} 최대 {L.max()} | "
              f"> 383토큰 {int((L > 383).sum()):,}행 ({(L > 383).mean():.4%}) | echo 입력 평균 {np.minimum(L, 383).mean() * 2 + 1 + len(sep):.1f}토큰 | {time.time() - t0:.0f}초", flush=True)
print("### H6 TOK STATS 끝", flush=True)
