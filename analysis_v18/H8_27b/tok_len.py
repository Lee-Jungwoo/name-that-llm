"""v18-H8: Qwen3.8 토크나이저(공식, revision 37561816)로 train 2,699행 전부와 풀 20,000행 표본(seed 0)의 지문 토큰 수를 셉니다.
H11(Qwen3 토크나이저)과 같은 상한(사본당 383토큰)에서 잘리는 비율을 봅니다. 1코어, 수 분.
사용: python -I tok_len.py <저장소 루트> <Qwen3.8 토크나이저 폴더> <Qwen3 토크나이저 폴더>"""
import sys, time
from pathlib import Path
import numpy as np, pandas as pd, pyarrow.parquet as pq
from transformers import AutoTokenizer
R, T38, T3 = map(Path, sys.argv[1:4])
t0 = time.time()
tr = pd.read_csv(R / "data/name-that-llm/train.csv", usecols=["text"])
pool = pq.read_table(R / "data/open-pool/ntl_open_pool.parquet", columns=["text"]).to_pandas().sample(n=20000, random_state=0)
for name, d in (("Qwen3.8", T38), ("Qwen3", T3)):
    tok = AutoTokenizer.from_pretrained(d)
    for tag, s in (("train", tr.text), ("pool20k", pool.text)):
        n = np.array([len(x) for x in tok(list(s.astype(str)), add_special_tokens=False)["input_ids"]])
        print(f"{name} {tag}: {len(n):,}행 | 토큰 중앙 {np.median(n):.0f} 평균 {n.mean():.1f} p95 {np.percentile(n, 95):.0f} 최대 {n.max()} | 383 넘음 {(n > 383).mean():.4%}", flush=True)
print(f"끝 {time.time() - t0:.0f}초")
