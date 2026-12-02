# S2: ModernBERT-large 토크나이저로 지문 길이(특수 토큰 제외). tokenizer.json은 out/v14/H4/s2_tok/ (HF에서 받음).
import numpy as np, pandas as pd
from tokenizers import Tokenizer
tok = Tokenizer.from_file("out/v14/H4/s2_tok/tokenizer.json")
L = lambda t: np.array([len(e.ids) for e in tok.encode_batch(list(t), add_special_tokens=False)])
tr = pd.read_csv("data/name-that-llm/train.csv")
pool = pd.read_parquet("data/open-pool/ntl_open_pool.parquet", columns=["text"]).sample(20000, random_state=0)
for n, t in [("train 2699", tr.text), ("Open Pool 표본 20000", pool.text)]:
    l = L(t); print(n, "평균", round(l.mean(), 1), "중앙값", np.median(l), "99%", np.percentile(l, 99), "최대", l.max(), "510 초과 비율", (l > 510).mean())
