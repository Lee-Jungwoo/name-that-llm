"""S2 설계용 빠른 감사 (CPU): 공개 정제 데이터 후보의 크기·라벨·우리 풀과의 겹침. 정식 P0-0 감사는 S3 p00_audit.py."""
import re, sys, json, hashlib
import numpy as np, pandas as pd
ROOT = sys.argv[1]
LABELS = ["gpt-5.5", "gpt-5.6-luna", "gpt-5.6-sol", "gpt-5.6-terra", "gpt-6-astra", "gemini-3.1-pro-preview", "gemini-3.6-flash",
          "gemini-3.7-flash", "gemini-3.8-flash", "claude-fable-5", "claude-opus-4-8", "claude-sonnet-4-8", "glm-5.3", "glm-5.3-flash",
          "kimi-k3", "qwen3.7-max", "deepseek-v4", "grok-5"]
norm = lambda s: re.sub(r"\W+", " ", str(s).lower()).strip()
h = lambda s: hashlib.sha1(norm(s).encode()).hexdigest()
import zipfile
tr = pd.read_csv(f"{ROOT}/data/name-that-llm/train.csv")
print("train labels ok:", set(tr.model) == set(LABELS) or sorted(set(tr.model)))
LABELS = sorted(set(tr.model)) if set(tr.model) != set(LABELS) else LABELS
trh = set(tr.text.map(h))
ours = pd.read_parquet(f"{ROOT}/data/open-pool/ntl_open_pool.parquet", columns=["id", "text", "model", "prompt_group", "source_dataset"])
ours = ours[ours.model.isin(LABELS)]
ours["h"] = ours.text.map(h)
ours = ours[~ours.h.isin(trh)]
tail = ours.prompt_group.fillna("").astype(str).str.split(":").str[-1]
ours = ours[~tail.isin(set(tr.prompt_id.astype(str))).values]
print("ours (stage1 230,950 expected):", len(ours))
oh = set(ours.h)
v18 = pd.read_parquet(f"{ROOT}/data/open-pool-v13/ntl_open_pool.parquet", columns=["id", "text", "model", "prompt_group", "source_dataset", "flag_kb_proxy", "flag_kb_proxy_after_ruling", "gen_reasoning"])
v18["h"] = v18.text.map(h)
print("v18 rows", len(v18), "labels in 18:", v18.model.isin(LABELS).sum(), "in train text:", v18.h.isin(trh).sum())
print("ours ∩ v18 (by id):", ours.id.isin(set(v18.id)).sum(), " by text:", ours.h.isin(set(v18.h)).sum())
print("v18 not in ours (text):", (~v18.h.isin(oh)).sum())
print("v18 flag_kb_proxy", v18.flag_kb_proxy.sum(), "after_ruling", v18.flag_kb_proxy_after_ruling.sum())
out = {}
for f in ["nlm_matched_clean", "nlm_pool_v2", "nlm_pool_v5"]:
    d = pd.read_parquet(f"{ROOT}/data/nlm-matched-clean/{f}.parquet")
    d["h"] = d.text.map(h)
    lab_ok = d.model.isin(LABELS)
    print(f"\n== {f}: rows {len(d)}, in-18-label {lab_ok.sum()}, dup(norm) {d.h.duplicated().sum()}, train-text {d.h.isin(trh).sum()}, "
          f"in ours {d.h.isin(oh).sum()}, in v18 {d.h.isin(set(v18.h)).sum()}")
    print("label counts:", d.model.value_counts().to_dict())
    if "src" in d:
        print("src top:", d.src.value_counts().head(25).to_dict())
    if "prompt_key" in d:
        pk = d.prompt_key.astype(str)
        print("prompt_key sample:", pk.head(3).tolist(), "n unique", pk.nunique(), "eq train prompt_id:", pk.isin(set(tr.prompt_id.astype(str))).sum())
    if "w_host" in d:
        print("w_host describe:", d.w_host.describe().round(3).to_dict())
    print("words median:", d.text.str.split().str.len().median())
