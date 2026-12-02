"""실험 14-H8 대비책: VM의 끝 단계(조각 합치기·저장)가 실패했을 때 서버에서 풀 조각(part_XX.npz)으로 최종 파일을 만듭니다. CPU, 학습 없음.

노트북 H8 실행 셀의 '모으기'와 같은 계산입니다:
  pool_emb.npy (fp16) = part_00..NN의 emb를 이어 붙임, pool_logits.npy (fp16) = logits를 이어 붙여 fp16으로.
  pool_meta.npz는 노트북 셀 10(풀 읽기·라벨 거르기·train과 같은 지문 빼기)과 deb_stage1_pool()(train 프롬프트 id 빼기)을 그대로 다시 해서 만듭니다
  (y, row = parquet 행 번호, prompt_group, text_md5).
이미 있는 파일은 덮어쓰지 않고, 같은 이름의 ..._assembled 파일을 만들어 md5를 비교합니다(emb_times.json에 VM md5가 있으면 그것과도).
사용: .venv/bin/python -I analysis_v14/H8_deb_knn/assemble_parts.py [--emb-dir out/v14/H8/emb] [--part-rows 20000]
"""
import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
LABELS = ["gpt-5.5", "gpt-5.6-luna", "gpt-5.6-sol", "gpt-5.6-terra", "gpt-6-astra",
          "gemini-3.1-pro-preview", "gemini-3.6-flash", "gemini-3.7-flash", "gemini-3.8-flash",
          "claude-fable-5", "claude-opus-4-6", "claude-opus-4-8", "claude-opus-5", "claude-sonnet-5",
          "qwen3.8-max", "glm-5.3", "glm-5.3-flash", "kimi-k3"]
L2I = {l: i for i, l in enumerate(LABELS)}
ap = argparse.ArgumentParser()
ap.add_argument("--emb-dir", default=str(ROOT / "out/v14/H8/emb"))
ap.add_argument("--part-rows", type=int, default=20000)
args = ap.parse_args()
E = Path(args.emb_dir)


def md5(p):
    m = hashlib.md5()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            m.update(b)
    return m.hexdigest()


def out_path(name):
    p = E / name
    return p if not p.exists() else E / (p.stem + "_assembled" + p.suffix)


# 풀 메타 (노트북 셀 10 + deb_stage1_pool, full 모드, deb_drop_train_prompt_ids=True)
train = pd.read_csv(ROOT / "data/name-that-llm/train.csv")
train["text"] = train["text"].astype(str)
pool = pd.read_parquet(ROOT / "data/open-pool/ntl_open_pool.parquet", columns=["text", "model", "match_weight", "prompt_group"])
pool["parquet_row"] = np.arange(len(pool))
pool = pool[pool.model.isin(LABELS)].reset_index(drop=True)
norm = lambda s: re.sub(r"\W+", " ", s.lower()).strip()
pool = pool[~pool.text.map(norm).isin(set(train.text.map(norm)))].reset_index(drop=True)
tail = pool.prompt_group.fillna("").astype(str).str.split(":").str[-1]
drop = tail.isin(set(train.prompt_id.astype(str)))
dp = pool[~drop.values].reset_index(drop=True)
print(f"색인 풀 {len(dp):,}행 (뺀 train 프롬프트 행 {int(drop.sum())}), 라벨 {dp.model.nunique()}개", flush=True)

n_parts = -(-len(dp) // args.part_rows)
parts = []
for p in range(n_parts):
    f = E / f"part_{p:02d}.npz"
    if not f.exists():
        print(f"조각 없음: {f} (part_{p:02d}.partial.npz {'있음' if (E / f'part_{p:02d}.partial.npz').exists() else '없음'}) -> 합칠 수 없습니다")
        print("### H8 조각 합치기 실패")
        sys.exit(2)
    z = np.load(f)
    lo, hi = p * args.part_rows, min(len(dp), (p + 1) * args.part_rows)
    assert int(z["lo"]) == lo and int(z["hi"]) == hi and len(z["emb"]) == hi - lo, f.name
    parts.append(z)
emb = np.concatenate([z["emb"] for z in parts]).astype(np.float16)
lg = np.concatenate([z["logits"] for z in parts]).astype(np.float32)
assert len(emb) == len(dp) and np.isfinite(emb).all() and np.isfinite(lg).all()
res = {}
for name, arr in (("pool_emb.npy", emb), ("pool_logits.npy", lg.astype(np.float16))):
    q = out_path(name)
    np.save(q, arr)
    res[name] = (q, md5(q))
q = out_path("pool_meta.npz")
np.savez(q, y=dp.model.map(L2I).values.astype(np.int16), row=dp.parquet_row.values.astype(np.int64),
         prompt_group=dp.prompt_group.fillna("").astype(str).values.astype("U"),
         text_md5=np.array([hashlib.md5(t.encode("utf-8")).hexdigest() for t in dp.text.values]).astype("U32"))
res["pool_meta.npz"] = (q, md5(q))
vm = {}
tj = E / "emb_times.json"
if tj.exists():
    vm = json.load(open(tj)).get("md5", {})
for name, (q, m) in res.items():
    other = E / name
    cmp = f"VM md5 {vm[name]} {'같음' if vm.get(name) == m else '다름'}" if name in vm else "VM md5 없음"
    if q != other:
        cmp += f" | 받은 파일 md5 {md5(other)} {'같음' if md5(other) == m else '다름'}"
    print(f"{q.name}: md5 {m} | {cmp}", flush=True)
if (E / "pool_meta.npz").exists() and res["pool_meta.npz"][0] != E / "pool_meta.npz":  # npz(zip)는 md5가 달라도 내용이 같을 수 있어 배열로 비교
    a, b = np.load(E / "pool_meta.npz"), np.load(res["pool_meta.npz"][0])
    print("pool_meta 배열 비교 (받은 파일 vs 다시 만든 것): " + ", ".join(f"{k} {'같음' if np.array_equal(a[k], b[k]) else '다름'}" for k in b.files))
print(f"풀 머리 로짓 BA {np.mean([(lg.argmax(1) == dp.model.map(L2I).values)[dp.model.map(L2I).values == c].mean() for c in range(18)]):.4f}")
print("### H8 조각 합치기 끝")
