"""재는 일 v15-R15: VM에 올릴 입력을 만듭니다 (design.md 3.2). 새로 계산하는 값은 없고 옮겨 담기만 합니다.

  out/v15/R15/inputs/r15_inputs.parquet : kind(val | proxy), id, text, y, fold(val), part·tier(proxy)
      val   = train.csv 2,699행(train 순서, fold는 PC OOF의 fold = analysis_v4 fold)
      proxy = 표본 B 6,295행(h3k_proxy_saved.npz의 ids 순서: H41 2,700 + R7 새 3,595)
  out/v15/R15/inputs/r15_pc_ref.npz     : PC OOF 로짓 시드 42(out/v15/H3/oof.npz), 시드 1042(out/v15/H3/s1042/oof.npz), ids·fold·y·labels
  out/v15/R15/inputs/adapters_md5.json  : 어댑터 10개 md5 (bootstrap.sh가 올린 뒤 VM 값과 비교)
사용: .venv/bin/python -I analysis_v15/R15_h3m_proxy/make_inputs.py > analysis_v15/R15_h3m_proxy/logs/make_inputs.log
"""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "out/v15/R15/inputs"
OUT.mkdir(parents=True, exist_ok=True)
md5 = lambda p: hashlib.md5(Path(p).read_bytes()).hexdigest()
sv = np.load(ROOT / "out/v15/R15/proxy_ds/h3k_proxy_saved.npz")
LABELS = [str(v) for v in sv["labels"]]
L2I = {l: i for i, l in enumerate(LABELS)}
train = pd.read_csv(ROOT / "data/name-that-llm/train.csv")
train["text"] = train["text"].astype(str)  # train_h3.py 셀 10과 같음
pc = {42: np.load(ROOT / "out/v15/H3/oof.npz"), 1042: np.load(ROOT / "out/v15/H3/s1042/oof.npz")}
for s, z in pc.items():
    assert [str(v) for v in z["labels"]] == LABELS and (z["ids"] == train.id.astype(str).values).all() and (z["y"] == train.model.map(L2I).values).all()
assert (pc[42]["fold"] == pc[1042]["fold"]).all()
v4 = np.load(ROOT / "analysis_v4/oof_v4.npz", allow_pickle=True)
assert (v4["fold"].astype(int) == pc[42]["fold"]).all(), "PC OOF fold가 analysis_v4 fold와 다릅니다."
fold = pc[42]["fold"].astype(int)
val = pd.DataFrame(dict(kind="val", id=train.id.astype(str).values, text=train.text.values, y=train.model.map(L2I).values, fold=fold, part=-1, tier=-1))
h41 = pd.read_parquet(ROOT / "out/v14/H41/proxy/h41_proxy.parquet")
new = pd.read_parquet(ROOT / "out/v15/R7/proxy/r7_proxy.parquet")
src = pd.concat([h41[["id", "text", "model"]], new[["id", "text", "model"]]], ignore_index=True)
src["id"] = src.id.astype(str)
src = src.set_index("id").loc[sv["ids"].astype(str)]
assert (src.model.map(L2I).values == sv["y"]).all()
px = pd.DataFrame(dict(kind="proxy", id=sv["ids"].astype(str), text=src.text.astype(str).values, y=sv["y"], fold=-1, part=sv["part"], tier=sv["tier"]))
inp = pd.concat([val, px], ignore_index=True)
assert inp.id.is_unique and inp.text.str.len().min() > 0
inp.to_parquet(OUT / "r15_inputs.parquet", index=False)
np.savez(OUT / "r15_pc_ref.npz", ids=val.id.values.astype("U"), fold=fold, y=val.y.values, labels=np.array(LABELS), seeds=np.array([42, 1042]),
         oof_s42=pc[42]["oof"].astype(np.float32), oof_s1042=pc[1042]["oof"].astype(np.float32))
ad = {}
for s, d in ((42, "run_main"), (1042, "s1042")):
    for k in range(5):
        p = ROOT / f"out/v15/H3/{d}/ntl_lora_v15h3_fold{k}_s{s}.pt"
        ad[p.name] = dict(path=str(p.relative_to(ROOT)), md5=md5(p), bytes=p.stat().st_size)
json.dump(ad, open(OUT / "adapters_md5.json", "w"), indent=1)
print(f"r15_inputs.parquet: 검증 {len(val):,}행 (fold별 {np.bincount(fold).tolist()}), 대리 {len(px):,}행 (H41 {int((px.part == 0).sum()):,}, 새 행 {int((px.part == 1).sum()):,}, "
      f"B1 {int(((px.part == 0) | (px.tier == 1)).sum()):,}) | md5 {md5(OUT / 'r15_inputs.parquet')}")
print(f"r15_pc_ref.npz md5 {md5(OUT / 'r15_pc_ref.npz')} | PC fold BA 시드 42 / 1042: "
      + " / ".join(f"{np.mean([(pc[s]['oof'].argmax(1)[pc[s]['y'] == c] == c).mean() for c in range(18)]):.4f}" for s in (42, 1042)))
for n, v in ad.items():
    print(f"어댑터 {n}: {v['md5']} {v['bytes']:,}바이트")
print("make_inputs 끝")
