"""R14 평가 도구 점검용 가짜 점수 표 (결과 전, design.md 6장 도구 확인만). out/v15/R14/dry/에만 씁니다.
OOF: R8 clean 표(네 쌍 s 그대로) + 새 쌍 순서쌍(needed_pairs_r14의 새 쌍 + 진짜 짝)에 h22lib.fake_scores(v4 4B 로짓 a − b 차)를 넣은 표.
대리: R8 대리 표(네 머리 그대로) + 새 머리 열 0, r14new 목록은 모든 머리 0.
사용: .venv/bin/python -I -W ignore analysis_v15/R14_xenc_pairs/make_dry.py"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
import r14lib  # noqa: E402

H = r14lib.h22lib
O = ROOT / "out/v15/R14/dry"
O.mkdir(parents=True, exist_ok=True)
r8 = pd.read_parquet(ROOT / "out/v15/R8/clean/xenc_scores_clean.parquet")
need = pd.read_parquet(ROOT / "out/v15/R14/inputs/needed_pairs_r14.parquet")
nn = need[need.pair.isin(r14lib.NEW)][["i", "j", "pair"]].assign(needed=True)
v4 = np.load(ROOT / "analysis_v4/oof_v4.npz", allow_pickle=True)
tp = H.true_pairs(v4["prompt_id"], v4["y"])
tp = tp[tp.pair.isin(r14lib.NEW)]
tp2 = pd.concat([tp[["i", "j", "pair"]], tp[["j", "i", "pair"]].rename(columns={"j": "i", "i": "j"})]).assign(true_pair=True)
new = nn.merge(tp2, on=["i", "j", "pair"], how="outer")
new["needed"] = new.needed.fillna(False).astype(bool)
new["true_pair"] = new.true_pair.fillna(False).astype(bool)
f = H.fake_scores(v4["lora_oof"], new)
ids = np.load(ROOT / "analysis_v10/oof_v10.npz", allow_pickle=True)["ids"].astype(str)
f["id_i"], f["id_j"], f["needed"], f["true_pair"] = ids[f.i.values], ids[f.j.values], new.needed.values, new.true_pair.values
df = pd.concat([r8[["i", "j", "id_i", "id_j", "pair", "s", "s_s1h", "needed", "true_pair"]], f[["i", "j", "id_i", "id_j", "pair", "s", "s_s1h", "needed", "true_pair"]]], ignore_index=True)
df.to_parquet(O / "xenc_scores_pairs7.parquet", index=False)
print("OOF 가짜 표", len(df), df.pair.value_counts().to_dict())
for src, dst in (("out/v15/R8/clean/r8_pxs_h41.parquet", "r8_pxs_h41.parquet"), ("out/v15/R8/px/r8_pxs_r7.parquet", "r8_pxs_r7.parquet")):
    p = pd.read_parquet(ROOT / src)
    for n in r14lib.NEW:
        p[f"s_{n}"] = 0.0
    p.to_parquet(O / dst, index=False)
p = pd.read_parquet(ROOT / "out/v15/R14/inputs/r8_px_r14new.parquet")
for n in H.NAMES:
    p[f"s_{n}"] = 0.0
p.to_parquet(O / "r8_pxs_r14new.parquet", index=False)
print("### R14 DRY 표 끝")
