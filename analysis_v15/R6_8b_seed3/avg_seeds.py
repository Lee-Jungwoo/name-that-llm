"""v15-R6: 두 시드의 LoRA OOF 로짓을 행마다 단순 평균해 s_avg npz를 만듭니다(design 7절).
줄은 ids로 맞추고 y·fold가 같은지 확인합니다. 로짓은 원 값(온도 1) 그대로 평균합니다. test는 넣지 않습니다(이 실험은 test 로짓을 만들지 않음).
사용: avg_seeds.py [<seed 42 OOF> <seed 2042 OOF> <출력>]
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
A = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "out/v12/H6/stage2/ntl_lora_v12h6_8b_oof.npz"
B = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "out/v15/R6/ntl_lora_v15r6_s2042_oof.npz"
OUT = Path(sys.argv[3]) if len(sys.argv) > 3 else ROOT / "out/v15/R6/ntl_lora_v15r6_savg_oof.npz"
a, b = np.load(A), np.load(B)
ids = a["ids"].astype(str)
pos = {v: i for i, v in enumerate(b["ids"].astype(str))}
assert len(pos) == len(ids) == len(b["ids"]) and set(pos) == set(ids), "두 OOF의 ids가 다릅니다."
order = np.array([pos[v] for v in ids])
ob, yb, fb = b["oof"][order], b["y"][order], b["fold"][order]
assert a["oof"].shape == ob.shape and a["oof"].ndim == 2 and a["oof"].shape[1] == 18, (a["oof"].shape, ob.shape)
assert (a["y"] == yb).all() and (a["fold"] == fb).all(), "두 OOF의 y 또는 fold가 다릅니다."
assert np.isfinite(a["oof"]).all() and np.isfinite(ob).all()
avg = ((a["oof"].astype(np.float64) + ob.astype(np.float64)) / 2).astype(np.float32)
np.savez(OUT, oof=avg, y=a["y"], fold=a["fold"], ids=ids.astype("U"))


def ba(logits, y):
    pred = logits.argmax(1)
    return float(np.mean([(pred[y == c] == c).mean() for c in np.unique(y)]))


y = a["y"]
print(f"s42   {A} | 단독 OOF BA {ba(a['oof'], y):.4f}")
print(f"s2042 {B} | 단독 OOF BA {ba(ob, y):.4f}")
print(f"s_avg {OUT} | 단독 OOF BA {ba(avg, y):.4f} | 행 {avg.shape[0]} x {avg.shape[1]} | 줄 순서 같음 {bool((order == np.arange(len(order))).all())}")
print(f"두 시드의 1순위 불일치 비율 {(a['oof'].argmax(1) != ob.argmax(1)).mean():.4f} | 둘 다 맞음 {((a['oof'].argmax(1) == y) & (ob.argmax(1) == y)).mean():.4f} "
      f"| 하나만 맞음 {((a['oof'].argmax(1) == y) ^ (ob.argmax(1) == y)).mean():.4f} | 둘 다 틀림 {((a['oof'].argmax(1) != y) & (ob.argmax(1) != y)).mean():.4f}")
print("fold별 단독 BA  s42  : " + " / ".join(f"{ba(a['oof'][a['fold'] == k], y[a['fold'] == k]):.4f}" for k in range(5)))
print("fold별 단독 BA  s2042: " + " / ".join(f"{ba(ob[a['fold'] == k], y[a['fold'] == k]):.4f}" for k in range(5)))
print("fold별 단독 BA  s_avg: " + " / ".join(f"{ba(avg[a['fold'] == k], y[a['fold'] == k]):.4f}" for k in range(5)))
print("### R6 AVG 끝")
