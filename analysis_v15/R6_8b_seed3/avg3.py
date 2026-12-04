"""v15-R6: 여러 시드의 LoRA OOF 로짓을 행마다 단순 평균한 npz를 만듭니다(design 6절). R3 avg_seeds.py(두 시드)를 N개로 넓힌 것입니다.
줄은 첫 입력의 ids 순서로 맞추고 y·fold가 같은지 확인합니다. 로짓은 원 값(온도 1) 그대로 평균합니다. test는 넣지 않습니다.
사용: avg3.py <출력 npz> <이름=OOF npz> <이름=OOF npz> [...]
"""
import sys
from pathlib import Path

import numpy as np

OUT, ins = Path(sys.argv[1]), [a.split("=", 1) for a in sys.argv[2:]]
assert len(ins) >= 2, "입력이 둘 이상이어야 합니다."
z0 = np.load(ins[0][1])
ids, y, fold = z0["ids"].astype(str), z0["y"], z0["fold"]
L = []
for name, path in ins:
    z = np.load(path)
    pos = {v: i for i, v in enumerate(z["ids"].astype(str))}
    assert len(pos) == len(ids) == len(z["ids"]) and set(pos) == set(ids), f"{name}: ids가 다릅니다."
    o = np.array([pos[v] for v in ids])
    a = z["oof"][o]
    assert a.shape == (len(ids), 18) and np.isfinite(a).all(), (name, a.shape)
    assert (z["y"][o] == y).all() and (z["fold"][o] == fold).all(), f"{name}: y 또는 fold가 다릅니다."
    L.append(a.astype(np.float64))
avg = (np.sum(L, axis=0) / len(L)).astype(np.float32)
np.savez(OUT, oof=avg, y=y, fold=fold, ids=ids.astype("U"))


def ba(logits, yy):
    pred = logits.argmax(1)
    return float(np.mean([(pred[yy == c] == c).mean() for c in np.unique(yy)]))


for (name, path), a in zip(ins, L):
    print(f"{name:6s} {path} | 단독 OOF BA {ba(a, y):.4f} | fold별 " + " / ".join(f"{ba(a[fold == k], y[fold == k]):.4f}" for k in range(5)))
print(f"평균({len(L)}개) {OUT} | 단독 OOF BA {ba(avg, y):.4f} | fold별 " + " / ".join(f"{ba(avg[fold == k], y[fold == k]):.4f}" for k in range(5))
      + f" | 행 {avg.shape[0]} x {avg.shape[1]}")
P = [a.argmax(1) for a in L]
for i in range(len(L)):
    for j in range(i + 1, len(L)):
        print(f"1순위 불일치 비율 {ins[i][0]} vs {ins[j][0]}: {(P[i] != P[j]).mean():.4f}")
ok = np.sum([p == y for p in P], axis=0)
print("맞힌 시드 수별 행 비율: " + " | ".join(f"{k}개 {(ok == k).mean():.4f}" for k in range(len(L) + 1)))
print("### R6 AVG 끝")
