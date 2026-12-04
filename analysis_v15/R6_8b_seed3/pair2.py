"""v15-R6: ntl_eval.py --save로 남긴 SK 예측 npz 두 개의 짝 차이(b − a). analysis_v15/B3_bundle/pair.py와 같은 계산입니다
(공용 도구의 Base.delta = 프롬프트 150개 paired bootstrap, wba, fold). pair.py는 파일 이름 여섯 개가 고정이라 인자로 받게만 했습니다.
사용(저장소 루트): pair2.py <이름b>=<npz b>:<이름a>=<npz a> [...]   (npz 자리에 "<npz>@base"를 쓰면 그 파일의 sk_base = V11)
"""
import sys

import numpy as np

sys.path.insert(0, "tools/eval")
import ntl_eval as E  # noqa: E402

B = E.Base()
y = B.y


def load(spec):
    name, path = spec.split("=", 1)
    key = "sk"
    if path.endswith("@base"):
        path, key = path[:-5], "sk_base"
    z = np.load(path, allow_pickle=True)
    assert (z["y"] == y).all() and (z["ids"].astype(str) == B.ids.astype(str)).all(), f"{name}: y 또는 ids 순서가 기준과 다릅니다."
    return name, z[key]


for arg in sys.argv[1:]:
    sb, sa = arg.split(":", 1)
    (nb, pb), (na, pa) = load(sb), load(sa)
    d, lo, hi, p = B.delta(pb, pa)
    nf = sum(E.wba(y[t], pb[t]) > E.wba(y[t], pa[t]) for _, t in B.folds)
    fix, brk = int(((pa != y) & (pb == y)).sum()), int(((pa == y) & (pb != y)).sum())
    print(f"{nb} - {na}: {d:+.4f} [{lo:+.4f}, {hi:+.4f}] P {p:.3f} fold {nf}/5 fix {fix}/brk {brk} | 다른 지문 {int((pa != pb).sum())}")
print("### R6 PAIR 끝")
