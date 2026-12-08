"""v18-H6b B0 판정 입력 (design 4.1): b0_two.sh가 ntl_eval --save로 남긴 SK 예측 npz로 Δ_H11·Δ_V17(각각 − pub)과 규칙 결과를 찍는다.
짝 차이 계산은 공용 도구 ntl_eval.Base.delta(프롬프트 150개 paired bootstrap)와 같다(pair2.py와 같은 식). 규칙은 design 4.1 그대로.
사용: .venv/bin/python -I -W ignore analysis_v18/H6b_v17reader/b0_decide.py <sk 폴더>
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/eval"))
import ntl_eval as E  # noqa: E402

B = E.Base()
y = B.y
D = Path(sys.argv[1])
ADOPT = 0.007


def load(n):
    z = np.load(D / f"sk_{n}.npz", allow_pickle=True)
    assert (z["y"] == y).all() and (z["ids"].astype(str) == B.ids.astype(str)).all(), f"{n}: 순서가 기준과 다릅니다."
    return z["sk"]


def pair(b, a):
    pb, pa = load(b), load(a)
    d, lo, hi, p = B.delta(pb, pa)
    fix, brk = int(((pa != y) & (pb == y)).sum()), int(((pa == y) & (pb != y)).sum())
    print(f"  {b} − {a}: Δ {d:+.4f} [{lo:+.4f}, {hi:+.4f}] P(Δ>0) {p:.3f} | 고침 {fix} / 망침 {brk} | SK {E.wba(y, pb):.4f} vs {E.wba(y, pa):.4f}")
    return d, lo, hi


print("### v18-H6b B0 두 판 짝 차이 (b − a, 프롬프트 150개 paired bootstrap)")
dh, lh, _ = pair("pub_h11", "pub")
dv, lv, _ = pair("pub_v17", "pub")
pair("pub_v17", "pub_h11")
pair("pub_h11_w10", "pub")
pair("pub_v17_w10", "pub")
if dv > dh and dv > 0:
    rule = "1: Δ_V17 > Δ_H11, Δ_V17 > 0 → B 대신 B′를 먼저 냄, C 자리는 C″"
elif dh > 0:
    rule = "2: Δ_V17 ≤ Δ_H11, Δ_H11 > 0 → B 그대로(B′·C″·C″w 내지 않음)"
else:
    rule = "3: 둘 다 ≤ 0 → B·B′ 내지 않음, C 자리는 H7 규칙(C″를 C′보다 먼저)"
wpick = ""
if rule.startswith("1") and dv >= ADOPT and lv > 0:
    wpick = " | 4: Δ_V17 ≥ +0.007·하한 > 0 → B′ 가중 = nested가 고른 V17 몫(ntl_eval 로그 pub_v17의 fold별 고른 가중 최빈값)"
print(f"\n== 판정 입력 (B0 두 판, design 4.1): Δ_H11 {dh:+.4f} | Δ_V17 {dv:+.4f} | 규칙 {rule}{wpick} ==")
