"""v20-H9: ntl_eval --save 출력 둘(기준 구성 = NQ8 단독 판독기, 후보 = NQ8+X nested)을 같은 Base.delta(프롬프트 paired bootstrap)로 비교.
ntl_eval의 판독기 모드 Δ는 v11 구성 대비라서, design 1장의 주 입력(NQ8 단독 대비 Δ)은 이 스크립트로 냅니다. 블렌드·bootstrap 새로 안 씀(Base.delta 그대로).
쓰는 법: k3_paired.py <기준 save npz> <후보 save npz> [이름]
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/eval"))
import ntl_eval as E  # noqa: E402

B = E.Base()
a = np.load(sys.argv[1], allow_pickle=True)
b = np.load(sys.argv[2], allow_pickle=True)
assert (a["ids"] == B.ids).all() and (b["ids"] == B.ids).all()
pa, pb = a["sk"], b["sk"]
d, lo, hi, p = B.delta(pb, pa)
y = B.y
fix, brk = int(((pa != y) & (pb == y)).sum()), int(((pa == y) & (pb != y)).sum())
nf = sum(E.wba(y[t], pb[t]) > E.wba(y[t], pa[t]) for _, t in B.folds)
name = sys.argv[3] if len(sys.argv) > 3 else "후보"
print(f"기준 '{a['label']}' SK {E.wba(y, pa):.4f} | 후보 '{b['label']}' SK {E.wba(y, pb):.4f}")
print(f"== 판정 입력 ({name}, NQ8 단독 판독기 구성 대비): SK Δ {d:+.4f} [{lo:+.4f}, {hi:+.4f}] P(Δ>0) {p:.3f} | 고침 {fix} / 망침 {brk} | f {float((pa != pb).mean()):.4f} | Δ>0 fold {nf}/5 | 규칙: {E.verdict(d, lo)}")
