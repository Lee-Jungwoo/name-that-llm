"""v15-H10 4장: (E1 + FAM) − E1 의 SK 차이를 ntl_eval Base.delta(프롬프트 150개 paired bootstrap 1,000회, 같은 난수)로 잽니다.
입력: ntl_eval --save로 저장한 두 npz (E1만 / E1 + FAM nested). 사용: e1_delta.py <E1.npz> <E1FAM.npz>
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/eval"))
import ntl_eval as E  # noqa: E402

B = E.Base()
a, b = np.load(sys.argv[1]), np.load(sys.argv[2])
assert (a["ids"] == B.ids).all() and (b["ids"] == B.ids).all() and (a["sk_base"] == b["sk_base"]).all()
pa, pb, y = a["sk"], b["sk"], B.y
d, lo, hi, p = B.delta(pb, pa)
fix, brk = int(((pa != y) & (pb == y)).sum()), int(((pa == y) & (pb != y)).sum())
nf = sum(E.wba(y[te], pb[te]) > E.wba(y[te], pa[te]) for _, te in B.folds)
print(f"(E1 + FAM) − E1: SK {E.wba(y, pa):.4f} → {E.wba(y, pb):.4f} Δ {d:+.4f} [{lo:+.4f}, {hi:+.4f}] P(Δ>0) {p:.3f} | 고침 {fix} / 망침 {brk} | "
      f"f {(fix + brk) / len(y):.4f} | Δ>0 fold {nf}/5 | E1 구성 '{a['label']}' / E1 + FAM '{b['label']}'")
