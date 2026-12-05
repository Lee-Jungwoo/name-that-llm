"""v15-E1: 저장한 SK 예측(out/v15/E1/sk_<태그>.npz, nested 판정 구성)끼리 paired 비교. ntl_eval.Base의 delta(프롬프트 150개 paired bootstrap 1,000회)를 그대로 씀."""
import sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/eval"))
import ntl_eval as E  # noqa: E402

B = E.Base()
y = B.y
PAIRS = [("v", "i", "mean5 − s42 (X 없음, mix)"), ("vi", "iv_i", "mean5 − s42 (+X, mix)"),
         ("ii", "i", "두 시드 − s42 (X 없음, mix)"), ("iv_ii", "iv_i", "두 시드 − s42 (+X, mix)"),
         ("v", "ii", "mean5 − 두 시드 (X 없음, mix)"), ("vi", "iv_ii", "mean5 − 두 시드 (+X, mix)"),
         ("iv_ii", "ii", "X 몫 (두 시드, mix)"), ("vi", "v", "X 몫 (mean5, mix)"),
         ("ii", "ii_first", "mix − first (두 시드)"), ("iv_ii", "iv_ii_first", "mix − first (두 시드 + X)"),
         ("vi", "vi_first", "mix − first (mean5 + X)"), ("iv_iii", "iv_ii", "셋(s42·s1042 따로) − 두 시드 평균 (+X)")]
for a, b, lab in PAIRS:
    za, zb = np.load(ROOT / f"out/v15/E1/sk_{a}.npz"), np.load(ROOT / f"out/v15/E1/sk_{b}.npz")
    assert (za["sk_base"] == zb["sk_base"]).all()
    d, lo, hi, p = B.delta(za["sk"], zb["sk"])
    fix = int(((zb["sk"] != y) & (za["sk"] == y)).sum()); brk = int(((zb["sk"] == y) & (za["sk"] != y)).sum())
    nf = sum(E.wba(y[t], za["sk"][t]) > E.wba(y[t], zb["sk"][t]) for _, t in B.folds)
    print(f"{lab:36s} {a} − {b}: Δ {d:+.4f} [{lo:+.4f}, {hi:+.4f}] P(Δ>0) {p:.3f} | 고침 {fix} / 망침 {brk} | Δ>0 fold {nf}/5", flush=True)
print("### PAIR_DIFF 끝")
