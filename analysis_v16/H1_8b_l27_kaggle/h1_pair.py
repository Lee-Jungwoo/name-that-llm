"""v16-H1 판정 V3·V4: 저장한 SK 예측(out/v15/E1/sk_<태그>.npz)끼리 paired 비교. analysis_v15/E1_reader_ensemble/pair_diff.py와 같은 식
(ntl_eval.Base의 delta = 프롬프트 150개 paired bootstrap 1,000회)을 쓰고, 쌍만 인자로 받습니다.
사용: .venv/bin/python -I -W ignore analysis_v16/H1_8b_l27_kaggle/h1_pair.py <후보 태그> <기준 태그>"""
import sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/eval"))
import ntl_eval as E  # noqa: E402

a, b = sys.argv[1], sys.argv[2]
B = E.Base()
y = B.y
za, zb = np.load(ROOT / f"out/v15/E1/sk_{a}.npz"), np.load(ROOT / f"out/v15/E1/sk_{b}.npz")
assert (za["sk_base"] == zb["sk_base"]).all()
d, lo, hi, p = B.delta(za["sk"], zb["sk"])
fix = int(((zb["sk"] != y) & (za["sk"] == y)).sum()); brk = int(((zb["sk"] == y) & (za["sk"] != y)).sum())
nf = sum(E.wba(y[t], za["sk"][t]) > E.wba(y[t], zb["sk"][t]) for _, t in B.folds)
rule = "채택 후보" if d >= 0.007 and lo > 0 else ("묶음 후보 (잡음 안)" if d > 0 else "기각")
print(f"판정 입력 H1: {a} − {b}: Δ {d:+.4f} [{lo:+.4f}, {hi:+.4f}] P(Δ>0) {p:.3f} | 고침 {fix} / 망침 {brk} | Δ>0 fold {nf}/5 | 규칙 적용: {rule}", flush=True)
print("### H1_PAIR 끝")
