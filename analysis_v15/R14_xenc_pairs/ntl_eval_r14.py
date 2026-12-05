"""재는 일 v15-R14 ① OOF 평가: tools/eval/ntl_eval.py를 쌍 일곱으로 부릅니다 (design.md 6.1).
r14lib을 import해 h22lib의 PAIRS·NAMES를 일곱 쌍으로 바꾼 뒤 ntl_eval.main(인자 그대로)을 부르는 것뿐입니다. 식은 ntl_eval 원문 그대로.
사용: .venv/bin/python -I -W ignore analysis_v15/R14_xenc_pairs/ntl_eval_r14.py --xslot pairs7=out/v15/R14/clean/xenc_scores_pairs7.parquet
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "tools/eval"))
import r14lib  # noqa: E402,F401  (먼저: h22lib 일곱 쌍)
import ntl_eval  # noqa: E402

print(f"R14: h22lib 쌍 {r14lib.h22lib.NAMES}", flush=True)
sys.exit(ntl_eval.main(sys.argv[1:]))
