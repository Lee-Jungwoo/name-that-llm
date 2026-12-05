"""재는 일 v15-R14 공통: 쌍 목록만 네 쌍 -> 일곱 쌍으로 넓힙니다. 식은 새로 쓰지 않습니다.

- h22lib(analysis_v14/H22_pair_xenc/h22lib.py, tools/eval/ntl_eval.py의 XSlot이 import)의 PAIRS(dict)·NAMES(list)를 **같은 객체를 고쳐** 일곱 쌍으로 만듭니다.
  h22lib 함수(partner_struct, XScores, zvals, nested_T, redistribute_slots, true_pairs)는 부를 때 모듈의 PAIRS·NAMES를 읽으므로 그대로 일곱 쌍에서 돕니다.
  이 모듈을 import한 프로세스 안에서만 바뀝니다(파일은 고치지 않음). 네 쌍으로 재려면 이 모듈을 import하지 않는 프로세스에서 잽니다.
- 커널 셀 원문 이름 공간(analysis_v15/R11_xenc_clean_s142/r8lib.load_kernel)도 같은 방법(load_kernel7).
- 새 쌍 순서는 count_pairs.py가 고른 순서(혼동 수 큰 것부터), 머리 순서 = gem, glm, fg53, fgfl, lusol, g55k3, solte (design.md 2장).
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
NEW = {"lusol": ("gpt-5.6-luna", "gpt-5.6-sol"), "g55k3": ("gpt-5.5", "kimi-k3"), "solte": ("gpt-5.6-sol", "gpt-5.6-terra")}
OLD = ("gem", "glm", "fg53", "fgfl")

sys.path.insert(0, str(ROOT / "analysis_v14/H22_pair_xenc"))
import h22lib  # noqa: E402

assert tuple(h22lib.NAMES) in (OLD, OLD + tuple(NEW)), h22lib.NAMES
h22lib.PAIRS.update(NEW)
h22lib.NAMES[:] = list(h22lib.PAIRS)
assert tuple(h22lib.NAMES) == OLD + tuple(NEW)


def load_kernel7():
    """r8lib.load_kernel()의 이름 공간에서 PAIRS·NAMES(= H22_NAMES)를 일곱 쌍으로 고친 것."""
    sys.path.insert(0, str(ROOT / "analysis_v15/R11_xenc_clean_s142"))
    import r8lib
    g = r8lib.load_kernel()
    assert tuple(g["NAMES"]) == OLD and g["H22_NAMES"] is g["NAMES"]
    g["PAIRS"].update(NEW)
    g["NAMES"][:] = list(g["PAIRS"])
    return g
