#!/usr/bin/env python3
"""ops_check.count_ntl_sessions 시험 (colab을 실제로 부르지 않음; 출력 흉내 문자열만).

  .venv/bin/python tools/workflow/ops_check_selftest.py
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ops_check import count_ntl_sessions  # noqa: E402

UPD = ("[colab] A new version of Colab CLI is available: 0.8.1 (current: 0.7.5)\n"
       "[colab] Run 'colab update' to update.\n")
CASES = [
    ("빈 서버", UPD + "\n[colab] No active sessions found on server.\n", 0),
    ("ntl 하나", UPD + "[ntl-v18h9] gpu-a100-s-abc | Hardware: A100 | Shape: High-RAM | Variant: GPU\n", 1),
    ("팀원 것만", "[?] gpu-t4-s-x1 | Hardware: T4 | Shape: Standard | Variant: GPU\n"
                 "[pgv4-run3] gpu-l4-s-x2 | Hardware: L4 | Shape: Standard | Variant: GPU\n", 0),
    ("섞임", "[?] gpu-t4-s-x1 | Hardware: T4 | Shape: Standard | Variant: GPU\n"
            "[ntl-v18h9] gpu-a100-s-x3 | Hardware: A100 | Shape: High-RAM | Variant: GPU\n"
            "[pgv4-a] gpu-l4-s-x2 | Hardware: L4 | Shape: Standard | Variant: GPU\n"
            "[ntl-v18h8] gpu-a100-s-x4 | Hardware: A100 | Shape: High-RAM | Variant: GPU\n", 2),
    ("ntl 이름 아님", "[my-ntl-x] gpu-t4-s-x1 | Hardware: T4 | Shape: Standard | Variant: GPU\n", 0),
    ("해석 못 함", "[colab] Error: authentication failed\n", None),
    ("빈 출력", "", None),
]


def main():
    bad = 0
    for name, text, want in CASES:
        got = count_ntl_sessions(text)
        ok = got == want
        bad += not ok
        print(f"{'ok ' if ok else 'BAD'} {name}: {got} (기대 {want})")
    print("모두 통과" if not bad else f"실패 {bad}개")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
