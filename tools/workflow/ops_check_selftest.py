#!/usr/bin/env python3
"""ops_check 시험 (colab을 실제로 부르지 않음; 출력 흉내 문자열·임시 폴더만).
  count_ntl_sessions, check_s4의 Colab 접음 표지·cancelled 끝 시각(12-09 S7 20회).

  .venv/bin/python tools/workflow/ops_check_selftest.py
"""
import argparse
import datetime as dt
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ops_check  # noqa: E402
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


HEAD = ("| 요청 시각 | 요청자 | 종류 | 실행물 | 상태 | 세션 | 로그 | 끝난 시각 |\n"
        "|---|---|---|---|---|---|---|---|\n")


def run_s4(queue_rows, marker, colab_n=0):
    """임시 ORCH에서 check_s4를 돌려 (s4 줄 목록, colab 호출 횟수)를 돌려줌."""
    calls = []

    def fake_colab(timeout=60):
        calls.append(1)
        return colab_n, ""
    with tempfile.TemporaryDirectory() as d:
        open(os.path.join(d, "queue.md"), "w", encoding="utf-8").write(HEAD + "".join(queue_rows))
        open(os.path.join(d, "requests.md"), "w", encoding="utf-8").write("")
        if marker:
            open(os.path.join(d, "colab_closed"), "w", encoding="utf-8").write("사용자 12-09 12:3x Colab 접음\n")
        old = ops_check.ORCH, ops_check.MISMATCH_STATE, ops_check.colab_ntl_sessions
        ops_check.ORCH, ops_check.MISMATCH_STATE = d, os.path.join(d, ".ops_s4_mismatch.json")
        ops_check.colab_ntl_sessions = fake_colab
        ops_check.OUT.clear()
        a = argparse.Namespace(s4_min=20, s4_stale_min=45, s4_done_min=15, s4_mismatch_min=20)
        try:
            ops_check.check_s4(a)
        finally:
            ops_check.ORCH, ops_check.MISMATCH_STATE, ops_check.colab_ntl_sessions = old
        return [(lv, t) for lv, c, t in ops_check.OUT if c == "s4"], len(calls)


def fmt(t):
    return dt.datetime.fromtimestamp(t).strftime("%Y-%m-%d %H:%M:%S")


def s4_cases():
    now = dt.datetime.now().timestamp()
    old_done = (f"| {fmt(now - 3 * 86400)} | 실험 A (ctx_aaaa1111) | colab | x.py | done | ntl-a | out/a.log "
                f"| {fmt(now - 2 * 86400)} |\n")
    canc_col = (f"| {fmt(now - 86400)} | 실험 B (ctx_bbbb2222) | colab | y.py | cancelled(사용자 Colab 접음) | ntl-b "
                f"| out/b.log | {fmt(now - 90 * 60)} |\n")
    hm = dt.datetime.fromtimestamp(now - 100 * 60)
    canc_txt = (f"| {fmt(now - 86400)} | 실험 C (ctx_cccc3333) | colab | z.py "
                f"| cancelled({hm:%m-%d %H:%M} 사용자 취소) | ntl-c | out/c.log | |\n")
    queued = f"| {fmt(now - 3600)} | 실험 D (ctx_dddd4444) | colab | w.py | queued | - | out/d.log | |\n"
    out = []
    # 1) 표지 있음 → OK 한 줄, colab CLI 안 부름 (queued만 있어도)
    got, n = run_s4([old_done, canc_col, queued], marker=True)
    out.append(("표지 있음 → OK 한 줄·colab 0번",
                 got == [("OK", "Colab 접음(사용자 12-09)")] and n == 0, f"{got} colab {n}번"))
    # 2) 표지 없음 + cancelled 끝 칸이 최신 → 빔 분 수가 cancelled 기준(90분), queue에 '접음' 있어도 queued가 있으면 검사
    got, n = run_s4([old_done, canc_col.replace("접음", "취소")], marker=False)
    beam = [t for lv, t in got if "Colab 빔" in t]
    out.append(("표지 없음 + cancelled 끝 칸 최신 → 빔 90분",
                 len(beam) == 1 and "마지막 끝 90분 전" in beam[0] and n == 1, f"{got} colab {n}번"))
    # 3) cancelled 끝 칸 비고 상태 칸에 시각 → 그 시각 기준(100분)
    got, n = run_s4([old_done, canc_txt], marker=False)
    beam = [t for lv, t in got if "Colab 빔" in t]
    # 상태 칸 시각은 초를 버리므로 100~101분
    out.append(("cancelled 끝 칸 빔, 상태 칸 시각 → 빔 100분",
                 len(beam) == 1 and any(f"마지막 끝 {m}분 전" in beam[0] for m in (100, 101)), f"{got}"))
    # 4) 표지 없음, queue.md에 '접음' 줄 + running·queued 없음 → OK 한 줄
    got, n = run_s4([old_done, canc_col], marker=False)
    out.append(("표지 없음 + queue '접음' 줄 → OK 한 줄",
                 got == [("OK", "Colab 접음(사용자 12-09)")] and n == 0, f"{got} colab {n}번"))
    # 5) 표지 없음, '접음' 줄 있어도 queued 있음(다시 엶) → 접음 아님, queued-no-running 경보
    got, n = run_s4([old_done, canc_col, queued.replace(fmt(now - 3600), fmt(now - 40 * 60))], marker=False)
    out.append(("'접음' 줄 + queued → 검사 돌아옴(ALARM queued)",
                 any(lv == "ALARM" and "running이 없음" in t for lv, t in got) and n == 1, f"{got} colab {n}번"))
    return out


def main():
    bad = 0
    for name, text, want in CASES:
        got = count_ntl_sessions(text)
        ok = got == want
        bad += not ok
        print(f"{'ok ' if ok else 'BAD'} {name}: {got} (기대 {want})")
    for name, ok, info in s4_cases():
        bad += not ok
        print(f"{'ok ' if ok else 'BAD'} s4 {name}" + ("" if ok else f": {info}"))
    print("모두 통과" if not bad else f"실패 {bad}개")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
