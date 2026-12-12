#!/usr/bin/env python3
"""ops_check 시험 (colab을 실제로 부르지 않음; 출력 흉내 문자열·임시 폴더만).
  count_ntl_sessions, check_s4의 Colab 접음 표지·cancelled 끝 시각(12-09 S7 20회),
  check_lb의 '== 제출' 블록·ALARM lb 한 번(12-09 S7 21회; kaggle을 부르지 않음).
  최신 spec_v<N>.md 고르기(12-10 S7 22회): spec_v20 0.729를 고르고 0.725는 ALARM 없음.
  check_expq의 consumer_fenced 알림 실패는 WARN 아님, 다른 실패는 WARN(12-10 v20-OPS5).
  check_pub(R64, 12-12 v20-OPS6): 6h +30 증가 WARN, 새 고득점 커널 WARN 한 번(두 번째는 말 없음),
  kaggle 실패 WARN(가짜 CSV·가짜 kernels list 문자열, kaggle을 부르지 않음).
  check_pub R64′(12-12 v20-OPS7): 감시 저자 새 실행 WARN(판 번호·주장), 첫 markdown 셀 주장 WARN,
  이미 본 판·실행은 다시 안 받음, 옛 꼴 ops_pub_seen.json 읽기, 한 번에 8개 받고 나머지 미룸, 실패 2번까지 다시
  (가짜 pull 함수; kaggle을 부르지 않음).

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


def sub(ref, status, score, desc="x"):
    return {"ref": ref, "status": status, "score": score, "desc": desc}


def lb_cases():
    """임시 ORCH에서 check_lb를 차례로 돌림 (상태 파일이 회차 사이에 이어짐)."""
    out = []
    with tempfile.TemporaryDirectory() as d:
        open(os.path.join(d, "spec_v19.md"), "w", encoding="utf-8").write("- 기준 LB는 0.659 한 번.\n")
        old = ops_check.ORCH
        ops_check.ORCH = d

        def run(subs):
            ops_check.OUT.clear()
            ops_check.check_lb(argparse.Namespace(), fetch=lambda: (subs, ""))
            return [(lv, t) for lv, c, t in ops_check.OUT if c == "lb"]
        try:
            # 1회: 처음(상태 없음) — 이미 COMPLETE인 옛 제출(0.700)은 알리지 않음, PENDING 둘 기억
            got = run([sub("101", "PENDING", None), sub("102", "PENDING", None), sub("90", "COMPLETE", 0.700)])
            out.append(("처음 실행: 옛 COMPLETE 기준 위 → 알림 없음", got == [], f"{got}"))
            # 2회: 101이 COMPLETE 0.662 > 0.659 → ALARM 한 번, 102는 COMPLETE 0.655(기준 아래) → 없음
            got = run([sub("101", "COMPLETE", 0.662, "v19-H5 A'"), sub("102", "COMPLETE", 0.655), sub("90", "COMPLETE", 0.700)])
            al = [t for lv, t in got if lv == "ALARM"]
            out.append(("PENDING→COMPLETE 기준 위 → ALARM 한 번",
                        len(al) == 1 and al[0].startswith("101 0.662 > 기준 0.659"), f"{got}"))
            out.append(("PENDING→COMPLETE 기준 아래 → 없음", not any("102" in t for _, t in got), f"{got}"))
            # 3회: 같은 ref 두 번째 → 없음
            got = run([sub("101", "COMPLETE", 0.662), sub("102", "COMPLETE", 0.655)])
            out.append(("같은 ref 두 번째 → 없음", got == [], f"{got}"))
            # 4회: 기준과 같음(0.659) → 없음(초과만), 상태 파일 뒤 처음 본 COMPLETE 0.670 → ALARM
            got = run([sub("103", "COMPLETE", 0.659), sub("104", "COMPLETE", 0.670)])
            al = [t for lv, t in got if lv == "ALARM"]
            out.append(("기준과 같음 → 없음, 처음 본 COMPLETE 기준 위 → ALARM",
                        len(al) == 1 and al[0].startswith("104 "), f"{got}"))
            # 5회: spec 없음 → 0.659 + WARN
            os.remove(os.path.join(d, "spec_v19.md"))
            got = run([])
            out.append(("spec 못 읽음 → WARN·0.659", any(lv == "WARN" and "0.659" in t for lv, t in got), f"{got}"))
        finally:
            ops_check.ORCH = old
    # 최신 spec 고르기 (S7 22회): v9·v19·v20·초안 → spec_v20.md 0.729, 0.725는 ALARM 없음, 0.735는 ALARM
    with tempfile.TemporaryDirectory() as d:
        for n, t in (("spec_v9.md", "- 기준 LB는 0.600.\n"), ("spec_v19.md", "- 기준 LB는 0.659 한 번.\n"),
                     ("spec_v20.md", "- **기준 LB는 0.729**(Av20c 한 번).\n"),
                     ("spec_v15_workflow_draft.md", "- 기준 LB는 0.999.\n")):
            open(os.path.join(d, n), "w", encoding="utf-8").write(t)
        old = ops_check.ORCH
        ops_check.ORCH = d
        try:
            got = ops_check.lb_base()
            out.append(("최신 spec_v20.md → 0.729", got == (0.729, "", "spec_v20.md"), f"{got}"))
            ops_check.OUT.clear()
            ops_check.check_lb(argparse.Namespace(), fetch=lambda: ([sub("201", "PENDING", None), sub("202", "PENDING", None)], ""))
            ops_check.OUT.clear()
            ops_check.check_lb(argparse.Namespace(), fetch=lambda: (
                [sub("201", "COMPLETE", 0.725, "D''"), sub("202", "COMPLETE", 0.735, "A'")], ""))
            got = [(lv, t) for lv, c, t in ops_check.OUT if c == "lb"]
            al = [t for lv, t in got if lv == "ALARM"]
            out.append(("기준 0.729: 0.725 → 없음, 0.735 → ALARM",
                        len(al) == 1 and al[0].startswith("202 0.735 > 기준 0.729")
                        and not any(lv == "WARN" for lv, _ in got), f"{got}"))
        finally:
            ops_check.ORCH = old
    return out


def expq_cases():
    """임시 ORCH/queue의 state.json으로 check_expq 알림 실패 줄을 봄."""
    import json
    out = []
    now = fmt(dt.datetime.now().timestamp())
    for name, err, want in [
            ("fenced는 INFO", f"{now} error: consumer_fenced: worker-start needs the coordinator bound to the Run",
             "INFO"),
            ("다른 실패는 WARN", f"{now} error: connection refused", "WARN")]:
        with tempfile.TemporaryDirectory() as d:
            os.makedirs(os.path.join(d, "queue"))
            open(os.path.join(d, "queue", "daemon.pid"), "w").write(str(os.getpid()))
            json.dump({"jobs": {}, "last_notify_error": err},
                      open(os.path.join(d, "queue", "state.json"), "w", encoding="utf-8"))
            old = ops_check.ORCH
            ops_check.ORCH = d
            ops_check.OUT.clear()
            try:
                ops_check.check_expq(argparse.Namespace(wait_warn_min=60))
            finally:
                ops_check.ORCH = old
            got = [lv for lv, c, t in ops_check.OUT if c == "expq" and "알림 실패" in t]
            out.append((name, got == [want], f"{got}"))
    return out


def pub_lb_csv(n_high, n_low=50, ours=0.729):
    """가짜 공개 LB CSV (BOM 포함): 0.740 팀 n_high개, 0.700 팀 n_low개, 우리 팀."""
    lines = ["﻿Rank,TeamId,TeamName,LastSubmissionDate,Score,SubmissionCount,TeamMemberUserNames"]
    k = 0
    for sc, cnt in ((0.740, n_high), (0.700, n_low)):
        for _ in range(cnt):
            k += 1
            lines.append(f'{k},{1000 + k},"team {k}","2026-12-11 21:59:32",{sc},3,"u{k}"')
    lines.append(f'{k + 1},17263860,Blkbeansoymilk,"2026-12-10 02:20:08",{ours},45,"a,b"')
    return "\n".join(lines) + "\n"


KERNELS = ("ref,title,author,lastRunTime,totalVotes\n"
           "x/ntl-0734-gating,NTL 0734 Residual Sibling Gating,X,2026-12-12 00:21:19.230000,0\n"
           "y/better-call-pool,Better Call Pool | 0.730 Pinned,Y,2026-12-12 00:08:05.640000,89\n"
           "z/ntl724a-abl5,ntl724a-abl5-gpt55,Z,2026-12-12 01:19:58.177000,0\n"
           "w/icefire,IceFire v4 | The 0.734 Stack Mirrored,W,2026-12-11 21:31:54.930000,0\n")


def pub_cases():
    """임시 ORCH에서 check_pub를 차례로 돌림 (기준 0.729 → 문턱 0.731)."""
    import json
    out = []
    now = dt.datetime.now().timestamp()
    with tempfile.TemporaryDirectory() as d:
        open(os.path.join(d, "spec_v20.md"), "w", encoding="utf-8").write("- **기준 LB는 0.729**(Av20c 한 번).\n")
        sp = os.path.join(d, "ops_pub_seen.json")
        # 6h 10분 전 179팀, 26h 전 1팀(24h 밖이라 버려야 함)
        json.dump({"counts": [[now - 26 * 3600, 1], [now - (6 * 3600 + 600), 179]], "kernels_seen": []},
                  open(sp, "w", encoding="utf-8"))
        old = ops_check.ORCH
        ops_check.ORCH = d

        def run(lb, kern, t=now):
            ops_check.OUT.clear()
            ops_check.check_pub(argparse.Namespace(), fetch_lb=lambda: lb, fetch_kernels=lambda: kern, now=t,
                                fetch_pull=lambda ref: ({"ver": 1, "source": nb_json("no claim")}, ""))
            return [(lv, x) for lv, c, x in ops_check.OUT if c == "pub" and lv != "INFO"]
        try:
            # (i) 179 → 287 (+108) → 증가 WARN 한 번, (ii) 0.734 커널 둘 WARN (0.730 < 0.731·0.724 없음 아님)
            got = run((pub_lb_csv(287), ""), (KERNELS, ""))
            jump = [x for lv, x in got if lv == "WARN" and "+108" in x]
            okl = [x for lv, x in got if lv == "OK"]
            kw = [x for lv, x in got if lv == "WARN" and "새 공개 커널" in x]
            out.append(("(i) 6h 179→287 → WARN pub +108 한 줄", len(jump) == 1 and "179 → 287" in jump[0], f"{got}"))
            out.append(("OK 줄: 우리 0.729 338등·≥0.731 287팀",
                        len(okl) == 1 and "우리 0.729 338등/338팀" in okl[0] and "≥0.731" in okl[0]
                        and " 287팀" in okl[0], f"{okl}"))
            out.append(("(ii) 새 고득점 커널 0734·0.734만 WARN",
                        len(kw) == 2 and any("x/ntl-0734-gating" in x and "2026-12-12 00:21" in x for x in kw)
                        and any("w/icefire" in x for x in kw), f"{kw}"))
            st = json.load(open(sp, encoding="utf-8"))
            out.append(("24h 밖 값 버림·이번 값 남김",
                        [h[1] for h in st["counts"]] == [179, 287], f"{st['counts']}"))
            # (ii) 두 번째 실행(10분 뒤, 같은 커널, +3팀): 커널 말 없음, 증가 WARN도 반복 안 함
            got = run((pub_lb_csv(290), ""), (KERNELS, ""), t=now + 600)
            out.append(("(ii) 두 번째 실행 → WARN 없음", not any(lv == "WARN" for lv, _ in got), f"{got}"))
            # 늘지 않음: 문턱 바로 위 0.731 = 포함, 우리 팀 점수 그대로
            out.append(("문턱 함수: 'Pool 0.730' 0.730, 'ntl724a' 없음, '0-731-x' 0.731",
                        (ops_check.pub_title_score("Pool | 0.730 Pinned"), ops_check.pub_title_score("ntl724a-abl5"),
                         ops_check.pub_title_score("0-731-x"), ops_check.pub_title_score("v 0.7345"))
                        == (0.73, None, 0.731, 0.734), ""))
            # (iii) kaggle 실패 → WARN pub 둘(이유 포함), 상태 파일 커널 목록 그대로
            got = run((None, "leaderboard 종료 코드 1: 401 Unauthorized"), (None, "kernels list 90초 넘김"),
                      t=now + 1200)
            w = [x for lv, x in got if lv == "WARN"]
            out.append(("(iii) kaggle 실패 → WARN pub 이유 두 줄",
                        len(w) == 2 and "401" in w[0] and "90초" in w[1] and not any(lv == "ALARM" for lv, _ in got),
                        f"{got}"))
            st = json.load(open(sp, encoding="utf-8"))
            out.append(("실패 뒤 seen 유지", len(st["kernels_seen"]) == 2, f"{st}"))
        finally:
            ops_check.ORCH = old
    # 처음(상태 없음): 증가 비교 없음, OK 한 줄
    with tempfile.TemporaryDirectory() as d:
        open(os.path.join(d, "spec_v20.md"), "w", encoding="utf-8").write("- **기준 LB는 0.729**(Av20c 한 번).\n")
        old = ops_check.ORCH
        ops_check.ORCH = d
        ops_check.OUT.clear()
        try:
            ops_check.check_pub(argparse.Namespace(), fetch_lb=lambda: (pub_lb_csv(100), ""),
                                fetch_kernels=lambda: ("ref,title,author,lastRunTime,totalVotes\n", ""), now=now,
                                fetch_pull=lambda ref: (None, "부르면 안 됨"))
        finally:
            ops_check.ORCH = old
        got = [(lv, x) for lv, c, x in ops_check.OUT if c == "pub"]
        out.append(("처음 실행 → OK 한 줄, WARN 없음", len(got) == 1 and got[0][0] == "OK", f"{got}"))
    return out


def nb_json(*mds):
    """가짜 노트북 본문: 코드 셀 하나 뒤 markdown 셀들."""
    import json
    cells = [{"cell_type": "code", "source": ["print('0.799')\n"]}]
    cells += [{"cell_type": "markdown", "source": [m]} for m in mds]
    return json.dumps({"cells": cells, "nbformat": 4})


L1, L2 = "2026-12-11 21:22:54.157000", "2026-12-12 09:00:00.000000"
WATCH_OLD = {"counts": [], "kernels_seen": ["areebbb/0-734-every-model-leaves-a-fingerprint"],
             "jump_warned": None, "base": 0.729, "thr": 0.731, "checked": "2026-12-12 16:22:31"}  # v20-OPS6 꼴


def watch_list(ice_lrt=L1, r_lrt=L1):
    return ("ref,title,author,lastRunTime,totalVotes\n"
            f"romanrozen/icefire-v4-ember-glm-0-55-class-lm-0-6,IceFire v4 Ember | GLM 0.55 + Class-LM 0.6,Roman Rozen,{ice_lrt},21\n"
            f"areebbb/0-734-every-model-leaves-a-fingerprint,0.734 | Every Model Leaves a Fingerprint,Areeb Ali,{L1},141\n"
            f"potterhan/ntl-0730-retry1,NTL 0730 GLM PB115 Qwen38 retry1,PotterHan,{L1},0\n"
            f"q/plain-eda,Some EDA,Q,{L1},0\n"
            f"r/low,Another one,R,{r_lrt},0\n"
            f"s/titled,0.740 thing,S,{L1},0\n")


def watch_cases():
    """R64′: 감시 저자·첫 셀 주장·이미 본 판 건너뛰기·옛 꼴·미룸·실패 (기준 0.729 → 문턱 0.731)."""
    import json
    out = []
    now = dt.datetime.now().timestamp()
    srcs = {"romanrozen/icefire-v4-ember-glm-0-55-class-lm-0-6":
            (1, nb_json("<p>The public 0.734 stack (GLM ramp) &middot; ember</p>", "LB 0.799 later cell")),
            "potterhan/ntl-0730-retry1": (3, nb_json("retry of our 0.730")),
            "q/plain-eda": (2, nb_json("# EDA\nscores **0.736** on public LB")),
            "r/low": (5, nb_json("got 0.725")),
            "s/titled": (1, nb_json("0.740"))}
    calls = []

    def pull(ref):
        calls.append(ref)
        v, src = srcs[ref]
        return {"ver": v, "source": src}, ""

    with tempfile.TemporaryDirectory() as d:
        open(os.path.join(d, "spec_v20.md"), "w", encoding="utf-8").write("- **기준 LB는 0.729**(Av20c 한 번).\n")
        sp = os.path.join(d, "ops_pub_seen.json")
        json.dump(WATCH_OLD, open(sp, "w", encoding="utf-8"))
        old = ops_check.ORCH
        ops_check.ORCH = d

        def run(kern, t=now, fp=pull):
            calls.clear()
            ops_check.OUT.clear()
            ops_check.check_pub(argparse.Namespace(), fetch_lb=lambda: (pub_lb_csv(100), ""),
                                fetch_kernels=lambda: (kern, ""), now=t, fetch_pull=fp)
            return [(lv, x) for lv, c, x in ops_check.OUT if c == "pub"]
        try:
            got = run(watch_list())
            w = [x for lv, x in got if lv == "WARN"]
            ice = [x for x in w if "romanrozen · icefire-v4-ember" in x]
            out.append(("(a)(b) 옛 꼴 파일 → romanrozen IceFire v4 Ember 감시 저자 WARN 주장 0.734≥0.731 · v1",
                        len(ice) == 1 and "감시 저자 새 실행" in ice[0] and "주장 0.734≥0.731" in ice[0]
                        and "· v1 " in ice[0] and "2026-12-11 21:22" in ice[0], f"{w}"))
            out.append(("(b) 첫 markdown 셀만 봄 (뒤 셀 0.799·코드 셀 0.799 안 셈)",
                        not any("0.799" in x for x in w), f"{w}"))
            pot = [x for x in w if "potterhan" in x]
            out.append(("(a) 감시 저자 문턱 아래(0.730)도 새 실행 WARN, '≥' 없음 · v3",
                        len(pot) == 1 and "주장 0.730 ·" in pot[0] and "· v3 " in pot[0], f"{pot}"))
            out.append(("옛 꼴: 이미 kernels_seen의 areebbb는 말 없음·안 받음",
                        not any("areebbb" in x for x in w) and "areebbb/0-734-every-model-leaves-a-fingerprint"
                        not in calls, f"{w} {calls}"))
            q = [x for x in w if "q · plain-eda" in x]
            out.append(("(b) 다른 저자 제목 점수 없음 → 첫 셀 주장 0.736 WARN · v2",
                        len(q) == 1 and "첫 셀 주장" in q[0] and "0.736≥0.731" in q[0] and "· v2 " in q[0], f"{w}"))
            out.append(("(b) 0.725 주장은 말 없음, 제목 점수 커널(s)은 안 받고 옛 줄로 WARN",
                        not any("r · low" in x for x in w) and "s/titled" not in calls
                        and any("새 공개 커널 0.740" in x and "s/titled" in x for x in w), f"{w} {calls}"))
            out.append(("받은 수 4 (romanrozen·potterhan·q·r)",
                        sorted(calls) == sorted(["romanrozen/icefire-v4-ember-glm-0-55-class-lm-0-6",
                                                 "potterhan/ntl-0730-retry1", "q/plain-eda", "r/low"]), f"{calls}"))
            st = json.load(open(sp, encoding="utf-8"))
            out.append(("상태: 옛 키 유지 + watch_runs·pulled",
                        "kernels_seen" in st and "counts" in st and
                        st["watch_runs"].get("romanrozen/icefire-v4-ember-glm-0-55-class-lm-0-6") == L1
                        and st["pulled"]["q/plain-eda"]["ver"] == 2, f"{st.get('watch_runs')}"))
            # 이미 본 판: 같은 목록 다시 → WARN 없음, 받기 0
            got = run(watch_list(), t=now + 600)
            out.append(("이미 본 판·실행 → WARN 없음·받기 0",
                        not any(lv == "WARN" for lv, _ in got) and calls == [], f"{got} {calls}"))
            # 새 실행: romanrozen lrt 바뀜(v2, 0.737), r(다른 저자) lrt 바뀜 → romanrozen만 받음
            srcs["romanrozen/icefire-v4-ember-glm-0-55-class-lm-0-6"] = (2, nb_json("now 0.737 public"))
            got = run(watch_list(ice_lrt=L2, r_lrt=L2), t=now + 1200)
            w = [x for lv, x in got if lv == "WARN"]
            out.append(("(a) 감시 저자 새 lastRunTime → 다시 받아 WARN 0.737 · v2, 다른 저자 재실행은 안 받음",
                        calls == ["romanrozen/icefire-v4-ember-glm-0-55-class-lm-0-6"] and len(w) == 1
                        and "주장 0.737≥0.731" in w[0] and "· v2 " in w[0], f"{w} {calls}"))
        finally:
            ops_check.ORCH = old
    # 미룸·실패
    with tempfile.TemporaryDirectory() as d:
        open(os.path.join(d, "spec_v20.md"), "w", encoding="utf-8").write("- **기준 LB는 0.729**(Av20c 한 번).\n")
        old = ops_check.ORCH
        ops_check.ORCH = d
        many = "ref,title,author,lastRunTime,totalVotes\n" + "".join(
            f"u{i}/k{i},Plain {i},U,{L1},0\n" for i in range(10))
        try:
            got = run(many, fp=lambda ref: (calls.append(ref) or ({"ver": 1, "source": nb_json("x")}, "")))
            info = [x for lv, x in got if lv == "INFO"]
            out.append(("한 번에 8개 받고 2개 미룸", len(calls) == 8 and info and "미룸 2" in info[0], f"{info} {calls}"))
            got = run(many, t=now + 600, fp=lambda ref: (calls.append(ref) or ({"ver": 1, "source": nb_json("x")}, "")))
            out.append(("다음 점검에 남은 2개만", sorted(calls) == ["u8/k8", "u9/k9"], f"{calls}"))
            fails = []
            one = f"ref,title,author,lastRunTime,totalVotes\nsanpier/new,Plain,S,{L1},0\n"
            for k in range(3):
                got = run(one, t=now + 1200 + k * 600,
                          fp=lambda ref: (calls.append(ref) or (None, "pull 종료 코드 1: 429")))
                fails.append((len(calls), [x for lv, x in got if lv == "WARN"]))
            out.append(("실패: WARN 이유 포함, 2번까지 다시, 3번째는 안 부름",
                        [f[0] for f in fails] == [1, 1, 0] and "429" in fails[0][1][0]
                        and "감시 저자 새 실행: sanpier · new · 주장 ?" in fails[0][1][-1]
                        and len(fails[1][1]) == 1 and fails[2][1] == [], f"{fails}"))
        finally:
            ops_check.ORCH = old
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
    for name, ok, info in lb_cases():
        bad += not ok
        print(f"{'ok ' if ok else 'BAD'} lb {name}" + ("" if ok else f": {info}"))
    for name, ok, info in expq_cases():
        bad += not ok
        print(f"{'ok ' if ok else 'BAD'} expq {name}" + ("" if ok else f": {info}"))
    for name, ok, info in pub_cases():
        bad += not ok
        print(f"{'ok ' if ok else 'BAD'} pub {name}" + ("" if ok else f": {info}"))
    for name, ok, info in watch_cases():
        bad += not ok
        print(f"{'ok ' if ok else 'BAD'} pub R64′ {name}" + ("" if ok else f": {info}"))
    print("모두 통과" if not bad else f"실패 {bad}개")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
