#!/usr/bin/env python3
"""운영 점검 한 번 (읽기만 합니다. 아무것도 고치거나 멈추지 않습니다).

오케스트레이터의 정기 점검(약 30분)이 눈으로 보던 것을 한 줄씩 냅니다.
  ALARM  지금 손을 써야 함   WARN  곧 문제가 됨   OK  이상 없음
ALARM이 하나라도 있으면 종료 코드 1입니다.

점검 항목 (v14에서 실제로 난 사고에서 뽑음)
  disk     서버 디스크 사용률 (12-03 100%로 멈춤)
  expq     큐 데몬이 살아 있는지, 대기 중인 작업의 가장 긴 대기 시간, 마지막 알림 실패
  s4       requests.md에 적힌 Colab 요청이 queue.md에 올랐는지 (12-03 04:43 S4 입력창 막힘),
           running 줄의 로그가 멈췄는지, chain 로그가 CHAIN DONE/STOP인데 15분 넘게 running인지,
           queued만 있고 running이 없는지,
           queue.md running 줄 수와 Colab ntl- 세션 수가 --s4-mismatch-min분 넘게 다른지
           (12-08 16:29~18:4x ntl- 세션 0개로 2h18m 빔; `colab sessions` 조회만, 팀원 세션 [?]·pgv4-*는 안 셈)
           Colab 접음(out/orchestration/colab_closed 표지 파일, 또는 queue.md에 '접음' 줄이 있고 running·queued 없음):
           빔·queued-no-running·세션 비교(`colab sessions` 호출 포함)를 건너뛰고 'OK s4 Colab 접음(사용자 12-09)'만 냄
           (사용자 12-09 12:3x "코랩 끝났네 이제 접자"; 요청 누락·외부 가중치 검사는 그대로)
  mail     S1이 자기 dispatch로 보낸 status (오케스트레이터가 못 받음, H13 위임 사고),
           답 없이 닫힌 ask, 오케스트레이터 메일함의 안 읽은 메일
  wsl      사용자 PC GPU가 비어 있는지 (--wsl을 줄 때만 ssh로 확인)
  extw     최근 48시간 Colab 요청서(requests.md 본문)·wsl/inbox 위임에 "외부 가중치:" 줄이 있는지 (S7 12-05)
  lb       `kaggle competitions submissions name-that-llm` 최근 8개를 '== 제출(최근 8)' 아래 한 줄씩
           (ref status publicScore 설명 앞 40자). 기준 LB는 out/orchestration/spec_v<N>.md 중 N이 가장 큰 파일
           (숫자 정렬 v9 < v10 < v20)에서 읽음(못 읽으면 0.659 + WARN, 이유에 파일 이름; S7 22회).
           PENDING으로 본 제출(또는 상태 파일이 있은 뒤 처음 본 제출)이 COMPLETE이고 publicScore > 기준이면
           'ALARM lb <ref> <score> > 기준 <base>' 한 번만 (상태 out/orchestration/ops_lb_seen.json, S7 21회)
  pub      공개 감시(R64, S8 26회): 공개 LB CSV를 받아 우리 팀(Blkbeansoymilk) 점수·등수와
           '기준 LB(lb와 같은 spec) + 0.002 이상' 팀 수를 한 줄로. 상태 out/orchestration/ops_pub_seen.json에
           시각별 팀 수(최근 24h)를 남기고 6시간 전보다 +30 넘게 늘면 'WARN pub'.
           `kaggle kernels list --competition … --sort-by dateRun`의 제목 점수(0.7xx; 0-7xx·07xx도)가
           기준 + 0.002 이상이고 처음 본 커널이면 'WARN pub' 한 번(ref·제목 앞 50자·lastRunTime).
           kaggle 실패는 WARN pub 한 줄(종료 코드 안 바뀜). 받은 파일은 임시 폴더째 지움. --no-pub로 끔.
           R64′(S8 27회, 12-12; 제목에 점수 없는 romanrozen 'IceFire v4 Ember'를 놓친 뒤):
           감시 저자(PUB_WATCH) 커널의 lastRunTime이 상태에 없으면 'WARN pub 감시 저자 새 실행' 한 줄
           (저자 · slug · 주장 점수 · 판 번호 · lastRunTime). 새로 본 커널(감시 저자의 새 실행 + 제목 점수 없는
           커널은 ref당 한 번)은 GetKernel 요청 한 번(`kaggle kernels pull -m`과 같은 요청; CLI는 판 번호를 안 줘서
           kaggle 파이썬 API로 부름)으로 본문만 임시 폴더에 받아 첫 markdown 셀 · 제목의 0.7xx 주장 중 가장 큰 값을 봄
           (실행하지 않음, 폴더째 지움). 주장 ≥ 기준 + 0.002면 감시 저자 줄에 '≥문턱', 다른 저자는
           'WARN pub 첫 셀 주장' 한 줄(같은 판은 한 번). 한 번에 PUB_PULL_MAX개까지 받고 나머지는 다음 점검으로 미룸;
           실패는 PUB_PULL_TRIES번까지 다시 해 봄. 상태는 ops_pub_seen.json의 watch_runs · pulled
           (옛 꼴 파일은 그대로 읽고, 처음 고칠 때 이미 kernels_seen에 있던 감시 저자 커널은 말 없이 등록).
           R64″(S8 37회): 첫 셀 주장은 참고일 뿐, 판정은 실측. 감시 저자 커널 중 최근 48h에 실행된 것(새 것부터
           PUB_MEASURE_MAX개)은 analysis_v21/H86_banany/web_scores.py의 session·call(익명 공개 웹 API, 조회만;
           쿠키는 임시 폴더째 지움)로 GetKernelViewModel을 불러 현재 판의 제출 점수와 best 판(판 번호 · 점수)을 봄.
           실측 ≥ 기준 + 0.001이면 (ref, 판)마다 한 번 'WARN pub pub-measured <ref> v<판> 실측 …'
           (R85′ 순위용, +0.002 이상이면 R64), 그 밖엔 'OK pub pub-measured …' 한 줄. 조회 실패는 WARN 한 줄
           (요청 하나 20초, 전체 90초 예산). 상태는 ops_pub_seen.json의 measured.

사용 예
  .venv/bin/python tools/workflow/ops_check.py --run run_bb6f3b4598af --s1 ctx_921201059d14 --wsl
"""
import argparse
import datetime as dt
import json
import os
import re
import shutil
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ORCH = os.path.join(ROOT, "out", "orchestration")
ORCA = os.path.expanduser("~/.orca/cli/bin/orca")
COLAB = os.path.expanduser("~/.local/bin/colab")
MISMATCH_STATE = os.path.join(ORCH, ".ops_s4_mismatch.json")
CLOSED_MARK = "colab_closed"  # ORCH 안 표지 파일 (사용자 12-09 Colab 접음)
CLOSED_RE = re.compile(r"접음")
# `colab sessions` 한 줄: "[이름] endpoint | Hardware: X | Shape: Y | Variant: Z" (이름 없는 세션은 [?])
SESSION_LINE_RE = re.compile(r"^\s*\[([^\]]*)\]\s+\S+.*\|\s*Hardware:", re.M)
OUT = []


def say(level, check, text):
    OUT.append((level, check, text))
    print(f"{level:5s} {check:5s} {text}")


def ts(s):
    s = s.strip()
    # 초 없는 시각('2026-12-07 04:27')도 받음 (12-07 v16-H6 거짓 ALARM)
    for fmt, n in (("%Y-%m-%d %H:%M:%S", 19), ("%Y-%m-%d %H:%M", 16)):
        try:
            return dt.datetime.strptime(s[:n], fmt).timestamp()
        except ValueError:
            continue
    raise ValueError(s)


def rows(path):
    if not os.path.exists(path):
        return []
    out = []
    for line in open(path, encoding="utf-8"):
        if line.startswith("| 20"):
            out.append([c.strip() for c in line.strip().strip("|").split("|")])
    return out


def check_disk(a):
    u = shutil.disk_usage(ROOT)
    pct, free = 100 * u.used / u.total, u.free / 2**30
    level = "ALARM" if pct >= a.disk_alarm else "WARN" if pct >= a.disk_warn else "OK"
    say(level, "disk", f"사용 {pct:.0f}%, 남은 {free:.0f}G (경고 {a.disk_warn}%, 경보 {a.disk_alarm}%)")


def check_expq(a):
    qd = os.path.join(ORCH, "queue")
    pidf, state = os.path.join(qd, "daemon.pid"), os.path.join(qd, "state.json")
    alive = False
    try:
        pid = int(open(pidf).read().split()[0])
        alive = os.path.exists(f"/proc/{pid}")
    except Exception:
        pid = None
    if not alive:
        say("ALARM", "expq", f"데몬이 안 돕니다 (pid {pid}). 오케스트레이터가 Orca 터미널 expq에서 다시 띄웁니다")
    try:
        s = json.load(open(state, encoding="utf-8"))
    except Exception as e:
        say("ALARM", "expq", f"state.json을 못 읽음: {e}")
        return
    jobs = list(s["jobs"].values()) if isinstance(s["jobs"], dict) else s["jobs"]
    now = time.time()
    waiting = [j for j in jobs if j.get("status") in ("queued", "waiting")]
    running = [j for j in jobs if j.get("status") == "running"]
    longest = max((now - j.get("requested_at", now)) / 60 for j in waiting) if waiting else 0
    level = "WARN" if longest > a.wait_warn_min else "OK"
    if alive:
        say(level, "expq", f"데몬 정상, 실행 {len(running)}개, 대기 {len(waiting)}개 (가장 긴 대기 {longest:.0f}분)")
    if s.get("last_notify_error"):
        # 6시간 지난 알림 실패는 끝난 일로 보고 끔(재시도 끝나 dropped로 간 것, S7 11회)
        try:
            old = (time.time() - ts(str(s["last_notify_error"])[:19])) / 3600 > 6
        except ValueError:
            old = False
        fenced = "consumer_fenced" in str(s["last_notify_error"])
        if fenced and not old:
            # 수신자 워커를 이미 놓은 경우(v20-OPS5 전 남은 값): 받을 사람이 없을 뿐 경보 아님
            say("INFO", "expq", f"마지막 알림 실패는 놓인 수신자(consumer_fenced), 경보 아님: "
                                f"{str(s['last_notify_error'])[:19]}")
        elif not old:
            say("WARN", "expq", f"마지막 알림 실패: {str(s['last_notify_error'])[:120]}")


EXTW = re.compile(r"외부 가중치\s*[:：]")
EXTW_SINCE = "2026-12-04 20:00:00"  # 이 규칙(expq 출처 가드 d8cf3ee) 뒤의 요청서만 봄


CANCEL_RE = re.compile(r"취소|멈춤 요청|거둠|거두|cancel")
# 기존 요청을 고치는 줄(새 요청 아님): 대조에서 뺌 (12-07 H11 덧붙임 거짓 ALARM)
AMEND_RE = re.compile(r"교체|덧붙임|바꿈|보충|고침|정정|수정|규칙 한 줄")


def check_extw_req(req, now, hours=48):
    """Colab 요청서(requests.md 줄의 '본문 <경로>')에 '외부 가중치:' 줄이 없으면 WARN (S7 12-05, 사용자 결정 12-03/04).
    expq kaggle_kernel은 출처 가드가 있지만 Colab 요청서·WSL 위임은 기계 가드가 없음."""
    bad = 0
    for r in req:
        try:
            t = ts(r[0])
        except ValueError:
            continue
        if (now - t) / 3600 > hours or t < ts(EXTW_SINCE):
            continue
        if len(r) > 2 and (CANCEL_RE.search(r[2]) or AMEND_RE.search(r[2])):  # 거둠·취소·고침 줄은 새 요청서가 아님 (12-06 05:52, 12-07 19:22 거짓 경보)
            continue
        text = " ".join(r[1:])
        m = re.search(r"본문\s+`?([\w./-]+\.md)", text)
        body = ""
        if m and os.path.exists(os.path.join(ROOT, m.group(1))):
            body = open(os.path.join(ROOT, m.group(1)), encoding="utf-8", errors="replace").read()
        if not EXTW.search(text + body):
            bad += 1
            say("WARN", "extw", f"{r[0]} 요청서에 '외부 가중치:' 줄 없음: {(r[2] if len(r) > 2 else '')[:50]}"
                + (f" (본문 {m.group(1)})" if m else " (본문 경로 없음)"))
    return bad


def check_extw_wsl(a, hours=48):
    d = os.path.join(ORCH, "wsl", "inbox")
    if not os.path.isdir(d):
        return
    now, bad = time.time(), 0
    for f in sorted(os.listdir(d)):
        p = os.path.join(d, f)
        if (not f.endswith(".md") or (now - os.path.getmtime(p)) / 3600 > hours
                or os.path.getmtime(p) < ts(EXTW_SINCE)):
            continue
        if not EXTW.search(open(p, encoding="utf-8", errors="replace").read()):
            bad += 1
            say("WARN", "extw", f"wsl/inbox/{f}에 '외부 가중치:' 줄 없음 → 위임 전에 채움")
    if not bad:
        say("OK", "extw", "최근 48시간 Colab 요청서·WSL 위임에 '외부 가중치:' 줄 있음 (요청서 쪽 WARN이 없으면)")


def count_ntl_sessions(text):
    """`colab sessions` 출력에서 이름이 ntl-로 시작하는 세션 수. 해석 못 하면 None.
    [?](이름 없는 세션)·pgv4-* 등 팀원 세션은 세지 않음."""
    names = SESSION_LINE_RE.findall(text)
    if not names and "No active sessions" not in text:
        return None
    return sum(1 for n in names if n.strip().startswith("ntl-"))


def colab_ntl_sessions(timeout=60):
    """`colab sessions`로 ntl- 세션 수를 셈 (조회만; stop·exec는 쓰지 않음). 실패하면 (None, 이유)."""
    env = dict(os.environ, PYTHONSAFEPATH="1")
    try:
        p = subprocess.run([COLAB, "sessions"], capture_output=True, text=True, timeout=timeout, env=env)
    except subprocess.TimeoutExpired:
        return None, f"{timeout}초 넘김"
    except OSError as e:
        return None, f"{type(e).__name__}: {e}"
    text = (p.stdout or "") + "\n" + (p.stderr or "")
    if p.returncode != 0:
        return None, f"종료 코드 {p.returncode}: {text.strip()[-120:]}"
    n = count_ntl_sessions(text)
    if n is None:
        return None, f"출력 해석 못 함: {text.strip()[-120:]}"
    return n, ""


def check_s4_sessions(a, run, now):
    """queue.md running 줄 수 ≠ Colab ntl- 세션 수가 s4_mismatch_min분 넘게 이어지면 ALARM.
    지속 시간은 MISMATCH_STATE에 기억(처음 어긋난 시각·두 수), 같아지면 지움.
    running 상태에 'A100 대기'가 있고 세션 0개이면 WARN으로 낮춤(CHAIN STOP 예외와 같은 방식, S7 11회).
    돌려주는 값: 세션 수(못 세면 None)."""
    n_ses, why = colab_ntl_sessions()
    if n_ses is None:
        say("WARN", "s4", f"colab sessions 조회 실패({why}) → running·세션 수 비교 건너뜀")
        return None
    n_run = len(run)
    if n_run == n_ses:
        if os.path.exists(MISMATCH_STATE):
            os.remove(MISMATCH_STATE)
        return n_ses
    st = {}
    try:
        st = json.load(open(MISMATCH_STATE, encoding="utf-8"))
    except (OSError, ValueError):
        pass
    first = st.get("first_ts") or now
    st = {"first_ts": first, "first": dt.datetime.fromtimestamp(first).strftime("%Y-%m-%d %H:%M:%S"),
          "running": n_run, "ntl_sessions": n_ses,
          "checked": dt.datetime.fromtimestamp(now).strftime("%Y-%m-%d %H:%M:%S")}
    with open(MISMATCH_STATE, "w", encoding="utf-8") as f:
        json.dump(st, f, ensure_ascii=False)
    dur = (now - first) / 60
    a100 = n_ses == 0 and any("A100 대기" in r[4] for _, _, r in run)
    if a100:
        say("WARN", "s4", f"A100 재시도 중, Colab 빔 {dur:.0f}분 (running {n_run}개, ntl- 세션 0개)")
    elif dur > a.s4_mismatch_min:
        say("ALARM", "s4", f"queue.md running {n_run}개 ≠ Colab ntl- 세션 {n_ses}개, {dur:.0f}분째 "
            f"(처음 {st['first'][11:16]}) → S4·Colab 세션 확인")
    else:
        say("WARN", "s4", f"queue.md running {n_run}개 ≠ Colab ntl- 세션 {n_ses}개, {dur:.0f}분째 "
            f"({a.s4_mismatch_min:.0f}분 넘으면 경보)")
    return n_ses


def colab_closed(run, queued):
    """Colab을 접었으면 True: ORCH/colab_closed 표지 파일이 있거나,
    queue.md에 '접음' 줄이 있고 running·queued 줄이 없음(다시 열어 S4가 줄을 올리면 검사가 돌아옴)."""
    if os.path.exists(os.path.join(ORCH, CLOSED_MARK)):
        return True
    if run or queued:
        return False
    qp = os.path.join(ORCH, "queue.md")
    if not os.path.exists(qp):
        return False
    return any(CLOSED_RE.search(line) for line in open(qp, encoding="utf-8"))


END_IN_TEXT_RE = re.compile(r"(?:(20\d\d)-)?(\d\d)-(\d\d)[ T](\d\d):(\d\d)")


def end_ts(r, qt):
    """queue 줄의 끝 시각. '끝난 시각' 칸을 먼저 보고, cancelled 줄이 그 칸을 비웠으면
    상태 칸 안의 'MM-DD HH:MM' 시각(연도는 요청 시각에서)을 씀. 못 찾으면 None."""
    try:
        return ts(r[7])
    except (ValueError, IndexError):
        pass
    if not r[4].startswith("cancelled"):
        return None
    best = None
    year = dt.datetime.fromtimestamp(qt).year
    for m in END_IN_TEXT_RE.finditer(r[4]):
        y, mo, d, h, mi = m.groups()
        try:
            t = dt.datetime(int(y or year), int(mo), int(d), int(h), int(mi)).timestamp()
        except ValueError:
            continue
        best = t if best is None else max(best, t)
    return best


def check_s4(a):
    req, que = rows(os.path.join(ORCH, "requests.md")), rows(os.path.join(ORCH, "queue.md"))
    now = time.time()
    did = re.compile(r"ctx_[0-9a-f]+")
    qrows = []
    for r in que:
        m = did.search(r[1]) if len(r) > 1 else None
        try:
            qrows.append((ts(r[0]), m.group(0) if m else "", r))
        except ValueError:
            pass
    miss = 0
    for r in req:
        try:
            t = ts(r[0])
        except ValueError:
            continue
        age = (now - t) / 60
        title = r[2] if len(r) > 2 else ""
        if age < a.s4_min or age > 48 * 60 or CANCEL_RE.search(title) or AMEND_RE.search(title):
            continue
        m = did.search(r[1])
        d = m.group(0) if m else ""
        # 같은 dispatch의 queue 줄이 요청 뒤에 생겼거나, 요청 전에 이미 올라 running·queued이면 맞음
        # (예: S4가 먼저 재개하고 S3가 뒤에 requests.md에 적은 '이어 하기' 요청, 12-04 H48)
        # S4가 requests.md 줄보다 몇 초~몇 분 먼저 queue 줄을 쓰는 일이 있음(12-06 H8b: queue 07:39:10, 요청 07:39:12)
        if not any(qd == d and (qt >= t - 600 or (len(q) > 4 and q[4].startswith(("running", "queued"))))
                   for qt, qd, q in qrows):
            miss += 1
            say("ALARM", "s4", f"{r[0]} 요청이 {age:.0f}분째 queue.md에 없음: {title[:60]} → S4 입력창·상태 확인")
    check_extw_req(req, now)
    run = [q for q in qrows if q[2][4].startswith("running")]
    queued = [q for q in qrows if q[2][4].startswith("queued")]
    if colab_closed(run, queued):
        # 사용자 12-09 Colab 접음: 빔·queued-no-running·세션 비교(colab CLI 호출)·running/failed 검사를 건너뜀
        if os.path.exists(MISMATCH_STATE):  # 다시 열 때 옛 불일치 시각으로 바로 ALARM 나지 않게
            os.remove(MISMATCH_STATE)
        try:
            with open(os.path.join(ORCH, CLOSED_MARK)) as f:
                first_line = f.readline().strip()
        except (OSError, ValueError):
            first_line = ""
        say("OK", "s4", f"Colab 비움: {first_line[:120]}" if first_line else "Colab 접음(사용자 12-09)")
        return
    for qt, qd, r in run:
        logs = [os.path.join(ROOT, p.strip()) for p in r[6].split(",")]
        mt = [os.path.getmtime(p) for p in logs if os.path.isfile(p)]
        if mt and (now - max(mt)) / 60 > a.s4_stale_min:
            say("WARN", "s4", f"running {r[1][:40]}: 로그가 {(now - max(mt)) / 60:.0f}분째 안 바뀜 ({r[6][:60]})")
        # 체인이 끝났는데 queue.md가 running으로 남아 Colab GPU가 노는 경우 (12-04 2.5시간 빔)
        for p in logs:
            if os.path.isfile(p) and "chain" in os.path.basename(p):
                try:
                    tail = open(p, encoding="utf-8", errors="replace").read()[-4000:]
                except OSError:
                    continue
                if re.search(r"== CHAIN (DONE|STOP)", tail):
                    idle = (now - os.path.getmtime(p)) / 60
                    # S4가 VM 사이 대기를 'running(VM N A100 대기)'로 적으면 다음 VM을 잡는 중이라 끔(S7 11회)
                    if re.search(r"VM\s*\d+\s*\S*\s*대기|할당 대기|A100 대기", r[4] + " " + (r[5] if len(r) > 5 else "")):
                        continue
                    if idle > a.s4_done_min:
                        say("ALARM", "s4", f"running {r[1][:40]}: chain 로그에 CHAIN DONE/STOP이 있는데 {idle:.0f}분째 running "
                            f"({os.path.relpath(p, ROOT)}) → S4가 끝 처리·다음 요청을 올렸는지 확인")
    if queued and not run:
        oldest = min(q[0] for q in queued)
        if (now - oldest) / 60 > a.s4_min:
            say("ALARM", "s4", f"queued {len(queued)}개인데 running이 없음 ({(now - oldest) / 60:.0f}분째) → Colab GPU가 놀고 있음")
    # Colab 빔: running·queued가 없고 마지막 끝난 시각에서 s4_min분 넘음 (12-05 S7: R6b 뒤 빔)
    # cancelled 줄의 끝 시각도 셈 (12-09 S7 20회: cancelled를 안 세서 '마지막 끝 2577분 전')
    ends = []
    for qt, qd, r in qrows:
        if len(r) > 4 and r[4].startswith(("done", "failed", "cancelled")):
            te = end_ts(r, qt)
            if te is not None:
                ends.append(te)
    if not run and not queued and ends:
        idle = (now - max(ends)) / 60
        if idle > a.s4_min:
            say("WARN", "s4", f"Colab 빔: running 0·queued 0, 마지막 끝 {idle:.0f}분 전 → 대기 카드 요청서 확인")
    # failed 줄: 3시간 안에 끝난 failed이고, 그 뒤 같은 dispatch의 running·done 줄이 없으면 WARN
    # 단 registry.md에서 그 dispatch 상태가 '끝'(S1이 마감, 다시 안 함)이면 끔 (12-06 H8·H8b 곡선 멈춤)
    closed = set()
    reg = os.path.join(ORCH, "registry.md")
    for line in (open(reg, encoding="utf-8") if os.path.exists(reg) else []):
        rr = [c.strip() for c in line.strip().strip("|").split("|")]
        if line.startswith("|") and len(rr) > 3 and rr[3].startswith("끝"):
            closed.update(did.findall(rr[1]))
    for qt, qd, r in qrows:
        if len(r) > 7 and r[4].startswith("failed") and qd not in closed:
            try:
                te = ts(r[7])
            except ValueError:
                te = qt
            if (now - te) / 3600 > 3:  # 3시간 넘은 failed는 S1이 이미 정리했다고 봄(R13처럼 다시 안 하는 것 포함)
                continue
            if not any(q2d == qd and q2t > qt and q2[4].startswith(("running", "done", "queued"))
                       for q2t, q2d, q2 in qrows):
                say("WARN", "s4", f"failed {r[1][:40]}: {r[4][:60]} → 재시도 요청 확인")
    n_ses = check_s4_sessions(a, run, now)
    if not miss:
        ses = "" if n_ses is None else f", Colab ntl- 세션 {n_ses}개"
        say("OK", "s4", f"요청 누락 없음, running {len(run)}개, queued {len(queued)}개{ses}")


def check_mail(a):
    if not a.run:
        return
    try:
        p = subprocess.run([ORCA, "orchestration", "inbox", "--run", a.run, "--limit", str(a.mail_limit), "--json", "--full"],
                           capture_output=True, text=True, timeout=60)
        msgs = json.loads(p.stdout)["result"]["messages"]
    except Exception as e:
        say("WARN", "mail", f"inbox를 못 읽음: {e}")
        return
    now = time.time()

    def age_min(m):
        t = dt.datetime.strptime(m["created_at"][:19].replace("T", " "), "%Y-%m-%d %H:%M:%S").replace(tzinfo=dt.timezone.utc)
        return (now - t.timestamp()) / 60
    recent = [m for m in msgs if age_min(m) <= a.mail_hours * 60]
    bad = 0
    if a.s1:
        # S1의 터미널 = 최근 run 메일함으로 가장 많이 보낸 터미널
        cnt = {}
        for m in recent:
            if m["to_handle"] == f"run:{a.run}" and m["from_handle"].startswith("term_"):
                cnt[m["from_handle"]] = cnt.get(m["from_handle"], 0) + 1
        s1_term = max(cnt, key=cnt.get) if cnt else None
        for m in recent:
            if s1_term and m["from_handle"] == s1_term and m["to_handle"] == f"dispatch:{a.s1}":
                bad += 1
                say("ALARM", "mail", f"S1이 자기 dispatch로 보낸 메일 ({age_min(m):.0f}분 전): {m['subject'][:70]} → 오케스트레이터가 직접 읽을 것")
    closed = [m for m in recent if "stopped without answering" in (m.get("body") or "")]
    if closed:
        say("WARN", "mail", f"최근 {a.mail_hours}시간에 답 없이 닫힌 ask {len(closed)}건 (묻는 쪽이 혼자 정함)")
    unread = [m for m in recent if m["to_handle"] == f"run:{a.run}" and not m.get("read") and age_min(m) > a.unread_min]
    if unread:
        bad += 1
        say("ALARM", "mail", f"오케스트레이터 메일함에 {a.unread_min}분 넘게 안 읽은 메일 {len(unread)}건: {unread[0]['subject'][:60]}")
    if not bad:
        say("OK", "mail", f"최근 {a.mail_hours}시간 메일 {len(recent)}건, 경로 실수·안 읽은 메일 없음")


HYP_DIR_RE = re.compile(r"^analysis_v(\d+)$")


def wsl_idle_allowed():
    """가장 큰 analysis_v<N>/hypotheses_v<N>.md의 '| WSL 3060 (PC)' 줄에 R84가 있으면 True. 못 읽으면 False."""
    try:
        found = [(int(m.group(1)), n) for n in os.listdir(ROOT) for m in [HYP_DIR_RE.match(n)] if m]
        n, d = max(found)
        with open(os.path.join(ROOT, d, f"hypotheses_v{n}.md"), encoding="utf-8") as f:
            return any(l.startswith("| WSL 3060 (PC)") and "R84" in l for l in f)
    except Exception:
        return False


def check_wsl(a):
    cmd = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", a.wsl_host,
           "/usr/lib/wsl/lib/nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader,nounits"]
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
        util, mem = [float(x) for x in p.stdout.strip().split(",")[:2]]
    except Exception as e:
        say("WARN", "wsl", f"PC에 못 붙음 ({a.wsl_host}): {str(e)[:80]}")
        return
    if mem < a.wsl_idle_mb and wsl_idle_allowed():
        say("OK", "wsl", f"PC GPU 빔(R84, 사용자 12-14 허용) (사용률 {util:.0f}%, 메모리 {mem:.0f}MiB)")
    elif mem < a.wsl_idle_mb:
        say("WARN", "wsl", f"PC GPU 비어 있음 (사용률 {util:.0f}%, 메모리 {mem:.0f}MiB) → 진행 중인 WSL 가설이 없으면 S1이 바로 채움")
    else:
        say("OK", "wsl", f"PC GPU 사용 중 (사용률 {util:.0f}%, 메모리 {mem:.0f}MiB)")


COMP = "name-that-llm"
KAGGLE = os.path.join(ROOT, ".venv", "bin", "kaggle")
LB_SEEN = "ops_lb_seen.json"  # ORCH 안
LB_BASE_DEFAULT = 0.659
LB_SPEC_RE = re.compile(r"^spec_v(\d+)\.md$")  # spec_v15_workflow_draft.md 같은 것은 안 셈
LB_BASE_RES = [re.compile(r"기준 LB는\s*\**\s*(0\.\d+)"), re.compile(r"Public LB\s*(0\.\d+)")]


def lb_spec():
    """ORCH 안 spec_v<N>.md 중 N이 가장 큰 파일 이름 (숫자 정렬). 없으면 None."""
    try:
        names = os.listdir(ORCH)
    except OSError:
        return None
    found = [(int(m.group(1)), n) for n in names for m in [LB_SPEC_RE.match(n)] if m]
    return max(found)[1] if found else None


def lb_base():
    """최신 spec_v<N>.md의 기준 LB. (값, 이유, 파일 이름); 못 읽으면 (0.659, 이유, 파일 이름)."""
    name = lb_spec()
    if name is None:
        return LB_BASE_DEFAULT, "spec_v*.md 없음", "spec_v*.md"
    try:
        text = open(os.path.join(ORCH, name), encoding="utf-8").read()
    except OSError as e:
        return LB_BASE_DEFAULT, f"{name} 못 읽음 ({type(e).__name__})", name
    for rx in LB_BASE_RES:
        m = rx.search(text)
        if m:
            return float(m.group(1)), "", name
    return LB_BASE_DEFAULT, f"{name}에 기준 LB 줄 없음", name


def kaggle_submissions(n=8, timeout=90):
    """최근 제출 n개 [{ref,status,score,desc}]. 실패하면 (None, 이유). 키·환경은 출력하지 않음."""
    import csv
    import io
    try:
        p = subprocess.run([KAGGLE, "competitions", "submissions", COMP, "--csv", "--page-size", str(max(n, 20))],
                           capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return None, f"{timeout}초 넘김"
    except OSError as e:
        return None, f"{type(e).__name__}"
    if p.returncode != 0 or not p.stdout.startswith("ref,"):
        last = ((p.stderr or p.stdout or "").strip().splitlines() or [""])[-1]
        return None, f"종료 코드 {p.returncode}: {last[:80]}"
    out = []
    for r in csv.DictReader(io.StringIO(p.stdout)):
        sc = (r.get("publicScore") or "").strip()
        try:
            score = float(sc) if sc and sc.lower() != "none" else None
        except ValueError:
            score = None
        out.append({"ref": (r.get("ref") or "").strip(),
                    "status": (r.get("status") or "").replace("SubmissionStatus.", "").strip(),
                    "score": score, "desc": " ".join((r.get("description") or "").split())})
    return out[:n], ""


def check_lb(a, fetch=None):
    """최근 제출 8개 블록 + 기준 위 새 COMPLETE면 ALARM lb 한 번 (S7 21회)."""
    base, why, _ = lb_base()
    if why:
        say("WARN", "lb", f"기준 LB를 못 읽어 {base} 씀: {why}")
    subs, err = (fetch or kaggle_submissions)()
    if subs is None:
        say("WARN", "lb", f"kaggle 제출 목록 못 읽음: {err}")
        return
    print("== 제출(최근 8)")
    for s in subs:
        sc = "-" if s["score"] is None else f"{s['score']:.3f}"
        print(f"  {s['ref']} {s['status']} {sc} {s['desc'][:40]}")
    sp = os.path.join(ORCH, LB_SEEN)
    had = os.path.exists(sp)
    st = {}
    if had:
        try:
            st = json.load(open(sp, encoding="utf-8"))
        except (OSError, ValueError):
            st = {}
    pending, complete, alarmed = (set(st.get(k, [])) for k in ("pending", "complete", "alarmed"))
    for s in subs:
        ref = s["ref"]
        if s["status"] == "PENDING":
            pending.add(ref)
        elif s["status"] == "COMPLETE":
            fresh = ref in pending or (had and ref not in complete)
            if fresh and s["score"] is not None and s["score"] > base and ref not in alarmed:
                say("ALARM", "lb", f"{ref} {s['score']:.3f} > 기준 {base} ({s['desc'][:40]})")
                alarmed.add(ref)
            complete.add(ref)
            pending.discard(ref)
    st = {"pending": sorted(pending), "complete": sorted(complete), "alarmed": sorted(alarmed),
          "base": base, "checked": dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")}
    with open(sp, "w", encoding="utf-8") as f:
        json.dump(st, f, ensure_ascii=False)


PUB_SEEN = "ops_pub_seen.json"  # ORCH 안
PUB_TEAM = "Blkbeansoymilk"
PUB_MARGIN = 0.002  # 우리 LB + 이만큼 이상이면 '위' 팀
PUB_JUMP = 30  # 6시간에 이 수보다 많이 늘면 WARN
PUB_WINDOW_H = 6
PUB_KEEP_H = 24
PUB_KERNEL_WARN_MAX = 6  # 한 번에 줄로 낼 새 커널 수 (나머지는 한 줄로 셈)
# 제목 점수: 0.7xx(뒤 숫자 무시), 0-7xx·0_7xx·07xx (예: 'NTL 0734 …', '0-730-glm-…')
PUB_TITLE_RE = re.compile(r"(?<![\d.])0(?:\.(7\d\d)\d*|[-_]?(7\d\d)(?!\d))")
# R64′(S8 27회): 감시 저자 (ref 앞 소유자 slug, 소문자) — 목록은 여기 한 곳
PUB_WATCH = ("lightningv08", "sanpier", "romanrozen", "areebbb", "alexchilton", "potterhan",
             "siddhantrajhans", "kirilltym", "banany338", "kozykappa", "mzishran")
PUB_PULL_MAX = 8  # 한 점검에 받을 커널 수 (요청 수 제한; 나머지는 다음 점검)
PUB_PULL_TRIES = 2  # 받기 실패를 다시 해 볼 횟수 (같은 실행에 대해)
PUB_MIN_GAP_S = 3600  # 실제 점검(now 없음)은 한 시간에 한 번만 (12-12 18:5x Kaggle 429, 오케스트레이터 지시)
PUB_PULL_KEEP_D = 14  # pulled 기록을 남기는 날 수 (지금 목록에 있으면 계속 남김)
PUB_CLAIM_RE = re.compile(r"(?<![\d.])0\.(7\d\d)")  # 첫 markdown 셀의 점수 주장
# R64″(S8 37회): 감시 저자 커널의 판별 실측 LB — v21-H86 web_scores.py의 session·call을 그대로 씀(익명 공개 웹 API, 조회만)
PUB_WEB_SCORES = os.path.join(ROOT, "analysis_v21", "H86_banany", "web_scores.py")
PUB_MEASURE_MARGIN = 0.001  # 실측 ≥ 기준 + 이만큼이면 'WARN pub pub-measured'
PUB_MEASURE_MAX = 4  # 한 점검에 실측 조회할 커널 수 (최근 실행 순)
PUB_MEASURE_HOURS = 48  # 이 시간 안에 실행된 감시 저자 커널만
PUB_MEASURE_TIMEOUT = 20  # 요청 하나(curl) 초
PUB_MEASURE_BUDGET_S = 90  # 실측 조회 전체 초 (넘으면 나머지는 다음 점검)


def pub_title_score(title):
    m = PUB_TITLE_RE.search(title or "")
    return None if m is None else int(m.group(1) or m.group(2)) / 1000


def kaggle_pub_leaderboard(timeout=90):
    """공개 LB CSV 본문. 실패하면 (None, 이유). 임시 폴더에 받고 끝에 폴더째 지움."""
    import tempfile
    import zipfile
    with tempfile.TemporaryDirectory(prefix="ops_pub_") as d:
        try:
            p = subprocess.run([KAGGLE, "competitions", "leaderboard", COMP, "--download", "-p", d],
                               capture_output=True, text=True, timeout=timeout)
        except subprocess.TimeoutExpired:
            return None, f"leaderboard {timeout}초 넘김"
        except OSError as e:
            return None, f"leaderboard {type(e).__name__}"
        if p.returncode != 0:
            last = ((p.stderr or p.stdout or "").strip().splitlines() or [""])[-1]
            return None, f"leaderboard 종료 코드 {p.returncode}: {last[:80]}"
        for n in sorted(os.listdir(d)):
            fp = os.path.join(d, n)
            try:
                if n.endswith(".zip"):
                    with zipfile.ZipFile(fp) as z:
                        csvs = [m for m in z.namelist() if m.endswith(".csv")]
                        if csvs:
                            return z.read(csvs[0]).decode("utf-8-sig"), ""
                elif n.endswith(".csv"):
                    return open(fp, encoding="utf-8-sig").read(), ""
            except (OSError, zipfile.BadZipFile, UnicodeDecodeError) as e:
                return None, f"leaderboard 파일 못 읽음 ({type(e).__name__})"
        return None, "leaderboard 받은 CSV 없음"


def kaggle_pub_kernels(timeout=90):
    """`kernels list` CSV 본문. 실패하면 (None, 이유)."""
    try:
        p = subprocess.run([KAGGLE, "kernels", "list", "--competition", COMP, "--sort-by", "dateRun",
                            "--page-size", "40", "--csv"], capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return None, f"kernels list {timeout}초 넘김"
    except OSError as e:
        return None, f"kernels list {type(e).__name__}"
    if p.returncode != 0 or not p.stdout.lstrip("﻿").startswith("ref,"):
        last = ((p.stderr or p.stdout or "").strip().splitlines() or [""])[-1]
        return None, f"kernels list 종료 코드 {p.returncode}: {last[:80]}"
    return p.stdout, ""


# GetKernel 한 번 (kaggle kernels pull -m 과 같은 요청). argv: ref, 본문 쓸 경로. stdout: 판 번호 등 JSON 한 줄.
# 키는 kaggle 설정에서 읽고 출력하지 않음. 받은 본문은 파일로만 쓰고 실행하지 않음.
_PUB_PULL_PY = r"""
import json, sys
from kaggle.api.kaggle_api_extended import KaggleApi
from kagglesdk.kernels.types.kernels_api_service import ApiGetKernelRequest
ref, out = sys.argv[1], sys.argv[2]
owner, slug = ref.split("/", 1)
api = KaggleApi()
api.authenticate()
with api.build_kaggle_client() as k:
    req = ApiGetKernelRequest()
    req.user_name = owner
    req.kernel_slug = slug
    resp = k.kernels.kernels_api_client.get_kernel(req)
m, b = resp.metadata, resp.blob
with open(out, "w", encoding="utf-8") as f:
    f.write(b.source or "")
print(json.dumps({"ver": m.current_version_number, "type": b.kernel_type or "", "title": m.title or ""}))
"""


def kaggle_pub_pull(ref, timeout=120):
    """공개 커널 본문 하나 ({ver, type, title, source}, "") 또는 (None, 이유). 임시 폴더에 받고 폴더째 지움."""
    import tempfile
    py = os.path.join(ROOT, ".venv", "bin", "python")
    with tempfile.TemporaryDirectory(prefix="ops_pub_pull_") as d:
        dst = os.path.join(d, "kernel_source.txt")
        try:
            p = subprocess.run([py, "-I", "-c", _PUB_PULL_PY, ref, dst], capture_output=True, text=True,
                               timeout=timeout, cwd=d)
        except subprocess.TimeoutExpired:
            return None, f"pull {timeout}초 넘김"
        except OSError as e:
            return None, f"pull {type(e).__name__}"
        if p.returncode != 0:
            last = ((p.stderr or p.stdout or "").strip().splitlines() or [""])[-1]
            return None, f"pull 종료 코드 {p.returncode}: {last[:80]}"
        try:
            info = json.loads((p.stdout.strip().splitlines() or ["{}"])[-1])
            info["source"] = open(dst, encoding="utf-8").read()
        except (OSError, ValueError, UnicodeDecodeError) as e:
            return None, f"pull 결과 못 읽음 ({type(e).__name__})"
        return info, ""


def pub_first_markdown(source):
    """노트북 본문(JSON 문자열)의 첫 markdown 셀 글. 노트북이 아니거나 markdown이 없으면 ''."""
    try:
        nb = json.loads(source or "")
    except ValueError:
        return ""
    for c in (nb.get("cells") or []) if isinstance(nb, dict) else []:
        if isinstance(c, dict) and c.get("cell_type") == "markdown":
            src = c.get("source") or ""
            return "".join(src) if isinstance(src, list) else str(src)
    return ""


def pub_claim(title, markdown):
    """제목·첫 markdown 셀의 0.7xx 주장 중 가장 큰 값 (없으면 None)."""
    vals = [int(x) / 1000 for x in PUB_CLAIM_RE.findall(markdown or "")]
    t = pub_title_score(title)
    if t is not None:
        vals.append(t)
    return max(vals) if vals else None


def pub_parse_lb(text):
    """[(rank, team, score)] (점수 없는 줄은 뺌)."""
    import csv
    import io
    out = []
    for r in csv.DictReader(io.StringIO(text.lstrip("﻿"))):
        try:
            out.append((int(r.get("Rank") or 0), (r.get("TeamName") or "").strip(), float(r.get("Score") or "")))
        except ValueError:
            continue
    return out


def check_pub(a, fetch_lb=None, fetch_kernels=None, now=None, fetch_pull=None, fetch_measure=None):
    """공개 감시(R64): 우리 LB + 0.002 이상 팀 수와 6h 증가, 처음 본 고득점 공개 커널 (읽기만)."""
    import csv
    import io
    real = now is None
    now = time.time() if now is None else now
    if real:
        try:
            last = json.load(open(os.path.join(ORCH, PUB_SEEN), encoding="utf-8")).get("checked_ts", 0)
        except (OSError, ValueError):
            last = 0
        if now - last < PUB_MIN_GAP_S:
            say("OK", "pub", f"건너뜀: 마지막 점검 {int((now - last) // 60)}분 전 (간격 {PUB_MIN_GAP_S // 60}분, 429 줄이기)")
            return
    base, why, _ = lb_base()
    if why:
        say("WARN", "pub", f"기준 LB를 못 읽어 {base} 씀: {why}")
    thr = round(base + PUB_MARGIN, 4)
    sp = os.path.join(ORCH, PUB_SEEN)
    st = {}
    if os.path.exists(sp):
        try:
            st = json.load(open(sp, encoding="utf-8"))
        except (OSError, ValueError):
            st = {}
    hist = [h for h in st.get("counts", []) if now - h[0] <= PUB_KEEP_H * 3600]
    seen = set(st.get("kernels_seen", []))
    seen0 = set(seen)  # 이번 점검 전 (R64′ 옛 꼴 옮기기용)
    migrate = "watch_runs" not in st  # v20-OPS6 꼴 파일 (watch_runs·pulled 없음)
    runs = dict(st.get("watch_runs") or {})  # 감시 저자 ref -> 마지막으로 본 lastRunTime
    pulled = dict(st.get("pulled") or {})  # ref -> {lrt, t, ver, claim, tries, err, warned}
    measured = dict(st.get("measured") or {})  # R64″: ref -> {t, cur, best, warned}
    warned = st.get("jump_warned")  # [시각, 팀 수] 마지막 증가 WARN
    # (a)·(b) 공개 LB 팀 수
    text, err = (fetch_lb or kaggle_pub_leaderboard)()
    rows_ = pub_parse_lb(text) if text is not None else []
    if text is None:
        say("WARN", "pub", f"공개 LB 못 읽음: {err}")
    elif not rows_:
        say("WARN", "pub", "공개 LB CSV에 점수 줄 없음")
    else:
        n = sum(1 for _, _, sc in rows_ if sc >= thr - 1e-9)
        ours = [(rk, sc) for rk, tm, sc in rows_ if tm == PUB_TEAM]
        us = f"우리 {ours[0][1]:.3f} {ours[0][0]}등/{len(rows_)}팀" if ours else f"우리 팀 없음/{len(rows_)}팀"
        top = max(sc for _, _, sc in rows_)
        old = [h for h in hist if now - h[0] >= PUB_WINDOW_H * 3600]
        ref = max(old) if old else (min(hist) if hist else None)  # 6h 전에 가장 가까운 값, 없으면 가장 옛 값
        delta = ""
        if ref is not None:
            hrs = (now - ref[0]) / 3600
            d = n - ref[1]
            delta = f" · {hrs:.1f}h 전 {ref[1]} ({d:+d})"
            if d > PUB_JUMP and (not warned or now - warned[0] >= PUB_WINDOW_H * 3600 or n - warned[1] > PUB_JUMP):
                say("WARN", "pub", f"≥{thr:.3f} 팀 {ref[1]} → {n} (+{d}, {hrs:.1f}h) → 공개 사본 카드")
                warned = [now, n]
        say("OK", "pub", f"{us} · ≥{thr:.3f}(기준 {base}+{PUB_MARGIN}) {n}팀{delta} · 1위 {top:.3f}")
        hist.append([now, n])
    # (c) 공개 커널 제목 점수
    ktext, kerr = (fetch_kernels or kaggle_pub_kernels)()
    krows = []
    if ktext is None:
        say("WARN", "pub", f"공개 커널 목록 못 읽음: {kerr}")
    else:
        new = []
        krows = []
        for r in csv.DictReader(io.StringIO(ktext.lstrip("﻿"))):
            ref_ = (r.get("ref") or "").strip()
            title = " ".join((r.get("title") or "").split())
            sc = pub_title_score(title)
            if ref_ and "/" in ref_:
                krows.append((ref_, title, (r.get("lastRunTime") or "").strip(), sc))
            if ref_ and sc is not None and sc >= thr - 1e-9 and ref_ not in seen:
                new.append((ref_, title, (r.get("lastRunTime") or "").strip()[:16], sc))
                seen.add(ref_)
        for ref_, title, lrt, sc in new[:PUB_KERNEL_WARN_MAX]:
            say("WARN", "pub", f"새 공개 커널 {sc:.3f}≥{thr:.3f}: {ref_} '{title[:50]}' {lrt}")
        if len(new) > PUB_KERNEL_WARN_MAX:
            say("WARN", "pub", f"새 공개 커널 {len(new) - PUB_KERNEL_WARN_MAX}개 더 (seen에 넣음)")
        pub_watch_pull(krows, runs, pulled, seen0, migrate, thr, now, fetch_pull or kaggle_pub_pull)
        pub_measure(krows, measured, base, now, fetch_measure or pub_web_measure)
    listed = {k[0] for k in krows} if ktext is not None else set()
    pulled = {r: v for r, v in pulled.items() if r in listed or now - v.get("t", 0) <= PUB_PULL_KEEP_D * 86400}
    measured = {r: v for r, v in measured.items() if r in listed or now - v.get("t", 0) <= PUB_PULL_KEEP_D * 86400}
    st = {"counts": hist, "kernels_seen": sorted(seen), "jump_warned": warned, "base": base, "thr": thr,
          "watch_runs": runs, "pulled": pulled, "measured": measured,
          "checked": dt.datetime.fromtimestamp(now).strftime("%Y-%m-%d %H:%M:%S"), "checked_ts": now}
    if migrate and ktext is None:  # 목록을 못 읽었으면 옛 꼴 옮기기를 다음 점검으로 미룸
        del st["watch_runs"], st["pulled"]
    with open(sp, "w", encoding="utf-8") as f:
        json.dump(st, f, ensure_ascii=False)


def pub_watch_pull(krows, runs, pulled, seen0, migrate, thr, now, fetch_pull):
    """R64′: 감시 저자 새 실행 WARN + 새로 본 커널 첫 markdown 셀 주장 (runs·pulled를 고침)."""
    if migrate:  # 옛 꼴: 이미 제목 점수로 WARN한 감시 저자 커널은 말 없이 등록
        for ref_, _, lrt, _ in krows:
            if ref_.split("/")[0].lower() in PUB_WATCH and ref_ in seen0:
                runs[ref_] = lrt
                pulled.setdefault(ref_, {"lrt": lrt, "t": now, "ver": None, "claim": None, "tries": 0,
                                         "err": "옛 꼴에서 옮김(안 받음)"})
    todo, newrun = [], {}
    for ref_, title, lrt, sc in krows:
        w = ref_.split("/")[0].lower() in PUB_WATCH
        if w and runs.get(ref_) != lrt:
            newrun[ref_] = (title, lrt)
        p = pulled.get(ref_)
        retry = p is not None and p.get("err") and not p.get("err", "").startswith("옛 꼴") \
            and p.get("tries", 0) < PUB_PULL_TRIES and p.get("lrt") == lrt
        if w:
            need = p is None or p.get("lrt") != lrt or retry
        else:
            need = sc is None and (p is None or retry)
        if need:
            todo.append((0 if w else 1, ref_, title, lrt))
    todo.sort(key=lambda x: x[0])  # 감시 저자 먼저, 그 안은 목록 순서(dateRun 새 것 먼저)
    later = todo[PUB_PULL_MAX:]
    got, hot = 0, 0
    warns = []
    for _, ref_, title, lrt in todo[:PUB_PULL_MAX]:
        prev = pulled.get(ref_) or {}
        info, err = fetch_pull(ref_)
        tries = (prev.get("tries", 0) if prev.get("lrt") == lrt else 0) + 1
        if info is None:
            pulled[ref_] = {"lrt": lrt, "t": now, "ver": prev.get("ver"), "claim": prev.get("claim"),
                            "tries": tries, "err": err, "warned": prev.get("warned")}
            say("WARN", "pub", f"공개 커널 받기 실패 {ref_} ({tries}/{PUB_PULL_TRIES}): {err}")
            continue
        got += 1
        ver = info.get("ver")
        claim = pub_claim(title or info.get("title") or "", pub_first_markdown(info.get("source")))
        ent = {"lrt": lrt, "t": now, "ver": ver, "claim": claim, "tries": 0, "warned": prev.get("warned")}
        if claim is not None and claim >= thr - 1e-9:
            hot += 1
            key = f"v{ver}" if ver else lrt
            if ref_ not in newrun and ent["warned"] != key:
                warns.append(f"첫 셀 주장(참고, 실측이 판정): {ref_.split('/')[0]} · {ref_.split('/', 1)[1]}"
                             f" · 주장 {claim:.3f}≥{thr:.3f} · v{ver if ver else '?'} ({lrt[:16]}) '{title[:40]}'")
            ent["warned"] = key
        pulled[ref_] = ent
    for ref_, (title, lrt) in newrun.items():
        p = pulled.get(ref_) or {}
        if p.get("lrt") == lrt and not p.get("err"):
            c = p.get("claim")
            cs = "주장 없음" if c is None else f"주장 {c:.3f}" + (f"≥{thr:.3f}" if c >= thr - 1e-9 else "")
            vs = f"v{p['ver']}" if p.get("ver") else "v?"
        else:
            cs, vs = "주장 ?(받기 미룸·실패)", "v?"
        cs += "(참고)"
        say("WARN", "pub", f"감시 저자 새 실행: {ref_.split('/')[0]} · {ref_.split('/', 1)[1]} · {cs} · {vs}"
                           f" ({lrt[:16]}) '{title[:40]}'")
        runs[ref_] = lrt
    for x in warns[:PUB_KERNEL_WARN_MAX]:
        say("WARN", "pub", x)
    if len(warns) > PUB_KERNEL_WARN_MAX:
        say("WARN", "pub", f"첫 셀 주장 {len(warns) - PUB_KERNEL_WARN_MAX}개 더")
    if todo:
        say("INFO", "pub", f"공개 커널 받음 {got}/{min(len(todo), PUB_PULL_MAX)} (주장 ≥{thr:.3f} {hot})"
                           f" · 다음 점검으로 미룸 {len(later)}")


def _pub_web_fns(tmpdir, timeout):
    """web_scores.py(v21-H86)의 session·call 정의와 BASE만 꺼내 씀 (파일 위쪽 조회 코드는 안 돌림).
    쿠키 파일은 OUT=tmpdir 안에만 생기고 폴더째 지워짐. curl 하나는 timeout초, 다시 해 보기 쉼은 2초까지."""
    import ast
    import pathlib
    import types
    tree = ast.parse(open(PUB_WEB_SCORES, encoding="utf-8").read(), PUB_WEB_SCORES)
    ns = {"json": json, "re": re, "OUT": pathlib.Path(tmpdir)}
    keep = []
    for n in tree.body:
        if isinstance(n, ast.FunctionDef) and n.name in ("session", "call"):
            keep.append(n)
        elif isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "BASE" for t in n.targets):
            ns["BASE"] = ast.literal_eval(n.value)

    def run(*args, **kw):
        kw.setdefault("timeout", timeout)
        return subprocess.run(*args, **kw)
    ns["subprocess"] = types.SimpleNamespace(run=run, CalledProcessError=subprocess.CalledProcessError)
    ns["time"] = types.SimpleNamespace(sleep=lambda s: time.sleep(min(s, 2)))
    exec(compile(ast.Module(body=keep, type_ignores=[]), PUB_WEB_SCORES, "exec"), ns)
    if not all(k in ns for k in ("session", "call", "BASE")):
        raise RuntimeError("web_scores.py에 session·call·BASE 없음")
    return ns["session"], ns["call"]


def _pub_f(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def pub_viewmodel_scores(vm):
    """GetKernelViewModel 응답 → {"cur": [판, 실측|None, 채점 중?] | None, "best": [판, 실측] | None}.
    cur = 현재 판(kernelRun)에 붙은 제출 점수, best = bestSubmissionScore(커널 최고 판). ListKernelVersions는 판별 점수가 비어 옴."""
    run = vm.get("kernelRun") or {}
    sub = vm.get("submission") or {}
    cur_v = run.get("kernelVersionNumber") or vm.get("currentVersionNumber")
    if sub:
        sc = _pub_f(sub.get("scoreFormatted"))
        same = run.get("id") is None or sub.get("sourceScriptVersionId") == run.get("id")
        cur = [cur_v if same else None, sc, sc is None]
    else:
        cur = [cur_v, None, False]
    bs = vm.get("bestSubmissionScore") or {}
    if bs:
        best = [bs.get("kernelVersionNumber"), _pub_f(bs.get("scoreFormatted"))]
    else:
        bp = _pub_f((vm.get("kernel") or {}).get("bestPublicScore"))
        best = [None, bp] if bp is not None else None
    return {"cur": cur, "best": best}


def pub_web_measure(refs, timeout=PUB_MEASURE_TIMEOUT, budget=PUB_MEASURE_BUDGET_S):
    """ref별 판별 실측 ({ref: pub_viewmodel_scores 결과 | {"err": 이유}}, 전체 실패 이유 또는 "")."""
    import tempfile
    t0 = time.time()
    out = {}
    with tempfile.TemporaryDirectory(prefix="ops_pub_web_") as d:
        try:
            session, call = _pub_web_fns(d, timeout)
            cj, tok = session()
        except subprocess.TimeoutExpired:
            return out, f"웹 세션 {timeout}초 넘김"
        except Exception as e:  # 헬퍼 파일 없음 · curl 실패 · XSRF 없음 등
            return out, f"웹 세션 실패 ({type(e).__name__})"
        for ref in refs:
            if time.time() - t0 > budget:
                out[ref] = {"err": f"시간 예산 {budget}초 넘김(다음 점검)"}
                continue
            u, s = ref.split("/", 1)
            try:
                vm = call(cj, tok, "kernels.LegacyKernelsService/GetKernelViewModel",
                          {"authorUserName": u, "kernelSlug": s})
            except subprocess.TimeoutExpired:
                out[ref] = {"err": f"{timeout}초 넘김"}
                continue
            except Exception as e:
                out[ref] = {"err": type(e).__name__}
                continue
            if not isinstance(vm, dict) or "kernel" not in vm:
                out[ref] = {"err": "응답 JSON 아님" if vm is None else "응답에 kernel 없음"}
                continue
            out[ref] = pub_viewmodel_scores(vm)
    return out, ""


def _pub_utc_ts(s):
    """kernels list lastRunTime('2026-12-14 00:45:34.44', UTC) → epoch. 못 읽으면 None."""
    for fmt, n in (("%Y-%m-%d %H:%M:%S", 19), ("%Y-%m-%d %H:%M", 16)):
        try:
            return dt.datetime.strptime((s or "").strip()[:n], fmt).replace(tzinfo=dt.timezone.utc).timestamp()
        except ValueError:
            continue
    return None


def pub_measure(krows, measured, base, now, fetch):
    """R64″: 감시 저자 커널(최근 PUB_MEASURE_HOURS h 실행, 새 것부터 PUB_MEASURE_MAX개)의 판별 실측 LB.
    실측 ≥ 기준 + PUB_MEASURE_MARGIN이면 (ref, 판)마다 한 번 'WARN pub pub-measured'. 첫 셀 주장은 참고일 뿐, 실측이 판정."""
    mthr = round(base + PUB_MEASURE_MARGIN, 4)
    cand = []
    for ref_, _, lrt, _ in krows:
        t = _pub_utc_ts(lrt)
        if ref_.split("/")[0].lower() in PUB_WATCH and t is not None and now - t <= PUB_MEASURE_HOURS * 3600:
            cand.append((t, ref_))
    refs = [r for _, r in sorted(cand, reverse=True)[:PUB_MEASURE_MAX]]
    if not refs:
        say("OK", "pub", f"pub-measured 대상 없음 (감시 저자 {PUB_MEASURE_HOURS}h 안 실행 0)")
        return
    try:
        res, err = fetch(refs)
    except Exception as e:  # 실측 조회가 죽어도 pub 점검은 계속
        res, err = {}, f"{type(e).__name__}: {e}"
    if err:
        say("WARN", "pub", f"pub-measured 실측 조회 실패: {err} (이번엔 첫 셀 주장만 봄)")
        return
    parts, fails, warns = [], [], []
    for ref_ in refs:
        r = res.get(ref_) or {"err": "결과 없음"}
        who = ref_.split("/")[0]
        if r.get("err"):
            fails.append(f"{who}: {r['err']}")
            continue
        cur, best = r.get("cur"), r.get("best")
        ent = measured.get(ref_) or {}
        warned = set(ent.get("warned") or [])
        for pv in (best, cur):
            if not pv or pv[1] is None:
                continue
            ver, sc = pv[0], pv[1]
            key = f"v{ver}" if ver else f"?{sc:.3f}"
            if sc >= mthr - 1e-9 and key not in warned:
                warns.append(f"pub-measured {ref_} v{ver if ver else '?'} 실측 {sc:.3f} (기준 {base:.3f})"
                             f" → R85′ 순위용 / ≥ +0.002면 R64")
                warned.add(key)
        if cur is None or cur[0] is None:
            cs = "현재 v?"
        elif cur[1] is not None:
            cs = f"현재 v{cur[0]} {cur[1]:.3f}"
        else:
            cs = f"현재 v{cur[0]} " + ("채점 중" if cur[2] else "제출 없음")
        bs = "best 없음" if not best or best[1] is None else f"best v{best[0] if best[0] else '?'} {best[1]:.3f}"
        parts.append(f"{who} {cs} · {bs}")
        measured[ref_] = {"t": now, "cur": cur, "best": best, "warned": sorted(warned)}
    for x in warns:
        say("WARN", "pub", x)
    tail = f" · 실패 {'; '.join(fails)}" if fails else ""
    if parts:
        say("OK", "pub", f"pub-measured {len(parts)}/{len(refs)} (≥{mthr:.3f}면 WARN): " + " | ".join(parts) + tail)
    else:
        say("WARN", "pub", f"pub-measured 실측 조회 실패 {len(fails)}/{len(refs)}{tail} (이번엔 첫 셀 주장만 봄)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", help="오케스트레이터 Run id (메일 점검)")
    ap.add_argument("--s1", help="S1 dispatch id (경로 실수 점검)")
    ap.add_argument("--wsl", action="store_true", help="사용자 PC GPU도 ssh로 확인")
    ap.add_argument("--wsl-host", default="linux@6p-wsl")
    ap.add_argument("--wsl-idle-mb", type=float, default=1000)
    ap.add_argument("--disk-warn", type=float, default=85)
    ap.add_argument("--disk-alarm", type=float, default=93)
    ap.add_argument("--wait-warn-min", type=float, default=60)
    ap.add_argument("--s4-min", type=float, default=20, help="요청 뒤 이 분 수가 지나도 queue.md에 없으면 경보")
    ap.add_argument("--s4-stale-min", type=float, default=45)
    ap.add_argument("--s4-done-min", type=float, default=15, help="chain 로그 CHAIN DONE 뒤 이 분 수가 지나도 running이면 경보")
    ap.add_argument("--s4-mismatch-min", type=float, default=20,
                    help="queue.md running 수와 Colab ntl- 세션 수가 이 분 수 넘게 다르면 경보")
    ap.add_argument("--mail-hours", type=float, default=6)
    ap.add_argument("--unread-min", type=float, default=15)
    ap.add_argument("--mail-limit", type=int, default=400)
    ap.add_argument("--no-pub", action="store_true", help="공개 LB·공개 커널 감시(pub, R64)를 끔")
    a = ap.parse_args()
    checks = [check_disk, check_expq, check_s4, check_extw_wsl, check_mail, check_lb]
    if not a.no_pub:
        checks.append(check_pub)
    for fn in checks:
        try:
            fn(a)
        except Exception as e:  # 점검 하나가 죽어도 나머지는 계속
            say("WARN", fn.__name__[6:], f"점검 실패: {type(e).__name__}: {e}")
    if a.wsl:
        check_wsl(a)
    return 1 if any(level == "ALARM" for level, _, _ in OUT) else 0


if __name__ == "__main__":
    sys.exit(main())
