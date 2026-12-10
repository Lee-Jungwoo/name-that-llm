#!/usr/bin/env python3
"""실험 큐 데몬 (S4의 CPU·Kaggle 몫 대체). 규칙 기반, 표준 라이브러리만 사용합니다.

사용법은 README.md 참고. 하위 명령: submit, daemon, start, stop, status, cancel.
"""
import argparse
import collections
import datetime
import fcntl
import hashlib
import json
import os
import re
import shlex
import shutil
import signal
import subprocess
import sys
import time
import uuid
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEFAULT_REPO = HERE.parent.parent
KINDS = ("cpu", "kaggle_kernel", "kaggle_submit")
SAFETY_GB = 2.0
HEAVY_MEM_GB = 6.0
TOTAL_CORES = 4
# Kaggle 계정의 GPU 커널 동시 실행 한도 (R36, 12-09). 3번째 GPU 커널부터는 대기합니다.
KAGGLE_GPU_SLOTS = 2
# 대회 "Name that LLM"의 하루 제출 한도. `kaggle competitions submission-limits name-that-llm`
# (2026-11-29, 오늘 제출 수 + 오늘 남은 수)로 확인한 값입니다.
DEFAULT_MAX_DAILY_SUBMITS = 5
LOG_SUFFIXES = (".log", ".txt", ".out")
MD_MARK = "expq 자동 생성"
BODY_MAX = 6000
LINE_MAX = 300
RSS_RE = re.compile(r"Maximum resident set size \(kbytes\):\s*(\d+)")
ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.\-]{0,80}$")
DISPATCH_RE = re.compile(r"^[A-Za-z0-9_.\-]+$")
KSTATUS_RE = re.compile(r'has status "([^"]+)"')
# 접근 토큰이 만료된 뒤 kaggle CLI가 갱신하기 전 약 30분 동안 나오는 오류들 (2026-11-29 실제 출력)
AUTH_ERR_RE = re.compile(r"Authentication required|Invalid credentials|status code 401|401 Client Error|"
                         r"Permission 'kernels\.get' was denied")
MAX_DEFER = 12
REMAINING_RE = re.compile(r"Remaining today:\s*(\d+)")
SUBMIT_REF_RE = re.compile(r"Submission ref:\s*\d+", re.I)

WRAP = (
    'ef=$1; root=$2; shift 2; '
    'cd "$root" || { echo 127 >"$ef.tmp"; mv "$ef.tmp" "$ef"; exit 127; }; '
    'if [ -x /usr/bin/time ]; then /usr/bin/time -v "$@"; else "$@"; fi; '
    'rc=$?; echo $rc >"$ef.tmp"; mv "$ef.tmp" "$ef"; exit $rc'
)


def now_ts():
    return time.time()


def fmt_ts(ts):
    if not ts:
        return "-"
    return datetime.datetime.fromtimestamp(ts).astimezone().strftime("%Y-%m-%d %H:%M:%S")


def fmt_dur(sec):
    sec = int(max(0, sec))
    h, r = divmod(sec, 3600)
    m, s = divmod(r, 60)
    if h:
        return f"{h}시간 {m}분 {s}초"
    if m:
        return f"{m}분 {s}초"
    return f"{s}초"


def utc_day(ts):
    return datetime.datetime.fromtimestamp(ts, datetime.timezone.utc).date()


# ---------------------------------------------------------------- 설정

class Config:
    def __init__(self, state_dir=None, repo_root=None, notify_file=None, orca=None,
                 kaggle=None, queue_md=None, meminfo=None, interval=30.0,
                 kaggle_poll=300.0, notify_backoff=30.0, notify_max_attempts=10,
                 max_daily_submits=None, orca_from=None, notify_to=None):
        e = os.environ
        self.repo_root = Path(repo_root or e.get("EXPQ_REPO_ROOT") or DEFAULT_REPO).resolve()
        default_state = self.repo_root / "out/orchestration/queue"
        sd = state_dir or e.get("EXPQ_STATE_DIR")
        self.state_dir = Path(sd).resolve() if sd else default_state
        qm = queue_md or e.get("EXPQ_QUEUE_MD")
        if qm:
            self.queue_md = self.path(qm)
        elif sd:
            self.queue_md = self.state_dir / "queue.md"
        else:
            # queue.md는 S4(Colab 담당)가 손으로 고치는 파일이라 건드리지 않습니다.
            self.queue_md = self.repo_root / "out/orchestration/cpu_queue.md"
        nf = notify_file or e.get("EXPQ_NOTIFY_FILE")
        self.notify_file = Path(nf) if nf else None
        self.orca = orca or e.get("EXPQ_ORCA") or "/home/ubuntu/.orca/cli/bin/orca"
        # 데몬은 Orca 터미널이 아니므로 보내는 쪽 터미널 핸들(--from)이 있어야 send가 됩니다.
        self.orca_from = orca_from or e.get("EXPQ_ORCA_FROM") or e.get("ORCA_TERMINAL_HANDLE") or None
        # 시험용: 모든 알림의 --to를 이 주소로 바꿉니다 (예: run:<id>).
        self.notify_to = notify_to or e.get("EXPQ_NOTIFY_TO") or None
        self.kaggle = kaggle or e.get("EXPQ_KAGGLE") or str(self.repo_root / ".venv/bin/kaggle")
        self.meminfo = Path(meminfo or e.get("EXPQ_MEMINFO") or "/proc/meminfo")
        self.interval = float(e.get("EXPQ_INTERVAL", interval))
        self.kaggle_poll = float(e.get("EXPQ_KAGGLE_POLL_S", kaggle_poll))
        self.notify_backoff = float(e.get("EXPQ_NOTIFY_BACKOFF_S", notify_backoff))
        self.notify_max_attempts = int(notify_max_attempts)
        mds = max_daily_submits if max_daily_submits is not None else e.get("EXPQ_MAX_DAILY_SUBMITS")
        self.max_daily_submits = int(mds) if mds is not None else DEFAULT_MAX_DAILY_SUBMITS

    @property
    def requests(self):
        return self.state_dir / "requests"

    @property
    def jobs_dir(self):
        return self.state_dir / "jobs"

    @property
    def cancel_dir(self):
        return self.state_dir / "cancel"

    @property
    def state_file(self):
        return self.state_dir / "state.json"

    @property
    def pid_file(self):
        return self.state_dir / "daemon.pid"

    @property
    def log_file(self):
        return self.state_dir / "daemon.log"

    def ensure_dirs(self):
        for p in (self.requests, self.requests / "accepted", self.requests / "rejected",
                  self.jobs_dir, self.cancel_dir):
            p.mkdir(parents=True, exist_ok=True)

    def path(self, p):
        p = Path(p)
        return p if p.is_absolute() else self.repo_root / p


def atomic_write(path, text):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.{os.getpid()}.{uuid.uuid4().hex[:6]}.tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def exclusive_write(path, text):
    """path가 없을 때만 원자적으로 만듭니다. 이미 있으면 FileExistsError."""
    path = Path(path)
    tmp = path.parent / f".{path.name}.{os.getpid()}.{uuid.uuid4().hex[:6]}.tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    try:
        os.link(tmp, path)
    finally:
        os.unlink(tmp)


# ---------------------------------------------------------------- 검증

def _num(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def dir_nonempty(p):
    try:
        return p.exists() and (not p.is_dir() or any(p.iterdir()))
    except OSError:
        return True


def validate(req, cfg):
    """(errors, normalized) 반환. errors가 비어야 통과."""
    errs = []
    if not isinstance(req, dict):
        return ["요청은 JSON 객체여야 합니다"], None
    r = dict(req)

    def need_str(k):
        v = r.get(k)
        if not isinstance(v, str) or not v.strip():
            errs.append(f"{k}: 필수 문자열입니다")
            return None
        return v.strip()

    r["title"] = need_str("title") or ""
    r["requester_name"] = need_str("requester_name") or ""
    d = need_str("requester_dispatch")
    if d:
        if d.startswith("dispatch:"):
            d = d[len("dispatch:"):]
        if not DISPATCH_RE.match(d):
            errs.append("requester_dispatch: 형식이 올바르지 않습니다 (예: ctx_abc123)")
        r["requester_dispatch"] = d
    run = r.get("requester_run")
    if run is not None and (not isinstance(run, str) or not run.strip()):
        errs.append("requester_run: 문자열이어야 합니다")
    kind = r.get("kind")
    if kind not in KINDS:
        errs.append(f"kind: {' | '.join(KINDS)} 중 하나여야 합니다")
        return errs, None
    jid = r.get("job_id")
    if jid is not None and (not isinstance(jid, str) or not ID_RE.match(jid)):
        errs.append("job_id: 형식이 올바르지 않습니다 (영문·숫자·_.- 만, 81자 이하)")
    if r.get("timeout_h") is not None:
        if not _num(r["timeout_h"]) or r["timeout_h"] <= 0:
            errs.append("timeout_h: 0보다 큰 숫자여야 합니다")
    for k in ("done_marker", "fail_marker"):
        if r.get(k) is not None and not isinstance(r[k], str):
            errs.append(f"{k}: 문자열이어야 합니다")
    outs = r.get("outputs", [])
    if not isinstance(outs, list) or not all(isinstance(x, str) and x for x in outs):
        errs.append("outputs: 경로 문자열의 목록이어야 합니다")
    r["outputs"] = outs if isinstance(outs, list) else []
    log = r.get("log")
    if log is not None:
        if not isinstance(log, str) or not log.strip():
            errs.append("log: 문자열이어야 합니다")
        elif not log.strip().endswith(LOG_SUFFIXES):
            errs.append(f"log: 확장자가 {', '.join(LOG_SUFFIXES)} 중 하나여야 합니다 (다른 파일에 덧붙이지 않도록)")
        elif cfg.path(log.strip()).is_dir():
            errs.append("log: 폴더가 아니라 파일 경로여야 합니다")

    if kind == "cpu":
        cmd = r.get("cmd")
        ok = (isinstance(cmd, str) and cmd.strip()) or (
            isinstance(cmd, list) and cmd and all(isinstance(x, str) for x in cmd))
        if not ok:
            errs.append("cmd: 문자열 또는 인자 목록이 필요합니다")
        if log is None:
            errs.append("log: 필수 문자열입니다")
        m, c = r.get("est_mem_gb"), r.get("est_cores")
        if not _num(m) or m < 0:
            errs.append("est_mem_gb: 0 이상의 숫자가 필요합니다")
        if not isinstance(c, int) or isinstance(c, bool) or c < 1:
            errs.append("est_cores: 1 이상의 정수가 필요합니다")
    elif kind == "kaggle_kernel":
        for k in ("kernel_dir", "download_dir"):
            if not isinstance(r.get(k), str) or not r.get(k, "").strip():
                errs.append(f"{k}: 필수 문자열입니다")
        if isinstance(r.get("kernel_dir"), str) and r["kernel_dir"].strip():
            meta, e = load_kernel_meta(cfg, r["kernel_dir"])
            if e:
                errs.append(e)
        if isinstance(r.get("download_dir"), str) and r["download_dir"].strip():
            if dir_nonempty(cfg.path(r["download_dir"])):
                errs.append("download_dir: 없거나 빈 폴더여야 합니다 (kaggle kernels output이 같은 이름 파일을 덮어씁니다)")
    elif kind == "kaggle_submit":
        if r.get("s1_decision") is not True:
            errs.append("s1_decision: kaggle_submit은 S1 결정(s1_decision: true)이 있어야 합니다")
        kn = r.get("kernel")
        if isinstance(kn, str) and "/" in kn and kn.split("/")[0].lower() not in ALLOW["own_accounts"]:
            errs.append(f"kernel: {kn}는 우리 계정 커널이 아닙니다(남의 노트북 출력 제출 불허, 사용자 결정 12-04)")
        for k in ("competition", "kernel", "file", "message"):
            if not isinstance(r.get(k), str) or not r.get(k, "").strip():
                errs.append(f"{k}: 필수 문자열입니다")
        v = r.get("kernel_version")
        if not isinstance(v, int) or isinstance(v, bool) or v < 1:
            errs.append("kernel_version: 1 이상의 정수가 필요합니다")
    return errs, (r if not errs else None)


def load_kernel_meta(cfg, kernel_dir):
    p = cfg.path(kernel_dir) / "kernel-metadata.json"
    if not p.is_file():
        return None, f"kernel_dir: {p} 가 없습니다 (kernel-metadata.json 필요)"
    try:
        meta = json.loads(p.read_text(encoding="utf-8"))
    except Exception as e:  # noqa
        return None, f"kernel-metadata.json을 읽을 수 없습니다: {e}"
    if meta.get("is_private") is not True:
        return None, 'kernel-metadata.json의 "is_private": true 가 아닙니다 (비공개 커널만 허용)'
    if not isinstance(meta.get("id"), str) or "/" not in meta["id"]:
        return None, 'kernel-metadata.json의 "id"가 없거나 owner/slug 형식이 아닙니다'
    bad = check_sources(meta)
    if bad:
        return None, ("kernel-metadata.json 출처가 허용 목록 밖입니다(공개 가중치 불허, 사용자 결정 12-04; "
                      "tools/exp_queue/source_allowlist.json): " + ", ".join(bad))
    foreign = check_sources(meta, ignore_open=True)
    if foreign:
        print(f"[expq] 남의 출처 {len(foreign)}개를 해제 시각({open_sources_from()}) 뒤라 허용 (사용자 결정 12-08): "
              + ", ".join(foreign[:8]) + (" …" if len(foreign) > 8 else ""), file=sys.stderr, flush=True)
    return meta, None


ALLOW_FILE = Path(__file__).resolve().parent / "source_allowlist.json"


def load_allowlist():
    try:
        a = json.loads(ALLOW_FILE.read_text(encoding="utf-8"))
    except Exception:  # noqa  목록을 못 읽으면 남의 출처는 모두 거절
        a = {}
    return {k: [str(x).lower().strip("/") for x in a.get(k, [])]
            for k in ("own_accounts", "competitions", "public_data_datasets", "base_models")}


ALLOW = load_allowlist()


def open_sources_from():
    """source_allowlist.json의 open_sources_from(ISO 8601, 시간대 포함) 시각. 없거나 읽을 수 없으면 None.
    호출마다 파일을 다시 읽으므로 도는 데몬도 재시작 없이 반영된다(사용자 결정 12-08: 2026-12-10 00:00 KST 해제)."""
    try:
        v = json.loads(ALLOW_FILE.read_text(encoding="utf-8")).get("open_sources_from")
        t = datetime.datetime.fromisoformat(str(v)) if v else None
        return t if t is not None and t.tzinfo is not None else None
    except Exception:  # noqa  못 읽으면 닫힌 쪽(지금 규칙)
        return None


def sources_open(now=None):
    t = open_sources_from()
    now = now or datetime.datetime.now(datetime.timezone.utc)
    return t is not None and now >= t


def check_sources(meta, ignore_open=False):
    """dataset·kernel은 커널과 같은 계정 또는 공개 데이터 목록, model은 베이스 모델 목록(버전 무시), competition은 목록만.
    open_sources_from 시각 뒤에는 dataset·kernel·model 출처를 모두 통과시킨다(ignore_open=True면 해제와 상관없이 목록 밖 출처를 돌려줌)."""
    own = {meta["id"].split("/")[0].lower()} | set(ALLOW["own_accounts"])
    opened = (not ignore_open) and sources_open()
    bad = []
    for k in ("dataset_sources", "kernel_sources", "model_sources", "competition_sources"):
        v = meta.get(k) or []
        if not isinstance(v, list):
            bad.append(f"{k}: 목록이 아님")
            continue
        for src in v:
            s = str(src).strip().strip("/").lower()
            if not s:
                continue
            if k == "competition_sources":
                ok = s in ALLOW["competitions"]
            elif k == "model_sources":
                ok = any(s == m or s.startswith(m + "/") for m in ALLOW["base_models"])
            else:
                ok = s.split("/")[0] in own or (k == "dataset_sources" and s in ALLOW["public_data_datasets"])
            if not ok and opened and k != "competition_sources":
                ok = True
            if not ok:
                bad.append(f"{k} {src}")
    return bad


# ---------------------------------------------------------------- 프로세스 유틸

def _stat_rest(pid):
    s = Path(f"/proc/{pid}/stat").read_text()
    return s[s.rindex(")") + 2:].split()


def proc_start(pid):
    """살아 있는(좀비 아닌) 프로세스의 starttime, 없으면 None."""
    try:
        rest = _stat_rest(pid)
        if rest[0] == "Z":
            return None
        return int(rest[19])
    except Exception:
        return None


def proc_cmdline(pid):
    try:
        return Path(f"/proc/{pid}/cmdline").read_bytes().replace(b"\0", b" ").decode(errors="replace")
    except Exception:
        return ""


def group_rss_gb():
    """{프로세스 그룹 id: 그 그룹의 RSS 합(GB)}."""
    page = os.sysconf("SC_PAGE_SIZE")
    out = collections.defaultdict(float)
    for d in os.listdir("/proc"):
        if not d.isdigit():
            continue
        try:
            rest = _stat_rest(d)
            out[int(rest[2])] += int(rest[21]) * page / 1024 ** 3
        except Exception:
            continue
    return out


def read_mem_available_gb(cfg):
    try:
        for line in Path(cfg.meminfo).read_text().splitlines():
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) / 1024 / 1024
    except Exception:
        pass
    return None


def file_size(p):
    try:
        return Path(p).stat().st_size
    except OSError:
        return 0


# ---------------------------------------------------------------- 완료 판정

def scan_logs(logs, done_marker, fail_marker, offsets=None):
    """logs의 각 파일을 offsets[i] 바이트부터 읽습니다 (이번 실행이 덧붙인 부분만)."""
    info = {"fail_line": None, "done_line": None, "traceback": False,
            "max_rss_kb": None, "tail": []}
    tail = collections.deque(maxlen=30)
    offsets = offsets or []
    for i, lp in enumerate(logs):
        off = offsets[i] if i < len(offsets) else 0
        try:
            f = open(lp, "rb")
        except Exception:
            continue
        with f:
            try:
                if off and os.fstat(f.fileno()).st_size >= off:
                    f.seek(off)
            except OSError:
                pass
            for raw in f:
                line = raw.decode("utf-8", errors="replace").rstrip("\n")
                if i == 0:
                    tail.append(line[-LINE_MAX:])
                m = RSS_RE.search(line)
                if m:
                    info["max_rss_kb"] = int(m.group(1))
                if line.startswith("\tCommand being timed:"):
                    continue
                if "Traceback (most recent call last)" in line:
                    info["traceback"] = True
                if fail_marker and fail_marker in line and info["fail_line"] is None:
                    info["fail_line"] = line.strip()
                if done_marker and done_marker in line:
                    info["done_line"] = line.strip()
    info["tail"] = list(tail)
    return info


def newest_mtime(p):
    p = Path(p)
    try:
        m = p.stat().st_mtime
    except OSError:
        return None
    if p.is_dir():
        for root, _, files in os.walk(p):
            for fn in files:
                try:
                    m = max(m, os.stat(os.path.join(root, fn)).st_mtime)
                except OSError:
                    pass
    return m


def judge(cfg, job, exit_code, logs, extra_reasons=(), offsets=None, check_mtime=True):
    info = scan_logs(logs, job.get("done_marker"), job.get("fail_marker"), offsets)
    reasons = list(extra_reasons)
    if exit_code is None:
        reasons.append("종료 코드를 알 수 없습니다 (프로세스가 비정상 종료됐거나 종료 파일이 없습니다)")
    elif exit_code != 0:
        reasons.append(f"종료 코드 {exit_code}")
    if info["fail_line"]:
        reasons.append(f"실패 문자열 발견: {info['fail_line'][:200]}")
    if info["traceback"]:
        reasons.append("로그에 Traceback (most recent call last)")
    if job.get("done_marker") and not info["done_line"]:
        reasons.append(f"완료 문자열 없음: {job['done_marker']!r}")
    start = job.get("started_at") or 0
    for o in job.get("outputs", []):
        m = newest_mtime(cfg.path(o))
        if m is None:
            reasons.append(f"산출물 없음: {o}")
        elif check_mtime and m < start:
            reasons.append(f"산출물이 실행 전 파일입니다 (mtime이 시작보다 이전): {o}")
    info["ok"] = not reasons
    info["reason"] = "; ".join(reasons)
    return info


class StateError(Exception):
    pass


# ---------------------------------------------------------------- 큐

class Queue:
    def __init__(self, cfg, log=None, strict=False):
        self.cfg = cfg
        self.log = log or (lambda msg: print(msg, file=sys.stderr))
        self.children = {}
        self.state = {"version": 1, "jobs": {}, "order": [], "outbox": [], "submits": [],
                      "dropped": [], "last_notify_error": ""}
        self.dirty = True
        self.load(strict)

    # ---- 상태
    def load(self, strict=False):
        try:
            data = json.loads(self.cfg.state_file.read_text(encoding="utf-8"))
            if not isinstance(data, dict) or not isinstance(data.get("jobs", {}), dict) \
                    or not isinstance(data.get("order", []), list):
                raise ValueError("구조가 올바르지 않습니다")
            self.state.update(data)
        except FileNotFoundError:
            pass
        except Exception as e:  # noqa
            msg = f"state.json을 읽지 못했습니다({e})"
            if strict:
                # 실행 중인 작업을 모르는 채로 새로 시작하면 무거운 작업이 겹칠 수 있어 멈춥니다.
                raise StateError(msg + ". 파일을 확인하고 고치거나 옮긴 뒤 다시 시작하세요")
            self.log(msg)

    def save(self):
        atomic_write(self.cfg.state_file, json.dumps(self.state, ensure_ascii=False, indent=1))

    @property
    def jobs(self):
        return self.state["jobs"]

    def ordered(self):
        return [self.jobs[i] for i in self.state["order"] if i in self.jobs]

    # ---- 알림
    def notify(self, job, state_word, body):
        self.notify_raw(job["requester_dispatch"], f"{job['title']} {state_word}", body,
                        run=job.get("requester_run"), job_id=job["job_id"])

    def notify_raw(self, dispatch, subject, body, run=None, job_id=None):
        if len(body) > BODY_MAX:
            body = body[:BODY_MAX // 3] + "\n...(줄임)...\n" + body[-(BODY_MAX * 2 // 3):]
        self.state["outbox"].append({"to": dispatch, "run": run, "subject": subject,
                                     "body": body, "attempts": 0, "next_try": 0, "job_id": job_id})
        self.dirty = True

    def target(self, n):
        return self.cfg.notify_to or f"dispatch:{n['to']}"

    def send_one(self, n):
        cfg = self.cfg
        if cfg.notify_file:
            rec = {"ts": fmt_ts(now_ts()), "to": self.target(n), "run": n.get("run"),
                   "from": cfg.orca_from, "type": "status", "subject": n["subject"],
                   "body": n["body"], "job_id": n.get("job_id")}
            with open(cfg.notify_file, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            return True, ""
        bdir = cfg.state_dir / "outbox"
        bdir.mkdir(parents=True, exist_ok=True)
        bf = bdir / f"{uuid.uuid4().hex}.txt"
        bf.write_text(n["body"], encoding="utf-8")
        cmd = [cfg.orca, "orchestration", "send", "--to", self.target(n),
               "--type", "status", "--subject", n["subject"], "--body-file", str(bf)]
        if cfg.orca_from:
            cmd += ["--from", cfg.orca_from]
        if n.get("run") and not cfg.notify_to:
            cmd += ["--run", n["run"]]
        try:
            p = subprocess.run(cmd, capture_output=True, text=True, timeout=120,
                               stdin=subprocess.DEVNULL)
            if p.returncode == 0:
                return True, (p.stdout or "").strip()[-200:]
            return False, ((p.stderr or "") + (p.stdout or "")).strip()[-300:]
        except Exception as e:  # noqa
            return False, str(e)
        finally:
            try:
                bf.unlink()
            except OSError:
                pass

    def flush_outbox(self):
        keep = []
        blocked = set()  # 같은 수신자에게 앞선 알림이 남아 있으면 순서를 지키려고 뒤 알림도 미룹니다
        for n in self.state["outbox"]:
            if n["to"] in blocked or n["next_try"] > now_ts():
                keep.append(n)
                blocked.add(n["to"])
                continue
            try:
                ok, err = self.send_one(n)
            except Exception as e:  # noqa
                ok, err = False, str(e)
            n["attempts"] += 1
            self.dirty = True
            if ok:
                self.log(f"알림 전송: {n['subject']} -> {self.target(n)} {err}")
                continue
            if "consumer_fenced" in (err or ""):
                # 수신자(워커)를 S1이 이미 놓음: 다시 보내도 받을 사람이 없으니 바로 버립니다.
                # last_notify_error는 건드리지 않고(ops_check 거짓 WARN 방지), 같은 수신자의 뒤 알림도 막지 않습니다.
                self.log(f"알림 버림(수신자 놓임, consumer_fenced): {n['subject']} -> {self.target(n)}")
                self.state["dropped"] = (self.state.get("dropped", []) + [
                    {"ts": fmt_ts(now_ts()), "to": n["to"], "subject": n["subject"], "job_id": n.get("job_id"),
                     "reason": "consumer_fenced"}])[-50:]
                continue
            self.state["last_notify_error"] = f"{fmt_ts(now_ts())} {err[:200]}"
            self.log(f"알림 실패({n['attempts']}회): {n['subject']} -> {self.target(n)}: {err}")
            if n["attempts"] >= self.cfg.notify_max_attempts:
                self.log("알림을 포기합니다 (재시도 횟수 초과)")
                self.state["dropped"] = (self.state.get("dropped", []) + [
                    {"ts": fmt_ts(now_ts()), "to": n["to"], "subject": n["subject"], "job_id": n.get("job_id")}])[-50:]
            else:
                n["next_try"] = now_ts() + min(1800.0, self.cfg.notify_backoff * (2 ** (n["attempts"] - 1)))
                keep.append(n)
                blocked.add(n["to"])
        self.state["outbox"] = keep

    # ---- 요청 받기
    def intake(self):
        cfg = self.cfg
        files = []
        for p in cfg.requests.glob("*.json"):
            if p.name.startswith("."):
                continue
            try:
                files.append((p.stat().st_mtime, p.name, p))
            except OSError:
                continue
        for _, _, p in sorted(files):
            try:
                self.intake_one(p)
            except Exception as e:  # noqa
                self.log(f"요청 처리 중 예외 {p.name}: {e!r}")

    def _move(self, p, sub):
        dest = self.cfg.requests / sub / p.name
        if dest.exists():
            dest = dest.with_name(f"{dest.stem}.{int(now_ts())}.{uuid.uuid4().hex[:4]}{dest.suffix}")
        os.replace(p, dest)
        return dest

    def reject(self, p, errs, req=None):
        dest = self._move(p, "rejected")
        atomic_write(dest.with_suffix(".reason.txt"), "\n".join(errs) + "\n")
        self.log(f"요청 거부 {p.name}: {errs}")
        d = req.get("requester_dispatch") if isinstance(req, dict) else None
        if isinstance(d, str):
            d = d.strip().replace("dispatch:", "", 1)
        if isinstance(d, str) and DISPATCH_RE.match(d):
            title = req.get("title") if isinstance(req.get("title"), str) and req.get("title") else p.name
            body = ("요청 파일이 규칙에 맞지 않아 접수하지 않았습니다.\n파일: "
                    f"{dest}\n\n" + "\n".join(f"- {e}" for e in errs) +
                    "\n\n고친 뒤 `expq.py submit`으로 다시 보내 주세요.")
            self.notify_raw(d, f"{title} 거부(rejected)", body,
                            run=req.get("requester_run") if isinstance(req.get("requester_run"), str) else None)
        self.dirty = True

    def intake_one(self, p):
        raw = p.read_bytes()
        digest = hashlib.sha1(raw).hexdigest()
        for j in self.jobs.values():
            # 저장 직후 이동 전에 죽은 경우만 (같은 이름이라도 내용이 다르면 새 요청)
            if j.get("request_file") == p.name and j.get("request_sha1") == digest:
                self._move(p, "accepted")
                return
        try:
            req = json.loads(raw.decode("utf-8"))
        except Exception as e:  # noqa
            self.reject(p, [f"JSON을 읽을 수 없습니다: {e}"])
            return
        errs, norm = validate(req, self.cfg)
        if errs:
            self.reject(p, errs, req)
            return
        jid = norm.get("job_id")
        if not jid or jid in self.jobs:
            base = jid or "h-" + re.sub(r"[^A-Za-z0-9_.\-]", "_", p.stem)[:40]
            jid = base
            n = 1
            while jid in self.jobs:
                n += 1
                jid = f"{base}-{n}"
        job = dict(norm)
        job.update({"job_id": jid, "status": "queued", "request_file": p.name, "request_sha1": digest,
                    "requested_at": now_ts(), "wait_reason": "", "pid": None})
        if job["kind"] == "kaggle_kernel":
            meta, _ = load_kernel_meta(self.cfg, job["kernel_dir"])
            job["kernel"] = meta["id"]
            job["gpu"] = bool(job.get("gpu", meta.get("enable_gpu", False)))
        if job["kind"] != "cpu":
            job.setdefault("log", str(self.cfg.jobs_dir / f"{jid}.log"))
        job["log"] = job["log"].strip()
        job["est_mem_gb"] = float(job.get("est_mem_gb") or 0)
        job["est_cores"] = int(job.get("est_cores") or 1)
        self.state["jobs"][jid] = job
        self.state["order"].append(jid)
        self.save()
        self._move(p, "accepted")
        self.log(f"접수 {jid} ({job['kind']}): {job['title']}")
        pos = sum(1 for j in self.jobs.values() if j["status"] == "queued") - 1
        self.notify(job, "queued", (
            f"요청을 접수했습니다. 작업 id: {jid}\n종류: {job['kind']}\n"
            f"앞에 대기 중인 작업: {pos}개\n로그 경로: {job['log']}\n"
            f"큐 표: {self.cfg.queue_md}\n시작하면 running 알림을 한 번 더 보냅니다."))
        self.dirty = True

    # ---- 취소
    def process_cancels(self):
        for p in sorted(self.cfg.cancel_dir.glob("*")):
            jid = p.name
            job = self.jobs.get(jid)
            try:
                p.unlink()
            except OSError:
                pass
            if not job or job["status"] not in ("queued", "running"):
                self.log(f"취소 무시: {jid} (없거나 이미 끝남)")
                continue
            self.log(f"취소: {jid}")
            if job["status"] == "queued":
                self.finish_simple(job, "cancelled", "사용자 취소 (시작 전)")
            elif job["kind"] == "cpu":
                self.kill_own(job, "cancelled")
                self.finalize_cpu(job)
            else:
                self.finish_simple(job, "cancelled", "사용자 취소 (Kaggle 쪽 커널은 웹에서 직접 중단해야 합니다)")

    def finish_simple(self, job, status, reason):
        job["status"] = status
        job["ended_at"] = now_ts()
        job["reason"] = reason
        self.dirty = True
        self.notify(job, status, f"{reason}\n작업 id: {job['job_id']}")

    # ---- CPU 실행
    def is_alive(self, job):
        pid = job.get("pid")
        if not pid:
            return False
        ch = self.children.get(pid)
        if ch is not None:
            ch.poll()
        st = proc_start(pid)
        return st is not None and st == job.get("pid_start") and job["exitfile"] in proc_cmdline(pid)

    def launch_cpu(self, job):
        cfg = self.cfg
        cmd = job["cmd"]
        # 로그인 셸(-l)은 부하가 높을 때 수십 초 걸려 쓰지 않습니다. 작업은 .venv/bin/python을 직접 부릅니다.
        argv = ["bash", "-c", cmd] if isinstance(cmd, str) else list(cmd)
        exitfile = str(cfg.jobs_dir / f"{job['job_id']}.exit")
        try:
            os.unlink(exitfile)  # 우리 jobs/ 폴더 안의 우리 파일
        except OSError:
            pass
        log = cfg.path(job["log"])
        log.parent.mkdir(parents=True, exist_ok=True)
        full = ["bash", "-c", WRAP, "expq-wrap", exitfile, str(cfg.repo_root)] + argv
        if shutil.which("nohup"):
            full = ["nohup"] + full
        job["started_at"] = now_ts()
        # 기존 로그를 지우지 않도록 덧붙이고, 판정은 이번 실행이 쓴 부분(log_offset 뒤)만 봅니다.
        with open(log, "ab") as lf:
            job["log_offset"] = lf.tell()
            lf.write(f"===== expq {job['job_id']} 시작 {fmt_ts(job['started_at'])} =====\n".encode())
            lf.flush()
            proc = subprocess.Popen(full, stdin=subprocess.DEVNULL, stdout=lf, stderr=subprocess.STDOUT,
                                    start_new_session=True, cwd=str(cfg.repo_root))
        self.children[proc.pid] = proc
        job.update({"pid": proc.pid, "exitfile": exitfile, "status": "running", "wait_reason": ""})
        st = None
        for _ in range(20):
            st = proc_start(proc.pid)
            if st is not None:
                break
            if proc.poll() is not None:
                break
            time.sleep(0.01)
        job["pid_start"] = st if st is not None else -1  # 아주 빨리 끝난 경우
        self.save()  # 다음 순회 전에 데몬이 죽어도 같은 작업을 두 번 띄우지 않도록 바로 저장
        self.log(f"시작 {job['job_id']} pid={proc.pid}")
        self.dirty = True
        self.notify(job, "running", (
            f"실행을 시작했습니다. 작업 id: {job['job_id']}\nPID: {proc.pid}\n"
            f"시작 시각: {fmt_ts(job['started_at'])}\n로그 경로: {job['log']}"))

    def kill_own(self, job, reason):
        """우리가 띄운 작업의 프로세스 그룹만 종료. 신원이 확인될 때만."""
        pid = job.get("pid")
        job["kill_reason"] = reason
        if not pid or not self.is_alive(job):
            return
        try:
            if os.getpgid(pid) != pid:
                self.log(f"{job['job_id']}: pgid 불일치, 종료하지 않습니다")
                return
            os.killpg(pid, signal.SIGTERM)
        except ProcessLookupError:
            return
        for _ in range(50):
            if not self.is_alive(job):
                return
            time.sleep(0.1)
        try:
            if self.is_alive(job):
                os.killpg(pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        for _ in range(20):
            if not self.is_alive(job):
                return
            time.sleep(0.1)

    def finalize_cpu(self, job):
        ef = Path(job["exitfile"])
        code, ended = None, now_ts()
        try:
            code = int(ef.read_text().strip())
            ended = ef.stat().st_mtime
        except Exception:
            pass
        job["ended_at"] = ended
        job["exit_code"] = code
        extra = []
        kr = job.get("kill_reason")
        if kr == "timeout":
            extra.append(f"timeout_h={job.get('timeout_h')} 초과로 종료했습니다")
        elif kr == "cancelled":
            extra.append("사용자 취소")
        elif job.get("lost"):
            extra.append(job["lost"])
        info = judge(self.cfg, job, code, [self.cfg.path(job["log"])], extra, [job.get("log_offset", 0)])
        self.apply_result(job, info)

    def apply_result(self, job, info):
        job["max_rss_kb"] = info["max_rss_kb"]
        job["done_line"] = info["done_line"]
        elapsed = (job["ended_at"] - (job.get("started_at") or job["ended_at"]))
        rss = (f"{info['max_rss_kb'] / 1024 / 1024:.2f} GB" if info["max_rss_kb"] else "알 수 없음")
        if info["ok"]:
            job["status"] = "done"
            job["reason"] = ""
            outs = "\n".join(f"- {o}" for o in job.get("outputs", [])) or "- (지정 없음)"
            body = (f"끝났습니다 (done). 작업 id: {job['job_id']}\n산출물:\n{outs}\n"
                    f"로그 경로: {job.get('log')}\n걸린 시간: {fmt_dur(elapsed)}\n"
                    f"최대 메모리(RSS): {rss}\n완료 판정 줄: {info['done_line'] or '(완료 문자열 미지정)'}")
            self.notify(job, "done", body)
        else:
            job["status"] = "failed" if job.get("kill_reason") != "cancelled" else "cancelled"
            job["reason"] = info["reason"]
            body = (f"실패했습니다. 작업 id: {job['job_id']}\n사유: {info['reason']}\n"
                    f"로그 경로: {job.get('log')}\n걸린 시간: {fmt_dur(elapsed)}\n"
                    f"최대 메모리(RSS): {rss}\n\n로그 끝 30줄:\n" + "\n".join(info["tail"]))
            self.notify(job, job["status"], body)
        self.log(f"종료 {job['job_id']}: {job['status']} {job['reason']}")
        self.dirty = True

    def update_cpu(self, job):
        if self.is_alive(job):
            th = job.get("timeout_h")
            if th and now_ts() - job["started_at"] > th * 3600 and not job.get("kill_reason"):
                self.log(f"timeout: {job['job_id']}")
                self.kill_own(job, "timeout")
                self.finalize_cpu(job)
            return
        if not Path(job["exitfile"]).exists():
            if job.get("pid") and proc_start(job["pid"]) is not None:
                job["lost"] = f"PID {job['pid']}가 다른 프로세스에 재사용됐습니다 (건드리지 않음)"
            else:
                job["lost"] = "프로세스가 사라졌고 종료 파일이 없습니다"
        self.finalize_cpu(job)

    # ---- Kaggle
    def run_kaggle(self, args, timeout=900):
        cmd = shlex.split(self.cfg.kaggle) + args
        try:
            p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout,
                               cwd=str(self.cfg.repo_root), stdin=subprocess.DEVNULL)
            return p.returncode, (p.stdout or "") + (p.stderr or "")
        except Exception as e:  # noqa
            return 127, f"kaggle 실행 실패: {e}"

    @staticmethod
    def is_auth_error(out):
        return bool(AUTH_ERR_RE.search(out or ""))

    def defer(self, job, why):
        """일시적인 Kaggle 오류(인증 토큰 갱신 등): 다시 queued로 두고 나중에 재시도. 횟수를 넘으면 False."""
        if job.get("defer_count", 0) >= MAX_DEFER:
            return False
        job["status"] = "queued"
        job["retry_at"] = now_ts() + self.cfg.kaggle_poll
        job["wait_reason"] = why
        job["defer_count"] = job.get("defer_count", 0) + 1
        self.log(f"{job['job_id']} 보류: {why}")
        self.dirty = True
        self.save()
        return True

    def append_log(self, job, text):
        lp = self.cfg.path(job["log"])
        lp.parent.mkdir(parents=True, exist_ok=True)
        with open(lp, "a", encoding="utf-8") as f:
            f.write(text if text.endswith("\n") else text + "\n")

    def start_kernel(self, job):
        meta, err = load_kernel_meta(self.cfg, job["kernel_dir"])
        dl = self.cfg.path(job["download_dir"])
        if not err and dir_nonempty(dl):
            err = f"download_dir {job['download_dir']}가 비어 있지 않습니다 (덮어쓰지 않으려고 멈춥니다)"
        job["started_at"] = now_ts()
        job["log_offset"] = file_size(self.cfg.path(job["log"]))
        if err:
            job["ended_at"] = now_ts()
            self.apply_result(job, {"ok": False, "reason": err, "max_rss_kb": None, "done_line": None, "tail": []})
            return
        job.update({"status": "running", "kernel": meta["id"], "next_poll": now_ts() + self.cfg.kaggle_poll,
                    "poll_errors": 0, "wait_reason": "", "pushed": False})
        self.save()
        rc, out = self.run_kaggle(["kernels", "push", "-p", str(self.cfg.path(job["kernel_dir"]))])
        self.append_log(job, f"$ kaggle kernels push -p {job['kernel_dir']}\n{out}")
        if rc != 0 and self.is_auth_error(out) and \
                self.defer(job, "Kaggle 인증 실패로 push를 미룹니다 (토큰 갱신 대기, 자동 재시도)"):
            return
        if rc != 0:
            job["ended_at"] = now_ts()
            self.apply_result(job, {"ok": False, "reason": f"kaggle kernels push 실패 (종료 코드 {rc})",
                                    "max_rss_kb": None, "done_line": None, "tail": out.splitlines()[-30:]})
            return
        job["pushed"] = True
        m = re.search(r"[Vv]ersion\s+(\d+)", out)
        job["kernel_version"] = int(m.group(1)) if m else None
        self.log(f"커널 push 완료 {job['job_id']}: {meta['id']} v{job['kernel_version']}")
        self.dirty = True
        self.notify(job, "running", (
            f"Kaggle 커널을 push했습니다. 작업 id: {job['job_id']}\n커널: {meta['id']} "
            f"(버전 {job['kernel_version'] or '알 수 없음'})\nGPU: {'예' if job.get('gpu') else '아니오'}\n"
            f"상태는 {int(self.cfg.kaggle_poll)}초마다 확인합니다.\n로그 경로: {job['log']}"))

    @staticmethod
    def parse_kernel_status(out):
        m = KSTATUS_RE.search(out)
        word = (m.group(1) if m else "").split(".")[-1].lower()
        if "complete" in word:
            return "complete"
        if "error" in word or "fail" in word:
            return "error"
        if "cancel" in word:
            return "cancel"
        return "running"  # queued, running, new_script, 알 수 없는 출력

    def update_kernel(self, job):
        if not job.get("pushed", True):
            # push 도중 데몬이 죽었습니다. 다시 push하면 새 버전이 생기므로 하지 않습니다.
            job["ended_at"] = now_ts()
            self.apply_result(job, {"ok": False, "reason": "push 도중 데몬이 중단되어 결과를 알 수 없습니다 (Kaggle에서 직접 확인)",
                                    "max_rss_kb": None, "done_line": None, "tail": []})
            return
        th = job.get("timeout_h")
        if th and now_ts() - job["started_at"] > th * 3600:
            job["ended_at"] = now_ts()
            self.apply_result(job, {"ok": False, "reason": f"timeout_h={th} 초과 (Kaggle 커널은 웹에서 직접 중단해야 합니다)",
                                    "max_rss_kb": None, "done_line": None, "tail": []})
            return
        if now_ts() < job.get("next_poll", 0):
            return
        job["next_poll"] = now_ts() + self.cfg.kaggle_poll
        rc, out = self.run_kaggle(["kernels", "status", job["kernel"]], timeout=120)
        self.dirty = True
        if rc != 0 or not KSTATUS_RE.search(out):
            job["poll_errors"] = job.get("poll_errors", 0) + 1
            self.log(f"{job['job_id']} 상태 조회 실패 ({job['poll_errors']}회): {out[-200:]}")
            if job["poll_errors"] >= 12:
                job["ended_at"] = now_ts()
                self.apply_result(job, {"ok": False, "reason": "kaggle kernels status가 12번 연속 실패했습니다",
                                        "max_rss_kb": None, "done_line": None, "tail": out.splitlines()[-30:]})
            return
        job["poll_errors"] = 0
        st = self.parse_kernel_status(out)
        job["kernel_status"] = st
        if st == "running":
            return
        self.append_log(job, f"$ kaggle kernels status {job['kernel']}\n{out}")
        dl = self.cfg.path(job["download_dir"])
        dl.mkdir(parents=True, exist_ok=True)
        rc2, out2 = self.run_kaggle(["kernels", "output", job["kernel"], "-p", str(dl)])
        self.append_log(job, f"$ kaggle kernels output {job['kernel']} -p {job['download_dir']}\n{out2}")
        if rc2 != 0 and self.is_auth_error(out2) and job.get("output_errors", 0) < MAX_DEFER:
            # 토큰 만료 직후 약 30분은 비공개 커널이 권한 거부로 보입니다. 나중에 다시 받습니다.
            job["output_errors"] = job.get("output_errors", 0) + 1
            job["next_poll"] = now_ts() + self.cfg.kaggle_poll
            self.log(f"{job['job_id']} output 다운로드 인증/권한 실패 ({job['output_errors']}회), 다시 시도합니다")
            return
        job["ended_at"] = now_ts()
        # download_dir는 시작 때 비어 있어야 했으므로 안의 파일은 모두 이번 실행분입니다.
        # kaggle kernels output은 파일 시각을 서버 쪽 시각으로 두므로 mtime으로 거르지 않습니다.
        logs = [self.cfg.path(job["log"])] + sorted(dl.glob("*.log"))
        extra = []
        if st != "complete":
            extra.append(f"커널 상태: {st}")
        info = judge(self.cfg, job, 0 if rc2 == 0 else rc2, logs, extra, [job.get("log_offset", 0)],
                     check_mtime=False)
        if rc2 != 0 and info["ok"] is False:
            info["reason"] = "kernels output 다운로드 실패; " + info["reason"]
        self.apply_result(job, info)

    def remote_remaining(self, competition):
        """Kaggle이 알려 주는 오늘(UTC) 남은 제출 수. (n, None) | (None, '인증') | (None, 기타)."""
        rc, out = self.run_kaggle(["competitions", "submission-limits", competition], timeout=120)
        m = REMAINING_RE.search(out)
        if rc == 0 and m:
            return int(m.group(1)), None
        return None, ("auth" if self.is_auth_error(out) else out.strip()[-200:])

    def run_submit(self, job):
        args = ["competitions", "submit", "-c", job["competition"], "-k", job["kernel"],
                "-v", str(job["kernel_version"]), "-f", job["file"], "-m", job["message"]]
        detail = (f"대회: {job['competition']}\n커널: {job['kernel']} v{job['kernel_version']}\n"
                  f"제출 파일: {job['file']}\n메시지: {job['message']}")
        job["started_at"] = now_ts()
        job["log_offset"] = file_size(self.cfg.path(job["log"]))
        job["status"] = "running"
        self.save()  # 제출 도중 죽으면 다시 제출하지 않고 failed로 둡니다 (tick 참고)
        rc, out = self.run_kaggle(args, timeout=600)
        self.append_log(job, f"$ kaggle {' '.join(shlex.quote(a) for a in args)}\n{out}")
        if rc != 0 and self.is_auth_error(out) and \
                self.defer(job, "Kaggle 인증 실패로 제출을 미룹니다 (토큰 갱신 대기, 자동 재시도)"):
            return
        self.state["submits"].append(now_ts())
        job["ended_at"] = now_ts()
        job["exit_code"] = rc
        # kaggle CLI 판에 따라 'Successfully submitted ...' 또는 'Submission ref: <번호>'를 찍습니다.
        done_line = next((l for l in out.splitlines()
                          if "successfully submitted" in l.lower() or SUBMIT_REF_RE.search(l)), None)
        ok = rc == 0 and done_line is not None
        reason = "" if ok else (f"제출 실패 (종료 코드 {rc})" if rc != 0 else
                                "출력에 'Successfully submitted'나 'Submission ref:'가 없습니다")
        job["submit_detail"] = detail
        self.notify(job, "running", f"Kaggle 제출을 실행했습니다 (S1 결정 확인됨).\n{detail}")
        self.apply_result(job, {"ok": ok, "reason": reason, "max_rss_kb": None, "done_line": done_line,
                                "tail": out.splitlines()[-30:]})
        if ok:
            self.notify_raw(job["requester_dispatch"], f"{job['title']} 제출 내용",
                            detail + "\n" + "\n".join(l for l in out.splitlines() if l.strip())[-500:] +
                            "\n점수는 `kaggle competitions submissions -c "
                            f"{job['competition']}`로 확인하세요.", job.get("requester_run"), job["job_id"])

    # ---- 스케줄
    def schedule(self):
        cfg = self.cfg
        run_cpu = [j for j in self.jobs.values() if j["status"] == "running" and j["kind"] == "cpu"]
        queued = [j for j in self.ordered() if j["status"] == "queued"]
        gpu_running = sum(1 for j in self.jobs.values()
                          if j["status"] == "running" and j["kind"] == "kaggle_kernel" and j.get("gpu"))
        cpu_blocked = False
        rss = None
        for job in queued:
            if job["kind"] != "cpu":
                # 커널/제출은 CPU 규칙과 별개로 FIFO
                if job.get("retry_at", 0) > now_ts():
                    continue
                if job["kind"] == "kaggle_kernel":
                    if job.get("gpu") and gpu_running >= KAGGLE_GPU_SLOTS:
                        self.set_wait(job, f"GPU 커널은 동시에 {KAGGLE_GPU_SLOTS}개까지 실행합니다 (Kaggle 계정 한도)")
                        continue
                    self.set_wait(job, "")
                    self.start_kernel(job)
                    if job["status"] == "running" and job.get("gpu"):
                        gpu_running += 1
                else:
                    self.try_submit(job)
                continue
            if cpu_blocked:
                self.set_wait(job, "앞 작업이 먼저 시작되어야 합니다 (FIFO)")
                continue
            if rss is None:
                rss = group_rss_gb()
            ok, why = self.can_start(job, run_cpu, rss)
            if not ok:
                self.set_wait(job, why)
                cpu_blocked = True
                continue
            self.set_wait(job, "")
            self.launch_cpu(job)
            run_cpu.append(job)
            if self.is_heavy(job):
                cpu_blocked = True

    def try_submit(self, job):
        cfg = self.cfg
        today = utc_day(now_ts())
        self.state["submits"] = [t for t in self.state["submits"] if t > now_ts() - 3 * 86400]
        mine = sum(1 for t in self.state["submits"] if utc_day(t) == today)
        if mine >= cfg.max_daily_submits:
            self.set_wait(job, f"오늘(UTC) 제출 한도 {cfg.max_daily_submits}회에 도달했습니다 (UTC 자정에 풀림)")
            job["retry_at"] = now_ts() + cfg.kaggle_poll
            return
        n, err = self.remote_remaining(job["competition"])
        if n is None and err == "auth":
            self.set_wait(job, "Kaggle 인증 실패로 남은 제출 수를 못 읽었습니다 (자동 재시도)")
            job["retry_at"] = now_ts() + cfg.kaggle_poll
            return
        if n is None:
            self.log(f"submission-limits를 읽지 못해 데몬 쪽 한도만 씁니다: {err}")
        elif n <= 0:
            self.set_wait(job, "Kaggle이 알려 준 오늘(UTC) 남은 제출이 0회입니다 (UTC 자정에 풀림)")
            job["retry_at"] = now_ts() + cfg.kaggle_poll
            return
        self.set_wait(job, "")
        self.run_submit(job)

    def set_wait(self, job, why):
        if job.get("wait_reason") != why:
            job["wait_reason"] = why
            self.dirty = True

    @staticmethod
    def is_heavy(job):
        return job["est_mem_gb"] > HEAVY_MEM_GB or job["est_cores"] >= TOTAL_CORES

    def can_start(self, job, running, rss=None):
        heavy = self.is_heavy(job)
        if any(self.is_heavy(r) for r in running):
            return False, "무거운 작업이 단독 실행 중입니다"
        if heavy and running:
            return False, "무거운 작업이라 실행 중인 작업이 끝나기를 기다립니다"
        cores = sum(r["est_cores"] for r in running) + job["est_cores"]
        if cores > TOTAL_CORES:
            return False, f"코어 합계가 {TOTAL_CORES}를 넘습니다 ({cores})"
        avail = read_mem_available_gb(self.cfg)
        if avail is None:
            return False, "MemAvailable을 읽을 수 없습니다"
        rss = rss if rss is not None else group_rss_gb()
        # 실행 중인 작업이 앞으로 더 쓸 수 있는 몫(예상 - 지금 RSS)을 미리 뺍니다.
        reserve = sum(max(0.0, r["est_mem_gb"] - rss.get(r.get("pid") or -1, 0.0)) for r in running)
        free = avail - reserve
        if free - job["est_mem_gb"] < SAFETY_GB:
            return False, (f"메모리 부족: MemAvailable {avail:.1f}GB - 실행 중 작업 몫 {reserve:.1f}GB - 예상 "
                           f"{job['est_mem_gb']:.1f}GB < 여유 {SAFETY_GB:.0f}GB")
        return True, ""

    # ---- 한 번의 순회
    def tick(self):
        self.cfg.ensure_dirs()
        for step in (self.process_cancels, self.intake):
            try:
                step()
            except Exception as e:  # noqa
                self.log(f"{step.__name__} 중 예외: {e!r}")
        for job in self.ordered():
            if job["status"] != "running":
                continue
            try:
                if job["kind"] == "cpu":
                    self.update_cpu(job)
                elif job["kind"] == "kaggle_kernel":
                    self.update_kernel(job)
                else:  # 제출 중 데몬이 죽은 경우
                    self.finish_simple(job, "failed", "제출 도중 데몬이 중단되어 결과를 알 수 없습니다 (Kaggle에서 직접 확인)")
            except Exception as e:  # noqa
                self.log(f"갱신 중 예외 {job['job_id']}: {e!r}")
        try:
            self.schedule()
        except Exception as e:  # noqa
            self.log(f"스케줄 중 예외: {e!r}")
        if self.dirty:  # 알림 전송(느릴 수 있음) 전에 먼저 저장
            self.save()
        self.flush_outbox()
        if self.dirty:
            self.save()
            self.render()
            self.dirty = False

    # ---- 표
    def render_text(self):
        lines = [f"규칙 v3 반영 ({MD_MARK}, expq 데몬이 덮어씁니다. 손으로 고치지 마세요) 갱신: {fmt_ts(now_ts())}",
                 "", "# 실험 큐 상태 (CPU, Kaggle)", ""]
        if self.state.get("last_notify_error"):
            lines += [f"마지막 알림 실패: {self.state['last_notify_error']}", ""]
        lines += ["| 요청 시각 | 요청자(이름, dispatch id) | 종류 | 실행물/명령 | 상태 | PID 또는 커널 | 로그 경로 | 끝난 시각 | 사유 | 작업 id |",
                  "|---|---|---|---|---|---|---|---|---|---|"]

        def esc(s):
            return str(s).replace("|", "\\|").replace("\n", " ")

        for j in self.ordered()[-300:]:
            if j["kind"] == "cpu":
                what = j["cmd"] if isinstance(j["cmd"], str) else " ".join(j["cmd"])
                pid = j.get("pid") or "-"
            elif j["kind"] == "kaggle_kernel":
                what = j["kernel_dir"]
                pid = j.get("kernel", "-") + (f" v{j['kernel_version']}" if j.get("kernel_version") else "")
            else:
                what, pid = f"{j['kernel']} v{j['kernel_version']} -> {j['competition']}", "-"
            what = what if len(what) <= 90 else what[:87] + "..."
            reason = j.get("reason") or j.get("wait_reason") or ""
            row = [fmt_ts(j["requested_at"]), f"{j['title']} / {j['requester_name']} ({j['requester_dispatch']})",
                   j["kind"], f"`{what}`", j["status"], pid, j.get("log", "-"),
                   fmt_ts(j.get("ended_at")), reason[:200], j["job_id"]]
            lines.append("| " + " | ".join(esc(x) for x in row) + " |")
        return "\n".join(lines) + "\n"

    def render(self):
        qm = Path(self.cfg.queue_md)
        try:
            if qm.exists():
                with open(qm, encoding="utf-8", errors="replace") as f:
                    first = f.readline()
                if MD_MARK not in first:
                    self.log(f"{qm}는 expq가 만든 표가 아니라서 덮어쓰지 않습니다 (--queue-md로 다른 경로를 주세요)")
                    return
            atomic_write(qm, self.render_text())
        except Exception as e:  # noqa
            self.log(f"큐 표 쓰기 실패: {e!r}")


# ---------------------------------------------------------------- 명령

def setup_logger(cfg):
    import logging
    cfg.state_dir.mkdir(parents=True, exist_ok=True)
    lg = logging.getLogger("expq")
    lg.setLevel(logging.INFO)
    if not lg.handlers:
        fh = logging.FileHandler(cfg.log_file, encoding="utf-8")
        fh.setFormatter(logging.Formatter("%(asctime)s %(message)s"))
        lg.addHandler(fh)
        if sys.stderr.isatty():
            lg.addHandler(logging.StreamHandler())
    return lg.info


def acquire_lock(cfg, wait_s=3.0):
    cfg.state_dir.mkdir(parents=True, exist_ok=True)
    fd = os.open(cfg.pid_file, os.O_RDWR | os.O_CREAT, 0o644)
    end = time.time() + wait_s
    while True:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            break
        except OSError:
            # status/start가 잠금을 잠깐 잡아 볼 수 있어 잠시 다시 시도합니다
            if time.time() >= end:
                os.close(fd)
                return None
            time.sleep(0.1)
    os.ftruncate(fd, 0)
    os.write(fd, f"{os.getpid()}\n".encode())
    return fd


def daemon_running(cfg):
    """pid 파일 잠금을 시도해 실행 중인지 확인. 실행 중이면 pid."""
    try:
        fd = os.open(cfg.pid_file, os.O_RDWR)
    except OSError:
        return None
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        fcntl.flock(fd, fcntl.LOCK_UN)
        return None
    except OSError:
        try:
            return int(Path(cfg.pid_file).read_text().strip())
        except Exception:
            return -1
    finally:
        os.close(fd)


def sender_problem(cfg):
    if cfg.notify_file or cfg.orca_from:
        return None
    return ("Orca 알림을 보낼 터미널 핸들이 없습니다. Orca 터미널 안에서 시작하거나(ORCA_TERMINAL_HANDLE), "
            "--orca-from <핸들> 또는 EXPQ_ORCA_FROM을 주세요. 시험이면 --dry-run-notify를 쓰세요")


def cmd_daemon(cfg, args):
    log = setup_logger(cfg)
    prob = sender_problem(cfg)
    if prob:
        log(prob)
        print(prob, file=sys.stderr)
        return 2
    fd = acquire_lock(cfg)
    if fd is None:
        print("이미 데몬이 실행 중입니다", file=sys.stderr)
        return 1
    stop = {"flag": False}

    def handler(signum, frame):
        stop["flag"] = True

    signal.signal(signal.SIGTERM, handler)
    signal.signal(signal.SIGINT, handler)
    cfg.ensure_dirs()
    try:
        q = Queue(cfg, log, strict=True)
    except StateError as e:
        log(str(e))
        print(str(e), file=sys.stderr)
        return 3
    log(f"데몬 시작 pid={os.getpid()} state={cfg.state_dir} 표={cfg.queue_md} "
        f"알림={'파일 ' + str(cfg.notify_file) if cfg.notify_file else 'orca --from ' + str(cfg.orca_from)}"
        f"{' (--to 덮어쓰기 ' + cfg.notify_to + ')' if cfg.notify_to else ''}")
    # 재시작 시 실행 중이던 작업에 다시 붙음 (update_cpu가 신원 확인)
    while not stop["flag"]:
        try:
            q.tick()
        except Exception as e:  # noqa
            log(f"tick 예외: {e!r}")
        if args.once:
            break
        end = time.time() + cfg.interval
        while time.time() < end and not stop["flag"]:
            time.sleep(min(1.0, max(0.0, end - time.time())))
    log("데몬 종료 (실행 중인 작업은 그대로 둡니다)")
    return 0


def _taken_ids(cfg):
    ids = set()
    try:
        ids |= set(json.loads(cfg.state_file.read_text(encoding="utf-8")).get("jobs", {}).keys())
    except Exception:
        pass
    for d in (cfg.requests, cfg.requests / "accepted"):
        ids |= {p.stem for p in d.glob("*.json")}
    return ids


def cmd_submit(cfg, args):
    try:
        text = sys.stdin.read() if args.file == "-" else Path(args.file).read_text(encoding="utf-8")
        req = json.loads(text)
    except Exception as e:  # noqa
        print(f"요청 파일을 읽을 수 없습니다: {e}")
        return 2
    errs, norm = validate(req, cfg)
    if errs:
        print("요청이 거부되었습니다:")
        for e in errs:
            print(f"  - {e}")
        return 2
    cfg.ensure_dirs()
    base = norm.get("job_id") or time.strftime("q%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:4]
    taken = _taken_ids(cfg)
    jid, n = base, 1
    while True:
        if jid not in taken:
            norm["job_id"] = jid
            norm["submitted_at"] = fmt_ts(now_ts())
            try:
                exclusive_write(cfg.requests / f"{jid}.json", json.dumps(norm, ensure_ascii=False, indent=1))
                break
            except FileExistsError:
                pass
        n += 1
        jid = f"{base}-{n}"
    if jid != base:
        print(f"작업 id {base}가 이미 있어 {jid}로 냈습니다", file=sys.stderr)
    print(jid)
    if not daemon_running(cfg):
        print("주의: 데몬이 꺼져 있어 데몬을 시작할 때 처리됩니다", file=sys.stderr)
    return 0


def cmd_status(cfg, args):
    pid = daemon_running(cfg)
    print(f"데몬: {'실행 중 (pid %s)' % pid if pid else '꺼져 있음'}")
    q = Queue(cfg)
    print(q.render_text())
    if q.state["outbox"]:
        print(f"전송 대기 중인 알림: {len(q.state['outbox'])}개")
    if q.state.get("dropped"):
        print(f"포기한 알림(최근 50개 중): {len(q.state['dropped'])}개, 마지막: {q.state['dropped'][-1]}")
    return 0


def cmd_stop(cfg, args):
    pid = daemon_running(cfg)
    if not pid or pid < 0:
        print("실행 중인 데몬이 없습니다")
        return 0
    os.kill(pid, signal.SIGTERM)
    for _ in range(150):
        time.sleep(0.2)
        if not daemon_running(cfg):
            print("데몬을 멈췄습니다 (실행 중인 작업은 그대로 돌고 있습니다)")
            return 0
    print("데몬이 아직 종료되지 않았습니다 (Kaggle 명령이 끝나기를 기다리는 중일 수 있습니다)")
    return 1


def cmd_start(cfg, args, global_args):
    if daemon_running(cfg):
        print("이미 실행 중입니다")
        return 0
    prob = sender_problem(cfg)
    if prob:
        print(prob)
        return 2
    cfg.state_dir.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, str(Path(__file__).resolve())] + global_args + ["daemon"]
    if shutil.which("nohup"):
        cmd = ["nohup"] + cmd
    with open(cfg.log_file, "ab") as lf:
        subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=lf, stderr=lf, start_new_session=True,
                         cwd=str(cfg.repo_root))
    for _ in range(50):
        time.sleep(0.2)
        pid = daemon_running(cfg)
        if pid:
            print(f"데몬을 시작했습니다 (pid {pid}), 로그: {cfg.log_file}, 표: {cfg.queue_md}")
            return 0
    print("데몬 시작을 확인하지 못했습니다. daemon.log를 보세요")
    return 1


def cmd_cancel(cfg, args):
    if not ID_RE.match(args.job_id):
        print("작업 id 형식이 올바르지 않습니다")
        return 2
    cfg.ensure_dirs()
    (cfg.cancel_dir / args.job_id).write_text("")
    print(f"{args.job_id} 취소를 요청했습니다 (데몬이 다음 순회에서 처리합니다)")
    if not daemon_running(cfg):
        print("주의: 데몬이 꺼져 있어 데몬을 시작할 때 처리됩니다")
    return 0


def build_parser():
    ap = argparse.ArgumentParser(prog="expq.py", description="실험 큐 데몬")
    ap.add_argument("--state-dir", help="상태 디렉터리 (기본 out/orchestration/queue, 또는 EXPQ_STATE_DIR)")
    ap.add_argument("--repo-root", help="저장소 루트 (기본 이 파일의 두 단계 위)")
    ap.add_argument("--queue-md", help="큐 표 경로 (기본 out/orchestration/cpu_queue.md, 또는 EXPQ_QUEUE_MD)")
    ap.add_argument("--orca-from", help="orca send --from 핸들 (기본 EXPQ_ORCA_FROM, 없으면 ORCA_TERMINAL_HANDLE)")
    ap.add_argument("--notify-to", help="시험용: 모든 알림을 이 주소로 보냄 (예: run:<id>), 또는 EXPQ_NOTIFY_TO")
    ap.add_argument("--dry-run-notify", action="store_true",
                    help="Orca 대신 <state-dir>/notify_dryrun.jsonl에 알림을 기록")
    sub = ap.add_subparsers(dest="sub", required=True)
    s = sub.add_parser("submit")
    s.add_argument("--file", required=True, help="요청 JSON 파일 (표준 입력은 -)")
    d = sub.add_parser("daemon")
    d.add_argument("--once", action="store_true", help="한 번만 순회하고 끝냄")
    sub.add_parser("start")
    sub.add_parser("stop")
    sub.add_parser("status")
    c = sub.add_parser("cancel")
    c.add_argument("job_id")
    return ap


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    args = build_parser().parse_args(argv)
    cfg = Config(state_dir=args.state_dir, repo_root=args.repo_root, queue_md=args.queue_md,
                 orca_from=args.orca_from, notify_to=args.notify_to)
    gl = []
    if args.state_dir:
        gl += ["--state-dir", str(cfg.state_dir)]
    if args.repo_root:
        gl += ["--repo-root", str(cfg.repo_root)]
    if args.queue_md:
        gl += ["--queue-md", str(cfg.queue_md)]
    if cfg.orca_from:
        gl += ["--orca-from", cfg.orca_from]  # 시작한 터미널의 핸들을 고정해 넘깁니다
    if args.notify_to:
        gl += ["--notify-to", args.notify_to]
    if args.dry_run_notify:
        cfg.notify_file = cfg.state_dir / "notify_dryrun.jsonl"
        gl += ["--dry-run-notify"]
    if args.sub == "start":
        return cmd_start(cfg, args, gl)
    return {"submit": cmd_submit, "daemon": cmd_daemon, "status": cmd_status,
            "stop": cmd_stop, "cancel": cmd_cancel}[args.sub](cfg, args)


if __name__ == "__main__":
    sys.exit(main())
