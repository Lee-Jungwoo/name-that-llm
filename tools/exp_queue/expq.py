#!/usr/bin/env python3
"""실험 큐 데몬 (S4 대체). 규칙 기반, 표준 라이브러리만 사용합니다.

사용법은 README.md 참고. 하위 명령: submit, daemon, start, stop, status, cancel.
"""
import argparse
import collections
import datetime
import fcntl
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
RSS_RE = re.compile(r"Maximum resident set size \(kbytes\):\s*(\d+)")
ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.\-]{0,80}$")
DISPATCH_RE = re.compile(r"^[A-Za-z0-9_.\-]+$")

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


# ---------------------------------------------------------------- 설정

class Config:
    def __init__(self, state_dir=None, repo_root=None, notify_file=None, orca=None,
                 kaggle=None, queue_md=None, meminfo=None, interval=30.0,
                 kaggle_poll=300.0, notify_backoff=30.0, notify_max_attempts=6,
                 max_daily_submits=5):
        e = os.environ
        self.repo_root = Path(repo_root or e.get("EXPQ_REPO_ROOT") or DEFAULT_REPO).resolve()
        default_state = self.repo_root / "out/orchestration/queue"
        sd = state_dir or e.get("EXPQ_STATE_DIR")
        self.state_dir = Path(sd).resolve() if sd else default_state
        qm = queue_md or e.get("EXPQ_QUEUE_MD")
        if qm:
            self.queue_md = Path(qm)
        elif sd:
            self.queue_md = self.state_dir / "queue.md"
        else:
            self.queue_md = self.repo_root / "out/orchestration/queue.md"
        nf = notify_file or e.get("EXPQ_NOTIFY_FILE")
        self.notify_file = Path(nf) if nf else None
        self.orca = orca or e.get("EXPQ_ORCA") or "/home/ubuntu/.orca/cli/bin/orca"
        self.kaggle = kaggle or e.get("EXPQ_KAGGLE") or str(self.repo_root / ".venv/bin/kaggle")
        self.meminfo = Path(meminfo or e.get("EXPQ_MEMINFO") or "/proc/meminfo")
        self.interval = float(e.get("EXPQ_INTERVAL", interval))
        self.kaggle_poll = float(e.get("EXPQ_KAGGLE_POLL_S", kaggle_poll))
        self.notify_backoff = float(e.get("EXPQ_NOTIFY_BACKOFF_S", notify_backoff))
        self.notify_max_attempts = int(notify_max_attempts)
        self.max_daily_submits = int(e.get("EXPQ_MAX_DAILY_SUBMITS", max_daily_submits))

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


# ---------------------------------------------------------------- 검증

def _num(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool)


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
        errs.append("job_id: 형식이 올바르지 않습니다")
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

    if kind == "cpu":
        cmd = r.get("cmd")
        ok = (isinstance(cmd, str) and cmd.strip()) or (
            isinstance(cmd, list) and cmd and all(isinstance(x, str) for x in cmd))
        if not ok:
            errs.append("cmd: 문자열 또는 인자 목록이 필요합니다")
        if not isinstance(r.get("log"), str) or not r.get("log", "").strip():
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
    elif kind == "kaggle_submit":
        if r.get("s1_decision") is not True:
            errs.append("s1_decision: kaggle_submit은 S1 결정(s1_decision: true)이 있어야 합니다")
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
    return meta, None


# ---------------------------------------------------------------- 프로세스 유틸

def proc_start(pid):
    """살아 있는(좀비 아닌) 프로세스의 starttime, 없으면 None."""
    try:
        s = Path(f"/proc/{pid}/stat").read_text()
        rest = s[s.rindex(")") + 2:].split()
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


def read_mem_available_gb(cfg):
    try:
        for line in Path(cfg.meminfo).read_text().splitlines():
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) / 1024 / 1024
    except Exception:
        pass
    return None


# ---------------------------------------------------------------- 완료 판정

def scan_logs(logs, done_marker, fail_marker):
    info = {"fail_line": None, "done_line": None, "traceback": False,
            "max_rss_kb": None, "tail": []}
    tail = collections.deque(maxlen=30)
    for i, lp in enumerate(logs):
        try:
            f = open(lp, "r", encoding="utf-8", errors="replace")
        except Exception:
            continue
        with f:
            for line in f:
                line = line.rstrip("\n")
                if i == 0:
                    tail.append(line)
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


def judge(cfg, job, exit_code, logs, extra_reasons=()):
    info = scan_logs(logs, job.get("done_marker"), job.get("fail_marker"))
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
        elif m < start:
            reasons.append(f"산출물이 실행 전 파일입니다 (mtime이 시작보다 이전): {o}")
    info["ok"] = not reasons
    info["reason"] = "; ".join(reasons)
    return info


# ---------------------------------------------------------------- 큐

class Queue:
    def __init__(self, cfg, log=None):
        self.cfg = cfg
        self.log = log or (lambda msg: print(msg, file=sys.stderr))
        self.children = {}
        self.state = {"version": 1, "jobs": {}, "order": [], "outbox": [], "submits": []}
        self.dirty = True
        self.load()

    # ---- 상태
    def load(self):
        try:
            self.state.update(json.loads(self.cfg.state_file.read_text(encoding="utf-8")))
        except FileNotFoundError:
            pass
        except Exception as e:  # noqa
            bak = self.cfg.state_file.with_suffix(f".corrupt.{int(now_ts())}")
            try:
                shutil.copy(self.cfg.state_file, bak)
            except Exception:
                pass
            self.log(f"state.json을 읽지 못했습니다({e}); {bak} 로 백업하고 새로 시작합니다")

    def save(self):
        atomic_write(self.cfg.state_file, json.dumps(self.state, ensure_ascii=False, indent=1))

    @property
    def jobs(self):
        return self.state["jobs"]

    def ordered(self):
        return [self.jobs[i] for i in self.state["order"] if i in self.jobs]

    # ---- 알림
    def notify(self, job, state_word, body):
        self.state["outbox"].append({
            "to": job["requester_dispatch"], "run": job.get("requester_run"),
            "subject": f"{job['title']} {state_word}", "body": body,
            "attempts": 0, "next_try": 0, "job_id": job["job_id"]})
        self.dirty = True

    def notify_raw(self, dispatch, subject, body, run=None, job_id=None):
        self.state["outbox"].append({"to": dispatch, "run": run, "subject": subject,
                                     "body": body, "attempts": 0, "next_try": 0, "job_id": job_id})
        self.dirty = True

    def send_one(self, n):
        cfg = self.cfg
        if cfg.notify_file:
            rec = {"ts": fmt_ts(now_ts()), "to": f"dispatch:{n['to']}", "run": n.get("run"),
                   "type": "status", "subject": n["subject"], "body": n["body"], "job_id": n.get("job_id")}
            with open(cfg.notify_file, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            return True, ""
        cmd = [cfg.orca, "orchestration", "send", "--to", f"dispatch:{n['to']}",
               "--type", "status", "--subject", n["subject"], "--body", n["body"]]
        if n.get("run"):
            cmd += ["--run", n["run"]]
        try:
            p = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
            if p.returncode == 0:
                return True, ""
            return False, (p.stderr or p.stdout)[-300:]
        except Exception as e:  # noqa
            return False, str(e)

    def flush_outbox(self):
        keep = []
        for n in self.state["outbox"]:
            if n["next_try"] > now_ts():
                keep.append(n)
                continue
            try:
                ok, err = self.send_one(n)
            except Exception as e:  # noqa
                ok, err = False, str(e)
            n["attempts"] += 1
            if ok:
                self.log(f"알림 전송: {n['subject']} -> {n['to']}")
                self.dirty = True
                continue
            self.log(f"알림 실패({n['attempts']}회): {n['subject']} -> {n['to']}: {err}")
            if n["attempts"] >= self.cfg.notify_max_attempts:
                self.log("알림을 포기합니다 (재시도 횟수 초과)")
            else:
                n["next_try"] = now_ts() + self.cfg.notify_backoff * (2 ** (n["attempts"] - 1))
                keep.append(n)
            self.dirty = True
        self.state["outbox"] = keep

    # ---- 요청 받기
    def intake(self):
        cfg = self.cfg
        files = sorted([p for p in cfg.requests.glob("*.json") if not p.name.startswith(".")],
                       key=lambda p: (p.stat().st_mtime, p.name))
        for p in files:
            try:
                self.intake_one(p)
            except Exception as e:  # noqa
                self.log(f"요청 처리 중 예외 {p.name}: {e!r}")

    def _move(self, p, sub):
        dest = self.cfg.requests / sub / p.name
        if dest.exists():
            dest = dest.with_name(f"{dest.stem}.{int(now_ts())}{dest.suffix}")
        os.replace(p, dest)
        return dest

    def reject(self, p, errs, req=None):
        dest = self._move(p, "rejected")
        atomic_write(dest.with_suffix(".reason.txt"), "\n".join(errs) + "\n")
        self.log(f"요청 거부 {p.name}: {errs}")
        d = req.get("requester_dispatch") if isinstance(req, dict) else None
        if isinstance(d, str):
            d = d.replace("dispatch:", "", 1)
        if isinstance(d, str) and DISPATCH_RE.match(d):
            title = req.get("title", p.name) if isinstance(req.get("title", ""), str) else p.name
            body = ("요청 파일이 규칙에 맞지 않아 접수하지 않았습니다.\n파일: "
                    f"{dest}\n\n" + "\n".join(f"- {e}" for e in errs) +
                    "\n\n고친 뒤 `expq.py submit`으로 다시 보내 주세요.")
            self.notify_raw(d, f"{title} 거부(rejected)", body,
                            run=req.get("requester_run") if isinstance(req.get("requester_run"), str) else None)
        self.dirty = True

    def intake_one(self, p):
        for j in self.jobs.values():
            if j.get("request_file") == p.name:  # 저장 직후 이동 전에 죽은 경우
                self._move(p, "accepted")
                return
        try:
            req = json.loads(p.read_text(encoding="utf-8"))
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
        job.update({"job_id": jid, "status": "queued", "request_file": p.name,
                    "requested_at": now_ts(), "wait_reason": "", "pid": None})
        if job["kind"] == "kaggle_kernel":
            meta, _ = load_kernel_meta(self.cfg, job["kernel_dir"])
            job["kernel"] = meta["id"]
            job["gpu"] = bool(job.get("gpu", meta.get("enable_gpu", False)))
            job.setdefault("log", str((self.cfg.jobs_dir / f"{jid}.log")))
        elif job["kind"] == "kaggle_submit":
            job.setdefault("log", str(self.cfg.jobs_dir / f"{jid}.log"))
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
            f"앞에 대기 중인 작업: {pos}개\n로그 경로: {job['log'] if job.get('log') else '-'}\n"
            "시작하면 running 알림을 한 번 더 보냅니다."))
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
        word = "failed" if status == "failed" else status
        self.notify(job, word, f"{reason}\n작업 id: {job['job_id']}")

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
        argv = ["bash", "-lc", cmd] if isinstance(cmd, str) else list(cmd)
        exitfile = str(cfg.jobs_dir / f"{job['job_id']}.exit")
        try:
            os.unlink(exitfile)
        except OSError:
            pass
        log = cfg.path(job["log"])
        log.parent.mkdir(parents=True, exist_ok=True)
        full = ["bash", "-c", WRAP, "expq-wrap", exitfile, str(cfg.repo_root)] + argv
        if shutil.which("nohup"):
            full = ["nohup"] + full
        job["started_at"] = now_ts()
        with open(log, "wb") as lf:
            proc = subprocess.Popen(full, stdin=subprocess.DEVNULL, stdout=lf, stderr=subprocess.STDOUT,
                                    start_new_session=True, cwd=str(cfg.repo_root))
        self.children[proc.pid] = proc
        job.update({"pid": proc.pid, "exitfile": exitfile, "status": "running", "wait_reason": ""})
        time.sleep(0.05)
        job["pid_start"] = proc_start(proc.pid)
        if job["pid_start"] is None:  # 아주 빨리 끝난 경우: 시작 시각을 /proc에서 못 읽음
            job["pid_start"] = -1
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
        info = judge(self.cfg, job, code, [self.cfg.path(job["log"])], extra)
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
            self.notify(job, "failed" if job["status"] == "failed" else "cancelled", body)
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
        if not Path(job["exitfile"]).exists() and job.get("pid") and proc_start(job["pid"]) is not None \
                and not self.is_alive(job):
            job["lost"] = f"PID {job['pid']}가 다른 프로세스에 재사용됐습니다 (건드리지 않음)"
        elif not Path(job["exitfile"]).exists():
            job["lost"] = "프로세스가 사라졌고 종료 파일이 없습니다"
        self.finalize_cpu(job)

    # ---- Kaggle
    def run_kaggle(self, args, timeout=900):
        cmd = shlex.split(self.cfg.kaggle) + args
        try:
            p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, cwd=str(self.cfg.repo_root))
            return p.returncode, (p.stdout or "") + (p.stderr or "")
        except Exception as e:  # noqa
            return 127, f"kaggle 실행 실패: {e}"

    def append_log(self, job, text):
        lp = self.cfg.path(job["log"])
        lp.parent.mkdir(parents=True, exist_ok=True)
        with open(lp, "a", encoding="utf-8") as f:
            f.write(text if text.endswith("\n") else text + "\n")

    def start_kernel(self, job):
        meta, err = load_kernel_meta(self.cfg, job["kernel_dir"])
        job["started_at"] = now_ts()
        lp = self.cfg.path(job["log"])
        lp.parent.mkdir(parents=True, exist_ok=True)
        lp.write_text("", encoding="utf-8")
        if err:
            job["ended_at"] = now_ts()
            self.apply_result(job, {"ok": False, "reason": err, "max_rss_kb": None, "done_line": None, "tail": []})
            return
        rc, out = self.run_kaggle(["kernels", "push", "-p", str(self.cfg.path(job["kernel_dir"]))])
        self.append_log(job, f"$ kaggle kernels push -p {job['kernel_dir']}\n{out}")
        if rc != 0:
            job["ended_at"] = now_ts()
            self.apply_result(job, {"ok": False, "reason": f"kaggle kernels push 실패 (종료 코드 {rc})",
                                    "max_rss_kb": None, "done_line": None, "tail": out.splitlines()[-30:]})
            return
        job.update({"status": "running", "kernel": meta["id"], "next_poll": now_ts() + self.cfg.kaggle_poll,
                    "poll_errors": 0, "wait_reason": ""})
        self.log(f"커널 push 완료 {job['job_id']}: {meta['id']}")
        self.dirty = True
        self.notify(job, "running", (
            f"Kaggle 커널을 push했습니다. 작업 id: {job['job_id']}\n커널: {meta['id']}\n"
            f"GPU: {'예' if job.get('gpu') else '아니오'}\n"
            f"상태는 {int(self.cfg.kaggle_poll)}초마다 확인합니다.\n로그 경로: {job['log']}"))

    @staticmethod
    def parse_kernel_status(out):
        m = re.search(r'status\s*"?([A-Za-z_.]+)"?', out)
        word = (m.group(1) if m else out).split(".")[-1].lower()
        if "complete" in word:
            return "complete"
        if "error" in word or "fail" in word:
            return "error"
        if "cancel" in word:
            return "cancel"
        return "running"

    def update_kernel(self, job):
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
        if rc != 0:
            job["poll_errors"] = job.get("poll_errors", 0) + 1
            self.log(f"{job['job_id']} 상태 조회 실패 ({job['poll_errors']}회): {out[-200:]}")
            if job["poll_errors"] >= 10:
                job["ended_at"] = now_ts()
                self.apply_result(job, {"ok": False, "reason": "kaggle kernels status가 10번 연속 실패했습니다",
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
        job["ended_at"] = now_ts()
        logs = [self.cfg.path(job["log"])] + [p for p in sorted(dl.glob("*.log"))
                                              if p.stat().st_mtime >= job["started_at"]]
        extra = []
        if st != "complete":
            extra.append(f"커널 상태: {st}")
        info = judge(self.cfg, job, 0 if rc2 == 0 else rc2, logs, extra)
        if rc2 != 0 and info["ok"] is False:
            info["reason"] = "kernels output 다운로드 실패; " + info["reason"]
        self.apply_result(job, info)

    def run_submit(self, job):
        job["started_at"] = now_ts()
        lp = self.cfg.path(job["log"])
        lp.parent.mkdir(parents=True, exist_ok=True)
        args = ["competitions", "submit", "-c", job["competition"], "-k", job["kernel"],
                "-v", str(job["kernel_version"]), "-f", job["file"], "-m", job["message"]]
        detail = (f"대회: {job['competition']}\n커널: {job['kernel']} v{job['kernel_version']}\n"
                  f"제출 파일: {job['file']}\n메시지: {job['message']}")
        self.state["submits"].append(now_ts())
        job["status"] = "running"
        self.notify(job, "running", f"Kaggle 제출을 실행합니다 (S1 결정 확인됨).\n{detail}")
        rc, out = self.run_kaggle(args, timeout=600)
        lp.write_text(f"$ kaggle {' '.join(shlex.quote(a) for a in args)}\n{out}\n", encoding="utf-8")
        job["ended_at"] = now_ts()
        job["exit_code"] = rc
        ok = rc == 0 and "successfully submitted" in out.lower()
        reason = "" if ok else (f"제출 실패 (종료 코드 {rc})" if rc != 0 else "출력에 'Successfully submitted'가 없습니다")
        done_line = next((l for l in out.splitlines() if "successfully submitted" in l.lower()), None)
        job["submit_detail"] = detail
        self.apply_result(job, {"ok": ok, "reason": reason, "max_rss_kb": None, "done_line": done_line,
                                "tail": out.splitlines()[-30:]})
        if ok:
            self.notify_raw(job["requester_dispatch"], f"{job['title']} 제출 내용",
                            detail + "\n점수는 `kaggle competitions submissions -c "
                            f"{job['competition']}`로 확인하세요.", job.get("requester_run"), job["job_id"])

    # ---- 스케줄
    def schedule(self):
        cfg = self.cfg
        run_cpu = [j for j in self.jobs.values() if j["status"] == "running" and j["kind"] == "cpu"]
        queued = [j for j in self.ordered() if j["status"] == "queued"]
        # 커널/제출은 CPU 규칙과 별개로 FIFO
        gpu_busy = any(j["status"] == "running" and j["kind"] == "kaggle_kernel" and j.get("gpu")
                       for j in self.jobs.values())
        cpu_blocked = False
        for job in queued:
            if job["kind"] == "kaggle_kernel":
                if job.get("gpu") and gpu_busy:
                    self.set_wait(job, "GPU 커널은 한 번에 하나만 실행합니다")
                    continue
                self.set_wait(job, "")
                self.start_kernel(job)
                if job["status"] == "running" and job.get("gpu"):
                    gpu_busy = True
            elif job["kind"] == "kaggle_submit":
                recent = [t for t in self.state["submits"] if t > now_ts() - 86400]
                self.state["submits"] = recent
                if len(recent) >= cfg.max_daily_submits:
                    self.set_wait(job, f"24시간 제출 한도({cfg.max_daily_submits}회)에 도달했습니다")
                    continue
                self.set_wait(job, "")
                self.run_submit(job)
            else:
                if cpu_blocked:
                    self.set_wait(job, "앞 작업이 먼저 시작되어야 합니다 (FIFO)")
                    continue
                ok, why = self.can_start(job, run_cpu)
                if not ok:
                    self.set_wait(job, why)
                    cpu_blocked = True
                    continue
                self.set_wait(job, "")
                self.launch_cpu(job)
                run_cpu.append(job)
                if self.is_heavy(job):
                    cpu_blocked = True

    def set_wait(self, job, why):
        if job.get("wait_reason") != why:
            job["wait_reason"] = why
            self.dirty = True

    @staticmethod
    def is_heavy(job):
        return job["est_mem_gb"] > HEAVY_MEM_GB or job["est_cores"] >= TOTAL_CORES

    def can_start(self, job, running):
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
        recent = sum(r["est_mem_gb"] for r in running if now_ts() - (r.get("started_at") or 0) < 120)
        free = avail - recent
        if free - job["est_mem_gb"] < SAFETY_GB:
            return False, (f"메모리 부족: MemAvailable {avail:.1f}GB - 최근 시작분 {recent:.1f}GB - 예상 "
                           f"{job['est_mem_gb']:.1f}GB < 여유 {SAFETY_GB:.0f}GB")
        return True, ""

    # ---- 한 번의 순회
    def tick(self):
        self.cfg.ensure_dirs()
        self.process_cancels()
        self.intake()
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
        self.flush_outbox()
        if self.dirty:
            self.save()
            self.render()
            self.dirty = False

    # ---- 표
    def render_text(self):
        lines = [f"규칙 v3 반영 (자동 생성, expq 데몬이 덮어씁니다) 갱신: {fmt_ts(now_ts())}", "",
                 "# 실험 큐 상태", "",
                 "| 요청 시각 | 요청자(이름, dispatch id) | 종류 | 실행물/명령 | 상태 | PID 또는 커널 | 로그 경로 | 끝난 시각 | 사유 |",
                 "|---|---|---|---|---|---|---|---|---|"]

        def esc(s):
            return str(s).replace("|", "\\|").replace("\n", " ")

        for j in self.ordered()[-300:]:
            if j["kind"] == "cpu":
                what = j["cmd"] if isinstance(j["cmd"], str) else " ".join(j["cmd"])
                pid = j.get("pid") or "-"
            elif j["kind"] == "kaggle_kernel":
                what, pid = j["kernel_dir"], j.get("kernel", "-")
            else:
                what, pid = f"{j['kernel']} v{j['kernel_version']} -> {j['competition']}", "-"
            what = what if len(what) <= 90 else what[:87] + "..."
            reason = j.get("reason") or j.get("wait_reason") or ""
            row = [fmt_ts(j["requested_at"]), f"{j['title']} / {j['requester_name']} ({j['requester_dispatch']})",
                   j["kind"], f"`{what}`", j["status"], pid, j.get("log", "-"),
                   fmt_ts(j.get("ended_at")), reason[:200]]
            lines.append("| " + " | ".join(esc(x) for x in row) + " |")
        return "\n".join(lines) + "\n"

    def render(self):
        try:
            atomic_write(self.cfg.queue_md, self.render_text())
        except Exception as e:  # noqa
            self.log(f"queue.md 쓰기 실패: {e!r}")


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


def acquire_lock(cfg):
    cfg.state_dir.mkdir(parents=True, exist_ok=True)
    fd = os.open(cfg.pid_file, os.O_RDWR | os.O_CREAT, 0o644)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        os.close(fd)
        return None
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


def cmd_daemon(cfg, args):
    log = setup_logger(cfg)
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
    q = Queue(cfg, log)
    log(f"데몬 시작 pid={os.getpid()} state={cfg.state_dir}")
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
    jid = norm.get("job_id") or time.strftime("q%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:4]
    norm["job_id"] = jid
    norm["submitted_at"] = fmt_ts(now_ts())
    cfg.ensure_dirs()
    atomic_write(cfg.requests / f"{jid}.json", json.dumps(norm, ensure_ascii=False, indent=1))
    print(jid)
    return 0


def cmd_status(cfg, args):
    pid = daemon_running(cfg)
    print(f"데몬: {'실행 중 (pid %s)' % pid if pid else '꺼져 있음'}")
    q = Queue(cfg)
    print(q.render_text())
    if q.state["outbox"]:
        print(f"전송 대기 중인 알림: {len(q.state['outbox'])}개")
    return 0


def cmd_stop(cfg, args):
    pid = daemon_running(cfg)
    if not pid or pid < 0:
        print("실행 중인 데몬이 없습니다")
        return 0
    os.kill(pid, signal.SIGTERM)
    for _ in range(100):
        time.sleep(0.2)
        if not daemon_running(cfg):
            print("데몬을 멈췄습니다 (실행 중인 작업은 그대로 돌고 있습니다)")
            return 0
    print("데몬이 아직 종료되지 않았습니다")
    return 1


def cmd_start(cfg, args, global_args):
    if daemon_running(cfg):
        print("이미 실행 중입니다")
        return 0
    cfg.state_dir.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, str(Path(__file__).resolve())] + global_args + ["daemon"]
    if shutil.which("nohup"):
        cmd = ["nohup"] + cmd
    lf = open(cfg.log_file, "ab")
    subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=lf, stderr=lf, start_new_session=True,
                     cwd=str(cfg.repo_root))
    for _ in range(30):
        time.sleep(0.2)
        pid = daemon_running(cfg)
        if pid:
            print(f"데몬을 시작했습니다 (pid {pid}), 로그: {cfg.log_file}")
            return 0
    print("데몬 시작을 확인하지 못했습니다. daemon.log를 보세요")
    return 1


def cmd_cancel(cfg, args):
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
    cfg = Config(state_dir=args.state_dir, repo_root=args.repo_root)
    gl = []
    if args.state_dir:
        gl += ["--state-dir", args.state_dir]
    if args.repo_root:
        gl += ["--repo-root", args.repo_root]
    if args.dry_run_notify:
        cfg.notify_file = cfg.state_dir / "notify_dryrun.jsonl"
        gl += ["--dry-run-notify"]
    if args.sub == "start":
        return cmd_start(cfg, args, gl)
    return {"submit": cmd_submit, "daemon": cmd_daemon, "status": cmd_status,
            "stop": cmd_stop, "cancel": cmd_cancel}[args.sub](cfg, args)


if __name__ == "__main__":
    sys.exit(main())
