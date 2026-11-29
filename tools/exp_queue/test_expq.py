import json
import os
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import expq  # noqa: E402


FAKE_KAGGLE = r'''#!/usr/bin/env bash
echo "$@" >> "$FAKE_KAGGLE_CALLS"
case "$1 $2" in
  "kernels push") echo "Kernel version 1 successfully pushed." ;;
  "kernels status") echo "x has status \"KernelWorkerStatus.${FAKE_STATUS:-COMPLETE}\"" ;;
  "kernels output")
    d=""; while [ $# -gt 0 ]; do [ "$1" = "-p" ] && d="$2"; shift; done
    mkdir -p "$d"; echo "ALL DONE" > "$d/k.log"; echo r > "$d/result.txt" ;;
  "competitions submit") echo "Successfully submitted to Name that LLM" ;;
esac
'''


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name) / "repo"
        self.root.mkdir()
        self.state = Path(self.tmp.name) / "state"
        self.notify = Path(self.tmp.name) / "notify.jsonl"
        self.meminfo = Path(self.tmp.name) / "meminfo"
        self.set_mem(16)
        self.calls = Path(self.tmp.name) / "kaggle_calls.txt"
        self.kaggle = Path(self.tmp.name) / "fakekaggle"
        self.kaggle.write_text(FAKE_KAGGLE)
        self.kaggle.chmod(0o755)
        os.environ["FAKE_KAGGLE_CALLS"] = str(self.calls)
        os.environ.pop("FAKE_STATUS", None)
        self.cfg = expq.Config(state_dir=str(self.state), repo_root=str(self.root),
                               notify_file=str(self.notify), kaggle=str(self.kaggle),
                               meminfo=str(self.meminfo), kaggle_poll=0, notify_backoff=0)
        self.cfg.ensure_dirs()
        self.q = expq.Queue(self.cfg, log=lambda m: None)
        self.n = 0

    def tearDown(self):
        for j in self.q.jobs.values():
            if j.get("pid") and j["status"] == "running":
                try:
                    os.killpg(j["pid"], signal.SIGKILL)
                except Exception:
                    pass
        self.tmp.cleanup()

    def set_mem(self, gb):
        self.meminfo.write_text(f"MemTotal: 99999999 kB\nMemAvailable: {int(gb * 1024 * 1024)} kB\n")

    def req(self, **kw):
        self.n += 1
        r = {"title": f"t{self.n}", "requester_name": "tester", "requester_dispatch": "ctx_abc",
             "kind": "cpu", "cmd": "echo hi", "log": f"logs/t{self.n}.log", "outputs": [],
             "est_mem_gb": 1, "est_cores": 1}
        r.update(kw)
        r = {k: v for k, v in r.items() if v is not None}
        return r

    def drop(self, **kw):
        r = self.req(**kw)
        jid = f"j{self.n}"
        r["job_id"] = jid
        (self.cfg.requests / f"{jid}.json").write_text(json.dumps(r))
        return jid

    def wait(self, cond, timeout=90):
        end = time.time() + timeout
        while time.time() < end:
            self.q.tick()
            if cond():
                return True
            time.sleep(0.2)
        self.q.tick()
        return cond()

    def status(self, jid):
        return self.q.jobs[jid]["status"]

    def notes(self):
        if not self.notify.exists():
            return []
        return [json.loads(l) for l in self.notify.read_text().splitlines()]


class TestValidation(Base):
    def test_ok(self):
        errs, _ = expq.validate(self.req(), self.cfg)
        self.assertEqual(errs, [])

    def test_missing_fields(self):
        r = self.req()
        del r["cmd"]
        del r["est_mem_gb"]
        errs, _ = expq.validate(r, self.cfg)
        self.assertTrue(any("cmd" in e for e in errs))
        self.assertTrue(any("est_mem_gb" in e for e in errs))

    def test_bad_kind(self):
        errs, _ = expq.validate(self.req(kind="gpu"), self.cfg)
        self.assertTrue(errs)

    def test_cli_submit_and_reject_exit_code(self):
        good = Path(self.tmp.name) / "good.json"
        good.write_text(json.dumps(self.req()))
        bad = Path(self.tmp.name) / "bad.json"
        bad.write_text(json.dumps({"title": "x"}))
        base = [sys.executable, str(Path(expq.__file__)), "--state-dir", str(self.state),
                "--repo-root", str(self.root)]
        p = subprocess.run(base + ["submit", "--file", str(good)], capture_output=True, text=True)
        self.assertEqual(p.returncode, 0, p.stderr)
        jid = p.stdout.strip()
        self.assertTrue((self.cfg.requests / f"{jid}.json").exists())
        p = subprocess.run(base + ["submit", "--file", str(bad)], capture_output=True, text=True)
        self.assertEqual(p.returncode, 2)
        self.assertIn("거부", p.stdout)

    def test_hand_dropped_malformed_rejected_and_notified(self):
        (self.cfg.requests / "hand.json").write_text(json.dumps(
            {"title": "손으로", "requester_name": "a", "requester_dispatch": "ctx_zz", "kind": "cpu"}))
        (self.cfg.requests / "junk.json").write_text("{not json")
        self.q.tick()
        rej = self.cfg.requests / "rejected"
        self.assertTrue((rej / "hand.json").exists())
        self.assertTrue((rej / "junk.json").exists())
        self.assertTrue((rej / "hand.reason.txt").exists())
        self.assertFalse((self.cfg.requests / "hand.json").exists())
        n = self.notes()
        self.assertEqual(len(n), 1)  # JSON 깨진 파일은 보낼 곳이 없음
        self.assertEqual(n[0]["to"], "dispatch:ctx_zz")
        self.assertIn("rejected", n[0]["subject"])
        self.assertEqual(self.q.jobs, {})

    def test_accepted_moved_not_deleted(self):
        jid = self.drop()
        self.q.tick()
        self.assertTrue((self.cfg.requests / "accepted" / f"{jid}.json").exists())


class TestSubmitGate(Base):
    def kdir(self, private=True):
        d = self.root / "kern"
        d.mkdir(exist_ok=True)
        (d / "kernel-metadata.json").write_text(json.dumps(
            {"id": "me/slug", "is_private": private, "enable_gpu": True}))
        return "kern"

    def test_s1_decision_required(self):
        base = dict(kind="kaggle_submit", competition="c", kernel="me/slug", kernel_version=1,
                    file="submission.parquet", message="m", cmd=None, log=None,
                    est_mem_gb=None, est_cores=None)
        errs, _ = expq.validate(self.req(**base), self.cfg)
        self.assertTrue(any("s1_decision" in e for e in errs))
        errs, _ = expq.validate(self.req(s1_decision=False, **base), self.cfg)
        self.assertTrue(errs)
        errs, _ = expq.validate(self.req(s1_decision=True, **base), self.cfg)
        self.assertEqual(errs, [])

    def test_public_kernel_refused(self):
        kd = self.kdir(private=False)
        errs, _ = expq.validate(self.req(kind="kaggle_kernel", kernel_dir=kd, download_dir="o",
                                         cmd=None, log=None, est_mem_gb=None, est_cores=None), self.cfg)
        self.assertTrue(any("is_private" in e for e in errs))

    def test_kernel_flow(self):
        kd = self.kdir()
        jid = self.drop(kind="kaggle_kernel", kernel_dir=kd, download_dir="out_k", cmd=None, log=None,
                        outputs=["out_k/result.txt"], done_marker="ALL DONE", est_mem_gb=None, est_cores=None)
        self.assertTrue(self.wait(lambda: self.status(jid) == "done"))
        calls = self.calls.read_text()
        self.assertIn("kernels push", calls)
        self.assertIn("kernels output me/slug", calls)
        self.assertNotIn("competitions submit", calls)

    def test_kernel_error_status_fails(self):
        os.environ["FAKE_STATUS"] = "ERROR"
        kd = self.kdir()
        jid = self.drop(kind="kaggle_kernel", kernel_dir=kd, download_dir="o2", cmd=None, log=None,
                        est_mem_gb=None, est_cores=None)
        self.assertTrue(self.wait(lambda: self.status(jid) == "failed"))
        self.assertIn("error", self.q.jobs[jid]["reason"])

    def test_gpu_kernel_one_at_a_time(self):
        os.environ["FAKE_STATUS"] = "RUNNING"
        kd = self.kdir()
        a = self.drop(kind="kaggle_kernel", kernel_dir=kd, download_dir="a", cmd=None, log=None,
                      est_mem_gb=None, est_cores=None)
        b = self.drop(kind="kaggle_kernel", kernel_dir=kd, download_dir="b", cmd=None, log=None,
                      est_mem_gb=None, est_cores=None)
        for _ in range(3):
            self.q.tick()
        self.assertEqual(self.status(a), "running")
        self.assertEqual(self.status(b), "queued")
        self.assertEqual(self.calls.read_text().count("kernels push"), 1)

    def test_submit_flow_and_notification(self):
        jid = self.drop(kind="kaggle_submit", s1_decision=True, competition="name-that-llm",
                        kernel="me/slug", kernel_version=3, file="submission.parquet", message="v11 test",
                        cmd=None, log=None, est_mem_gb=None, est_cores=None)
        self.assertTrue(self.wait(lambda: self.status(jid) == "done"))
        call = self.calls.read_text()
        self.assertIn("competitions submit -c name-that-llm -k me/slug -v 3 -f submission.parquet -m v11 test", call)
        self.assertTrue(any("제출 내용" in n["subject"] and "v11 test" in n["body"] for n in self.notes()))

    def test_submit_daily_limit(self):
        self.cfg.max_daily_submits = 1
        mk = lambda: self.drop(kind="kaggle_submit", s1_decision=True, competition="c", kernel="me/s",
                               kernel_version=1, file="f", message="m", cmd=None, log=None,
                               est_mem_gb=None, est_cores=None)
        a, b = mk(), mk()
        self.q.tick()
        self.assertEqual(self.status(a), "done")
        self.assertEqual(self.status(b), "queued")
        self.assertIn("한도", self.q.jobs[b]["wait_reason"])


class TestScheduling(Base):
    def test_heavy_exclusive(self):
        h = self.drop(cmd="sleep 3", est_mem_gb=8)
        l1 = self.drop(cmd="sleep 0.2")
        self.q.tick()
        self.assertEqual(self.status(h), "running")
        self.assertEqual(self.status(l1), "queued")
        self.assertTrue(self.wait(lambda: self.status(l1) == "done"))
        self.assertLessEqual(self.q.jobs[h]["ended_at"], self.q.jobs[l1]["started_at"] + 0.5)

    def test_heavy_waits_for_running_and_blocks_new_light(self):
        a = self.drop(cmd="sleep 2")
        self.q.tick()
        h = self.drop(cmd="echo h", est_cores=4)
        c = self.drop(cmd="echo c")
        self.q.tick()
        self.assertEqual(self.status(a), "running")
        self.assertEqual(self.status(h), "queued")
        self.assertEqual(self.status(c), "queued")  # 무거운 작업이 head이므로 새 가벼운 작업도 대기
        self.assertTrue(self.wait(lambda: self.status(c) == "done"))
        self.assertGreaterEqual(self.q.jobs[h]["started_at"], self.q.jobs[a]["ended_at"] - 0.01)

    def test_light_concurrent_and_core_cap(self):
        ids = [self.drop(cmd="sleep 2", est_cores=2) for _ in range(3)]
        self.q.tick()
        st = [self.status(i) for i in ids]
        self.assertEqual(st, ["running", "running", "queued"])

    def test_memory_gate(self):
        self.set_mem(4)  # 4 - 3 = 1 < 2
        a = self.drop(cmd="echo a", est_mem_gb=3)
        self.q.tick()
        self.assertEqual(self.status(a), "queued")
        self.assertIn("메모리 부족", self.q.jobs[a]["wait_reason"])
        self.set_mem(5.5)  # 5.5 - 3 >= 2
        self.assertTrue(self.wait(lambda: self.status(a) == "done"))

    def test_fifo_head_blocks_followers(self):
        self.set_mem(4)
        a = self.drop(cmd="echo a", est_mem_gb=3)
        b = self.drop(cmd="echo b", est_mem_gb=0.1)
        self.q.tick()
        self.assertEqual(self.status(b), "queued")


class TestJudgement(Base):
    def run_job(self, **kw):
        jid = self.drop(**kw)
        self.assertTrue(self.wait(lambda: self.status(jid) in ("done", "failed")))
        return self.q.jobs[jid]

    def test_done_with_markers_outputs_rss(self):
        j = self.run_job(cmd="echo START; echo ALL_OK; echo data > res.txt", outputs=["res.txt"],
                         done_marker="ALL_OK", fail_marker="BOOM")
        self.assertEqual(j["status"], "done", j.get("reason"))
        self.assertEqual(j["done_line"], "ALL_OK")
        self.assertTrue(j["max_rss_kb"] is None or j["max_rss_kb"] > 0)
        n = [x for x in self.notes() if x["subject"].endswith("done")][0]
        self.assertIn("res.txt", n["body"])
        self.assertIn("ALL_OK", n["body"])
        self.assertIn("걸린 시간", n["body"])
        self.assertEqual(n["to"], "dispatch:ctx_abc")

    def test_exit_code(self):
        j = self.run_job(cmd="echo x; exit 3")
        self.assertEqual(j["status"], "failed")
        self.assertIn("종료 코드 3", j["reason"])

    def test_done_marker_missing(self):
        j = self.run_job(cmd="echo x", done_marker="NEVER")
        self.assertEqual(j["status"], "failed")
        self.assertIn("완료 문자열 없음", j["reason"])

    def test_fail_marker(self):
        j = self.run_job(cmd="echo BOOM_HERE", fail_marker="BOOM")
        self.assertEqual(j["status"], "failed")
        self.assertIn("실패 문자열", j["reason"])

    def test_traceback(self):
        j = self.run_job(cmd="echo 'Traceback (most recent call last):'; echo err")
        self.assertEqual(j["status"], "failed")
        self.assertIn("Traceback", j["reason"])
        n = [x for x in self.notes() if x["subject"].endswith("failed")][0]
        self.assertIn("로그 끝 30줄", n["body"])
        self.assertIn("err", n["body"])

    def test_missing_output(self):
        j = self.run_job(cmd="echo x", outputs=["nope.txt"])
        self.assertEqual(j["status"], "failed")
        self.assertIn("산출물 없음", j["reason"])

    def test_stale_output(self):
        (self.root / "old.txt").write_text("old")
        old = time.time() - 3600
        os.utime(self.root / "old.txt", (old, old))
        j = self.run_job(cmd="echo x", outputs=["old.txt"])
        self.assertEqual(j["status"], "failed")
        self.assertIn("실행 전", j["reason"])

    def test_command_text_not_matched_as_marker(self):
        # /usr/bin/time -v가 찍는 "Command being timed" 줄은 마커 검색에서 제외
        j = self.run_job(cmd="true  # NEEDLE", fail_marker="NEEDLE")
        self.assertEqual(j["status"], "done", j.get("reason"))


class TestRestartAndKill(Base):
    def test_reattach_after_restart(self):
        jid = self.drop(cmd="sleep 2; echo FIN", done_marker="FIN")
        self.q.tick()
        pid = self.q.jobs[jid]["pid"]
        q2 = expq.Queue(self.cfg, log=lambda m: None)  # 데몬 재시작 흉내
        self.assertEqual(q2.jobs[jid]["pid"], pid)
        q2.tick()
        self.assertEqual(q2.jobs[jid]["status"], "running")
        end = time.time() + 90
        while time.time() < end and q2.jobs[jid]["status"] == "running":
            time.sleep(0.3)
            q2.tick()
        self.assertEqual(q2.jobs[jid]["status"], "done", q2.jobs[jid].get("reason"))

    def test_timeout_kills_only_own_job(self):
        bystander = subprocess.Popen(["sleep", "30"], start_new_session=True)
        try:
            jid = self.drop(cmd="sleep 30", timeout_h=0.0003)
            self.assertTrue(self.wait(lambda: self.status(jid) == "failed"))
            self.assertIn("timeout", self.q.jobs[jid]["reason"])
            self.assertIsNone(bystander.poll())
            self.assertIsNone(proc_alive := (None if expq.proc_start(self.q.jobs[jid]["pid"]) is None else 1))
        finally:
            bystander.kill()
            bystander.wait()

    def test_timeout_kills_process_group_children(self):
        jid = self.drop(cmd="sleep 40 & wait", timeout_h=0.0003)
        self.assertTrue(self.wait(lambda: self.status(jid) == "failed"))

    def test_pid_reuse_not_killed(self):
        stranger = subprocess.Popen(["sleep", "30"], start_new_session=True)
        try:
            jid = self.drop(cmd="sleep 30", timeout_h=0.0003)
            self.q.tick()
            real = self.q.jobs[jid]
            os.killpg(real["pid"], signal.SIGKILL)
            time.sleep(0.3)
            # 상태를 낯선 프로세스의 PID로 바꿔치기한다 (PID 재사용 상황)
            real["pid"] = stranger.pid
            self.q.tick()
            self.assertEqual(self.status(jid), "failed")
            self.assertIsNone(stranger.poll())
        finally:
            stranger.kill()
            stranger.wait()

    def test_cancel_queued_and_running(self):
        a = self.drop(cmd="sleep 30")
        self.q.tick()
        self.assertEqual(self.status(a), "running")
        self.set_mem(2)
        b = self.drop(cmd="echo b", est_mem_gb=1)
        self.q.tick()
        self.assertEqual(self.status(b), "queued")
        (self.cfg.cancel_dir / b).write_text("")
        (self.cfg.cancel_dir / a).write_text("")
        self.q.tick()
        self.assertEqual(self.status(b), "cancelled")
        self.assertEqual(self.status(a), "cancelled")
        self.assertIsNone(expq.proc_start(self.q.jobs[a]["pid"]))


class TestNotify(Base):
    def test_queued_and_running_notifications(self):
        jid = self.drop(cmd="sleep 1", requester_run="run_9")
        self.q.tick()
        subs = [n["subject"] for n in self.notes()]
        self.assertTrue(any(s.endswith("queued") for s in subs))
        self.assertTrue(any(s.endswith("running") for s in subs))
        self.assertTrue(all(n["run"] == "run_9" for n in self.notes()))

    def test_orca_command_and_retry(self):
        fake = Path(self.tmp.name) / "fakeorca"
        cnt = Path(self.tmp.name) / "orca_calls"
        fake.write_text(f'#!/usr/bin/env bash\necho "$@" >> {cnt}\n'
                        f'[ $(wc -l < {cnt}) -ge 2 ] && exit 0\necho fail >&2; exit 1\n')
        fake.chmod(0o755)
        cfg = expq.Config(state_dir=str(self.state), repo_root=str(self.root), orca=str(fake),
                          kaggle=str(self.kaggle), meminfo=str(self.meminfo), notify_backoff=0)
        cfg.notify_file = None
        q = expq.Queue(cfg, log=lambda m: None)
        q.notify_raw("ctx_q", "제목 queued", "본문", run="run_1")
        q.flush_outbox()
        self.assertEqual(len(q.state["outbox"]), 1)  # 첫 시도 실패, 남음
        q.flush_outbox()
        self.assertEqual(q.state["outbox"], [])
        line = cnt.read_text().splitlines()[0]
        self.assertIn("orchestration send --to dispatch:ctx_q --type status --subject 제목 queued --body 본문 --run run_1", line)

    def test_notify_failure_never_crashes(self):
        cfg = expq.Config(state_dir=str(self.state), repo_root=str(self.root),
                          orca="/nonexistent/orca", meminfo=str(self.meminfo), notify_backoff=0)
        cfg.notify_file = None
        q = expq.Queue(cfg, log=lambda m: None)
        q.notify_raw("ctx_q", "s", "b")
        for _ in range(10):
            q.flush_outbox()
        self.assertEqual(q.state["outbox"], [])  # 횟수 초과로 포기


class TestDaemonLock(Base):
    def test_single_instance(self):
        fd = expq.acquire_lock(self.cfg)
        try:
            self.assertIsNone(expq.acquire_lock(self.cfg))
            self.assertEqual(expq.daemon_running(self.cfg), os.getpid())
        finally:
            os.close(fd)
        self.assertIsNone(expq.daemon_running(self.cfg))

    def test_queue_md_rendered(self):
        self.drop(cmd="echo a|b")
        self.q.tick()
        txt = self.cfg.queue_md.read_text()
        self.assertIn("| 요청 시각 | 요청자(이름, dispatch id) | 종류 |", txt)
        self.assertIn("ctx_abc", txt)


if __name__ == "__main__":
    unittest.main()
