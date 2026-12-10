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
expq.ALLOW["own_accounts"].append("me")  # 테스트 커널 계정 me/slug를 우리 계정으로 봄


FAKE_KAGGLE = r'''#!/usr/bin/env bash
echo "$@" >> "$FAKE_KAGGLE_CALLS"
if [ -n "$FAKE_AUTH_FAIL" ]; then echo "Authentication required to call the Kaggle API."; exit 1; fi
case "$1 $2" in
  "kernels push") echo "Kernel version 1 successfully pushed." ;;
  "kernels status") echo "x has status \"KernelWorkerStatus.${FAKE_STATUS:-COMPLETE}\"" ;;
  "kernels output")
    d=""; while [ $# -gt 0 ]; do [ "$1" = "-p" ] && d="$2"; shift; done
    mkdir -p "$d"; echo "ALL DONE" > "$d/k.log"; echo r > "$d/result.txt"
    if [ -n "$FAKE_OLD_MTIME" ]; then touch -d "2020-01-01" "$d/k.log" "$d/result.txt"; fi ;;
  "competitions submit")
    if [ -n "$FAKE_SUBMIT_REF_ONLY" ]; then echo "Submission ref: 59100395"; echo "4 submissions remaining today.";
    else echo "Successfully submitted to Name that LLM"; echo "Submission ref: 123"; fi ;;
  "competitions submission-limits") echo "Submissions today: 0"; echo "Lifetime submissions: 9"; echo "Remaining today: ${FAKE_REMAINING:-5}" ;;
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
        os.environ.pop("FAKE_AUTH_FAIL", None)
        os.environ.pop("FAKE_REMAINING", None)
        os.environ.pop("FAKE_OLD_MTIME", None)
        os.environ.pop("FAKE_SUBMIT_REF_ONLY", None)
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

    def kmeta(self, **kw):
        d = self.root / "kern2"
        d.mkdir(exist_ok=True)
        m = {"id": "me/slug", "is_private": True, "enable_gpu": True}
        m.update(kw)
        (d / "kernel-metadata.json").write_text(json.dumps(m))
        return expq.validate(self.req(kind="kaggle_kernel", kernel_dir="kern2", download_dir="o",
                                      cmd=None, log=None, est_mem_gb=None, est_cores=None), self.cfg)[0]

    def test_sources_allowlist(self):
        # 해제 전(닫힌) 규칙을 시험한다: 실제 파일의 open_sources_from과 상관없게 미래 시각 사본을 쓴다(12-09 14:2x 앞당김)
        old_file = expq.ALLOW_FILE
        a = json.loads(old_file.read_text(encoding="utf-8"))
        a["open_sources_from"] = "2999-01-01T00:00:00+09:00"
        f = self.root / "allow_closed.json"
        f.write_text(json.dumps(a))
        expq.ALLOW_FILE = f
        self.addCleanup(setattr, expq, "ALLOW_FILE", old_file)
        # 같은 계정·대회·베이스 모델·공개 데이터 목록은 통과
        self.assertEqual(self.kmeta(dataset_sources=["me/w", "crtproduction/name-that-llm-open-pool"],
                                    kernel_sources=["me/k"], competition_sources=["name-that-llm"],
                                    model_sources=["qwen-lm/qwen-3/Transformers/8b-base/1"]), [])
        # 남이 학습한 가중치(데이터셋·커널·모델)는 거절 (사용자 결정 12-04)
        for kw in ({"dataset_sources": ["dhruvtibarewal/nlm-l24-adapters-v5"]},
                   {"kernel_sources": ["lucasboesen/name-that-llm-train-lora24-s7"]},
                   {"model_sources": ["alexchilton/llama-3-1-8b-base/Transformers/default/1"]},
                   {"model_sources": ["qwen-lm/qwen-3/Transformers/8b-base-evil/1"]},
                   {"competition_sources": ["other-comp"]}):
            errs = self.kmeta(**kw)
            self.assertTrue(any("허용 목록 밖" in e for e in errs), (kw, errs))

    def test_sources_open_after_time(self):
        # 사용자 결정 12-08: open_sources_from 시각 뒤에는 남의 dataset·kernel·model 출처 허용, 대회 출처·제출 계정 규칙은 그대로
        old_file = expq.ALLOW_FILE
        foreign = dict(dataset_sources=["dhruvtibarewal/nlm-l24-adapters-v5", "jinghengwu/ntl-glm53-iq3xxs-segs-a"],
                       kernel_sources=["estopadilla/ntl-glm-prefix-ab"],
                       model_sources=["alexchilton/llama-3-1-8b-base/Transformers/default/1"])
        try:
            for when, opened in (("2999-01-01T00:00:00+09:00", False), ("2020-01-01T00:00:00+09:00", True), (None, False), ("2020-01-01T00:00:00", False)):
                f = self.root / f"allow_{opened}_{when}.json"
                a = json.loads(old_file.read_text(encoding="utf-8"))
                a.pop("open_sources_from", None)
                if when:
                    a["open_sources_from"] = when
                f.write_text(json.dumps(a))
                expq.ALLOW_FILE = f
                errs = self.kmeta(**foreign)
                self.assertEqual(errs == [], opened, (when, errs))
                self.assertEqual(expq.sources_open(), opened, when)
                self.assertEqual(len(expq.check_sources({"id": "me/slug", **foreign}, ignore_open=True)), 4)
                errs = self.kmeta(competition_sources=["other-comp"])
                self.assertTrue(any("허용 목록 밖" in e for e in errs), (when, errs))
                errs, _ = expq.validate(self.req(kind="kaggle_submit", competition="c", kernel_version=1, s1_decision=True,
                                                 file="submission.parquet", message="m", cmd=None, log=None, est_mem_gb=None,
                                                 est_cores=None, kernel="lightningv08/0-730-x"), self.cfg)
                self.assertTrue(any("우리 계정" in e for e in errs))
        finally:
            expq.ALLOW_FILE = old_file

    def test_submit_other_account_refused(self):
        base = dict(kind="kaggle_submit", competition="c", kernel_version=1, s1_decision=True,
                    file="submission.parquet", message="m", cmd=None, log=None,
                    est_mem_gb=None, est_cores=None)
        errs, _ = expq.validate(self.req(kernel="lightningv08/0-730-x", **base), self.cfg)
        self.assertTrue(any("우리 계정" in e for e in errs))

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

    def test_kernel_output_with_server_mtime_is_done(self):
        # kaggle kernels output은 파일 시각을 서버 시각(실행 전)으로 둔다. 그래도 done이어야 한다.
        os.environ["FAKE_OLD_MTIME"] = "1"
        kd = self.kdir()
        jid = self.drop(kind="kaggle_kernel", kernel_dir=kd, download_dir="out_old", cmd=None, log=None,
                        outputs=["out_old/result.txt"], done_marker="ALL DONE", est_mem_gb=None, est_cores=None)
        self.assertTrue(self.wait(lambda: self.status(jid) in ("done", "failed")))
        self.assertEqual(self.status(jid), "done", self.q.jobs[jid].get("reason"))

    def test_submit_ref_only_output_is_done(self):
        # 새 kaggle CLI는 'Successfully submitted' 없이 'Submission ref: <번호>'만 찍는다.
        os.environ["FAKE_SUBMIT_REF_ONLY"] = "1"
        jid = self.drop(kind="kaggle_submit", s1_decision=True, competition="name-that-llm",
                        kernel="me/slug", kernel_version=1, file="submission.parquet", message="m",
                        cmd=None, log=None, est_mem_gb=None, est_cores=None)
        self.assertTrue(self.wait(lambda: self.status(jid) in ("done", "failed")))
        self.assertEqual(self.status(jid), "done", self.q.jobs[jid].get("reason"))
        self.assertIn("Submission ref: 59100395", self.q.jobs[jid].get("done_line") or "")

    def test_kernel_error_status_fails(self):
        os.environ["FAKE_STATUS"] = "ERROR"
        kd = self.kdir()
        jid = self.drop(kind="kaggle_kernel", kernel_dir=kd, download_dir="o2", cmd=None, log=None,
                        est_mem_gb=None, est_cores=None)
        self.assertTrue(self.wait(lambda: self.status(jid) == "failed"))
        self.assertIn("error", self.q.jobs[jid]["reason"])

    def test_gpu_kernel_two_at_a_time(self):
        os.environ["FAKE_STATUS"] = "RUNNING"
        kd = self.kdir()
        mk = lambda d: self.drop(kind="kaggle_kernel", kernel_dir=kd, download_dir=d, cmd=None, log=None,
                                 est_mem_gb=None, est_cores=None)
        a, b, c = mk("a"), mk("b"), mk("c")
        for _ in range(3):
            self.q.tick()
        self.assertEqual(expq.KAGGLE_GPU_SLOTS, 2)
        self.assertEqual(self.status(a), "running")
        self.assertEqual(self.status(b), "running")
        self.assertEqual(self.status(c), "queued")
        self.assertIn("동시에 2개", self.q.jobs[c]["wait_reason"])
        self.assertEqual(self.calls.read_text().count("kernels push"), 2)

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
        pidf = self.root / "child.pid"
        jid = self.drop(cmd=f"sleep 40 & echo $! > {pidf}; wait", timeout_h=0.0003)
        self.assertTrue(self.wait(lambda: self.status(jid) == "failed"))
        child = int(pidf.read_text())
        self.assertIsNone(expq.proc_start(child))  # 손자 프로세스까지 그룹째 종료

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
        bodies = Path(self.tmp.name) / "orca_bodies"
        # --body-file 내용을 따로 남기고, 두 번째 호출부터 성공
        fake.write_text(f'#!/usr/bin/env bash\necho "$@" >> {cnt}\n'
                        f'while [ $# -gt 0 ]; do [ "$1" = --body-file ] && cat "$2" >> {bodies}; shift; done\n'
                        f'[ $(wc -l < {cnt}) -ge 2 ] && {{ echo messageId=msg_x; exit 0; }}\n'
                        'echo fail >&2; exit 1\n')
        fake.chmod(0o755)
        cfg = expq.Config(state_dir=str(self.state), repo_root=str(self.root), orca=str(fake),
                          kaggle=str(self.kaggle), meminfo=str(self.meminfo), notify_backoff=0,
                          orca_from="term_test")
        cfg.notify_file = None
        q = expq.Queue(cfg, log=lambda m: None)
        q.notify_raw("ctx_q", "제목 queued", "본문\n둘째 줄", run="run_1")
        q.flush_outbox()
        self.assertEqual(len(q.state["outbox"]), 1)  # 첫 시도 실패, 남음
        self.assertIn("fail", q.state["last_notify_error"])
        q.flush_outbox()
        self.assertEqual(q.state["outbox"], [])
        line = cnt.read_text().splitlines()[0]
        self.assertRegex(line, r"^orchestration send --to dispatch:ctx_q --type status --subject 제목 queued "
                               r"--body-file \S+\.txt --from term_test --run run_1$")
        self.assertEqual(bodies.read_text(), "본문\n둘째 줄본문\n둘째 줄")
        self.assertEqual(list((self.state / "outbox").glob("*")), [])  # 본문 임시 파일은 지움

    def test_notify_to_override_and_order_per_recipient(self):
        fake = Path(self.tmp.name) / "fakeorca2"
        cnt = Path(self.tmp.name) / "orca_calls2"
        # 첫 호출만 실패
        fake.write_text(f'#!/usr/bin/env bash\necho "$@" >> {cnt}\n'
                        f'[ $(wc -l < {cnt}) -ge 2 ] && exit 0\nexit 1\n')
        fake.chmod(0o755)
        cfg = expq.Config(state_dir=str(self.state), repo_root=str(self.root), orca=str(fake),
                          meminfo=str(self.meminfo), notify_backoff=0, orca_from="term_test",
                          notify_to="run:run_test")
        cfg.notify_file = None
        q = expq.Queue(cfg, log=lambda m: None)
        q.notify_raw("ctx_a", "A queued", "1", run="run_9")
        q.notify_raw("ctx_a", "A running", "2")
        q.notify_raw("ctx_b", "B queued", "3")
        q.flush_outbox()
        calls = cnt.read_text().splitlines()
        # A queued 실패 -> A running은 순서를 지키려고 미룸, B는 보냄
        self.assertEqual(len(calls), 2)
        self.assertIn("--subject B queued", calls[1])
        self.assertTrue(all("--to run:run_test" in c and "--run" not in c for c in calls))
        q.flush_outbox()
        calls = cnt.read_text().splitlines()
        self.assertIn("--subject A queued", calls[2])
        self.assertIn("--subject A running", calls[3])
        self.assertEqual(q.state["outbox"], [])

    def test_consumer_fenced_dropped_at_once(self):
        fake = Path(self.tmp.name) / "fakeorca_fenced"
        cnt = Path(self.tmp.name) / "orca_calls_fenced"
        # 첫 호출만 consumer_fenced로 실패, 그 뒤는 성공
        fake.write_text(f'#!/usr/bin/env bash\necho "$@" >> {cnt}\n'
                        f'[ $(wc -l < {cnt}) -ge 2 ] && exit 0\n'
                        'echo "error: consumer_fenced: worker-start needs the coordinator bound to the Run" >&2\n'
                        'exit 1\n')
        fake.chmod(0o755)
        cfg = expq.Config(state_dir=str(self.state), repo_root=str(self.root), orca=str(fake),
                          meminfo=str(self.meminfo), notify_backoff=0, orca_from="term_test")
        cfg.notify_file = None
        q = expq.Queue(cfg, log=lambda m: None)
        q.notify_raw("ctx_gone", "K2 done", "1")
        q.notify_raw("ctx_gone", "K2 after", "2")
        q.flush_outbox()
        self.assertEqual(q.state["outbox"], [])  # 버림 + 같은 수신자 뒤 알림은 막히지 않고 보냄
        self.assertFalse(q.state.get("last_notify_error"))
        self.assertEqual(q.state["dropped"][-1]["reason"], "consumer_fenced")
        self.assertEqual(q.state["dropped"][-1]["subject"], "K2 done")
        self.assertEqual(len(cnt.read_text().splitlines()), 2)

    def test_long_body_truncated(self):
        self.q.notify_raw("ctx_a", "s", "x" * 100000)
        self.assertLessEqual(len(self.q.state["outbox"][0]["body"]), expq.BODY_MAX + 50)

    def test_notify_failure_never_crashes(self):
        cfg = expq.Config(state_dir=str(self.state), repo_root=str(self.root),
                          orca="/nonexistent/orca", meminfo=str(self.meminfo), notify_backoff=0)
        cfg.notify_file = None
        q = expq.Queue(cfg, log=lambda m: None)
        q.notify_raw("ctx_q", "s", "b")
        for _ in range(cfg.notify_max_attempts):
            q.flush_outbox()
        self.assertEqual(q.state["outbox"], [])  # 횟수 초과로 포기
        self.assertEqual(len(q.state["dropped"]), 1)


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


class TestSafety(Base):
    """데몬이 만들지 않은 파일을 지우거나 덮어쓰지 않는지."""

    def test_default_table_is_cpu_queue_md_not_s4_queue_md(self):
        for k in ("EXPQ_STATE_DIR", "EXPQ_QUEUE_MD"):
            os.environ.pop(k, None)
        cfg = expq.Config(repo_root=str(self.root))
        self.assertEqual(cfg.queue_md, self.root / "out/orchestration/cpu_queue.md")
        cfg = expq.Config(repo_root=str(self.root), state_dir=str(self.state), queue_md="x/t.md")
        self.assertEqual(cfg.queue_md, self.root / "x/t.md")

    def test_foreign_table_not_overwritten(self):
        foreign = self.root / "queue.md"
        foreign.write_text("S4가 손으로 쓰는 표\n| a |\n")
        self.cfg.queue_md = foreign
        self.drop(cmd="echo a")
        self.q.tick()
        self.assertEqual(foreign.read_text(), "S4가 손으로 쓰는 표\n| a |\n")
        own = self.root / "own.md"
        self.cfg.queue_md = own
        self.q.dirty = True
        self.q.tick()
        self.assertIn(expq.MD_MARK, own.read_text().splitlines()[0])
        self.q.dirty = True
        self.q.tick()  # 자기가 만든 표는 다시 씀
        self.assertIn("작업 id", own.read_text())

    def test_existing_log_kept_and_old_markers_ignored(self):
        lp = self.root / "logs/x.log"
        lp.parent.mkdir()
        lp.write_text("지난 실행 ALL_OK\nTraceback (most recent call last):\n")
        jid = self.drop(cmd="echo new run", log="logs/x.log", done_marker="ALL_OK")
        self.assertTrue(self.wait(lambda: self.status(jid) in ("done", "failed")))
        txt = lp.read_text()
        self.assertTrue(txt.startswith("지난 실행 ALL_OK\n"))  # 지우지 않고 덧붙임
        self.assertIn("new run", txt)
        r = self.q.jobs[jid]["reason"]
        self.assertIn("완료 문자열 없음", r)  # 지난 실행의 ALL_OK는 세지 않음
        self.assertNotIn("Traceback", r)

    def test_log_suffix_required(self):
        errs, _ = expq.validate(self.req(log="EXPERIMENTS.md"), self.cfg)
        self.assertTrue(any("확장자" in e for e in errs))

    def test_cancel_path_traversal_refused(self):
        victim = self.root / "victim.md"
        victim.write_text("keep")
        rc = expq.main(["--state-dir", str(self.state), "--repo-root", str(self.root),
                        "--dry-run-notify", "cancel", "../../repo/victim.md"])
        self.assertEqual(rc, 2)
        self.assertEqual(victim.read_text(), "keep")

    def test_download_dir_must_be_empty(self):
        d = self.root / "kern"
        d.mkdir()
        (d / "kernel-metadata.json").write_text(json.dumps({"id": "me/s", "is_private": True}))
        (self.root / "prev").mkdir()
        (self.root / "prev/oof.npz").write_text("old")
        errs, _ = expq.validate(self.req(kind="kaggle_kernel", kernel_dir="kern", download_dir="prev",
                                         cmd=None, log=None, est_mem_gb=None, est_cores=None), self.cfg)
        self.assertTrue(any("download_dir" in e for e in errs))
        errs, _ = expq.validate(self.req(kind="kaggle_kernel", kernel_dir="kern", download_dir="new_dir",
                                         cmd=None, log=None, est_mem_gb=None, est_cores=None), self.cfg)
        self.assertEqual(errs, [])


class TestRobustness(Base):
    def test_state_saved_right_after_launch(self):
        jid = self.drop(cmd="sleep 2")
        self.q.intake()
        self.q.schedule()  # 저장 없이 죽었다고 가정: tick 끝까지 가지 않음
        q2 = expq.Queue(self.cfg, log=lambda m: None)
        self.assertEqual(q2.jobs[jid]["status"], "running")
        self.assertEqual(q2.jobs[jid]["pid"], self.q.jobs[jid]["pid"])

    def test_corrupt_state_daemon_refuses(self):
        self.cfg.state_file.write_text("{broken")
        with self.assertRaises(expq.StateError):
            expq.Queue(self.cfg, log=lambda m: None, strict=True)
        expq.Queue(self.cfg, log=lambda m: None)  # status용은 그대로 열림
        rc = expq.main(["--state-dir", str(self.state), "--repo-root", str(self.root),
                        "--dry-run-notify", "daemon", "--once"])
        self.assertEqual(rc, 3)
        self.assertEqual(self.cfg.state_file.read_text(), "{broken")  # 덮어쓰지 않음

    def test_request_filename_reused_with_new_content(self):
        p = self.cfg.requests / "hand.json"
        p.write_text(json.dumps(self.req(cmd="echo one")))
        self.q.tick()
        p.write_text(json.dumps(self.req(cmd="echo two")))
        self.q.tick()
        cmds = sorted(j["cmd"] for j in self.q.jobs.values())
        self.assertEqual(cmds, ["echo one", "echo two"])
        self.assertEqual(len(list((self.cfg.requests / "accepted").glob("hand*.json"))), 2)

    def test_submit_duplicate_job_id_gets_suffix(self):
        f = Path(self.tmp.name) / "r.json"
        f.write_text(json.dumps(dict(self.req(), job_id="same")))
        base = [sys.executable, str(Path(expq.__file__)), "--state-dir", str(self.state),
                "--repo-root", str(self.root), "--dry-run-notify"]
        ids = [subprocess.run(base + ["submit", "--file", str(f)], capture_output=True, text=True).stdout.strip()
               for _ in range(2)]
        self.assertEqual(ids, ["same", "same-2"])
        self.q.tick()
        self.assertEqual(sorted(self.q.jobs), ["same", "same-2"])

    def test_memory_reserve_for_running_jobs(self):
        self.set_mem(6)
        a = self.drop(cmd="sleep 5", est_mem_gb=3)
        self.q.tick()
        self.assertEqual(self.status(a), "running")
        # MemAvailable 6 - (a의 예상 3 - 지금 RSS 거의 0) - 1.5 < 2
        b = self.drop(cmd="echo b", est_mem_gb=1.5)
        self.q.tick()
        self.assertEqual(self.status(b), "queued")
        self.assertIn("실행 중 작업 몫", self.q.jobs[b]["wait_reason"])

    def test_daemon_refuses_without_sender_handle(self):
        env = {k: v for k, v in os.environ.items()
               if k not in ("ORCA_TERMINAL_HANDLE", "EXPQ_ORCA_FROM", "EXPQ_NOTIFY_FILE")}
        p = subprocess.run([sys.executable, str(Path(expq.__file__)), "--state-dir", str(self.state),
                            "--repo-root", str(self.root), "daemon", "--once"],
                           capture_output=True, text=True, env=env)
        self.assertEqual(p.returncode, 2)
        self.assertIn("--orca-from", p.stderr)
        p = subprocess.run([sys.executable, str(Path(expq.__file__)), "--state-dir", str(self.state),
                            "--repo-root", str(self.root), "--dry-run-notify", "daemon", "--once"],
                           capture_output=True, text=True, env=env)
        self.assertEqual(p.returncode, 0, p.stderr)


class TestKaggleParsing(Base):
    def kdir(self):
        d = self.root / "kern"
        d.mkdir(exist_ok=True)
        (d / "kernel-metadata.json").write_text(json.dumps({"id": "me/slug", "is_private": True}))
        return "kern"

    def test_parse_real_status_lines(self):
        P = expq.Queue.parse_kernel_status
        self.assertEqual(P('me/k has status "KernelWorkerStatus.COMPLETE"\n'), "complete")
        self.assertEqual(P('me/k has status "KernelWorkerStatus.RUNNING"\n'), "running")
        self.assertEqual(P('me/k has status "KernelWorkerStatus.QUEUED"\n'), "running")
        self.assertEqual(P('me/k has status "KernelWorkerStatus.ERROR"\nFailure message: "x"\n'), "error")
        self.assertEqual(P('me/k has status "KernelWorkerStatus.CANCEL_ACKNOWLEDGED"\n'), "cancel")
        # 슬러그에 status, error가 들어가도 상태 문자열만 봄
        self.assertEqual(P('me/status-error-k has status "KernelWorkerStatus.RUNNING"\n'), "running")

    def test_auth_error_defers_push_then_runs(self):
        os.environ["FAKE_AUTH_FAIL"] = "1"
        jid = self.drop(kind="kaggle_kernel", kernel_dir=self.kdir(), download_dir="dl", cmd=None, log=None,
                        est_mem_gb=None, est_cores=None)
        self.q.tick()
        self.assertEqual(self.status(jid), "queued")
        self.assertIn("인증", self.q.jobs[jid]["wait_reason"])
        os.environ.pop("FAKE_AUTH_FAIL")
        self.assertTrue(self.wait(lambda: self.status(jid) == "done", timeout=30))

    def test_auth_error_defers_submit_without_counting(self):
        os.environ["FAKE_AUTH_FAIL"] = "1"
        jid = self.drop(kind="kaggle_submit", s1_decision=True, competition="c", kernel="me/s",
                        kernel_version=1, file="f", message="m", cmd=None, log=None,
                        est_mem_gb=None, est_cores=None)
        self.q.tick()
        self.assertEqual(self.status(jid), "queued")
        self.assertEqual(self.q.state["submits"], [])
        self.assertNotIn("competitions submit ", self.calls.read_text())
        os.environ.pop("FAKE_AUTH_FAIL")
        self.assertTrue(self.wait(lambda: self.status(jid) == "done", timeout=30))
        self.assertEqual(len(self.q.state["submits"]), 1)

    def test_remote_remaining_zero_blocks_submit(self):
        os.environ["FAKE_REMAINING"] = "0"
        jid = self.drop(kind="kaggle_submit", s1_decision=True, competition="c", kernel="me/s",
                        kernel_version=1, file="f", message="m", cmd=None, log=None,
                        est_mem_gb=None, est_cores=None)
        self.q.tick()
        self.assertEqual(self.status(jid), "queued")
        self.assertIn("남은 제출이 0회", self.q.jobs[jid]["wait_reason"])
        self.assertNotIn("competitions submit ", self.calls.read_text())

    def test_crash_during_push_not_repushed(self):
        jid = self.drop(kind="kaggle_kernel", kernel_dir=self.kdir(), download_dir="dl2", cmd=None, log=None,
                        est_mem_gb=None, est_cores=None)
        self.q.intake()
        job = self.q.jobs[jid]
        job.update({"status": "running", "pushed": False, "started_at": time.time()})
        self.q.tick()
        self.assertEqual(self.status(jid), "failed")
        self.assertNotIn("kernels push", self.calls.read_text() if self.calls.exists() else "")


if __name__ == "__main__":
    unittest.main()
