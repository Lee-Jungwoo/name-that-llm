"""v18-H6c R31: 12-10 00:00 KST A 커널을 Kaggle 대기열에서 지키는 세 하위 명령. r31_queue.sh가 부른다.

  clean [--yes] [--only SLUG_PREFIX] [--days N] [--dry-run]
      우리 계정(blkbeansoymilk)의 QUEUED·RUNNING 커널을 출력한다(최근 N일에 돈 것만 status 조회, 기본 3).
      --yes: 그중 슬러그가 'ntl-'로 시작하는 것만 `kaggle kernels delete -y`로 지우고, 같은 커널을 보던 expq 작업을
             `expq cancel`한다(안 하면 expq가 그 작업을 GPU 실행 중으로 들고 있어 다음 GPU 커널(A)을 막음).
             'ntl-' 밖의 것은 목록에만 적고 건드리지 않는다. 지우기 전 목록을 로그에 먼저 남긴다.
      --only: 지울 대상을 이 접두어로 시작하는 슬러그로 좁힘(예: A·A2 경주에서 진 쪽 하나만 지울 때).
      --dry-run: Kaggle 읽기(list·status)는 하고, 지우기·expq cancel은 명령만 출력.
  probe [--dry-run]
      입력 없는 T4 탐침 커널(틀 analysis_v16/K1_kaggle_probe/t4)을 새 슬러그 ntl-r31-probe-<MMDD-HHMM KST>로 만들고
      expq 요청서(kaggle_kernel, gpu는 메타데이터 그대로 true, timeout_h 0.4)를 써서 expq submit 한다.
      --dry-run: 틀·요청서를 out/v18/H6/r31_dry/ 아래에 만들고 expq validate만 한다(submit 없음).
  watch TARGET... [--minutes 20] [--interval 60] [--dry-run [--simulate STATUS]]
      TARGET = A | A2 | A3 (여럿이면 먼저 RUNNING이 되는 쪽을 알림). 상태를 interval초마다 보고
      RUNNING이 되면 다음 할 일(B0 두 판·B′, 진 쪽 지우기)을, minutes분 동안 QUEUED가 이어지면
      "A2를 내라" 한 줄과 명령을 출력한다. 스스로 아무것도 내지 않는다(S1이 냄).
      --dry-run: Kaggle을 부르지 않고 --simulate 상태(기본 QUEUED)로 한 바퀴 흉내.

모든 출력은 analysis_v18/H6_public/logs/r31_<명령>_<시각>[_dry].log 에도 남는다.
"""
import argparse
import csv
import datetime
import json
import re
import shlex
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
KG = ".venv/bin/kaggle"  # 모든 명령은 cwd=ROOT에서 돎(출력도 그대로 붙여 칠 수 있게 상대 경로)
PY = ".venv/bin/python"
EXPQ = [PY, "tools/exp_queue/expq.py"]
OWNER = "blkbeansoymilk"
OUR_PREFIX = "ntl-"
KST = datetime.timezone(datetime.timedelta(hours=9))
PROBE_TPL = ROOT / "analysis_v16/K1_kaggle_probe/t4"
STATUS_RE = re.compile(r'has status "([^"]+)"')

# A 갈래: 이름 → (슬러그, expq 작업 id, 요청서)
VARIANTS = {
    "A": ("ntl-v18-h6-a", "v18_h6_a_commit", "analysis_v18/H6_public/req/commit_A.json"),
    "A2": ("ntl-v18-h6-a2-s", "v18_h6_a2_commit", "analysis_v18/H6_public/req/commit_A2.json"),
    "A3": ("ntl-v18-h6-a3-s", "v18_h6_a3_commit", "analysis_v18/H6_public/req/commit_A3.json"),
}
NEXT = {"A": "A2", "A2": "A3", "A3": None}

LOG = None


def now_kst():
    return datetime.datetime.now(KST)


def out(msg=""):
    line = f"[{now_kst():%m-%d %H:%M:%S}] {msg}" if msg else ""
    print(line, flush=True)
    if LOG:
        with open(LOG, "a", encoding="utf-8") as f:
            f.write(line + "\n")


def sh(cmd, timeout=120):
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, cwd=str(ROOT),
                           stdin=subprocess.DEVNULL)
        return p.returncode, (p.stdout or "") + (p.stderr or "")
    except Exception as e:  # noqa
        return 127, f"실행 실패: {e}"


def q(cmd):
    return " ".join(shlex.quote(c) for c in cmd)


def kstatus(ref):
    rc, o = sh([KG, "kernels", "status", ref])
    m = STATUS_RE.search(o)
    if rc != 0 or not m:
        return "?", o.strip().splitlines()[-1] if o.strip() else f"rc {rc}"
    return m.group(1).split(".")[-1].upper(), ""


def expq_jobs():
    try:
        s = json.loads((ROOT / "out/orchestration/queue/state.json").read_text(encoding="utf-8"))
        return list(s.get("jobs", {}).values())
    except Exception:  # noqa
        return []


# ---------------- clean
def cmd_clean(a):
    rc, o = sh([KG, "kernels", "list", "-m", "--sort-by", "dateRun", "--page-size", "100", "--csv"])
    if rc != 0:
        out(f"kaggle kernels list 실패(rc {rc}): {o.strip()[-300:]}")
        return 2
    lines = o.strip().splitlines()
    i0 = next((i for i, ln in enumerate(lines) if ln.startswith("ref,")), 0)
    rows = [r for r in csv.reader(lines[i0 + 1:]) if len(r) >= 4]
    cutoff = datetime.datetime.now(datetime.timezone.utc).replace(tzinfo=None) - datetime.timedelta(days=a.days)
    recent = []
    for r in rows:
        try:
            t = datetime.datetime.strptime(r[3][:19], "%Y-%m-%d %H:%M:%S")
        except ValueError:
            t = None
        if t is None or t >= cutoff:
            recent.append((r[0], r[3][:16]))
    out(f"우리 계정 커널 {len(rows)}개 중 최근 {a.days}일에 돈 것 {len(recent)}개의 상태를 봅니다")
    live = []
    for ref, last in recent:
        st, err = kstatus(ref)
        if st in ("QUEUED", "RUNNING", "NEW_SCRIPT", "?"):
            live.append((ref, st, last, err))
    out(f"== QUEUED·RUNNING(또는 상태 모름) {len(live)}개 (마지막 실행 UTC) ==")
    targets = []
    for ref, st, last, err in live:
        slug = ref.split("/", 1)[1]
        ours = ref.split("/")[0].lower() == OWNER and slug.startswith(OUR_PREFIX)
        pick = ours and st != "?" and (not a.only or slug.startswith(a.only))
        why = "지울 대상" if pick else ("'ntl-' 밖 — 건드리지 않음" if not ours else
                                      ("상태 모름 — 건드리지 않음" if st == "?" else f"--only {a.only} 밖"))
        out(f"  {ref:48s} {st:9s} {last}  {why}{('  ' + err) if err else ''}")
        if pick:
            targets.append(ref)
    held = [j for j in expq_jobs() if j.get("kind") == "kaggle_kernel" and j.get("status") in ("queued", "running")]
    out(f"== expq가 들고 있는 Kaggle 작업 {len(held)}개 ==")
    cancels = []
    for j in held:
        hit = j.get("kernel") in targets
        out(f"  {j['job_id']:28s} {j['status']:8s} {j.get('kernel')}  {'같이 cancel' if hit else '그대로'}")
        if hit:
            cancels.append(j["job_id"])
    if not targets:
        out("지울 것 없음")
        return 0
    if not a.yes or a.dry_run:
        out(f"== {'[dry-run] ' if a.dry_run else ''}지우려면 --yes. 낼 명령 ==")
        for ref in targets:
            out("  " + q([KG, "kernels", "delete", "-y", ref]))
        for jid in cancels:
            out("  " + q(EXPQ + ["cancel", jid]))
        return 0
    out(f"== 지웁니다 {len(targets)}개 (목록은 위에 이미 기록) ==")
    bad = 0
    for ref in targets:
        rc, o = sh([KG, "kernels", "delete", "-y", ref])
        out(f"  delete {ref}: rc {rc} {o.strip()[-200:]}")
        bad += rc != 0
    for jid in cancels:
        rc, o = sh(EXPQ + ["cancel", jid])
        out(f"  expq cancel {jid}: rc {rc} {o.strip()[-200:]}")
        bad += rc != 0
    out("== 다시 확인 ==")
    for ref in targets:
        st, err = kstatus(ref)
        out(f"  {ref} → {st} {err}")
    return 1 if bad else 0


# ---------------- probe
def cmd_probe(a):
    stamp = now_kst().strftime("%m%d-%H%M")
    slug = f"ntl-r31-probe-{stamp}"
    jid = f"r31_probe_{stamp.replace('-', '_')}"
    base = ROOT / ("out/v18/H6/r31_dry" if a.dry_run else "analysis_v18/H6_public/r31_probe")
    kdir = base / f"kernel_{stamp}"
    kdir.mkdir(parents=True, exist_ok=True)
    meta = json.loads((PROBE_TPL / "kernel-metadata.json").read_text(encoding="utf-8"))
    meta.update({"id": f"{OWNER}/{slug}", "title": slug})
    meta.pop("docker_image", None)
    for k in ("dataset_sources", "kernel_sources", "competition_sources", "model_sources"):
        assert meta.get(k) == [], f"탐침 틀에 입력이 있습니다: {k}"
    (kdir / "kernel-metadata.json").write_text(json.dumps(meta, indent=1) + "\n", encoding="utf-8")
    (kdir / meta["code_file"]).write_bytes((PROBE_TPL / meta["code_file"]).read_bytes())
    req_a = json.loads((ROOT / VARIANTS["A"][2]).read_text(encoding="utf-8"))
    dl = f"out/v18/H6/r31_probe_out_{stamp}" + ("_dry" if a.dry_run else "")
    req = {
        "requester_name": "v18-H6c R31 탐침 (S1)",
        "requester_dispatch": a.dispatch or req_a["requester_dispatch"],
        "kind": "kaggle_kernel",
        "title": f"R31 23:30 입력 없는 T4 탐침 {slug} — Kaggle 대기열이 도는지 봄(외부 입력 0, 약 2분). "
                 "timeout_h 0.4: 00:00 전에 expq GPU 자리를 비움",
        "job_id": jid,
        "kernel_dir": str(kdir.relative_to(ROOT)),
        "download_dir": dl,
        "outputs": [f"{dl}/probe.log"],
        "done_marker": "PROBE DONE",
        "timeout_h": 0.4,
    }
    rpath = (base if a.dry_run else HERE / "req") / f"r31_probe_{stamp}.json"
    rpath.write_text(json.dumps(req, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    out(f"탐침 틀: {kdir.relative_to(ROOT)}  ({meta['id']}, {meta['machine_shape']}, enable_gpu {meta['enable_gpu']}, 입력 0)")
    out(f"요청서: {rpath.relative_to(ROOT)}  (작업 id {jid}, gpu 우회 없음, timeout_h 0.4)")
    sys.path.insert(0, str(ROOT / "tools/exp_queue"))
    import expq  # noqa: E402
    errs, _ = expq.validate(req, expq.Config(repo_root=str(ROOT)))
    out(f"expq validate: {'오류 0' if not errs else errs}")
    if errs:
        return 2
    gpu_held = [j["job_id"] for j in expq_jobs()
                if j.get("kind") == "kaggle_kernel" and j.get("status") == "running" and j.get("gpu")]
    if gpu_held:
        out(f"주의: expq GPU 자리를 {gpu_held}가 들고 있어 탐침은 그 뒤에 push됩니다 → 먼저 clean --yes")
    cmd = EXPQ + ["submit", "--file", str(rpath.relative_to(ROOT))]
    if a.dry_run:
        out("[dry-run] 낼 명령: " + q(cmd))
        return 0
    rc, o = sh(cmd)
    out(f"expq submit: rc {rc} {o.strip()}")
    out(f"상태 보기: {q([KG, 'kernels', 'status', meta['id']])}   (COMPLETE면 대기열 정상, 23:55에도 QUEUED면 "
        f"r31_queue.sh clean --only ntl-r31-probe --yes)")
    return rc


# ---------------- watch
def cmd_watch(a):
    names = a.targets
    for n in names:
        if n not in VARIANTS:
            out(f"알 수 없는 대상 {n} (A|A2|A3)")
            return 2
    refs = {n: f"{OWNER}/{VARIANTS[n][0]}" for n in names}
    out(f"watch {' '.join(f'{n}={refs[n]}' for n in names)} : {a.minutes}분, {a.interval}초마다"
        + (f"  [dry-run, 흉내 상태 {a.simulate}]" if a.dry_run else ""))
    t0 = time.time()
    first = True
    last = {}
    while True:
        for n in names:
            st, err = (a.simulate, "") if a.dry_run else kstatus(refs[n])
            if st != last.get(n) or first:
                out(f"  {n} {refs[n]}: {st} {err}")
            last[n] = st
            if st == "RUNNING" or st == "COMPLETE":
                return report_running(n, names)
            if st in ("ERROR", "CANCEL_REQUESTED", "CANCEL_ACKNOWLEDGED"):
                out(f">> {n}가 {st}입니다. 로그: {q([KG, 'kernels', 'logs', refs[n]])}  — S1 판단(design 10.3·5장)")
        first = False
        if a.dry_run or time.time() - t0 >= a.minutes * 60:
            break
        time.sleep(a.interval)
    return report_queued(names, a)


def report_running(n, names):
    slug, jid, _ = VARIANTS[n]
    out(f">> {n}({slug})가 먼저 RUNNING입니다. 이것을 씁니다(R31 '먼저 도는 쪽').")
    losers = [m for m in names if m != n]
    for m in losers:
        out(f"   진 쪽 {m} 지우기(S1): bash analysis_v18/H6_public/r31_queue.sh clean --only {VARIANTS[m][0]} --yes")
    if n != "A" or losers:
        held = {j["job_id"]: j for j in expq_jobs() if j.get("status") in ("queued", "running")}
        if jid not in held:
            out(f"   주의: expq가 {jid}를 보고 있지 않습니다 → 끝나면 손으로 받기: "
                f"{q([KG, 'kernels', 'output', f'{OWNER}/{slug}', '-p', f'out/v18/H6/kernel_out_{n}'])}")
    out("   다음(S1, R31: A RUNNING 뒤): "
        + q(EXPQ + ["submit", "--file", "analysis_v18/H6b_v17reader/req/b0_two.json"])
        + "  → B0 판정 뒤 B 또는 B′ "
        + q(EXPQ + ["submit", "--file", "analysis_v18/H6b_v17reader/req/commit_Bp.json"])
        + "  (B′는 GPU라 expq에서 A 다음 차례로 기다렸다 push됨)")
    return 0


def report_queued(names, a):
    cur = names[-1]
    nxt = NEXT[cur]
    if not nxt:
        out(f">> {a.minutes}분 넘게 QUEUED ({', '.join(names)}). 슬러그 여분 없음 — S1 결정(기다리기 또는 다른 시각).")
        return 3
    slug_n, jid_n, req_n = VARIANTS[nxt]
    out(f">> {cur}가 {a.minutes}분 넘게 QUEUED입니다 — {nxt}({slug_n})를 내라 (S1이 냄, 이 스크립트는 내지 않음):")
    out(f"   1) {q(EXPQ + ['cancel', VARIANTS[cur][1]])}   # expq GPU 자리 비움(Kaggle 쪽 {cur}는 QUEUED 그대로 둠)")
    out(f"   2) {q(EXPQ + ['submit', '--file', req_n])}")
    out(f"   3) bash analysis_v18/H6_public/r31_queue.sh watch {' '.join(names + [nxt])}   # 먼저 RUNNING이 되는 쪽을 씀")
    return 1


def main():
    global LOG
    ap = argparse.ArgumentParser(prog="r31_queue.sh")
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("clean")
    c.add_argument("--yes", action="store_true")
    c.add_argument("--only", default="")
    c.add_argument("--days", type=float, default=3.0)
    c.add_argument("--dry-run", action="store_true")
    p = sub.add_parser("probe")
    p.add_argument("--dispatch", default="", help="expq 알림을 받을 dispatch (기본 commit_A.json과 같음)")
    p.add_argument("--dry-run", action="store_true")
    w = sub.add_parser("watch")
    w.add_argument("targets", nargs="+")
    w.add_argument("--minutes", type=float, default=20.0)
    w.add_argument("--interval", type=float, default=60.0)
    w.add_argument("--dry-run", action="store_true")
    w.add_argument("--simulate", default="QUEUED")
    a = ap.parse_args()
    if a.cmd == "clean" and a.only and not a.only.startswith(OUR_PREFIX):
        ap.error("--only는 'ntl-'로 시작해야 합니다")
    LOG = HERE / "logs" / f"r31_{a.cmd}_{now_kst():%m%d-%H%M%S}{'_dry' if a.dry_run else ''}.log"
    LOG.parent.mkdir(exist_ok=True)
    out(f"$ r31_queue.sh {' '.join(sys.argv[1:])}   (로그 {LOG.relative_to(ROOT)})")
    rc = {"clean": cmd_clean, "probe": cmd_probe, "watch": cmd_watch}[a.cmd](a)
    out(f"== R31 {a.cmd} 끝 rc {rc} ==")
    return rc


if __name__ == "__main__":
    sys.exit(main())
