"""v21-H8 PASS 뒤: Av734pf = Av734p20(analysis_v20/H19_av734/kernel_Av734p20, make_av734.py · check_av734.py PASS 판)에서
셀 29 `V1_PACK, V1_UBATCH_DIV, V1_SEQ_BATCH, V1_PREFETCH = False, 1, 8, False` 한 줄의 마지막 False → True만 바꾼 사본 + expq 요청서.

점검(모두 PASS여야 함):
  P1 Av734p20 빌드가 지금 소스와 같음(make_av734.py 다시 실행 → 노트북 sha 같음, check_av734.py PASS는 로그로)
  P2 셀 수 같음, 바뀐 셀 1개, 바뀐 줄 1줄(그 줄만)
  P3 메타 차이 = id · title · code_file뿐, 입력(dataset · kernel · model · competition) 같음, docker_image 없음
  P4 요청서 expq.validate 오류 0, 요청자 = T1 v21-H8
Use: .venv/bin/python -I analysis_v21/H8_v1prefetch/make_av734pf.py 2>&1 | tee analysis_v21/H8_v1prefetch/logs/make_av734pf.log
"""
import difflib, hashlib, json, subprocess, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "tools/exp_queue"))
import expq  # noqa: E402

BASE = ROOT / "analysis_v20/H19_av734/kernel_Av734p20"
SLUG = "ntl-v21-h8-av734pf"
OLD = "V1_PACK, V1_UBATCH_DIV, V1_SEQ_BATCH, V1_PREFETCH = False, 1, 8, False"
NEW = "V1_PACK, V1_UBATCH_DIV, V1_SEQ_BATCH, V1_PREFETCH = False, 1, 8, True"
ok = True


def check(name, cond, detail=""):
    global ok
    ok &= bool(cond); print(f"[{'PASS' if cond else 'FAIL'}] {name}" + (f": {detail}" if detail else ""), flush=True)


def src(c):
    s = c.get("source", ""); return "".join(s) if isinstance(s, list) else s


def main():
    mb = BASE / "kernel-metadata.json"
    meta_b = json.loads(mb.read_text(encoding="utf-8"))
    nb_bytes = (BASE / meta_b["code_file"]).read_bytes()
    sha0 = hashlib.sha256(nb_bytes).hexdigest()
    r = subprocess.run([sys.executable, "-I", str(ROOT / "analysis_v20/H19_av734/check_av734.py")], capture_output=True, text=True)
    fails = [ln for ln in r.stdout.splitlines() if ln.startswith("FAIL ")]
    post_run = [ln for ln in fails if ln.startswith(("FAIL Av734p20 R2 ", "FAIL Av734p20 R3 "))]   # its download_dir is full: it already ran
    check("P1 check_av734.py: FAIL은 실행 뒤 download_dir 두 줄(R2 · R3)뿐", r.returncode in (0, 1) and fails == post_run and len(r.stdout) > 0,
          f"FAIL {len(fails)}줄, 그중 R2·R3 {len(post_run)}")
    check("P1 Av734p20 노트북 sha = 제출한 판(ce234b4f…)", sha0.startswith("ce234b4f0c5d"), sha0[:12])
    nb = json.loads(nb_bytes)
    hits = [i for i, c in enumerate(nb["cells"]) if c["cell_type"] == "code" and OLD in src(c)]
    check("P2 바꿀 줄이 셀 하나에 한 번", len(hits) == 1 and src(nb["cells"][hits[0]]).count(OLD) == 1, str(hits))
    i = hits[0]
    before = src(nb["cells"][i])
    nb["cells"][i]["source"] = before.replace(OLD, NEW).splitlines(keepends=True)
    text = json.dumps(nb, ensure_ascii=False, indent=1) + "\n"
    nb0 = json.loads(nb_bytes)
    diff_cells = [k for k, (a, b) in enumerate(zip(nb0["cells"], nb["cells"])) if json.dumps(a, sort_keys=True) != json.dumps(b, sort_keys=True)]
    dl = [ln for ln in difflib.unified_diff(before.splitlines(), src(nb["cells"][i]).splitlines(), lineterm="", n=0) if ln[:1] in "+-" and not ln.startswith(("+++", "---"))]
    line_old = next(ln for ln in before.splitlines() if OLD in ln)
    check("P2 셀 수 같음, 바뀐 셀 1개, 바뀐 줄 1줄", len(nb0["cells"]) == len(nb["cells"]) and diff_cells == [i]
          and dl == ["-" + line_old, "+" + line_old.replace(OLD, NEW)],
          f"셀 {diff_cells}, 줄 {dl}")
    meta = dict(meta_b)
    meta.update(id=f"blkbeansoymilk/{SLUG}", title=SLUG, code_file=f"{SLUG}.ipynb")
    keys = sorted(k for k in set(meta_b) | set(meta) if meta_b.get(k) != meta.get(k))
    check("P3 메타 차이 = id · title · code_file, docker_image 없음, 비공개", keys == ["code_file", "id", "title"] and "docker_image" not in meta
          and meta["is_private"] is True, str(keys))
    d = HERE / "kernel_Av734pf"; d.mkdir(exist_ok=True)
    for old in d.glob("*.ipynb"): old.unlink()
    (d / meta["code_file"]).write_text(text, encoding="utf-8")
    (d / "kernel-metadata.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    rec = dict(base=str(BASE.relative_to(ROOT)), base_ipynb_sha256=sha0, ipynb_sha256=hashlib.sha256(text.encode()).hexdigest(),
               changed_cell=i, old_line=OLD, new_line=NEW)
    (d / "make_record.json").write_text(json.dumps(rec, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(rec, ensure_ascii=False))
    dl_dir = "out/v21/H8/kernel_out_Av734pf"
    req = dict(requester_name="T1 v21-H8", requester_dispatch="ctx_eff9dfe71d78", kind="kaggle_kernel", job_id="v21_h8_av734pf",
               title=("v21-H8 Av734pf: Av734p20(LB 0.734)에서 셀 29 V1_PREFETCH False → True 한 줄만 바꾼 사본(P0 PASS). "
                      "FAST_COMMIT 짧은 경로(입력 점검 + pool assert + CPU 미리보기), hard 1.2h, T4×2. 제출은 S1(R69)"),
               kernel_dir="analysis_v21/H8_v1prefetch/kernel_Av734pf", download_dir=dl_dir,
               outputs=[f"{dl_dir}/submission.parquet", f"{dl_dir}/variant-proof.json"],
               done_marker="rows: [245586] (v20 = 245,586)", fail_marker="H3 FAIL", timeout_h=1.2)
    errs, _ = expq.validate(req, expq.Config(repo_root=str(ROOT)))
    check("P4 expq.validate 오류 0", not errs, str(errs))
    (HERE / "req").mkdir(exist_ok=True)
    (HERE / "req/av734pf.json").write_text(json.dumps(req, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    sub = dict(title="v21-H8 Av734pf 제출 (S1 결정 때만, R69 빈 칸): 커널 ntl-v21-h8-av734pf v1, Av734p20 + V1 --prefetch 한 줄",
               requester_name="S1", requester_dispatch="ctx_e33261833b1a", kind="kaggle_submit", job_id="v21_h8_av734pf_submit",
               s1_decision=True, competition="name-that-llm", kernel=f"blkbeansoymilk/{SLUG}", kernel_version=1, file="submission.parquet",
               message="v21-H8 Av734pf: Av734p20 (private copy of public 0.734, Open Pool v20) with V1 --prefetch only")
    (HERE / "req/submit_av734pf.json").write_text(json.dumps(sub, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("== MAKE AV734PF " + ("PASS" if ok else "FAIL") + " ==")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
