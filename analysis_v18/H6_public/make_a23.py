"""v18-H6c (R31): A 커널 틀을 슬러그만 바꿔 A2·A3로 복사하고 요청서를 만든다 (네트워크·push 없음).

- 노트북은 A와 바이트까지 같다(같은 파일 이름 ntl-v18-h6-a.ipynb, sha256 대조).
- kernel-metadata.json은 id·title만 다르다(docker_image 없음 확인).
- req/commit_A2.json·commit_A3.json은 commit_A.json에서 title·job_id·kernel_dir·download_dir·outputs만 바꾼다.
- expq validate를 지금 가드(12-10 00:00 전 → 출처 1건 오류가 맞음)와 해제 뒤 가정(open_sources_from 2020)으로 두 번 돌린다.

사용: .venv/bin/python analysis_v18/H6_public/make_a23.py   (로그: logs/r31_make_a23.log 로 tee)
"""
import hashlib
import json
import shutil
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "tools/exp_queue"))
import expq  # noqa: E402

SRC = HERE / "kernel_A"
VARIANTS = {"A2": "ntl-v18-h6-a2-s", "A3": "ntl-v18-h6-a3-s"}
ok = True


def check(name, cond, detail=""):
    global ok
    ok &= bool(cond)
    print(f"{'PASS' if cond else 'FAIL'} {name} {detail}", flush=True)


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


meta_a = json.loads((SRC / "kernel-metadata.json").read_text(encoding="utf-8"))
nb_name = meta_a["code_file"]
sha_a = sha(SRC / nb_name)
req_a = json.loads((HERE / "req/commit_A.json").read_text(encoding="utf-8"))
print(f"A: {meta_a['id']} {nb_name} sha256 {sha_a}")

for v, slug in VARIANTS.items():
    d = HERE / f"kernel_{v}"
    d.mkdir(exist_ok=True)
    shutil.copyfile(SRC / nb_name, d / nb_name)
    m = dict(meta_a)
    m["id"] = f"{meta_a['id'].split('/')[0]}/{slug}"
    m["title"] = slug
    (d / "kernel-metadata.json").write_text(json.dumps(m, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    rec = {"variant": v, "copy_of": "kernel_A", "slug": m["id"], "code_file": nb_name,
           "ipynb_sha256": sha(d / nb_name), "kernel_A_ipynb_sha256": sha_a,
           "metadata_diff_keys": sorted(k for k in set(m) | set(meta_a) if m.get(k) != meta_a.get(k)),
           "why": "R31(spec_v19): 00:00 push 뒤 20분 넘게 QUEUED면 같은 코드를 새 슬러그로 나란히 냄"}
    (d / "make_record.json").write_text(json.dumps(rec, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")

    r = dict(req_a)
    r["title"] = (f"v18-H6c {v}: A와 바이트까지 같은 사본(새 슬러그 {slug}, R31 — A가 push 뒤 20분 넘게 QUEUED일 때만). "
                  + req_a["title"].split(": ", 1)[1])
    r["job_id"] = f"v18_h6_{v.lower()}_commit"
    r["kernel_dir"] = f"analysis_v18/H6_public/kernel_{v}"
    r["download_dir"] = f"out/v18/H6/kernel_out_{v}"
    r["outputs"] = [f"out/v18/H6/kernel_out_{v}/submission.parquet"]
    (HERE / f"req/commit_{v}.json").write_text(json.dumps(r, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    check(f"{v} ipynb 바이트 같음", rec["ipynb_sha256"] == sha_a, rec["ipynb_sha256"])
    check(f"{v} 메타 차이 = id·title", rec["metadata_diff_keys"] == ["id", "title"], rec["metadata_diff_keys"])
    check(f"{v} docker_image 없음", "docker_image" not in m)
    check(f"{v} 슬러그 우리 계정·ntl-", m["id"].startswith("blkbeansoymilk/ntl-"), m["id"])
    check(f"{v} 요청서 차이 키", sorted(k for k in r if r[k] != req_a.get(k)) ==
          ["download_dir", "job_id", "kernel_dir", "outputs", "title"])
    check(f"{v} download_dir 비었거나 없음", not expq.dir_nonempty(ROOT / r["download_dir"]), r["download_dir"])

    cfg = expq.Config(repo_root=str(ROOT))
    errs_now, _ = expq.validate(r, cfg)
    check(f"{v} 지금 가드: 출처 오류 1건(12-10 00:00 전 안전장치)",
          len(errs_now) == 1 and "허용 목록 밖" in errs_now[0], f"{len(errs_now)} 오류")
    old = expq.ALLOW_FILE
    with tempfile.TemporaryDirectory() as td:
        a = json.loads(old.read_text(encoding="utf-8"))
        a["open_sources_from"] = "2020-01-01T00:00:00+09:00"
        f = Path(td) / "allow.json"
        f.write_text(json.dumps(a))
        expq.ALLOW_FILE = f
        try:
            errs_open, _ = expq.validate(r, cfg)
        finally:
            expq.ALLOW_FILE = old
    check(f"{v} 해제 뒤 가정: 오류 0", errs_open == [], errs_open)

print("== MAKE A2 A3 " + ("PASS" if ok else "FAIL") + " ==")
sys.exit(0 if ok else 1)
