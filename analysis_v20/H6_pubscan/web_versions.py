"""v20-H6: Kaggle 공개 웹 API(로그인 없이, 익명 XSRF 쿠키)로 노트북별 best public score와 판 목록을 조회한다.

- kernels.KernelsService/ListKernels(competitionId, sortBy) → bestPublicScore(커널 단위 최고, 판 단위 아님)
- kernels.KernelsService/ListKernelVersions(kernelId) → 판 번호·판 이름·상태·실행 시각·run_time_seconds
조회만. 개인 정보 보내지 않음(쿠키는 익명 세션).

사용: .venv/bin/python -I analysis_v20/H6_pubscan/web_versions.py out/v20/H6
"""
import json
import re
import subprocess
import sys
import time
from pathlib import Path

BASE = "https://www.kaggle.com/api/i/"
CUTOFF = "2026-12-07T21:00"  # 12-08 06:00 KST


def session(tmp):
    cj = tmp / "cj"
    subprocess.run(["curl", "-sL", "-c", str(cj), "-A", "Mozilla/5.0", "-o", "/dev/null",
                    "https://www.kaggle.com/competitions/name-that-llm/code"], check=True)
    tok = [l.split("\t")[-1].strip() for l in cj.read_text().splitlines() if "XSRF-TOKEN" in l][0]
    return cj, tok


def call(cj, tok, ep, body):
    for t in range(3):
        r = subprocess.run(["curl", "-s", "-b", str(cj), "-A", "Mozilla/5.0", "-H", "content-type: application/json",
                            "-H", f"x-xsrf-token: {tok}", "-X", "POST", BASE + ep, "-d", json.dumps(body)],
                           capture_output=True, text=True)
        try:
            return json.loads(r.stdout)
        except Exception:
            time.sleep(5 * (t + 1))
    return None


def main(outdir):
    out = Path(outdir)
    cj, tok = session(out)
    best = {}
    for sort in ("DATE_RUN", "SCORE_DESCENDING", "VOTE_COUNT"):
        for p in range(1, 5):
            d = call(cj, tok, "kernels.KernelsService/ListKernels",
                     {"kernelFilterCriteria": {"search": "", "listRequest": {"competitionId": 170484, "sortBy": sort,
                                                                            "pageSize": 50, "group": "EVERYONE", "page": p}}})
            for k in (d or {}).get("kernels", []):
                ref = k["author"]["userName"] + "/" + k["currentUrlSlug"]
                best[ref] = {"id": k["id"], "best": k.get("bestPublicScore"), "scriptVersionId": k.get("scriptVersionId"),
                             "verDate": k.get("scriptVersionDateCreated"), "created": k.get("dateCreated"),
                             "medal": k.get("medal"), "linked_sub": k.get("hasLinkedSubmission")}
            time.sleep(1.5)
    refs = [l.strip() for l in (out / "new_refs.txt").read_text().splitlines() if l.strip()]
    res = {}
    for ref in refs:
        meta = json.loads((out / "pull" / ref.replace("/", "_") / "kernel-metadata.json").read_text())
        d = call(cj, tok, "kernels.KernelsService/ListKernelVersions", {"kernelId": meta["id_no"]})
        vers = []
        for it in (d or {}).get("items", []):
            r = it.get("run", {}) or {}
            iso = r.get("isolatorResults", "") or ""
            m = re.search(r"<run_time_seconds>(\d+)", iso)
            vers.append({"v": it.get("version", {}).get("versionNumber"), "name": (it.get("version", {}).get("versionName") or "")[:120],
                         "status": r.get("status"), "date": (r.get("dateCreated") or "")[:16],
                         "run_s": int(m.group(1)) if m else None, "acc": (it.get("blob", {}) or {}).get("settings", {}).get("accelerator")})
        vers.sort(key=lambda x: (x["v"] or 0))
        b = best.get(ref, {})
        res[ref] = {"best": b.get("best"), "linked_sub": b.get("linked_sub"), "medal": b.get("medal"),
                    "n_versions": len(vers), "latest_v": vers[-1]["v"] if vers else None,
                    "new_versions": [x for x in vers if x["date"] >= CUTOFF], "max_run_h": max([x["run_s"] or 0 for x in vers] or [0]) / 3600,
                    "versions": vers}
        time.sleep(1.2)
    (out / "web_best.json").write_text(json.dumps(best, indent=1))
    (out / "web_versions.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
    top = sorted([v["best"] for v in best.values() if v["best"] is not None], reverse=True)[:5]
    print(len(best), "kernels with score; top best:", top, "| versions fetched", len(res))


if __name__ == "__main__":
    main(sys.argv[1])
