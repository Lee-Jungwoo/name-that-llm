"""v22-H10: v22-H9 web_scores.py 사본 — banany338 small-experiments-explained 판별 실측 LB, kozykappa V51 참고(익명 공개 웹 API, 조회만).
H8 꼴. 사용: .venv/bin/python -I analysis_v22/H10_banany2/web_scores.py
"""
import json, re, subprocess, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]; OUT = ROOT / "out/v22/H10"; LOG = ROOT / "analysis_v22/H10_banany2/logs"
BASE = "https://www.kaggle.com/api/i/"
REFS = {"banany338/name-that-llm-0-738-small-experiments-explained": "cur", "kozykappa/name-that-llm-5-post-processing-experiments": "koz"}

def session():
    cj = OUT / "cj"
    subprocess.run(["curl", "-sL", "-c", str(cj), "-A", "Mozilla/5.0", "-o", "/dev/null", "https://www.kaggle.com/competitions/name-that-llm/code"], check=True)
    return cj, [l.split("\t")[-1].strip() for l in cj.read_text().splitlines() if "XSRF-TOKEN" in l][0]

def call(cj, tok, ep, body):
    for t in range(3):
        r = subprocess.run(["curl", "-s", "-b", str(cj), "-A", "Mozilla/5.0", "-H", "content-type: application/json", "-H", f"x-xsrf-token: {tok}",
                            "-X", "POST", BASE + ep, "-d", json.dumps(body)], capture_output=True, text=True)
        try: return json.loads(r.stdout)
        except Exception: time.sleep(5 * (t + 1))
    return None

cj, tok = session(); best = {}
for sort in ("SCORE_DESCENDING", "DATE_RUN"):
    for p in range(1, 4):
        d = call(cj, tok, "kernels.KernelsService/ListKernels", {"kernelFilterCriteria": {"search": "", "listRequest": {"competitionId": 170484, "sortBy": sort, "pageSize": 50, "group": "EVERYONE", "page": p}}})
        for k in (d or {}).get("kernels", []):
            ref = k["author"]["userName"] + "/" + k["currentUrlSlug"]
            best.setdefault(ref, {"best": k.get("bestPublicScore"), "scriptVersionId": k.get("scriptVersionId"), "verDate": k.get("scriptVersionDateCreated"),
                                  "licenseName": k.get("licenseName"), "medal": k.get("medal")})
        time.sleep(1.2)
res = {}
for ref, d_ in REFS.items():
    meta = json.loads((OUT / "pull" / d_ / "kernel-metadata.json").read_text())
    d = call(cj, tok, "kernels.KernelsService/ListKernelVersions", {"kernelId": meta["id_no"]})
    vers = []
    for it in (d or {}).get("items", []):
        r = it.get("run", {}) or {}; iso = r.get("isolatorResults", "") or ""; m = re.search(r"<run_time_seconds>(\d+)", iso)
        v = it.get("version", {}) or {}
        vers.append({"v": v.get("versionNumber"), "id": v.get("id") or r.get("id"), "name": (v.get("versionName") or "")[:120], "status": r.get("status"),
                     "date": (r.get("dateCreated") or "")[:16], "run_s": int(m.group(1)) if m else None,
                     "acc": (it.get("blob", {}) or {}).get("settings", {}).get("accelerator"),
                     "score": it.get("publicScore") or r.get("publicScore") or (it.get("submission") or {}).get("publicScore")})
    vers.sort(key=lambda x: x["v"] or 0)
    res[ref] = {"best": best.get(ref), "versions": vers, "raw_keys": sorted({k for it in (d or {}).get("items", []) for k in it})}
    time.sleep(1.2)
(LOG / "web_scores.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
top = sorted(((v["best"], r) for r, v in best.items() if v["best"]), reverse=True)[:12]
print("top best:"); [print(" ", s, r) for s, r in top]
for r, v in res.items():
    print(r, "best", v["best"]); [print("  ", x) for x in v["versions"][-12:]]
