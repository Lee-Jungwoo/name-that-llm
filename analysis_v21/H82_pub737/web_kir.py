"""v21-H82: kirilltym 커널 판 목록 · bestPublicScore 판(scriptVersionId) 조회(익명, 조회만)."""
import json, re, subprocess, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]; OUT = ROOT / "out/v21/H82"; LOG = ROOT / "analysis_v21/H82_pub737/logs"
BASE = "https://www.kaggle.com/api/i/"
cj = OUT / "cj"
subprocess.run(["curl", "-sL", "-c", str(cj), "-A", "Mozilla/5.0", "-o", "/dev/null", "https://www.kaggle.com/competitions/name-that-llm/code"], check=True)
tok = [l.split("\t")[-1].strip() for l in cj.read_text().splitlines() if "XSRF-TOKEN" in l][0]
def call(ep, body):
    r = subprocess.run(["curl", "-s", "-b", str(cj), "-A", "Mozilla/5.0", "-H", "content-type: application/json", "-H", f"x-xsrf-token: {tok}", "-X", "POST", BASE + ep, "-d", json.dumps(body)], capture_output=True, text=True)
    return json.loads(r.stdout)
d = call("kernels.KernelsService/ListKernels", {"kernelFilterCriteria": {"search": "", "listRequest": {"competitionId": 170484, "sortBy": "SCORE_DESCENDING", "pageSize": 20, "group": "EVERYONE", "page": 1}}})
out = {}
for k in d.get("kernels", []):
    ref = k["author"]["userName"] + "/" + k["currentUrlSlug"]
    if ref.startswith(("kirilltym/", "kozykappa/", "aikhmelnytskyy/")):
        out[ref] = {kk: k.get(kk) for kk in ("id", "bestPublicScore", "scriptVersionId", "scriptVersionDateCreated", "lastRunTime", "title")}
        vs = call("kernels.KernelsService/ListKernelVersions", {"kernelId": k["id"]}); time.sleep(1)
        out[ref]["versions"] = [{"v": (it.get("version") or {}).get("versionNumber"), "name": ((it.get("version") or {}).get("versionName") or "")[:90],
                                 "status": (it.get("run") or {}).get("status"), "date": ((it.get("run") or {}).get("dateCreated") or "")[:16],
                                 "run_id": (it.get("run") or {}).get("id")} for it in vs.get("items", [])]
        out[ref]["sample_item"] = json.dumps(vs.get("items", [{}])[0])[:1500]
(LOG / "web_kir.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
for r, v in out.items():
    print(r, v["bestPublicScore"], v["scriptVersionId"], v["scriptVersionDateCreated"])
    for x in sorted(v["versions"], key=lambda x: x["v"] or 0)[-8:]: print("   ", x)
print(next(iter(out.values()))["sample_item"])
