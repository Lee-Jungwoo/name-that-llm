"""v23-H4: GetKernelViewModel (anonymous, read-only) dump -> out/v23/H4/vm_<user>__<slug>[_v<n>].json. Args: user/slug[/version]."""
import json, subprocess, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]; OUT = ROOT / "out/v23/H4"; OUT.mkdir(parents=True, exist_ok=True)
cj = OUT / "cj"
subprocess.run(["curl", "-sL", "-c", str(cj), "-A", "Mozilla/5.0", "-o", "/dev/null", "https://www.kaggle.com/competitions/name-that-llm/code"], check=True)
tok = [l.split("\t")[-1].strip() for l in cj.read_text().splitlines() if "XSRF-TOKEN" in l][0]
def call(ep, body):
    r = subprocess.run(["curl", "-s", "-b", str(cj), "-A", "Mozilla/5.0", "-H", "content-type: application/json", "-H", f"x-xsrf-token: {tok}",
                        "-X", "POST", "https://www.kaggle.com/api/i/" + ep, "-d", json.dumps(body)], capture_output=True, text=True)
    try: return json.loads(r.stdout)
    except Exception: return {"_raw": r.stdout[:500]}
for ref in sys.argv[1:]:
    p = ref.split("/"); body = {"authorUserName": p[0], "kernelSlug": p[1]}
    if len(p) > 2: body["kernelVersionNumber"] = int(p[2])
    d = call("kernels.LegacyKernelsService/GetKernelViewModel", body)
    f = OUT / f"vm_{p[0]}__{p[1]}{'_v' + p[2] if len(p) > 2 else ''}.json"; f.write_text(json.dumps(d, indent=1))
    kr = d.get("kernelRun", {}); ri = kr.get("runInfo", {})
    print(ref, "| run", kr.get("id"), "v", kr.get("kernelVersionNumber"), kr.get("status"), kr.get("dateCreated"), "uptime", kr.get("workerUptimeSeconds"),
          "| dockerVer", kr.get("dockerImageVersionId"), (ri.get("dockerImageDigest") or "")[:10], "| pin", d.get("kernel", {}).get("dockerImagePinningType"),
          d.get("kernel", {}).get("originalDockerImageId"), "| best", d.get("bestSubmissionScore"))
    for s in d.get("dataSources", []):
        if s.get("sourceType") != "DATA_SOURCE_TYPE_COMPETITION": print("   ", s.get("sourceType", "")[17:], s.get("sourceId"), s.get("mountSlug"), {k: v for k, v in s.items() if k not in ("sourceType", "sourceId", "mountSlug", "datasetId")})
