"""v22-H3 (H86 · H82 사본): GetKernelViewModel(익명, 조회만) — 현재 런의 연결 제출 점수 · bestSubmissionScore 객체 · 라이선스."""
import json, re, subprocess, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]; OUT = ROOT / "out/v22/H3"; LOG = ROOT / "analysis_v22/H3_ye740/logs"
cj = OUT / "cj"
subprocess.run(["curl", "-sL", "-c", str(cj), "-A", "Mozilla/5.0", "-o", "/dev/null", "https://www.kaggle.com/competitions/name-that-llm/code"], check=True)
tok = [l.split("\t")[-1].strip() for l in cj.read_text().splitlines() if "XSRF-TOKEN" in l][0]
def call(ep, body):
    r = subprocess.run(["curl", "-s", "-b", str(cj), "-A", "Mozilla/5.0", "-H", "content-type: application/json", "-H", f"x-xsrf-token: {tok}", "-X", "POST", "https://www.kaggle.com/api/i/" + ep, "-d", json.dumps(body)], capture_output=True, text=True)
    return json.loads(r.stdout)
def find(o, keys, path=""):
    if isinstance(o, dict):
        for k, v in o.items():
            if any(x in k.lower() for x in keys): yield path + "." + k, v
            yield from find(v, keys, path + "." + k)
    elif isinstance(o, list):
        for i, v in enumerate(o): yield from find(v, keys, f"{path}[{i}]")
res = {}
for ref in sys.argv[1:]:
    u, s = ref.split("/"); d = call("kernels.LegacyKernelsService/GetKernelViewModel", {"authorUserName": u, "kernelSlug": s})
    (OUT / f"viewmodel_{u}.json").write_text(json.dumps(d, indent=1))
    hits = [(p, v) for p, v in find(d, ("score", "submission", "licen", "runid", "versionnumber", "datecreated")) if not isinstance(v, (dict, list)) or p.endswith(("submission", "bestSubmissionScore", "license"))]
    res[ref] = {p: v for p, v in hits}
    print("=====", ref); [print("  ", p, json.dumps(v)[:300]) for p, v in hits]
(LOG / "web_viewmodel.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
