"""v24-H4 (S1 12-18 msg_da67293759c1): code diff of public zehaozhao/ntl-v37-cover50 (latest pull) vs den42pin and vs our e1cover50 build.
    .venv/bin/python -I analysis_v24/H4_e1den/diff_pub_cover50.py | tee analysis_v24/H4_e1den/logs/diff_pub_cover50.log
"""
import difflib, hashlib, json
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
P = ROOT / "out/v24/H4/pub_cover50"
pub_meta = json.loads((P / "kernel-metadata.json").read_text())
pub_b = (P / pub_meta["code_file"]).read_bytes()
den = ROOT / "analysis_v23/H4_pinned/kernel_den42pin/ntl-v23-h4-den42pin.ipynb"
ours = ROOT / "analysis_v24/H4_e1den/kernel_H4/ntl-v24-h4-e1cover50.ipynb"
code = lambda b: ["".join(c["source"]) for c in json.loads(b)["cells"] if c["cell_type"] == "code"]
print("public", pub_meta["id"], "sha256", hashlib.sha256(pub_b).hexdigest()[:12], "| docker", pub_meta.get("docker_image", "")[-16:], "| pin", pub_meta.get("docker_image_pinning_type"))
den_meta = json.loads((den.parent / "kernel-metadata.json").read_text())
for k in ("dataset_sources", "model_sources", "kernel_sources"):
    a = sorted(s.rsplit("/", 1)[0] if k != "model_sources" else s for s in den_meta[k]); b = sorted(s.rsplit("/", 1)[0] if (k != "model_sources" and s.count("/") > 1) else s for s in pub_meta.get(k, []))
    print(f"  {k}: den42pin {len(a)} | public {len(b)} | only den {sorted(set(a) - set(b))} | only public {sorted(set(b) - set(a))}")
for name, path in (("den42pin", den), ("our e1cover50", ours)):
    cb, cp = code(path.read_bytes()), code(pub_b)
    print(f"\n===== public vs {name}: code cells {len(cb)} vs {len(cp)}")
    dl = list(difflib.unified_diff("\n".join(cb).split("\n"), "\n".join(cp).split("\n"), lineterm="", n=0))
    ch = [l for l in dl if l[:1] in "+-" and not l.startswith(("+++", "---"))]
    print(f"  changed lines: {len(ch)}")
    for l in dl[:80]: print("  ", l[:200])
