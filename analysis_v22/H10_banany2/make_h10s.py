"""v22-H10 R45'': same cell bytes as kernel_H10 (notebook, T4x2 QUEUED 10 min) as a script kernel.

The script embeds the code cells of kernel_H10/ntl-v22-h10-banany2.ipynb verbatim (sha256 checked) and runs them in order, as Jupyter would:
`%%writefile NAME` cells write NAME into the working dir, every other cell is exec'd in one shared namespace (`display` -> print,
the only IPython name the cells use). No shell magics exist in the notebook (checked). Inputs and metadata = kernel_H8, kernel_type script.
Use: .venv/bin/python -I analysis_v22/H10_banany2/make_h10s.py
"""
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
NB = HERE / "kernel_H10/ntl-v22-h10-banany2.ipynb"
NB_SHA = "c32ef1c7717e50aec5e4591b5175d01a110b27a96f60d2811ab5b002c515df71"
SLUG = "ntl-v22-h10-banany2s"
b = NB.read_bytes(); assert hashlib.sha256(b).hexdigest() == NB_SHA
cells = [c["source"] for c in json.loads(b)["cells"] if c["cell_type"] == "code"]
assert all(isinstance(s, str) for s in cells)
runner = f'''# v22-H10 banany2 (script form, R45''): code cells of ntl-v22-h10-banany2.ipynb (sha256 {NB_SHA}) run in order.
# Notebook = banany338 small-experiments-explained V2 cells (public 0.740; banany338 V4 + Kimi/ATLAS pair fusion; Apache-2.0 lineage).
import json, os, sys, traceback
CELLS = json.loads({json.dumps(json.dumps(cells, ensure_ascii=True))})
os.chdir("/kaggle/working") if os.path.isdir("/kaggle/working") else None
G = {{"__name__": "__main__", "__builtins__": __builtins__, "display": print}}
for i, src in enumerate(CELLS):
    head, _, body = src.partition("\\n")
    if head.startswith("%%writefile"):
        name = head.split()[-1]
        with open(name, "w", encoding="utf-8") as fh:
            fh.write(body)
        print(f"Writing {{name}}", flush=True)
        continue
    exec(compile(src, f"<cell {{i}}>", "exec"), G)
    sys.stdout.flush()
'''
d = HERE / "kernel_H10s"; d.mkdir(exist_ok=True)
(d / f"{SLUG}.py").write_text(runner, encoding="utf-8")
meta = json.loads((HERE / "kernel_H10/kernel-metadata.json").read_text())
meta.update(id=f"blkbeansoymilk/{SLUG}", title=SLUG, code_file=f"{SLUG}.py", kernel_type="script")
(d / "kernel-metadata.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n")
# self-check: the embedded cells decode back to exactly the notebook's code cells
ns = {}
exec(runner.split("os.chdir")[0], ns)
assert ns["CELLS"] == cells
print("cells", len(cells), "script sha256", hashlib.sha256(runner.encode()).hexdigest())
req = json.loads((HERE / "req/banany2.json").read_text())
req.update(title="[R45″ 스크립트 판, 같은 셀 바이트; 노트북 판 T4×2 QUEUED 10분] " + req["title"], job_id="v22_h10_banany2s",
           kernel_dir="analysis_v22/H10_banany2/kernel_H10s", download_dir="out/v22/H10/kernel_out_s",
           outputs=["out/v22/H10/kernel_out_s/submission.parquet"])
(HERE / "req/banany2s.json").write_text(json.dumps(req, indent=2, ensure_ascii=False) + "\n")
