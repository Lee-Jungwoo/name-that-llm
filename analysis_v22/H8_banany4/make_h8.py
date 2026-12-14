"""v22-H8: build kernel_H8 = our Avkir (kirilltym V27 byte copy, ipynb af2b6d0a) with ONE line replaced by banany338 V4's line,
plus the R80-style CPU check and the expq requests (commit + submit). No network, no push.

Source: `kaggle kernels pull -m banany338/name-that-llm-0-738-explained-readers-glm-kimi/4` (V4 "V3: 0.737 + MIX_FROM 6",
run/scriptVersionId 382538994, submission 59844542 = public 0.738), ipynb sha256 09bc1202...; upstream kirilltym V27 notebook is Apache-2.0.
Why Avkir + 1 line instead of the whole V4: diff_h8.py shows V4 vs Avkir = 39/39 %%writefile modules identical, inputs identical (35),
and the code-cell diff is MIX_FROM 10 -> 6 (scoring) + one read-only summary cell (not scoring) + rewritten markdown. Avkir + 1 line is the
smaller diff and keeps the bytes we already ran (Avkir LB 0.737).

Use: .venv/bin/python -I analysis_v22/H8_banany4/make_h8.py   (log: logs/make_h8.log via tee)
"""
import ast
import difflib
import hashlib
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
AVKIR = ROOT / "analysis_v21/H41_kirilltym/kernel_Avkir"
V4 = ROOT / "out/v22/H8/pull/banany4_v4/name-that-llm-0-738-explained-readers-glm-kimi.ipynb"
AVKIR_SHA = "af2b6d0aad7b0f1550d10c098270b0db0ff7fee8c303f58d8f5d7522511992c4"
V4_SHA = "09bc12027ff407e8dc09b93c8d3c92621253b72e3021feaa27ce15a617f2ab95"
OLD = "MIX_FROM = 10  # Use 19 for the original size policy."
SLUG = "ntl-v22-h8-banany4"
DISPATCH = "ctx_9d6342ec3c91"
sha = lambda b: hashlib.sha256(b).hexdigest()

ab = (AVKIR / "ntl-v21-h41-avkir.ipynb").read_bytes(); assert sha(ab) == AVKIR_SHA
vb = V4.read_bytes(); assert sha(vb) == V4_SHA
new_line = [l for l in "".join("".join(c["source"]) for c in json.loads(vb)["cells"] if c["cell_type"] == "code").split("\n") if l.startswith("MIX_FROM =")]
assert len(new_line) == 1, new_line
NEW = new_line[0]
print("V4 line:", NEW)

nb = json.loads(ab)
hits = 0
for c in nb["cells"]:
    if c["cell_type"] != "code":
        continue
    s = c["source"]  # Avkir keeps each cell source as one string
    assert isinstance(s, str)
    if s.startswith(OLD + "\n"):
        c["source"] = NEW + s[len(OLD):]; hits += 1
assert hits == 1, hits
text = json.dumps(nb, ensure_ascii=False, indent=1) + "\n"
# Avkir was written with the same json.dumps settings, so re-dumping the unchanged notebook must give Avkir's bytes back
assert sha((json.dumps(json.loads(ab), ensure_ascii=False, indent=1) + "\n").encode()) == AVKIR_SHA

d = HERE / "kernel_H8"; d.mkdir(exist_ok=True)
(d / f"{SLUG}.ipynb").write_text(text, encoding="utf-8")
meta = json.loads((AVKIR / "kernel-metadata.json").read_text())
meta.update(id=f"blkbeansoymilk/{SLUG}", title=SLUG, code_file=f"{SLUG}.ipynb", is_private=True)
(d / "kernel-metadata.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n")

# ---- R80-style CPU check (byte copy, constant-only change: R88 exempt) ----
nsha = sha(text.encode())
lines_a, lines_n = ab.decode().split("\n"), text.split("\n")
dl = [l for l in difflib.unified_diff(lines_a, lines_n, lineterm="", n=0) if l[:1] in "+-" and not l.startswith(("+++", "---"))]
print("ipynb byte-line diff vs Avkir:", len(dl)); [print("  ", l) for l in dl]
assert len(dl) == 2
v4meta = json.loads((V4.parent / "kernel-metadata.json").read_text())
for k in ("dataset_sources", "model_sources", "kernel_sources", "competition_sources"):
    assert sorted(meta[k]) == sorted(v4meta[k]), k
print("sources (13 datasets, 20 models, 1 kernel, comp) == V4:", True)
nok = 0
for c in nb["cells"]:
    if c["cell_type"] != "code":
        continue
    s = "".join(c["source"])
    if s.startswith("%%writefile"):
        body = s.split("\n", 1)[1] if "\n" in s else ""
        if s.split("\n", 1)[0].endswith(".py"):
            ast.parse(body); nok += 1
        continue
    src = "\n".join(l for l in s.split("\n") if not l.lstrip().startswith(("!", "%")))
    ast.parse(src); nok += 1
print("python cells parsed OK:", nok)
assert "mix_from=a.mix_from" in text and re.search(r"--mix-from|mix_from", text)
print("metadata.kaggle:", json.dumps(nb["metadata"]["kaggle"]))
print("kernel ipynb sha256:", nsha)

REQ = HERE / "req"; REQ.mkdir(exist_ok=True)
common = dict(requester_name="T1 v22-H8", requester_dispatch=DISPATCH)
(REQ / "banany4.json").write_text(json.dumps(dict(common, kind="kaggle_kernel",
    title=f"v22-H8 banany4: Avkir(kirilltym V27 바이트 사본) + banany338 V4 한 줄(MIX_FROM 10→6, 공개 실측 0.738, run 382538994), "
          f"ipynb sha {nsha[:12]}, 입력 35 같음. FAST_COMMIT 짧은 경로, hard 0.5h, T4×2. 제출은 R85′ 1칸",
    job_id="v22_h8_banany4", kernel_dir="analysis_v22/H8_banany4/kernel_H8", download_dir="out/v22/H8/kernel_out",
    outputs=["out/v22/H8/kernel_out/submission.parquet"],
    done_marker="Public example only. Three placeholders check the file format.",
    fail_marker="Traceback (most recent call last)", timeout_h=0.5), indent=2, ensure_ascii=False) + "\n")
(REQ / "submit_banany4.json").write_text(json.dumps(dict(common, kind="kaggle_submit",
    title="v22-H8 banany4 제출(R85′ 순위용 1칸, S1 12-15 04:2x 결정): ntl-v22-h8-banany4 v1 = Avkir + MIX_FROM 6 (banany338 V4 0.738)",
    job_id="v22_h8_banany4_submit", s1_decision=True, competition="name-that-llm", kernel=f"blkbeansoymilk/{SLUG}", kernel_version=1,
    file="submission.parquet",
    message="R85 rank slot, byte copy of banany338 V4 (kirilltym V27 + MIX_FROM 6), Apache-2.0 upstream, our metadata only"),
    indent=2, ensure_ascii=False) + "\n")
print("requests written:", sorted(p.name for p in REQ.iterdir()))
