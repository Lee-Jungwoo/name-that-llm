"""v22-H10: build kernel_H10 = byte copy of banany338 small-experiments-explained V2 cells (public measured 0.740, scriptVersionId 382818318;
= banany V4 + Kimi/ATLAS pair fusion) with our metadata (H8's kernel-metadata inputs 35 + H8's 5-key metadata.kaggle: T4, internet off, GPU on),
R80 CPU check, expq requests. No network. make_h9.py pattern.
Use: .venv/bin/python -I analysis_v22/H10_banany2/make_h10.py | tee analysis_v22/H10_banany2/logs/make_h10.log
"""
import ast, hashlib, json
from pathlib import Path
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]
V2 = ROOT / "out/v22/H10/pull/v2/name-that-llm-0-738-small-experiments-explained.ipynb"
V51 = ROOT / "out/v22/H9/pull/koz51/name-that-llm-5-post-processing-experiments.ipynb"
H8 = ROOT / "analysis_v22/H8_banany4/kernel_H8"
V2_SHA = "bad97fd43a5adaaadcbe662e31ea6971b7dc52ac0c7013fd6b984f3f40fa998c"
SLUG = "ntl-v22-h10-banany2"; DISPATCH = "ctx_4d0b9d1b2181"
sha = lambda b: hashlib.sha256(b).hexdigest()
vb = V2.read_bytes(); assert sha(vb) == V2_SHA
nb = json.loads(vb); h8nb = json.loads((H8 / "ntl-v22-h8-banany4.ipynb").read_text())
orig_ds = sorted((d["sourceType"], d.get("sourceId")) for d in nb["metadata"]["kaggle"]["dataSources"])
nb["metadata"]["kaggle"] = h8nb["metadata"]["kaggle"]            # same 5 keys as H8/H9 (internet off)
text = json.dumps(nb, ensure_ascii=False, indent=1) + "\n"
d = HERE / "kernel_H10"; d.mkdir(exist_ok=True)
(d / f"{SLUG}.ipynb").write_text(text, encoding="utf-8")
meta = json.loads((H8 / "kernel-metadata.json").read_text())
meta.update(id=f"blkbeansoymilk/{SLUG}", title=SLUG, code_file=f"{SLUG}.ipynb", is_private=True)
(d / "kernel-metadata.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n")

# ---- R80 CPU check ----
code = lambda n: ["".join(c["source"]) for c in n["cells"] if c["cell_type"] == "code"]
built = json.loads(text)
assert code(built) == code(json.loads(vb)); print("code cells == banany V2 (order + bytes):", len(code(built)))
assert [c["cell_type"] for c in built["cells"]] == [c["cell_type"] for c in json.loads(vb)["cells"]]
for k in ("dataset_sources", "model_sources", "kernel_sources", "competition_sources"):
    for ref in (V2.parent, V51.parent):
        assert sorted(meta[k]) == sorted(json.loads((ref / "kernel-metadata.json").read_text())[k]), (k, ref)
assert orig_ds == sorted((x["sourceType"], x.get("sourceId")) for x in json.loads(V51.read_bytes())["metadata"]["kaggle"]["dataSources"])
print("sources (slugs) == V2 == V51, pinned sourceIds V2 == V51:", len(orig_ds))
nok = 0
for c in built["cells"]:
    if c["cell_type"] != "code": continue
    s = "".join(c["source"])
    if s.startswith("%%writefile"):
        if s.split("\n", 1)[0].endswith(".py"): ast.parse(s.split("\n", 1)[1]); nok += 1
        continue
    ast.parse("\n".join(l for l in s.split("\n") if not l.lstrip().startswith(("!", "%")))); nok += 1
print("python cells parsed OK:", nok)
t = "\n".join(code(built))
assert "pip install" not in t and "sibling_variant" not in t and "MIX_FROM = 6" in t and "PAIR_FUSION = True" in t and "plan.PAIR_HINT = hint" in t
print("checks: no pip, no sibling_variant, MIX_FROM = 6, PAIR_FUSION = True, PAIR_HINT wired")
print("metadata.kaggle:", json.dumps(built["metadata"]["kaggle"]))
nsha = sha(text.encode()); print("kernel ipynb sha256:", nsha)

REQ = HERE / "req"; REQ.mkdir(exist_ok=True)
common = dict(requester_name="T1 v22-H10", requester_dispatch=DISPATCH)
(REQ / "banany2.json").write_text(json.dumps(dict(common, kind="kaggle_kernel",
    title=f"v22-H10 banany2: banany338 small-experiments-explained V2 셀 바이트 사본(공개 실측 0.740, sv 382818318; = banany V4 + Kimi/ATLAS pair fusion, "
          f"V51과 다른 채점 경로), ipynb sha {nsha[:12]}, 입력 35 = H8. FAST_COMMIT 짧은 경로, hard 0.5h, T4×2. 제출은 R64 1칸(watch_h10.sh)",
    job_id="v22_h10_banany2", kernel_dir="analysis_v22/H10_banany2/kernel_H10", download_dir="out/v22/H10/kernel_out",
    outputs=["out/v22/H10/kernel_out/submission.parquet"],
    done_marker="Public example only. Three placeholders check the file format.",
    fail_marker="Traceback (most recent call last)", timeout_h=0.5), indent=2, ensure_ascii=False) + "\n")
(REQ / "submit_banany2.json").write_text(json.dumps(dict(common, kind="kaggle_submit",
    title="v22-H10 banany2 제출(R64 1칸, banany V2 판 실측 0.740 ≥ 0.739): ntl-v22-h10-banany2 v1 = banany338 small-experiments V2 셀 바이트 사본",
    job_id="v22_h10_banany2_submit", s1_decision=True, competition="name-that-llm", kernel=f"blkbeansoymilk/{SLUG}", kernel_version=1,
    file="submission.parquet",
    message="R64 copy, byte copy of banany338 small-experiments-explained V2 cells (public 0.740, banany V4 + Kimi/ATLAS pair fusion), Apache-2.0 lineage, our metadata only"),
    indent=2, ensure_ascii=False) + "\n")
print("requests written:", sorted(p.name for p in REQ.iterdir()))
