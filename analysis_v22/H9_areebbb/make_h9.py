"""v22-H9: build kernel_H9 = byte copy of kozykappa V51 cells (public measured 0.741, run 382762375) with our metadata
(H8's kernel-metadata inputs 35 + H8's 5-key metadata.kaggle: T4, internet off, GPU on), R80 CPU check, expq requests. No network.

Why V51 and not areebbb v40: v40's run was CANCEL_ACKNOWLEDGED (no measured score will ever exist); V51 vs v40 code = v40 adds
one comment line + an `if FAST_COMMIT:` preflight block only, so the scoring path is byte-equal and V51 is the version with a measured LB.
Use: .venv/bin/python -I analysis_v22/H9_areebbb/make_h9.py | tee analysis_v22/H9_areebbb/logs/make_h9.log
"""
import ast, difflib, hashlib, json
from pathlib import Path
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]
V51 = ROOT / "out/v22/H9/pull/koz51/name-that-llm-5-post-processing-experiments.ipynb"
V40 = ROOT / "out/v22/H9/pull/v40/0-737-every-model-leaves-a-fingerprint.ipynb"
H8 = ROOT / "analysis_v22/H8_banany4/kernel_H8"
V51_SHA = "de71a0ef45380ef4d27f8e78ff7d75c3cbd9bcd40e44d9f01543bb472c43fe1b"
V40_SHA = "75c9f38b2624956836d0334ba7ceebcb91348431ff2f73486e69df63292e932c"
SLUG = "ntl-v22-h9-koz51"; DISPATCH = "ctx_b154b40439cb"
sha = lambda b: hashlib.sha256(b).hexdigest()
vb = V51.read_bytes(); assert sha(vb) == V51_SHA
assert sha(V40.read_bytes()) == V40_SHA
nb = json.loads(vb); h8nb = json.loads((H8 / "ntl-v22-h8-banany4.ipynb").read_text())
orig_ds = sorted((d["sourceType"], d.get("sourceId")) for d in nb["metadata"]["kaggle"]["dataSources"])
nb["metadata"]["kaggle"] = h8nb["metadata"]["kaggle"]            # same 5 keys as H8/Avkir (internet off)
text = json.dumps(nb, ensure_ascii=False, indent=1) + "\n"
d = HERE / "kernel_H9"; d.mkdir(exist_ok=True)
(d / f"{SLUG}.ipynb").write_text(text, encoding="utf-8")
meta = json.loads((H8 / "kernel-metadata.json").read_text())
meta.update(id=f"blkbeansoymilk/{SLUG}", title=SLUG, code_file=f"{SLUG}.ipynb", is_private=True)
(d / "kernel-metadata.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n")

# ---- R80 CPU check ----
code = lambda n: ["".join(c["source"]) for c in n["cells"] if c["cell_type"] == "code"]
built = json.loads(text)
assert code(built) == code(json.loads(vb)); print("code cells == V51 (order + bytes):", len(code(built)))
assert [c["cell_type"] for c in built["cells"]] == [c["cell_type"] for c in json.loads(vb)["cells"]]
for k in ("dataset_sources", "model_sources", "kernel_sources", "competition_sources"):
    for ref in (V51.parent, V40.parent):
        assert sorted(meta[k]) == sorted(json.loads((ref / "kernel-metadata.json").read_text())[k]), (k, ref)
v40nb = json.loads(V40.read_bytes())
assert orig_ds == sorted((x["sourceType"], x.get("sourceId")) for x in v40nb["metadata"]["kaggle"]["dataSources"])
print("sources (13 datasets, 20 models, 1 kernel, comp) == V51 == v40 (slugs), pinned sourceIds V51 == v40:", len(orig_ds))
dl = [l for l in difflib.unified_diff("\n".join(code(built)).split("\n"), "\n".join(code(v40nb)).split("\n"), lineterm="", n=0)
      if l[:1] in "+-" and not l.startswith(("+++", "---"))]
assert all(l.startswith("+") for l in dl)
added = [l[1:] for l in dl]
assert added[0].startswith("# Score reference:") and any(l.startswith("if FAST_COMMIT:") for l in added)
body = added[added.index("if FAST_COMMIT:") + 1:]
assert all(l == "" or l.startswith("    ") or l.startswith("#") for l in body), [l for l in body if l and not l.startswith(("    ", "#"))][:3]
print(f"v40 - V51 code lines: +{len(added)} -0 = 1 comment + `if FAST_COMMIT:` block only -> scoring path byte-equal")
nok = 0
for c in built["cells"]:
    if c["cell_type"] != "code": continue
    s = "".join(c["source"])
    if s.startswith("%%writefile"):
        if s.split("\n", 1)[0].endswith(".py"): ast.parse(s.split("\n", 1)[1]); nok += 1
        continue
    ast.parse("\n".join(l for l in s.split("\n") if not l.lstrip().startswith(("!", "%")))); nok += 1
print("python cells parsed OK:", nok)
t = "\n".join(code(built)); assert "pip install" not in t and "sibling_variant" in t and "MIX_FROM = 6" in t
print("metadata.kaggle:", json.dumps(built["metadata"]["kaggle"]))
nsha = sha(text.encode()); print("kernel ipynb sha256:", nsha)

REQ = HERE / "req"; REQ.mkdir(exist_ok=True)
common = dict(requester_name="T1 v22-H9", requester_dispatch=DISPATCH)
(REQ / "koz51.json").write_text(json.dumps(dict(common, kind="kaggle_kernel",
    title=f"v22-H9 koz51: kozykappa V51 셀 바이트 사본(공개 실측 0.741, run 382762375; areebbb v40 채점 경로와 같음), ipynb sha {nsha[:12]}, "
          "입력 35 = H8. FAST_COMMIT 짧은 경로, hard 0.5h, T4×2. 제출은 R64 1칸(watch_h9.sh)",
    job_id="v22_h9_koz51", kernel_dir="analysis_v22/H9_areebbb/kernel_H9", download_dir="out/v22/H9/kernel_out",
    outputs=["out/v22/H9/kernel_out/submission.parquet"],
    done_marker="Public example only. Three placeholders check the file format.",
    fail_marker="Traceback (most recent call last)", timeout_h=0.5), indent=2, ensure_ascii=False) + "\n")
(REQ / "submit_koz51.json").write_text(json.dumps(dict(common, kind="kaggle_submit",
    title="v22-H9 koz51 제출(R64 1칸, V51 판 실측 0.741 ≥ 0.739): ntl-v22-h9-koz51 v1 = kozykappa V51 셀 바이트 사본",
    job_id="v22_h9_koz51_submit", s1_decision=True, competition="name-that-llm", kernel=f"blkbeansoymilk/{SLUG}", kernel_version=1,
    file="submission.parquet",
    message="R64 copy, byte copy of kozykappa V51 cells (public 0.741, banany338 V4 + paired ATLAS calibration), Apache-2.0 lineage, our metadata only"),
    indent=2, ensure_ascii=False) + "\n")
print("requests written:", sorted(p.name for p in REQ.iterdir()))
