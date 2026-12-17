"""v24-H8: den42pin (R100 pinned copy, LB 0.744) + Kimi cover KIMI_POSITIONS 104k -> 140k + kirilltym V54 kimi_reader.final() VRAM trim.
The ipynb is the den42pin file with two raw-text replacements (each target occurs exactly once in the file); every other byte is kept.
kernel-metadata = den42pin's (docker 2757e0c7 pinned original, versioned sources), only id/title/code_file change. R80 CPU check + expq requests.
    out/venv_torch/venv/bin/python -I analysis_v24/H8_kimicov/make_h8.py | tee analysis_v24/H8_kimicov/logs/make_h8.log
"""
import ast, difflib, hashlib, json, sys, tempfile
from pathlib import Path
import numpy as np, pandas as pd

HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]
BASE = ROOT / "analysis_v23/H4_pinned/kernel_den42pin"
BASE_NB = BASE / "ntl-v23-h4-den42pin.ipynb"
BASE_SHA = "10eb5a5316372824178991aea7239a1299ac84431576c9ca9410d8d0b3a390b8"
V54_NB = next((ROOT / "out/v24/H3/pull_kir54").glob("*.ipynb"))
V54_SHA6 = "6fa16b69"
IMG = "gcr.io/kaggle-private-byod/python@sha256:2757e0c7d1e0a9cb43da657b97e223c321a98f5014bdf64f44f2f6b083ad2b2f"
SLUG = "ntl-v24-h8-kimicov"
DISPATCH = "ctx_13bb93519ee2"
NEW_POS = 140_000
fails = []
def check(name, ok, info=""):
    print(("PASS " if ok else "FAIL ") + name + (f"  [{info}]" if info != "" else "")); ok or fails.append(name)
sha = lambda b: hashlib.sha256(b).hexdigest()
code = lambda nb: ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
mods_of = lambda cs: {s.split("\n", 1)[0].split()[1]: s.split("\n", 1)[1] for s in cs if s.startswith("%%writefile")}
esc = lambda s: json.dumps(s)[1:-1]          # the ipynb stores each cell source as one JSON string

raw = BASE_NB.read_bytes(); check("base ipynb sha == den42pin 10eb5a53", sha(raw) == BASE_SHA, sha(raw)[:12])
v54raw = V54_NB.read_bytes(); check("V54 ipynb sha 6fa16b69", sha(v54raw).startswith(V54_SHA6), sha(v54raw)[:12])
den_kr = mods_of(code(json.loads(raw)))["kimi_reader.py"]
v54_kr = mods_of(code(json.loads(v54raw)))["kimi_reader.py"]
def final_block(src):
    a = src.index("    def final(self, Wf):\n"); b = src.index("        out = {k: v.cpu() for k, v in out.items()}\n", a)
    return src[a:b]
old_final, new_final = final_block(den_kr), final_block(v54_kr)
check("V54 kimi_reader == den42pin kimi_reader outside final() (modulo trailing newline)",
      den_kr.replace(old_final, new_final).rstrip("\n") == v54_kr.rstrip("\n"))
EDITS = [("\\nKIMI_POSITIONS = 104_000\\n", f"\\nKIMI_POSITIONS = {NEW_POS:_}\\n"), (esc(old_final), esc(new_final))]
text = raw.decode("utf-8")
for old, new in EDITS:
    check(f"edit target unique in raw file: {old[:50]!r}", text.count(old) == 1, text.count(old)); text = text.replace(old, new)
out_b = text.encode("utf-8")
d = HERE / "kernel_H8"; d.mkdir(exist_ok=True)
(d / f"{SLUG}.ipynb").write_bytes(out_b)
om = json.loads((BASE / "kernel-metadata.json").read_text())
meta = dict(om, id=f"blkbeansoymilk/{SLUG}", title=SLUG, code_file=f"{SLUG}.ipynb")
(d / "kernel-metadata.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n")

# ---- R80 CPU check ----
base, built = json.loads(raw), json.loads(out_b)
cb, cn = code(base), code(built)
check("code cells 51", len(cb) == len(cn) == 51, len(cn))
changed = [i for i, (a, b) in enumerate(zip(cb, cn)) if a != b]
check("changed code cells = kimi_plan (27) + kimi_reader (35) only", changed == [27, 35], changed)
dl = [l for a, b in zip(cb, cn) for l in difflib.unified_diff(a.split("\n"), b.split("\n"), lineterm="", n=0)]
for l in dl: print("   ", l)
mn = mods_of(cn)
check("built kimi_reader.py == V54 kimi_reader.py (modulo trailing newline)", mn["kimi_reader.py"].rstrip("\n") == v54_kr.rstrip("\n"))
check("kimi_plan KIMI_POSITIONS 140_000", "\nKIMI_POSITIONS = 140_000\n" in mn["kimi_plan.py"])
check("kimi_plan GLM_POSITIONS_FOR_KIMI untouched 20_000", "\nGLM_POSITIONS_FOR_KIMI = 20_000\n" in mn["kimi_plan.py"])
check("kimi_worker unchanged and reads plan.KIMI_POSITIONS", mn["kimi_worker.py"] == mods_of(cb)["kimi_worker.py"]
      and "prepare_pass(frame, queue, tokenizer, prefix, devices, plan.KIMI_POSITIONS)" in mn["kimi_worker.py"])
check("Kimi worker reads only logp + pooled from final()", 'group["logp"]' in mn["kimi_worker.py"] and '"ent"' not in mn["kimi_worker.py"] and '"top1"' not in mn["kimi_worker.py"])
check("markdown cells equal", [c["source"] for c in base["cells"] if c["cell_type"] != "code"] == [c["source"] for c in built["cells"] if c["cell_type"] != "code"])
check("notebook metadata equal", base["metadata"] == built["metadata"])
check("kernel-metadata: only id/title/code_file differ", {k for k in set(om) | set(meta) if om.get(k) != meta.get(k)} == {"id", "title", "code_file"})
check("docker pinned original 2757e0c7", meta["docker_image"] == IMG and meta["docker_image_pinning_type"] == "original")
check("is_private true, gpu, no internet, T4", meta["is_private"] is True and meta["enable_gpu"] and not meta["enable_internet"] and meta["machine_shape"] == "NvidiaTeslaT4")
nok = 0
for s in cn:
    if s.startswith("%%writefile"):
        if s.split("\n", 1)[0].endswith(".py"): ast.parse(s.split("\n", 1)[1]); nok += 1
        continue
    ast.parse("\n".join(l for l in s.split("\n") if not l.lstrip().startswith(("!", "%")))); nok += 1
print("python cells parsed OK:", nok)
check("FAST_COMMIT present", "FAST_COMMIT" in "\n".join(cn))

# rehearsal with the BUILT modules (design 0.2): rows one pass takes, two-card guard
tmp = Path(tempfile.mkdtemp())
for m in ("kimi_reader.py", "kimi_worker.py", "kimi_plan.py", "stream_author.py"): (tmp / m).write_text(mn[m])
sys.path.insert(0, str(tmp))
import kimi_reader, kimi_worker, kimi_plan  # noqa: E402
check("imported built kimi_plan.KIMI_POSITIONS == 140000", kimi_plan.KIMI_POSITIONS == NEW_POS)
tok = kimi_reader.Tok(ROOT / "out/v21/H35/ext/kimi_meta/int3-t4-p0/tiktoken.model")
tr = pd.read_csv(ROOT / "data/name-that-llm/train.csv", dtype={"id": str})
frame = tr[["id", "text"]].copy(); frame["text"] = frame.text.fillna("").astype(str)
order = np.random.default_rng(0).permutation(len(frame))
class T: encode = staticmethod(tok.encode)
got = {}
for lim in (104_000, kimi_plan.KIMI_POSITIONS):
    rows, seqs, splits = kimi_worker.prepare_pass(frame, order, T, [163589], ["cuda:0", "cuda:1"], lim)
    got[lim] = len(rows)
    print(f"  rehearsal {lim:,}: rows {len(rows)}, positions {sum(map(len, seqs)):,}, loads {[int(sum(len(seqs[j]) for j in p)) for _, p in splits]}")
check("cover grows 104k -> 140k on the same queue (695 -> 937)", got[104_000] == 695 and got[NEW_POS] == 937, got)

nsha = sha(out_b)
print("built", d / f"{SLUG}.ipynb", "sha256", nsha)
(HERE / "build_h8.json").write_text(json.dumps(dict(base_sha=BASE_SHA, built_sha=nsha, slug=f"blkbeansoymilk/{SLUG}", diff=dl), indent=1, ensure_ascii=False) + "\n")
REQ = HERE / "req"; REQ.mkdir(exist_ok=True)
common = dict(requester_name="T1 v24-H8", requester_dispatch=DISPATCH)
(REQ / "commit.json").write_text(json.dumps(dict(common, kind="kaggle_kernel",
    title=f"v24-H8 kimicov: den42pin(LB 0.744, sha 10eb5a53) + KIMI_POSITIONS 104k→140k + V54 kimi_reader.final() VRAM 패치, "
          f"ipynb sha {nsha[:12]}, docker 2757e0c7 pinning original, 입력 판 = den42pin. FAST_COMMIT 커밋 런, T4×2, hard 0.3h. 제출은 R101 1칸(T1 직접)",
    job_id="v24_h8_kimicov", kernel_dir="analysis_v24/H8_kimicov/kernel_H8", download_dir="out/v24/H8/kernel_out",
    outputs=["out/v24/H8/kernel_out/submission.parquet"], fail_marker="Traceback (most recent call last)", timeout_h=0.3),
    indent=2, ensure_ascii=False) + "\n")
(REQ / "submit.json").write_text(json.dumps(dict(common, kind="kaggle_submit",
    title=f"v24-H8 제출(R101 LB 한 칸, S1 12-18 01:2x 카드 승인 1): {SLUG} v1 = den42pin + Kimi 덮개 140k + V54 VRAM 패치",
    job_id="v24_h8_kimicov_submit", s1_decision=True, competition="name-that-llm", kernel=f"blkbeansoymilk/{SLUG}", kernel_version=1,
    file="submission.parquet", message="R101 Kimi cover 104k->140k + V54 VRAM patch on den42pin"), indent=2, ensure_ascii=False) + "\n")
print("requests:", sorted(p.name for p in REQ.iterdir()))
print("MAKE H8", "PASS" if not fails else f"FAIL {fails}")
sys.exit(1 if fails else 0)
