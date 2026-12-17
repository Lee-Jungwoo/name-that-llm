"""v24-H4: den42pin (R100 pinned copy, LB 0.744) + the three V1 cover constants of v23-H2 (33 -> 50 %). Nothing else changes.
The ipynb is the den42pin file with three raw-text replacements (each target occurs exactly once in the file); every other byte is kept.
kernel-metadata = den42pin's (docker 2757e0c7 pinned original, versioned sources), only id/title/code_file change. R80 CPU check + expq requests.
    .venv/bin/python -I analysis_v24/H4_e1den/make_h4e.py | tee analysis_v24/H4_e1den/logs/make_h4e.log
"""
import ast, difflib, hashlib, json, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]
BASE = ROOT / "analysis_v23/H4_pinned/kernel_den42pin"
BASE_NB = BASE / "ntl-v23-h4-den42pin.ipynb"
BASE_SHA = "10eb5a5316372824178991aea7239a1299ac84431576c9ca9410d8d0b3a390b8"
IMG = "gcr.io/kaggle-private-byod/python@sha256:2757e0c7d1e0a9cb43da657b97e223c321a98f5014bdf64f44f2f6b083ad2b2f"
SLUG = "ntl-v24-h4-e1cover50"
DISPATCH = "ctx_05ef5f927c2d"
# raw JSON text of the ipynb (sources are single strings with escaped newlines / quotes)
EDITS = [
    ("def score(store, cfg, inputs, devices, dtype, group_limit=100_000, log=print):",
     "def score(store, cfg, inputs, devices, dtype, group_limit=145_000, log=print):"),
    ("\\nTOKEN_LIMIT = 184_000\\n", "\\nTOKEN_LIMIT = 280_000\\n"),
    ('\\"--max-cover\\",\\n            \\"0.40\\",', '\\"--max-cover\\",\\n            \\"0.50\\",'),
]
fails = []
def check(name, ok, info=""):
    print(("PASS " if ok else "FAIL ") + name + (f"  [{info}]" if info != "" else "")); ok or fails.append(name)
sha = lambda b: hashlib.sha256(b).hexdigest()
code = lambda nb: ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]

raw = BASE_NB.read_bytes(); check("base ipynb sha == den42pin 10eb5a53", sha(raw) == BASE_SHA, sha(raw)[:12])
text = raw.decode("utf-8")
for old, new in EDITS:
    check(f"edit target unique in raw file: {old[:50]!r}", text.count(old) == 1, text.count(old)); text = text.replace(old, new)
out_b = text.encode("utf-8")
d = HERE / "kernel_H4"; d.mkdir(exist_ok=True)
(d / f"{SLUG}.ipynb").write_bytes(out_b)
om = json.loads((BASE / "kernel-metadata.json").read_text())
meta = dict(om, id=f"blkbeansoymilk/{SLUG}", title=SLUG, code_file=f"{SLUG}.ipynb")
(d / "kernel-metadata.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n")

# ---- R80 CPU check ----
base, built = json.loads(raw), json.loads(out_b)
check("byte diff only in the edited spans", len(out_b) == len(raw) and sum(a != b for a, b in zip(raw, out_b)) <= 12,
      f"len {len(raw)} -> {len(out_b)}, bytes differing {sum(a != b for a, b in zip(raw, out_b))}")
cb, cn = code(base), code(built)
check("code cells 51", len(cb) == len(cn) == 51, len(cn))
dl = [l for a, b in zip(cb, cn) for l in difflib.unified_diff(a.split("\n"), b.split("\n"), lineterm="", n=0)
      if l[:1] in "+-" and not l.startswith(("+++", "---"))]
check("code diff vs den42pin = exactly the 3 constant lines (-3 +3)", len(dl) == 6, dl)
for l in dl: print("   ", l)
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
mods = {s.split("\n", 1)[0].split()[1]: s.split("\n", 1)[1] for s in cn if s.startswith("%%writefile")}
check("paired_reader TOKEN_LIMIT 280_000", "\nTOKEN_LIMIT = 280_000\n" in mods["paired_reader.py"])
check("stream_author group_limit 145_000", "group_limit=145_000" in mods["stream_author.py"])
v1cell = next(s for s in cn if not s.startswith("%%writefile") and '"--max-cover",' in s and "v1_stage.py" in s)
check("V1 cell --max-cover 0.50", '"--max-cover",\n            "0.50",' in v1cell)

# cover path rehearsal on CPU: den42pin queue_size / stream_author split with the new constants on fake answer lengths
ns = {}
src = mods["paired_reader.py"]
start = src.index("\nMAX_TEXT_TOKENS") if "\nMAX_TEXT_TOKENS" in src else None
qs = src[src.index("def queue_size"):src.index("def check_scores")]
consts = "\n".join(l for l in src.split("\n") if l.startswith(("TOKEN_LIMIT =", "MAX_TEXT_TOKENS =")))
exec(compile("import numpy as np\n" + consts + "\n" + qs, "pr", "exec"), ns)
print("paired_reader consts:", consts.replace("\n", " | "))
rng = np.random.default_rng(0)
N = 4052                                   # test rows (v23-H2 ledger: 1,350 = 33.3 %)
lens = np.minimum(rng.lognormal(4.85, 0.55, size=N).astype(int) + 1, ns["MAX_TEXT_TOKENS"])
for cover in (0.40, 0.50):
    cand = lens[: int(cover * N)]
    n = ns["queue_size"](cand.tolist())
    print(f"  fake lengths (median {int(np.median(lens))}): cover {cover:.2f} -> candidates {len(cand)}, queue_size {n} "
          f"({n / N:.1%}), positions {int(np.sum(cand[:n] + 1))}")
sa = mods["stream_author.py"]
check("stream_author raises when a device load exceeds group_limit", "if max(split_loads) > group_limit:" in sa)
per_dev = 280_000 // 2 + ns["MAX_TEXT_TOKENS"]
check("two-device split of 280k + one text <= 145k", per_dev <= 145_000, per_dev)

nsha = sha(out_b)
print("built", d / f"{SLUG}.ipynb", "sha256", nsha)
(HERE / "build_h4e.json").write_text(json.dumps(dict(base_sha=BASE_SHA, built_sha=nsha, slug=f"blkbeansoymilk/{SLUG}", diff=dl), indent=1, ensure_ascii=False) + "\n")
REQ = HERE / "req"; REQ.mkdir(exist_ok=True)
common = dict(requester_name="T1 v24-H4", requester_dispatch=DISPATCH)
(REQ / "commit.json").write_text(json.dumps(dict(common, kind="kaggle_kernel",
    title=f"v24-H4 e1cover50: den42pin(LB 0.744, sha 10eb5a53) + V1 덮개 3줄(TOKEN_LIMIT 184k→280k, group_limit 100k→145k, --max-cover 0.40→0.50), "
          f"ipynb sha {nsha[:12]}, docker 2757e0c7 pinning original, 입력 판 = den42pin. FAST_COMMIT 커밋 런, T4×2, hard 0.3h. 제출은 R101 1칸(T1 직접)",
    job_id="v24_h4_e1cover50", kernel_dir="analysis_v24/H4_e1den/kernel_H4", download_dir="out/v24/H4/kernel_out",
    outputs=["out/v24/H4/kernel_out/submission.parquet"], fail_marker="Traceback (most recent call last)", timeout_h=0.3),
    indent=2, ensure_ascii=False) + "\n")
(REQ / "submit.json").write_text(json.dumps(dict(common, kind="kaggle_submit",
    title=f"v24-H4 제출(R101 E1 LB 한 칸, S1 12-18 00:0x 카드 승인 1): {SLUG} v1 = den42pin + V1 덮개 50 %",
    job_id="v24_h4_e1cover50_submit", s1_decision=True, competition="name-that-llm", kernel=f"blkbeansoymilk/{SLUG}", kernel_version=1,
    file="submission.parquet", message="R101 E1 GLM cover 50% on den42pin"), indent=2, ensure_ascii=False) + "\n")
print("requests:", sorted(p.name for p in REQ.iterdir()))
print("MAKE H4E", "PASS" if not fails else f"FAIL {fails}")
sys.exit(1 if fails else 0)
