"""v24-H5: den42pin (R100 pinned copy, LB 0.744) + Residual fit on train + pool v22 family rows (resext_block.py). Nothing else changes.
The ipynb is the den42pin file with two raw-text replacements in code cell 34 (each target occurs exactly once); every other byte is kept.
kernel-metadata = den42pin's + one input crtproduction/name-that-llm-open-pool/24. R80 CPU check incl. a server rehearsal of the
built cell 34 (pool file, local train, fake test = train texts), expq requests.
    out/venv_torch/venv/bin/python analysis_v24/H5_resext/make_h5.py | tee analysis_v24/H5_resext/logs/make_h5.log
"""
import ast, difflib, hashlib, json, os, resource, sys, tempfile, time
from pathlib import Path
import numpy as np, pandas as pd

HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]
BASE = ROOT / "analysis_v23/H4_pinned/kernel_den42pin"
BASE_NB = BASE / "ntl-v23-h4-den42pin.ipynb"
BASE_SHA = "10eb5a5316372824178991aea7239a1299ac84431576c9ca9410d8d0b3a390b8"
IMG = "gcr.io/kaggle-private-byod/python@sha256:2757e0c7d1e0a9cb43da657b97e223c321a98f5014bdf64f44f2f6b083ad2b2f"
POOL_SRC = "crtproduction/name-that-llm-open-pool/24"
POOL_FILE = ROOT / "data/open-pool-v22/ntl_open_pool.parquet"
SLUG = "ntl-v24-h5-resext"
DISPATCH = "ctx_b6592c024ffa"
BLOCK = (HERE / "resext_block.py").read_text()
esc = lambda s: json.dumps(s, ensure_ascii=False)[1:-1]
ANCHOR = 'if not FAST_COMMIT:\n    print("Checking sibling models and typography", flush=True)'
FIT_OLD = '    post_model = Residual(labels).fit(train_df.text.fillna("").astype(str), train_df.model)'
FIT_NEW = ('    post_model = Residual(labels).fit(list(train_df.text.fillna("").astype(str)) + RESEXT_TEXT, '
           'np.r_[train_df.model.to_numpy(dtype=object), np.asarray(RESEXT_MODEL, dtype=object)])')
EDITS = [('"source":"' + esc(ANCHOR), '"source":"' + esc(BLOCK + ANCHOR)), (esc(FIT_OLD), esc(FIT_NEW))]
fails = []
def check(name, ok, info=""):
    print(("PASS " if ok else "FAIL ") + name + (f"  [{info}]" if info != "" else "")); ok or fails.append(name)
sha = lambda b: hashlib.sha256(b).hexdigest()
code = lambda nb: ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]

raw = BASE_NB.read_bytes(); check("base ipynb sha == den42pin 10eb5a53", sha(raw) == BASE_SHA, sha(raw)[:12])
text = raw.decode("utf-8")
for old, new in EDITS:
    check(f"edit target unique in raw file: {old[:60]!r}", text.count(old) == 1, text.count(old)); text = text.replace(old, new)
out_b = text.encode("utf-8")
d = HERE / "kernel_H5"; d.mkdir(exist_ok=True)
(d / f"{SLUG}.ipynb").write_bytes(out_b)
om = json.loads((BASE / "kernel-metadata.json").read_text())
meta = dict(om, id=f"blkbeansoymilk/{SLUG}", title=SLUG, code_file=f"{SLUG}.ipynb", dataset_sources=om["dataset_sources"] + [POOL_SRC])
(d / "kernel-metadata.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n")

# ---- R80 CPU check ----
base, built = json.loads(raw), json.loads(out_b)
cb, cn = code(base), code(built)
check("code cells 51", len(cb) == len(cn) == 51, len(cn))
check("only code cell 34 differs", [i for i, (a, b) in enumerate(zip(cb, cn)) if a != b] == [34])
dl = [l for l in difflib.unified_diff(cb[34].split("\n"), cn[34].split("\n"), lineterm="", n=0) if l[:1] in "+-" and not l.startswith(("+++", "---"))]
minus = [l for l in dl if l.startswith("-")]; plus = [l for l in dl if l.startswith("+")]
check("cell 34 diff = -1 (fit line) + block lines + new fit line", minus == ["-" + FIT_OLD] and len(plus) == BLOCK.count("\n") + 1, f"-{len(minus)} +{len(plus)}")
check("cell 34 = block + den42pin cell 34 with the fit line swapped", cn[34] == BLOCK + cb[34].replace(FIT_OLD, FIT_NEW))
check("markdown cells equal", [c["source"] for c in base["cells"] if c["cell_type"] != "code"] == [c["source"] for c in built["cells"] if c["cell_type"] != "code"])
check("notebook metadata equal", base["metadata"] == built["metadata"])
check("kernel-metadata: only id/title/code_file/dataset_sources differ", {k for k in set(om) | set(meta) if om.get(k) != meta.get(k)} == {"id", "title", "code_file", "dataset_sources"})
check("dataset_sources = den42pin 13 + pool v24", meta["dataset_sources"][:-1] == om["dataset_sources"] and meta["dataset_sources"][-1] == POOL_SRC and len(meta["dataset_sources"]) == 14)
check("docker pinned original 2757e0c7", meta["docker_image"] == IMG and meta["docker_image_pinning_type"] == "original")
check("is_private true, gpu, no internet, T4", meta["is_private"] is True and meta["enable_gpu"] and not meta["enable_internet"] and meta["machine_shape"] == "NvidiaTeslaT4")
nok = 0
for s in cn:
    if s.startswith("%%writefile"):
        if s.split("\n", 1)[0].endswith(".py"): ast.parse(s.split("\n", 1)[1]); nok += 1
        continue
    ast.parse("\n".join(l for l in s.split("\n") if not l.lstrip().startswith(("!", "%")))); nok += 1
print("python cells parsed OK:", nok)
check("FAST_COMMIT present; block sits before 'if not FAST_COMMIT:' (runs in commit run)", "FAST_COMMIT" in "\n".join(cn) and cn[34].index("_resext_rows(") < cn[34].index("if not FAST_COMMIT:"))
check("names the block needs exist in cell 0 (os, time, Path, pd, DATA, V1_TEST_CSV)",
      all(k in cb[0] for k in ("import os", "import time", "from pathlib import Path", "import pandas as pd", "\nDATA = ", "\nV1_TEST_CSV = ")))
check("pool file size matches the block's size check", POOL_FILE.stat().st_size == 250200449, POOL_FILE.stat().st_size)

# ---- rehearsal of built cell 34 on the server (only /kaggle/input differs) ----
mods = {s.split("\n", 1)[0].split()[1]: s.split("\n", 1)[1] for s in cn if s.startswith("%%writefile")}
tmp = Path(tempfile.mkdtemp(prefix="h5_", dir=os.environ.get("TMPDIR", "/tmp")))
pdir = tmp / "input/datasets/crtproduction/name-that-llm-open-pool"; pdir.mkdir(parents=True); (pdir / "ntl_open_pool.parquet").symlink_to(POOL_FILE)
tr = pd.read_csv(ROOT / "data/name-that-llm/train.csv")
fake_test = tmp / "test.csv"; tr[["id", "text"]].to_csv(fake_test, index=False)   # fake test = 2,699 train texts (dedup must not remove pool rows wrongly)
ns = dict(DATA=str(ROOT / "data/name-that-llm"), V1_TEST_CSV=str(fake_test), FAST_COMMIT=True, pd=pd, np=np, os=os, time=time, Path=Path)
blk_run = cn[34][: cn[34].index("if not FAST_COMMIT:")].replace('Path("/kaggle/input")', f'Path("{tmp}/input")')
check("rehearsal changes only the /kaggle/input root", blk_run.count(str(tmp)) == 1)
t0 = time.time(); exec(compile(blk_run, "cell34_block", "exec"), ns); t_blk = time.time() - t0
st = ns["_RX_STAT"]
check("rehearsal: 16 labels x 8,000 rows added", st["added"] == 128000 and all(st[f"n_{l}"] == 8000 for l in sorted(tr.model.unique()) if l.split("-")[0] in ("claude", "gpt", "gemini", "glm")), st["added"])
check("rehearsal: RESEXT_TEXT / RESEXT_MODEL aligned, labels valid", len(ns["RESEXT_TEXT"]) == len(ns["RESEXT_MODEL"]) and set(ns["RESEXT_MODEL"]) <= set(tr.model))
PN = {}; exec(mods["pngy_residual.py"], PN)
labels = sorted(tr.model.unique()); train_df = tr
fit_ns = dict(Residual=PN["Residual"], labels=labels, train_df=train_df, np=np, RESEXT_TEXT=ns["RESEXT_TEXT"], RESEXT_MODEL=ns["RESEXT_MODEL"])
t0 = time.time(); exec(FIT_NEW.strip(), fit_ns); t_fit = time.time() - t0
pm = fit_ns["post_model"]
base_lp = np.log(np.full((len(tr), 18), 1 / 18))
t0 = time.time(); ref = pm.predict_log_probability(base_lp, tr.text.fillna("").astype(str)); t_pred = time.time() - t0
check("rehearsal: 4 family LRs fitted on train + ext rows", len(pm.models) == 4 and all(len(m.classes_) == len(c) for c, m in pm.models))
check("rehearsal: refined log-probs finite, shape", np.isfinite(ref).all() and ref.shape == (len(tr), 18))
rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
print(f"rehearsal times: block {t_blk:.0f}s (sampler {st}), fit {t_fit:.0f}s, predict 2,699 rows {t_pred:.1f}s; peak RSS {rss:.2f} GB")
for p in (pdir / "ntl_open_pool.parquet", fake_test): p.unlink()

nsha = sha(out_b)
print("built", d / f"{SLUG}.ipynb", "sha256", nsha)
print("cell 34 diff vs den42pin:"); [print("   ", l) for l in dl]
(HERE / "build_h5.json").write_text(json.dumps(dict(base_sha=BASE_SHA, built_sha=nsha, slug=f"blkbeansoymilk/{SLUG}", added_source=POOL_SRC,
    rehearsal=dict(stat=st, block_s=round(t_blk), fit_s=round(t_fit), predict_s=round(t_pred, 1), peak_rss_gb=round(rss, 2)), diff=dl), indent=1, ensure_ascii=False) + "\n")
REQ = HERE / "req"; REQ.mkdir(exist_ok=True)
common = dict(requester_name="T1 v24-H5", requester_dispatch=DISPATCH)
(REQ / "commit.json").write_text(json.dumps(dict(common, kind="kaggle_kernel",
    title=f"v24-H5 resext: den42pin(LB 0.744, sha 10eb5a53) + Residual fit에 pool v22(Kaggle 판 24) 무리 행 16 × 8k, ipynb sha {nsha[:12]}, "
          f"docker 2757e0c7 pinning original, 입력 = den42pin 13 + {POOL_SRC}. FAST_COMMIT 커밋 런(표집 블록은 커밋 런에서도 돎), T4×2, hard 0.3h. 제출은 R101 1칸(T1 직접)",
    job_id="v24_h5_resext", kernel_dir="analysis_v24/H5_resext/kernel_H5", download_dir="out/v24/H5/kernel_out",
    outputs=["out/v24/H5/kernel_out/submission.parquet"], fail_marker="Traceback (most recent call last)", timeout_h=0.3),
    indent=2, ensure_ascii=False) + "\n")
(REQ / "submit.json").write_text(json.dumps(dict(common, kind="kaggle_submit",
    title=f"v24-H5 제출(R101 R3g-01 LB 한 칸, S1 12-18 00:3x 카드 승인 1): {SLUG} v1 = den42pin + Residual fit pool v22 행",
    job_id="v24_h5_resext_submit", s1_decision=True, competition="name-that-llm", kernel=f"blkbeansoymilk/{SLUG}", kernel_version=1,
    file="submission.parquet", message="R101 R3g-01 Residual fit + pool v22 rows, den42pin base"), indent=2, ensure_ascii=False) + "\n")
print("requests:", sorted(p.name for p in REQ.iterdir()))
print("MAKE H5", "PASS" if not fails else f"FAIL {fails}")
sys.exit(1 if fails else 0)
