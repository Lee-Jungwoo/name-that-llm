"""v21-H52: build kernel_Av734clean = kernel_Av734p20 (v20-H19, LB 0.734) minus the six inputs whose Kaggle page states no
licence (design.md 27b0ac1 + 2ac1a3b), and its expq request (validated, NOT enqueued; no push, no submission).

Changes, nothing else:
  1. kernel-metadata: dataset_sources minus REMOVED (order kept); id / title / code_file.
  2. cells 3 · 6 · 7 (mount checks): the same six names out of _SLUGS.
  3. cell 9: OQ1 / OQ4 = None (were first('**/ntl-q14-lora[-v4]/heads.safetensors')); bitsandbytes wheel glob keeps A's pip
     input "same bytes at two paths" by copying the one remaining wheel (lightningv08 assets) to /kaggle/temp/h52-whl/.
  4. cell 27: n14b_clean adapters [OQ4, N14B] / adapter_weights [0.72, 0.28] -> [N14B] / [1.0]; w 2.5 and the rest unchanged.
  5. ipynb metadata.kaggle trimmed to the hand-notebook form (spec_v21 addendum 2).

Use: .venv/bin/python -I analysis_v21/H52_clean/make_av734clean.py   (log: logs/make_av734clean.log)
"""
import ast
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "tools/exp_queue"))
import expq  # noqa: E402

BASE = ROOT / "analysis_v20/H19_av734/kernel_Av734p20"
OWNER = "blkbeansoymilk"
SLUG = "ntl-v21-h52-av734clean"
JOB = "v21_h52_av734clean"
REQUESTER = dict(requester_name="T1 v21-H52", requester_dispatch="ctx_a85802670a96")
DONE = "rows: [245586] (v20 = 245,586)"

REMOVED = [
    "nuridudak/ntl-q14-lora",
    "nuridudak/ntl-q14-lora-v4",
    "kirilltym/ntl-spectral-style-heads-paired-4404",
    "bbucxi/qwen35-9b-safetensors",
    "dhruvtibarewal/nlm-enc-v5",
    "dhruvtibarewal/nlm-offline-wheels",
]
NAMES = [r.split("/")[1] for r in REMOVED]
SLUG_CELLS = (3, 6, 7)
KAGGLE_META = {"accelerator": "nvidiaTeslaT4", "isInternetEnabled": False, "language": "python", "sourceType": "notebook",
               "isGpuEnabled": True}

OQ_OLD = ("    OQ1 = os.path.dirname(first('/kaggle/input/**/ntl-q14-lora/heads.safetensors'))\n"
          "    OQ4 = os.path.dirname(first('/kaggle/input/**/ntl-q14-lora-v4/heads.safetensors'))\n")
OQ_NEW = ("    OQ1 = None   # ours (v21-H52): nuridudak/ntl-q14-lora removed (licence not stated; OQ1 was never used)\n"
          "    OQ4 = None   # ours (v21-H52): nuridudak/ntl-q14-lora-v4 removed (licence not stated); n14b_clean runs on N14B alone\n")
WHL_OLD = ("    wheels = glob.glob('/kaggle/input/**/bitsandbytes-*.whl', recursive=True)\n"
           "    if wheels:\n")
WHL_NEW = ("    wheels = glob.glob('/kaggle/input/**/bitsandbytes-*.whl', recursive=True)\n"
           "    # ours (v21-H52): A passed two byte-identical copies of this wheel (nlm-offline-wheels + lightningv08 assets, sha256\n"
           "    # 55348a9a...). nlm-offline-wheels is removed (licence not stated); a second path to the same bytes keeps pip's input as in A.\n"
           "    if len(wheels) == 1:\n"
           "        os.makedirs('/kaggle/temp/h52-whl', exist_ok=True)\n"
           "        shutil.copy(wheels[0], os.path.join('/kaggle/temp/h52-whl', os.path.basename(wheels[0])))\n"
           "        wheels.append(os.path.join('/kaggle/temp/h52-whl', os.path.basename(wheels[0])))\n"
           "    if wheels:\n")
N14_OLD = '"adapters": [OQ4, N14B], "adapter_weights": [0.72, 0.28],'
N14_NEW = '"adapters": [N14B], "adapter_weights": [1.0],'


def src_of(c):
    s = c["source"]
    return "".join(s) if isinstance(s, list) else s


def sha(b):
    return hashlib.sha256(b).hexdigest()


def drop_names(s):
    """Remove the six names from the _SLUGS list of a mount-check cell, keeping the cell's own list layout."""
    out = []
    for line in s.splitlines(keepends=True):
        if line.lstrip().startswith("_SLUGS = [") and line.rstrip().endswith("]"):
            head, lst = line.split("=", 1)
            nl = "\n" if line.endswith("\n") else ""
            vals = ast.literal_eval(lst.strip())
            assert all(n in vals for n in NAMES), line[:80]
            line = head + "= " + json.dumps([v for v in vals if v not in NAMES]) + nl
        elif line.strip().rstrip(",").strip('"') in NAMES and line.strip().startswith('"'):
            continue   # one name per line (cell 6)
        out.append(line)
    return "".join(out)


def build():
    meta_b = json.loads((BASE / "kernel-metadata.json").read_text(encoding="utf-8"))
    nb_bytes = (BASE / meta_b["code_file"]).read_bytes()
    nb = json.loads(nb_bytes)
    cells = nb["cells"]
    for i in SLUG_CELLS:
        s = src_of(cells[i])
        assert s.count("_SLUGS = [") == 1, i
        cells[i]["source"] = drop_names(s).splitlines(keepends=True)
    s9 = src_of(cells[9])
    for old, new in ((OQ_OLD, OQ_NEW), (WHL_OLD, WHL_NEW)):
        assert s9.count(old) == 1, old[:60]
        s9 = s9.replace(old, new)
    cells[9]["source"] = s9.splitlines(keepends=True)
    s27 = src_of(cells[27])
    assert s27.count(N14_OLD) == 1 and "MODELS = [" in s27
    cells[27]["source"] = s27.replace(N14_OLD, N14_NEW).splitlines(keepends=True)
    nb["metadata"]["kaggle"] = dict(KAGGLE_META)

    meta = dict(meta_b)
    assert all(r in meta_b["dataset_sources"] for r in REMOVED)
    meta.update(id=f"{OWNER}/{SLUG}", title=SLUG, code_file=f"{SLUG}.ipynb",
                dataset_sources=[d for d in meta_b["dataset_sources"] if d not in REMOVED])
    d = HERE / "kernel_Av734clean"
    d.mkdir(exist_ok=True)
    for old in d.glob("*.ipynb"):
        old.unlink()
    text = json.dumps(nb, ensure_ascii=False, indent=1) + "\n"
    (d / meta["code_file"]).write_text(text, encoding="utf-8")
    (d / "kernel-metadata.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    rec = dict(variant="Av734clean", slug=meta["id"], base=str(BASE.relative_to(ROOT)), base_ipynb_sha256=sha(nb_bytes),
               cells=len(cells), ipynb_sha256=sha(text.encode()), changed_cells=[3, 6, 7, 9, 27], removed=REMOVED,
               n_datasets=len(meta["dataset_sources"]), n_datasets_base=len(meta_b["dataset_sources"]))
    (d / "make_record.json").write_text(json.dumps(rec, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")

    r = dict(REQUESTER, kind="kaggle_kernel",
             title="v21-H52 Av734clean: Av734p20(LB 0.734) − 라이선스 표기 없는 입력 6개(n14b_clean = N14B 단독 1.0, 셀 3 · 6 · 7 · 9 · 27). "
                   "FAST_COMMIT 짧은 경로(입력 점검 + pool 판 20 assert + CPU 미리보기), hard 1.0h, T4×2. 넣기 · 제출은 S1(R77 (ii)안 후보, 사용자 결정)",
             job_id=JOB, kernel_dir="analysis_v21/H52_clean/kernel_Av734clean", download_dir="out/v21/H52/kernel_out_Av734clean",
             outputs=["out/v21/H52/kernel_out_Av734clean/submission.parquet", "out/v21/H52/kernel_out_Av734clean/variant-proof.json"],
             done_marker=DONE, fail_marker="H3 FAIL", timeout_h=1.0)
    (HERE / "req").mkdir(exist_ok=True)
    (HERE / "req/av734clean.json").write_text(json.dumps(r, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    errs, _ = expq.validate(r, expq.Config(repo_root=str(ROOT)))
    print(json.dumps(rec, ensure_ascii=False))
    print(f"expq.validate errors: {errs}")
    ok = not errs
    print("== MAKE AV734CLEAN " + ("PASS" if ok else "FAIL") + " ==", flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(build())
