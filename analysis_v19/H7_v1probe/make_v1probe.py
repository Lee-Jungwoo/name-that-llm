"""v19-H7: build kernel_v1probe (slug ntl-v19-h7-v1probe) and its expq request. No network, no push.

The notebook = nb_cells.py split on '# %% CELL' lines, with the V1 payload (base64 + sha) and the ntl-segrun sha
taken from A' (analysis_v19/H5_apack/kernel_Apack, cell 30) and probe_run.py inlined as a %%writefile cell.

Checks (all must hold, else FAIL):
  1. payload base64 is the exact string of A' cell 30, its sha256 matches the pin there, and run_pipeline.py inside
     is the file A' runs (the probe calls it unchanged)
  2. the ntl-segrun sha pinned here equals A' cell 30's pin
  3. metadata: private, GPU, no internet, no docker_image, machine_shape as A', inputs <= 50 and every input is one
     A' also attaches (GLM segments, the ntl-bin kernel output, the competition)
  4. the notebook compiles (magics stripped) and every placeholder is filled
  5. expq.validate(request) has no errors
Use: .venv/bin/python analysis_v19/H7_v1probe/make_v1probe.py [--slug ntl-v19-h7-v1probe] 2>&1 | tee analysis_v19/H7_v1probe/logs/make_v1probe.log
"""
import argparse
import base64
import hashlib
import io
import json
import re
import sys
import tarfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "tools/exp_queue"))
import expq  # noqa: E402

SRC = ROOT / "analysis_v19/H5_apack/kernel_Apack"
OWNER = "blkbeansoymilk"
DATASETS = ["jinghengwu/ntl-flash-iq3xxs-segs", "jinghengwu/ntl-glm53-iq3xxs-segs-a", "jinghengwu/ntl-glm53-iq3xxs-segs-b"]
KERNELS = ["estopadilla/ntl-glm-prefix-ab"]
REQUESTER = dict(requester_name="T1 v19-H7", requester_dispatch="ctx_3ad22645fe50")
results = []


def check(name, ok, detail=""):
    results.append(ok)
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f": {detail}" if detail else ""), flush=True)


def src_of(c):
    s = c.get("source", "")
    return "".join(s) if isinstance(s, list) else s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--slug", default="ntl-v19-h7-v1probe")
    ap.add_argument("--dir", default="kernel_v1probe")
    ap.add_argument("--job", default="v19_h7_v1probe")
    a = ap.parse_args()

    meta_s = json.loads((SRC / "kernel-metadata.json").read_text(encoding="utf-8"))
    nb_s = json.loads((SRC / meta_s["code_file"]).read_text(encoding="utf-8"))
    c30 = src_of(nb_s["cells"][30])
    payload = re.search(r'V1_PAYLOAD = "([^"]+)"', c30).group(1)
    pay_sha = re.search(r'hexdigest\(\) == "([0-9a-f]{64})"', c30).group(1)
    bin_sha = re.search(r'_sha\(p\) == "([0-9a-f]{64})"', c30).group(1)
    raw = base64.b64decode(payload)
    check("1 payload sha matches A' pin", hashlib.sha256(raw).hexdigest() == pay_sha, pay_sha[:12])
    names = tarfile.open(fileobj=io.BytesIO(raw), mode="r:gz").getnames()
    check("1 payload holds run_pipeline.py, segio.py, features.py, ll_model.json",
          all(n in names for n in ("run_pipeline.py", "segio.py", "features.py", "ll_model.json")), str(names))
    check("2 ntl-segrun sha = A' pin", bin_sha.startswith("a9e071e1529b"), bin_sha[:12])

    probe = (HERE / "probe_run.py").read_text(encoding="utf-8")
    text = (HERE / "nb_cells.py").read_text(encoding="utf-8")
    parts = re.split(r"^# %% CELL (\w+)\n", text, flags=re.M)
    cells = []
    for name, body in zip(parts[1::2], parts[2::2]):
        body = (body.replace("@@V1_PAYLOAD@@", payload).replace("@@PAYLOAD_SHA@@", pay_sha)
                .replace("@@BIN_SHA@@", bin_sha).replace("@@PROBE_RUN@@", probe.rstrip("\n")))
        cells.append((name, body.rstrip("\n") + "\n"))
    check("4 cells setup, probe_run, runs, summary", [n for n, _ in cells] == ["setup", "probe_run", "runs", "summary"])
    check("4 no placeholder left", not any("@@" in b for _, b in cells))
    for name, body in cells:
        code = body if not body.startswith("%%writefile") else body.split("\n", 1)[1]
        try:
            compile(code, name, "exec")
            check(f"4 cell {name} compiles", True)
        except SyntaxError as e:
            check(f"4 cell {name} compiles", False, repr(e))
    check("4 probe_run cell is a %%writefile of probe_run.py",
          cells[1][1] == "%%writefile /kaggle/temp/h7/probe_run.py\n" + probe.rstrip("\n") + "\n")

    md = ("# v19-H7 V1 --pack speed probe (ours)\n\nGLM-5.3 and GLM-5.3-Flash likelihood (V1 stage of our A' kernel, "
          "public layer-segment GGUFs and ntl-segrun) of 200 random train texts, without --pack (seq-batch 8) and with "
          "--pack, timed per segment call. Measures fixed cost, seconds per row, GPU memory and the likelihood "
          "difference of the two runs.\n")
    nb = {"cells": [{"cell_type": "markdown", "metadata": {}, "source": md}]
          + [{"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": b} for _, b in cells],
          "metadata": nb_s.get("metadata", {}), "nbformat": 4, "nbformat_minor": 4}

    meta = {"id": f"{OWNER}/{a.slug}", "title": a.slug, "code_file": f"{a.slug}.ipynb", "language": "python",
            "kernel_type": "notebook", "is_private": True, "enable_gpu": True, "enable_tpu": False,
            "enable_internet": False, "keywords": [], "dataset_sources": DATASETS, "kernel_sources": KERNELS,
            "competition_sources": ["name-that-llm"], "model_sources": [], "machine_shape": meta_s["machine_shape"]}
    n_in = len(DATASETS) + len(KERNELS) + 1
    check("3 private, GPU, no internet, no docker_image", meta["is_private"] and meta["enable_gpu"]
          and not meta["enable_internet"] and "docker_image" not in meta)
    check("3 inputs <= 50 and a subset of A' inputs", n_in <= 50 and set(DATASETS) <= set(meta_s["dataset_sources"])
          and set(KERNELS) <= set(meta_s["kernel_sources"]) and meta_s["competition_sources"] == ["name-that-llm"],
          f"{n_in} inputs")
    check("3 machine_shape as A'", meta["machine_shape"] == meta_s["machine_shape"], meta["machine_shape"])

    d = HERE / a.dir
    d.mkdir(exist_ok=True)
    for old in d.glob("*.ipynb"):
        old.unlink()
    nb_text = json.dumps(nb, ensure_ascii=False, indent=1) + "\n"
    (d / meta["code_file"]).write_text(nb_text, encoding="utf-8")
    (d / "kernel-metadata.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("notebook sha256", hashlib.sha256(nb_text.encode()).hexdigest()[:12], "bytes", len(nb_text), flush=True)

    req = dict(REQUESTER, kind="kaggle_kernel", job_id=a.job, timeout_h=2.6,
               title=(f"v19-H7 V1 --pack 속도 탐침({a.slug}): train 200글, GLM-5.3·Flash 없음(seq-batch 8)/pack, "
                      "segment별 올리기·계산 초, GPU 메모리, 우도 차 — 실제 실행(FAST_COMMIT 아님), 쿼터 ≤ 2.0h(가드 1.90h) "
                      "/ 실험 v19-H7 (ctx_3ad22645fe50)"),
               kernel_dir=f"analysis_v19/H7_v1probe/{a.dir}", download_dir=f"out/v19/H7/kernel_out_{a.dir.split('_', 1)[1]}",
               outputs=[f"out/v19/H7/kernel_out_{a.dir.split('_', 1)[1]}/h7/summary.json"],
               done_marker="== H7 PROBE DONE ==", fail_marker="H7 PROBE FAIL")
    errs, _ = expq.validate(req, expq.Config(repo_root=str(ROOT)))
    check("5 expq.validate", not errs, str(errs))
    (HERE / "req").mkdir(exist_ok=True)
    (HERE / "req" / f"{a.dir.split('_', 1)[1]}.json").write_text(json.dumps(req, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    ok = all(results)
    print(f"== MAKE V1PROBE {'PASS' if ok else 'FAIL'} ({sum(results)}/{len(results)}) ==", flush=True)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
