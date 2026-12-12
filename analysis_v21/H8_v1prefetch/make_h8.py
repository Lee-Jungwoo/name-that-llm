"""v21-H8: build the V1 --prefetch probe kernel (kernel_p0) and its expq request. No network, no push.

Checks (all must hold, else FAIL):
  1 payload base64 + sha and ntl-segrun sha = Av734p20 (A) cell 31 byte for byte; payload run_pipeline has --prefetch /
    --prefetch-after ("same bytes, only earlier"); v1_stage passes --prefetch and, for Flash, the first GLM-5.3 segment
  2 A's V1 config: no pack, ubatch-div 1, seq-batch 8, prefetch off (the probe's 'none' arm = A, 'prefetch' arm = the card)
  3 metadata private, GPU, no internet, no docker_image, machine_shape as A; inputs = A's own GLM segment datasets + the
    ntl-bin kernel A attaches + the competition (<= 50)
  4 cells compile (magics stripped), no placeholder; the two arms differ only in the --prefetch lines
  5 guard <= 1.75 h, expq timeout <= 2.0 h; expq.validate ok
Use: .venv/bin/python analysis_v21/H8_v1prefetch/make_h8.py [--n 80] [--guard 1.75] [--suffix ''] 2>&1 | tee analysis_v21/H8_v1prefetch/logs/make_h8.log
"""
import argparse, base64, hashlib, io, json, re, sys, tarfile
from pathlib import Path
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "tools/exp_queue"))
import expq  # noqa: E402
SRC = ROOT / "analysis_v20/H19_av734/kernel_Av734p20"
OWNER = "blkbeansoymilk"
DATASETS = ["tbn12321/glm53-iq3xxs-segs-a-mirror2", "tbn12321/glm53-iq3xxs-segs-b-mirror2", "tbn12321/glm53-flash-iq3xxs-segs-mirror2"]
KERNELS = ["estopadilla/ntl-glm-prefix-ab"]
REQ = dict(requester_name="T1 v21-H8", requester_dispatch="ctx_eff9dfe71d78")
results = []


def check(name, ok, detail=""):
    results.append(bool(ok)); print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f": {detail}" if detail else ""), flush=True)


def src(c):
    s = c.get("source", ""); return "".join(s) if isinstance(s, list) else s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=80); ap.add_argument("--guard", type=float, default=1.75)
    ap.add_argument("--suffix", default="")
    a = ap.parse_args()
    meta_s = json.loads((SRC / "kernel-metadata.json").read_text())
    cs = [src(c) for c in json.loads((SRC / meta_s["code_file"]).read_text())["cells"]]
    c_pay = next(s for s in cs if 'V1_PAYLOAD = "' in s)
    c_cfg = next(s for s in cs if "V1_PACK, V1_UBATCH_DIV" in s)
    payload = re.search(r'V1_PAYLOAD = "([^"]+)"', c_pay).group(1)
    pay_sha = re.search(r'hexdigest\(\) == "([0-9a-f]{64})"', c_pay).group(1)
    bin_sha = re.search(r'_sha\(p\) == "([0-9a-f]{64})"', c_pay).group(1)
    raw = base64.b64decode(payload)
    check("1 payload sha = A pin", hashlib.sha256(raw).hexdigest() == pay_sha and pay_sha.startswith("8e955eb2ef80"), pay_sha[:12])
    check("1 ntl-segrun pin = A", bin_sha.startswith("a9e071e1529b"), bin_sha[:12])
    tf = tarfile.open(fileobj=io.BytesIO(raw), mode="r:gz")
    rp = tf.extractfile("run_pipeline.py").read().decode(); vs = tf.extractfile("v1_stage.py").read().decode()
    check("1 run_pipeline: --prefetch, --prefetch-after, 'scores are unchanged'",
          "'--prefetch'" in rp and "'--prefetch-after'" in rp and "The same bytes, only earlier: scores are unchanged." in rp)
    check("1 v1_stage: --prefetch + Flash --prefetch-after first GLM-5.3 segment",
          "cmd.append('--prefetch')" in vs and "cmd += ['--prefetch-after', sorted(glob.glob(a.glm53_segs))[0]]" in vs)
    check("2 A's V1 config: no pack, ubatch-div 1, seq-batch 8, prefetch off",
          "V1_PACK, V1_UBATCH_DIV, V1_SEQ_BATCH, V1_PREFETCH = False, 1, 8, False" in c_cfg)
    check("5 guard <= 1.75 h", a.guard <= 1.75, str(a.guard))
    check("2 N texts in 40 .. 200", 40 <= a.n <= 200, str(a.n))
    probe_run = (HERE / "probe_run.py").read_text()
    text = (HERE / "nb_h8.py").read_text()
    parts = re.split(r"^# %% CELL (\w+)\n", text, flags=re.M)
    cells = []
    for name, body in zip(parts[1::2], parts[2::2]):
        body = (body.replace("@@V1_PAYLOAD@@", payload).replace("@@PAYLOAD_SHA@@", pay_sha).replace("@@BIN_SHA@@", bin_sha)
                .replace("@@PROBE_RUN@@", probe_run.rstrip("\n")).replace("@@N_TEXTS@@", str(a.n)).replace("@@GUARD_H@@", repr(a.guard)))
        cells.append((name, body.rstrip("\n") + "\n"))
    check("4 cells setup, probe_run, runs, summary; no placeholder", [n for n, _ in cells] == ["setup", "probe_run", "runs", "summary"]
          and not any("@@" in b for _, b in cells))
    for name, body in cells:
        code = body.split("\n", 1)[1] if body.startswith("%%writefile") else body
        try: compile(code, name, "exec"); ok = True
        except SyntaxError as e: ok = False; print(e)
        check(f"4 cell {name} compiles", ok)
    runs = cells[2][1]
    check("4 arms differ only in --prefetch lines; 'none' arm has no --pack/--ubatch-div/--shrink-min",
          runs.count("'--prefetch'") == 1 and runs.count("'--prefetch-after'") == 1 and not any(s in runs for s in ("--pack", "--ubatch-div", "--shrink-min"))
          and all(s in runs for s in ("'--seq-batch', '8'", "'--state-dtype', 'auto'", "MDL['user_template']", "'--prefix', MDL['prefix']")))
    slug = f"ntl-v21-h8-p0{a.suffix}"
    md = (f"# v21-H8 P0 (ours): V1 --prefetch probe\n\n{a.n} train texts under GLM-5.3-Flash and GLM-5.3 (A's IQ3_XXS segments, "
          f"A's V1 call via the payload's run_pipeline.py), with --prefetch and without, on one node: time per segment, RAM, "
          f"and whether the scores are byte-identical. Guard {a.guard} h.\n")
    nb_s = json.loads((SRC / meta_s["code_file"]).read_text())
    nb = {"cells": [{"cell_type": "markdown", "metadata": {}, "source": md}]
          + [{"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": b} for _, b in cells],
          "metadata": nb_s.get("metadata", {}), "nbformat": 4, "nbformat_minor": 4}
    meta = {"id": f"{OWNER}/{slug}", "title": slug, "code_file": f"{slug}.ipynb", "language": "python", "kernel_type": "notebook",
            "is_private": True, "enable_gpu": True, "enable_tpu": False, "enable_internet": False, "keywords": [],
            "dataset_sources": DATASETS, "kernel_sources": KERNELS, "competition_sources": ["name-that-llm"], "model_sources": [],
            "machine_shape": meta_s["machine_shape"]}
    check("3 private, GPU, no internet, no docker_image, T4 as A", meta["is_private"] and meta["enable_gpu"] and not meta["enable_internet"]
          and "docker_image" not in meta and meta["machine_shape"] == "NvidiaTeslaT4")
    check("3 inputs are A's own (GLM segments, ntl-bin kernel)", set(DATASETS) <= set(meta_s["dataset_sources"])
          and set(KERNELS) <= set(meta_s["kernel_sources"]) and len(DATASETS) + len(KERNELS) + 1 <= 50)
    d = HERE / f"kernel_p0{a.suffix}"; d.mkdir(exist_ok=True)
    for old in d.glob("*.ipynb"): old.unlink()
    nb_text = json.dumps(nb, ensure_ascii=False, indent=1) + "\n"
    (d / meta["code_file"]).write_text(nb_text); (d / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"{slug}: notebook sha256 {hashlib.sha256(nb_text.encode()).hexdigest()[:12]} bytes {len(nb_text)}", flush=True)
    dl = f"out/v21/H8/kernel_out_p0{a.suffix}"
    req = dict(REQ, kind="kaggle_kernel", job_id=f"v21_h8_p0{a.suffix}", timeout_h=1.95,
               title=(f"v21-H8 P0 V1 --prefetch 탐침({slug}): train {a.n}글 Flash · GLM-5.3 × {{prefetch, 없음}} 같은 노드, A V1 호출 그대로, "
                      f"점수 바이트 · 시간 · RAM, 가드 {a.guard}h, T4×2 칸 1(R53) / T1 v21-H8 (ctx_eff9dfe71d78)"),
               kernel_dir=f"analysis_v21/H8_v1prefetch/kernel_p0{a.suffix}", download_dir=dl,
               outputs=[f"{dl}/h8/summary.json"], done_marker="== H8 PROBE DONE", fail_marker="H8 PROBE FAIL")
    check("5 expq timeout <= 2.0 h", req["timeout_h"] <= 2.0)
    errs, _ = expq.validate(req, expq.Config(repo_root=str(ROOT)))
    check("5 expq.validate", not errs, str(errs))
    (HERE / "req").mkdir(exist_ok=True)
    (HERE / "req" / f"p0{a.suffix}.json").write_text(json.dumps(req, ensure_ascii=False, indent=2) + "\n")
    ok = all(results)
    print(f"== MAKE H8 {'PASS' if ok else 'FAIL'} ({sum(results)}/{len(results)}) ==", flush=True); sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
