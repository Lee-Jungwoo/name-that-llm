"""v21-H38 P0b: build the V1 cap-384 vs 160 probe kernel (Flash only, design addendum 3) and its expq request. No push.
Checks: payload / ntl-segrun pins = A cell 31; A V1 config (no pack, seq-batch 8); metadata private, GPU, no internet,
no docker; ipynb metadata.kaggle trimmed (5 keys); cells compile, no placeholder; arms differ only in the cap; guard <= 0.55 h,
expq timeout >= 1.5 h; expq.validate.
Use: .venv/bin/python analysis_v21/H38_v1cap/p0b/make_p0b.py [--n 240] [--guard 0.55] [--suffix '']"""
import argparse, base64, hashlib, json, re, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "tools/exp_queue"))
import expq  # noqa: E402
SRC = ROOT / "analysis_v20/H19_av734/kernel_Av734p20"; OWNER = "blkbeansoymilk"
DATASETS = ["tbn12321/glm53-flash-iq3xxs-segs-mirror2"]; KERNELS = ["estopadilla/ntl-glm-prefix-ab"]
REQ = dict(requester_name="T1 v21-H38", requester_dispatch="ctx_5e71940ad8b9")
KAG = {"accelerator": "nvidiaTeslaT4", "isInternetEnabled": False, "language": "python", "sourceType": "notebook", "isGpuEnabled": True}
results = []


def check(name, ok, detail=""):
    results.append(bool(ok)); print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f": {detail}" if detail else ""), flush=True)


def src(c):
    s = c.get("source", ""); return "".join(s) if isinstance(s, list) else s


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--n", type=int, default=160); ap.add_argument("--guard", type=float, default=0.55)
    ap.add_argument("--suffix", default=""); a = ap.parse_args()
    meta_s = json.loads((SRC / "kernel-metadata.json").read_text())
    nb_s = json.loads((SRC / meta_s["code_file"]).read_text()); cs = [src(c) for c in nb_s["cells"]]
    c_pay = next(s for s in cs if 'V1_PAYLOAD = "' in s); c_cfg = next(s for s in cs if "V1_PACK, V1_UBATCH_DIV" in s)
    payload = re.search(r'V1_PAYLOAD = "([^"]+)"', c_pay).group(1)
    pay_sha = re.search(r'hexdigest\(\) == "([0-9a-f]{64})"', c_pay).group(1); bin_sha = re.search(r'_sha\(p\) == "([0-9a-f]{64})"', c_pay).group(1)
    check("payload sha = A pin", hashlib.sha256(base64.b64decode(payload)).hexdigest() == pay_sha and pay_sha.startswith("8e955eb2ef80"), pay_sha[:12])
    check("ntl-segrun pin = A", bin_sha.startswith("a9e071e1529b"), bin_sha[:12])
    check("A V1 config: no pack, ubatch-div 1, seq-batch 8, prefetch off", "V1_PACK, V1_UBATCH_DIV, V1_SEQ_BATCH, V1_PREFETCH = False, 1, 8, False" in c_cfg)
    check("guard <= 0.55 h", a.guard <= 0.55, str(a.guard)); check("N in 100 .. 400", 100 <= a.n <= 400, str(a.n))
    text = (HERE / "nb_p0b.py").read_text(); probe_run = (HERE / "probe_run.py").read_text()
    parts = re.split(r"^# %% CELL (\w+)\n", text, flags=re.M); cells = []
    for name, body in zip(parts[1::2], parts[2::2]):
        body = (body.replace("@@V1_PAYLOAD@@", payload).replace("@@PAYLOAD_SHA@@", pay_sha).replace("@@BIN_SHA@@", bin_sha)
                .replace("@@PROBE_RUN@@", probe_run.rstrip("\n")).replace("@@N_TEXTS@@", str(a.n)).replace("@@GUARD_H@@", repr(a.guard)))
        cells.append((name, body.rstrip("\n") + "\n"))
    check("cells setup, probe_run, runs, summary; no placeholder", [n for n, _ in cells] == ["setup", "probe_run", "runs", "summary"] and not any("@@" in b for _, b in cells))
    for name, body in cells:
        code = body.split("\n", 1)[1] if body.startswith("%%writefile") else body
        try: compile(code, name, "exec"); ok = True
        except SyntaxError as e: ok = False; print(e)
        check(f"cell {name} compiles", ok)
    runs = cells[2][1]
    check("arms differ only in the cap; no --pack/--prefetch/--ubatch-div", "RUNS = [('flash', 384), ('flash', 160)]" in cells[0][1]
          and "'--max-text-tokens', str(_cap)" in runs and not any(s in runs for s in ("--pack", "--prefetch", "--ubatch-div", "--shrink-min"))
          and all(s in runs for s in ("'--seq-batch', '8'", "'--state-dtype', 'auto'", "MDL['user_template']", "'--prefix', MDL['prefix']")))
    slug = f"ntl-v21-h38-p0b{a.suffix}"
    md = (f"# v21-H38 P0b (ours): V1 read cap 384 vs 160\n\n{a.n} train texts under GLM-5.3-Flash (A's IQ3_XXS segments, A's V1 call via "
          f"the payload's run_pipeline.py), --max-text-tokens 384 then 160, on one node: GPU-busy time per text and per row. Guard {a.guard} h.\n")
    nb = {"cells": [{"cell_type": "markdown", "metadata": {}, "source": md}]
          + [{"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": b} for _, b in cells],
          "metadata": {"kernelspec": nb_s["metadata"]["kernelspec"], "language_info": nb_s["metadata"]["language_info"], "kaggle": dict(KAG)},
          "nbformat": 4, "nbformat_minor": 4}
    check("ipynb metadata.kaggle trimmed (5 keys)", nb["metadata"]["kaggle"] == KAG)
    meta = {"id": f"{OWNER}/{slug}", "title": slug, "code_file": f"{slug}.ipynb", "language": "python", "kernel_type": "notebook",
            "is_private": True, "enable_gpu": True, "enable_tpu": False, "enable_internet": False, "keywords": [],
            "dataset_sources": DATASETS, "kernel_sources": KERNELS, "competition_sources": ["name-that-llm"], "model_sources": [],
            "machine_shape": meta_s["machine_shape"]}
    check("private, GPU, no internet, no docker_image, T4 as A", meta["is_private"] and meta["enable_gpu"] and not meta["enable_internet"]
          and "docker_image" not in meta and meta["machine_shape"] == "NvidiaTeslaT4")
    check("inputs are A's own", set(DATASETS) <= set(meta_s["dataset_sources"]) and set(KERNELS) <= set(meta_s["kernel_sources"]))
    d = HERE.parent / f"kernel_p0b{a.suffix}"; d.mkdir(exist_ok=True)
    for old in d.glob("*.ipynb"): old.unlink()
    nb_text = json.dumps(nb, ensure_ascii=False, indent=1) + "\n"
    (d / meta["code_file"]).write_text(nb_text); (d / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"{slug}: notebook sha256 {hashlib.sha256(nb_text.encode()).hexdigest()[:12]} bytes {len(nb_text)}", flush=True)
    dl = f"out/v21/H38/kernel_out_p0b{a.suffix}"
    req = dict(REQ, kind="kaggle_kernel", job_id=f"v21_h38_p0b{a.suffix}", timeout_h=1.5,
               title=(f"v21-H38 P0b V1 캡 384 vs 160({slug}): train {a.n}글 Flash × {{384, 160}} 같은 노드, A V1 호출 그대로, "
                      f"글당 · 행당 GPU 시간, 가드 {a.guard}h, T4×2 칸 1 / T1 v21-H38 (ctx_5e71940ad8b9)"),
               kernel_dir=f"analysis_v21/H38_v1cap/kernel_p0b{a.suffix}", download_dir=dl,
               outputs=[f"{dl}/h38/summary.json"], done_marker="== H38 P0B DONE", fail_marker="H38 P0B FAIL")
    check("expq timeout >= 1.5 h", req["timeout_h"] >= 1.5)
    errs, _ = expq.validate(req, expq.Config(repo_root=str(ROOT))); check("expq.validate", not errs, str(errs))
    (HERE.parent / "req").mkdir(exist_ok=True); (HERE.parent / "req" / f"p0b{a.suffix}.json").write_text(json.dumps(req, ensure_ascii=False, indent=2) + "\n")
    ok = all(results); print(f"== MAKE H38 P0B {'PASS' if ok else 'FAIL'} ({sum(results)}/{len(results)}) ==", flush=True); sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
