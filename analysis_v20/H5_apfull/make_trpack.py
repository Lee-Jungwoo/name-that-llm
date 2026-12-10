"""v20-H5 (가): build the two train --pack kernels (GLM-5.3 / Flash) and their expq requests. No network, no push.

The notebook = nb_trpack.py split on '# %% CELL' lines, with the V1 payload (base64 + sha) and the ntl-segrun sha taken
byte for byte from A' (analysis_v19/H5_apack/kernel_Apack, cell 30), and TAG / GUARD_H per kernel.
Checks (all must hold, else FAIL):
  1. payload base64 is A' cell 30's string, sha matches its pin; run_pipeline.py inside = the file A' runs; ntl-segrun pin = A'
  2. the run call uses the arguments A' V1 stage gives the test: --seq-batch 8, --state-dtype auto, --max-text-tokens 160,
     ll_model prefix + user template, --pack; no --ubatch-div / --shrink-min / --prefetch (A' has none of them)
  3. metadata: private, GPU, no internet, no docker_image, machine_shape as A', inputs <= 50 and all also attached by A'
  4. cells compile, no placeholder left; the two notebooks differ only in the TAG / GUARD_H lines
  5. expq.validate(request) has no errors
Use: .venv/bin/python analysis_v20/H5_apfull/make_trpack.py [--guard-glm 2.0 --guard-flash 1.5] [--suffix 2] 2>&1 | tee analysis_v20/H5_apfull/logs/make_trpack.log
"""
import argparse, base64, hashlib, io, json, re, sys, tarfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "tools/exp_queue"))
import expq  # noqa: E402

SRC = ROOT / "analysis_v19/H5_apack/kernel_Apack"
OWNER = "blkbeansoymilk"
SEGS = {"glm53": ["jinghengwu/ntl-glm53-iq3xxs-segs-a", "jinghengwu/ntl-glm53-iq3xxs-segs-b"], "flash": ["jinghengwu/ntl-flash-iq3xxs-segs"]}
KERNELS = ["estopadilla/ntl-glm-prefix-ab"]
REQUESTER = dict(requester_name="T1 v20-H5", requester_dispatch="ctx_90bd7533bba1")
results = []


def check(name, ok, detail=""):
    results.append(ok)
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f": {detail}" if detail else ""), flush=True)


def src_of(c):
    s = c.get("source", "")
    return "".join(s) if isinstance(s, list) else s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--guard-glm", type=float, default=2.0)
    ap.add_argument("--guard-flash", type=float, default=1.5)
    ap.add_argument("--suffix", default="", help="R45: same bytes, new slug (e.g. 2 -> ntl-v20-h5-trpack-g2)")
    a = ap.parse_args()
    meta_s = json.loads((SRC / "kernel-metadata.json").read_text(encoding="utf-8"))
    nb_s = json.loads((SRC / meta_s["code_file"]).read_text(encoding="utf-8"))
    c30, c31 = src_of(nb_s["cells"][30]), src_of(nb_s["cells"][31])
    payload = re.search(r'V1_PAYLOAD = "([^"]+)"', c30).group(1)
    pay_sha = re.search(r'hexdigest\(\) == "([0-9a-f]{64})"', c30).group(1)
    bin_sha = re.search(r'_sha\(p\) == "([0-9a-f]{64})"', c30).group(1)
    raw = base64.b64decode(payload)
    check("1 payload sha matches A' pin", hashlib.sha256(raw).hexdigest() == pay_sha, pay_sha[:12])
    tf = tarfile.open(fileobj=io.BytesIO(raw), mode="r:gz")
    rp = tf.extractfile("run_pipeline.py").read().decode()
    mdl = json.loads(tf.extractfile("ll_model.json").read())
    check("1 payload holds run_pipeline.py (with --pack, --user-template), ll_model.json 160 tokens",
          "ap.add_argument('--pack'" in rp and "'--user-template'" in rp and mdl["max_text_tokens"] == 160)
    check("1 ntl-segrun pin = A' cell 30", bin_sha.startswith("a9e071e1529b"), bin_sha[:12])
    check("2 A' V1 stage (cell 31) calls with --seq-batch V1_SEQ_BATCH, --pack when V1_PACK; A' V1_PACK True, seq-batch 8, ubatch-div 1, no prefetch",
          "V1_PACK, V1_UBATCH_DIV, V1_SEQ_BATCH, V1_PREFETCH = True, 1, 8, False" in src_of(nb_s["cells"][28])
          and "_cmd += ['--pack'] if V1_PACK else []" in c31)

    text = (HERE / "nb_trpack.py").read_text(encoding="utf-8")
    parts = re.split(r"^# %% CELL (\w+)\n", text, flags=re.M)
    built = {}
    for tag, guard, letter in (("glm53", a.guard_glm, "g"), ("flash", a.guard_flash, "f")):
        slug = f"ntl-v20-h5-trpack-{letter}{a.suffix}"
        cells = []
        for name, body in zip(parts[1::2], parts[2::2]):
            body = (body.replace("@@V1_PAYLOAD@@", payload).replace("@@PAYLOAD_SHA@@", pay_sha).replace("@@BIN_SHA@@", bin_sha)
                    .replace("@@TAG@@", tag).replace("@@GUARD_H@@", repr(guard)))
            cells.append((name, body.rstrip("\n") + "\n"))
        check(f"4 {tag}: cells setup, run, check; no placeholder", [n for n, _ in cells] == ["setup", "run", "check"]
              and not any("@@" in b for _, b in cells))
        for name, body in cells:
            try:
                compile(body, name, "exec"); check(f"4 {tag} cell {name} compiles", True)
            except SyntaxError as e:
                check(f"4 {tag} cell {name} compiles", False, repr(e))
        run = cells[1][1]
        check(f"2 {tag}: run call args", all(s in run for s in ("'--seq-batch', '8'", "'--state-dtype', 'auto'", "MDL['max_text_tokens']",
              "'--prefix', MDL['prefix']", "'--pack']", "MDL['user_template']")) and not any(s in run for s in ("--ubatch-div", "--shrink-min", "--prefetch")))
        md = (f"# v20-H5 (ours): train GLM likelihood with --pack ({tag})\n\nAll 2,699 train texts under {'GLM-5.3' if tag == 'glm53' else 'GLM-5.3-Flash'} "
              "with the V1 stage call of our A' kernel (public layer-segment GGUFs, ntl-segrun, --pack). Outputs have the names and columns "
              "of the public PB-115 train features. Quota cap " + f"{guard} h.\n")
        nb = {"cells": [{"cell_type": "markdown", "metadata": {}, "source": md}]
              + [{"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": b} for _, b in cells],
              "metadata": nb_s.get("metadata", {}), "nbformat": 4, "nbformat_minor": 4}
        meta = {"id": f"{OWNER}/{slug}", "title": slug, "code_file": f"{slug}.ipynb", "language": "python", "kernel_type": "notebook",
                "is_private": True, "enable_gpu": True, "enable_tpu": False, "enable_internet": False, "keywords": [],
                "dataset_sources": SEGS[tag], "kernel_sources": KERNELS, "competition_sources": ["name-that-llm"], "model_sources": [],
                "machine_shape": meta_s["machine_shape"]}
        n_in = len(SEGS[tag]) + len(KERNELS) + 1
        check(f"3 {tag}: private, GPU, no internet, no docker_image, machine_shape as A'", meta["is_private"] and meta["enable_gpu"]
              and not meta["enable_internet"] and "docker_image" not in meta and meta["machine_shape"] == meta_s["machine_shape"])
        check(f"3 {tag}: inputs <= 50, all attached by A' too", n_in <= 50 and set(SEGS[tag]) <= set(meta_s["dataset_sources"])
              and set(KERNELS) <= set(meta_s["kernel_sources"]), f"{n_in} inputs")
        d = HERE / f"kernel_trpack_{letter}{a.suffix}"
        d.mkdir(exist_ok=True)
        for old in d.glob("*.ipynb"):
            old.unlink()
        nb_text = json.dumps(nb, ensure_ascii=False, indent=1) + "\n"
        (d / meta["code_file"]).write_text(nb_text, encoding="utf-8")
        (d / "kernel-metadata.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        built[tag] = [b for _, b in cells]
        print(f"{tag}: {slug} notebook sha256 {hashlib.sha256(nb_text.encode()).hexdigest()[:12]} bytes {len(nb_text)}", flush=True)
        dl = f"out/v20/H5/kernel_out_trpack_{letter}{a.suffix}"
        req = dict(REQUESTER, kind="kaggle_kernel", job_id=f"v20_h5_trpack_{letter}{a.suffix}", timeout_h=round(guard + 0.5, 2),
                   title=(f"v20-H5 (가) train 2,699행 {tag} --pack 우도 특징({slug}): A′ V1 단계와 같은 호출, 출력 이름·열 = 공개 PB-115 train 특징, "
                          f"쿼터 상한 {guard}h(run_pipeline --budget-s, 넘칠 것이면 일찍 exit 3) / T1 v20-H5 (ctx_90bd7533bba1)"),
                   kernel_dir=f"analysis_v20/H5_apfull/kernel_trpack_{letter}{a.suffix}", download_dir=dl,
                   outputs=[f"{dl}/h5/{tag}_features.csv", f"{dl}/h5/{tag}_scores.npz", f"{dl}/h5/summary.json"],
                   done_marker=f"== H5 TRPACK {tag} DONE ==", fail_marker="H5 TRPACK FAIL")
        errs, _ = expq.validate(req, expq.Config(repo_root=str(ROOT)))
        check(f"5 {tag}: expq.validate", not errs, str(errs))
        (HERE / "req").mkdir(exist_ok=True)
        (HERE / "req" / f"trpack_{letter}{a.suffix}.json").write_text(json.dumps(req, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    diff = [(i, x, y) for i, (cx, cy) in enumerate(zip(built["glm53"], built["flash"])) for x, y in zip(cx.splitlines(), cy.splitlines()) if x != y]
    check("4 the two notebooks differ only in TAG / GUARD_H", all(x.startswith(("TAG =", "GUARD_H =")) for _, x, _ in diff), str([x for _, x, _ in diff]))
    ok = all(results)
    print(f"== MAKE TRPACK {'PASS' if ok else 'FAIL'} ({sum(results)}/{len(results)}) ==", flush=True)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
