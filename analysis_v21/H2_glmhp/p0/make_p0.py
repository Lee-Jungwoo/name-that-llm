"""v21-H2 P0: build the two train kernels (iq3 control / iq4 IQ4_XS) and their expq requests. No network, no push.
Checks (all must hold):
  1 payload base64 + sha and ntl-segrun sha = Av734p20 (A) V1 setup cell, byte for byte; payload has run_pipeline with
    --shrink-min, ll_model 160 tokens; A's V1 call: no --pack, seq-batch 8, ubatch-div 1, no prefetch
  2 run call = A's V1 per-model call (seq-batch 8, state auto, 160, prefix + user template, no --pack/--ubatch-div/--prefetch)
  3 metadata private, GPU, no internet, no docker_image, machine_shape as A; iq3 inputs = A's own GLM-5.3 inputs
  4 cells compile, no placeholder; the two notebooks differ only in ARM / SEG_PATTERN / GUARD_H lines
  5 guards: each <= 1.6 h, sum <= 2.6 h (S1 approval); expq.validate ok
Use: .venv/bin/python analysis_v21/H2_glmhp/p0/make_p0.py [--guard-iq3 1.2 --guard-iq4 1.4] [--suffix 2]"""
import argparse, base64, hashlib, io, json, re, sys, tarfile
from pathlib import Path
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "tools/exp_queue"))
import expq  # noqa: E402
SRC = ROOT / "analysis_v20/H19_av734/kernel_Av734p20"
OWNER = "blkbeansoymilk"
ARMS = {"iq3": dict(segs=["tbn12321/glm53-iq3xxs-segs-a-mirror2", "tbn12321/glm53-iq3xxs-segs-b-mirror2"],
                    pattern="glm53_iq3xxs-seg*-of-19-*.gguf", n=19),
        "iq4": dict(segs=["tbn12321/glm53-iq4xs-segs-a-mirror2", "tbn12321/glm53-iq4xs-segs-b-mirror2"],
                    pattern="glm53_iq4xs2-seg*-of-39-*.gguf", n=39)}
KERNELS = ["estopadilla/ntl-glm-prefix-ab"]
REQ = dict(requester_name="T1 v21-H2", requester_dispatch="ctx_a30f2fc30d87")
results = []


def check(name, ok, detail=""):
    results.append(bool(ok)); print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f": {detail}" if detail else ""), flush=True)


def src(c):
    s = c.get("source", ""); return "".join(s) if isinstance(s, list) else s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--guard-iq3", type=float, default=1.2); ap.add_argument("--guard-iq4", type=float, default=1.4)
    ap.add_argument("--suffix", default="")
    ap.add_argument("--patch-i32", action="store_true", help="iq4 arm only: run_pipeline header reader accepts int32 keys (S1)")
    a = ap.parse_args()
    meta_s = json.loads((SRC / "kernel-metadata.json").read_text())
    nb_s = json.loads((SRC / meta_s["code_file"]).read_text())
    cs = [src(c) for c in nb_s["cells"]]
    c_pay = next(s for s in cs if 'V1_PAYLOAD = "' in s)
    c_cfg = next(s for s in cs if "V1_PACK, V1_UBATCH_DIV" in s)
    c_run = next(s for s in cs if "v1_stage.py'), '--test-csv'" in s)
    payload = re.search(r'V1_PAYLOAD = "([^"]+)"', c_pay).group(1)
    pay_sha = re.search(r'hexdigest\(\) == "([0-9a-f]{64})"', c_pay).group(1)
    bin_sha = re.search(r'_sha\(p\) == "([0-9a-f]{64})"', c_pay).group(1)
    raw = base64.b64decode(payload)
    check("1 payload sha = A pin", hashlib.sha256(raw).hexdigest() == pay_sha and pay_sha.startswith("8e955eb2ef80"), pay_sha[:12])
    tf = tarfile.open(fileobj=io.BytesIO(raw), mode="r:gz")
    rp = tf.extractfile("run_pipeline.py").read().decode(); mdl = json.loads(tf.extractfile("ll_model.json").read())
    check("1 payload run_pipeline has --shrink-min, --user-template; ll_model 160 tokens",
          "'--shrink-min'" in rp and "'--user-template'" in rp and "ntl.layer_start" in rp and mdl["max_text_tokens"] == 160)
    check("1 ntl-segrun pin = A", bin_sha.startswith("a9e071e1529b"), bin_sha[:12])
    check("1 A's V1 config: no pack, ubatch-div 1, seq-batch 8, no prefetch",
          "V1_PACK, V1_UBATCH_DIV, V1_SEQ_BATCH, V1_PREFETCH = False, 1, 8, False" in c_cfg and "'--hybrid-alpha', '0.50'" in c_run)
    for g in (a.guard_iq3, a.guard_iq4):
        check(f"5 guard {g} <= 1.6 h", g <= 1.6)
    check("5 guard sum <= 2.6 h", a.guard_iq3 + a.guard_iq4 <= 2.6 + 1e-9, f"{a.guard_iq3 + a.guard_iq4:.2f}")
    rows = json.loads((HERE / "rows_900.json").read_text())
    ids_json = json.dumps(rows["ids"], separators=(",", ":"))
    check("1 rows_900: 900 unique ids", len(rows["ids"]) == 900 and len(set(rows["ids"])) == 900 and "'" not in ids_json)
    text = (HERE / "nb_p0.py").read_text()
    parts = re.split(r"^# %% CELL (\w+)\n", text, flags=re.M)
    built = {}
    for arm, guard in (("iq3", a.guard_iq3), ("iq4", a.guard_iq4)):
        A = ARMS[arm]; slug = f"ntl-v21-h2-p0-{arm}{a.suffix}"
        cells = []
        for name, body in zip(parts[1::2], parts[2::2]):
            body = (body.replace("@@V1_PAYLOAD@@", payload).replace("@@PAYLOAD_SHA@@", pay_sha).replace("@@BIN_SHA@@", bin_sha)
                    .replace("@@ARM@@", arm).replace("@@SEG_PATTERN@@", A["pattern"]).replace("@@SEG_N@@", str(A["n"]))
                    .replace("@@GUARD_H@@", repr(guard)).replace("@@PATCH_I32@@", repr(bool(a.patch_i32 and arm == "iq4"))).replace("@@IDS_JSON@@", ids_json))
            cells.append((name, body.rstrip("\n") + "\n"))
        check(f"4 {arm}: cells setup, keys, run, check; no placeholder", [n for n, _ in cells] == ["setup", "keys", "run", "check"]
              and not any("@@" in b for _, b in cells))
        for name, body in cells:
            try: compile(body, name, "exec"); ok = True
            except SyntaxError as e: ok = False
            check(f"4 {arm} cell {name} compiles", ok)
        run = cells[2][1]
        check(f"2 {arm}: run call args", all(s in run for s in ("'--seq-batch', '8'", "'--state-dtype', 'auto'", "MDL['max_text_tokens']",
              "'--prefix', MDL['prefix']", "MDL['user_template']", "'--shrink-min'")) and not any(s in run for s in ("--pack", "--ubatch-div", "--prefetch")))
        md = (f"# v21-H2 P0 (ours): train GLM-5.3 likelihood, {arm}\n\n900 train texts (top GLM mass) under GLM-5.3 "
              f"{'IQ3_XXS (A segments, control)' if arm == 'iq3' else 'IQ4_XS'} with A's V1 call (ntl-segrun, public layer-segment GGUFs). "
              f"First checks the ntl layer keys of every segment. Quota cap {guard} h.\n")
        nb = {"cells": [{"cell_type": "markdown", "metadata": {}, "source": md}]
              + [{"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": b} for _, b in cells],
              "metadata": dict({k: v for k, v in nb_s.get("metadata", {}).items() if k != "kaggle"},
                               kaggle={"accelerator": "nvidiaTeslaT4", "isInternetEnabled": False, "language": "python",
                                       "sourceType": "notebook", "isGpuEnabled": True}),   # S1 01:4x: T4 block, no dockerImageVersionId / A's dataSources
              "nbformat": 4, "nbformat_minor": 4}
        meta = {"id": f"{OWNER}/{slug}", "title": slug, "code_file": f"{slug}.ipynb", "language": "python", "kernel_type": "notebook",
                "is_private": True, "enable_gpu": True, "enable_tpu": False, "enable_internet": False, "keywords": [],
                "dataset_sources": A["segs"], "kernel_sources": KERNELS, "competition_sources": ["name-that-llm"], "model_sources": [],
                "machine_shape": meta_s["machine_shape"]}
        check(f"3 {arm}: private, GPU, no internet, no docker_image, T4 as A", meta["is_private"] and meta["enable_gpu"]
              and not meta["enable_internet"] and "docker_image" not in meta and meta["machine_shape"] == meta_s["machine_shape"] == "NvidiaTeslaT4")
        check(f"3 {arm}: ntl-glm-prefix-ab attached by A" + (", segments = A's GLM-5.3 inputs" if arm == "iq3" else ""),
              set(KERNELS) <= set(meta_s["kernel_sources"]) and (arm != "iq3" or set(A["segs"]) <= set(meta_s["dataset_sources"])))
        d = HERE / f"kernel_{arm}{a.suffix}"; d.mkdir(exist_ok=True)
        for old in d.glob("*.ipynb"): old.unlink()
        nb_text = json.dumps(nb, ensure_ascii=False, indent=1) + "\n"
        (d / meta["code_file"]).write_text(nb_text); (d / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
        built[arm] = [b for _, b in cells]
        print(f"{arm}: {slug} notebook sha256 {hashlib.sha256(nb_text.encode()).hexdigest()[:12]} bytes {len(nb_text)}", flush=True)
        dl = f"out/v21/H2/p0/kernel_out_{arm}{a.suffix}"
        req = dict(REQ, kind="kaggle_kernel", job_id=f"v21_h2_p0_{arm}{a.suffix}", timeout_h=round(guard + 0.5, 2),
                   title=(f"v21-H2 P0 train 900행 GLM-5.3 {arm} 우도 특징({slug}): A V1 호출 그대로, 첫 셀 ntl.layer_start/end 확인, "
                          f"쿼터 상한 {guard}h(run_pipeline --budget-s, --shrink-min 450) / T1 v21-H2 (ctx_a30f2fc30d87)"),
                   kernel_dir=f"analysis_v21/H2_glmhp/p0/kernel_{arm}{a.suffix}", download_dir=dl,
                   outputs=[f"{dl}/h2/glm53_features.csv", f"{dl}/h2/glm53_scores.npz", f"{dl}/h2/summary.json"],
                   done_marker=f"== H2 P0 {arm} DONE", fail_marker="H2 P0 FAIL")
        errs, _ = expq.validate(req, expq.Config(repo_root=str(ROOT)))
        check(f"5 {arm}: expq.validate", not errs, str(errs))
        (HERE / "req").mkdir(exist_ok=True)
        (HERE / "req" / f"p0_{arm}{a.suffix}.json").write_text(json.dumps(req, ensure_ascii=False, indent=2) + "\n")
    diff = [x for cx, cy in zip(built["iq3"], built["iq4"]) for x, y in zip(cx.splitlines(), cy.splitlines()) if x != y]
    check("4 the two notebooks differ only in ARM / SEG_PATTERN / GUARD_H", diff and all(x.startswith(("ARM =", "SEG_PATTERN", "GUARD_H =", "PATCH_I32 =")) for x in diff), str(diff))
    ok = all(results)
    print(f"== MAKE P0 {'PASS' if ok else 'FAIL'} ({sum(results)}/{len(results)}) ==", flush=True); sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
