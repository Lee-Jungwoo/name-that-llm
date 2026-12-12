"""v21-H30 P0: build the Flash three-arm kernel (design 179ddba) and its expq request. No network, no push.
Checks (all must hold):
  1 payload base64 + sha and ntl-segrun sha = Av734p20 (A) V1 setup cell, byte for byte; payload run_pipeline has the users
    line the kernel patches (exactly once), --user-template, --shrink-min; ll_model prefix has {user}, 160 tokens
  2 run call = A's V1 per-model call (seq-batch 8, state auto, 160, prefix + user template, no --pack/--ubatch-div/--prefetch)
  3 metadata private, GPU, no internet, no docker_image, machine_shape as A; Flash segments + ntl-glm-prefix-ab = A's inputs;
    ipynb metadata.kaggle trimmed (5 keys)
  4 cells compile, no placeholder; items: 300 = rows_900[:300], prompt_ids from train.csv, p2 = own reconstructed prompt,
    p3 = a derangement (never own prompt), no braces / newlines / special tokens in prompts
  5 guard <= 1.2 h (S1 approval), expq timeout >= 1.5 h, expq.validate ok
Use: .venv/bin/python analysis_v21/H30_v1prompt/make_h30.py [--guard 1.05] [--suffix 2]"""
import argparse, base64, hashlib, io, json, re, sys, tarfile
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "tools/exp_queue"))
import expq  # noqa: E402
SRC = ROOT / "analysis_v20/H19_av734/kernel_Av734p20"
ROWS = ROOT / "analysis_v21/H2_glmhp/p0/rows_900.json"
PROMPTS = ROOT / "out/v21/H30/pub_prompts/train_prompts_reconstructed.csv"
OWNER = "blkbeansoymilk"
FLASH = "tbn12321/glm53-flash-iq3xxs-segs-mirror2"
KERNELS = ["estopadilla/ntl-glm-prefix-ab"]
REQ = dict(requester_name="T1 v21-H30", requester_dispatch="ctx_d55beb514819")
results = []


def check(name, ok, detail=""):
    results.append(bool(ok)); print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f": {detail}" if detail else ""), flush=True)


def src(c):
    s = c.get("source", ""); return "".join(s) if isinstance(s, list) else s


def items():
    ids = json.loads(ROWS.read_text())["ids"][:300]
    tr = pd.read_csv(ROOT / "data/name-that-llm/train.csv", dtype={"id": str}).set_index("id")
    pr = pd.read_csv(PROMPTS).set_index("prompt_id")["inferred_prompt"].astype(str).str.strip()
    pids = sorted(pr.index)
    rng = np.random.default_rng(0)
    while True:                       # derangement of the 150 prompt_ids (seed 0, first draw without a fixed point)
        perm = rng.permutation(len(pids))
        if not (perm == np.arange(len(pids))).any():
            break
    shuf = {p: pids[j] for p, j in zip(pids, perm)}
    out = [dict(id=i, pid=tr.loc[i, "prompt_id"], p2=pr[tr.loc[i, "prompt_id"]], p3=pr[shuf[tr.loc[i, "prompt_id"]]]) for i in ids]
    return out, pr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--guard", type=float, default=1.05); ap.add_argument("--suffix", default="")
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
    users_line = "    users = [a.user_template.format(n_words=len(t.split())) for t in texts]\n"
    check("1 payload run_pipeline: users line once, --user-template, --shrink-min, json imported; ll_model {user} prefix, 160",
          rp.count(users_line) == 1 and "'--user-template'" in rp and "'--shrink-min'" in rp and "\nimport json\n" in rp
          and "{user}" in mdl["prefix"] and mdl["max_text_tokens"] == 160 and '"' not in mdl["user_template"], mdl["user_template"])
    check("1 ntl-segrun pin = A", bin_sha.startswith("a9e071e1529b"), bin_sha[:12])
    check("1 A's V1 config: no pack, ubatch-div 1, seq-batch 8, no prefetch",
          "V1_PACK, V1_UBATCH_DIV, V1_SEQ_BATCH, V1_PREFETCH = False, 1, 8, False" in c_cfg and "'--hybrid-alpha', '0.50'" in c_run)
    check("5 guard <= 1.2 h", a.guard <= 1.2, str(a.guard))
    its, pr = items()
    tr = pd.read_csv(ROOT / "data/name-that-llm/train.csv", dtype={"id": str})
    check("4 prompts: 150 train prompt_ids covered, no braces / newline / special token",
          set(tr.prompt_id) <= set(pr.index) and len(pr) == 150 and not pr.str.contains(r"[{}\n]|<\|").any())
    check("4 items: 300 = rows_900[:300], p3 != p2 everywhere", len(its) == 300 and all(x["p3"] != x["p2"] for x in its)
          and [x["id"] for x in its] == json.loads(ROWS.read_text())["ids"][:300])
    lab = tr.set_index("id").loc[[x["id"] for x in its], "model"]
    print(f"items: GLM true {lab.isin(['glm-5.3', 'glm-5.3-flash']).sum()} (flash {(lab == 'glm-5.3-flash').sum()}), "
          f"prompts {len({x['pid'] for x in its})}, e.g. p2 {its[0]['p2'][:90]!r} | p3 {its[0]['p3'][:90]!r}")
    items_b64 = base64.b64encode(json.dumps(its).encode()).decode()
    text = (HERE / "nb_h30.py").read_text()
    parts = re.split(r"^# %% CELL (\w+)\n", text, flags=re.M)
    slug = f"ntl-v21-h30-p0{a.suffix}"
    cells = []
    for name, body in zip(parts[1::2], parts[2::2]):
        body = (body.replace("@@V1_PAYLOAD@@", payload).replace("@@PAYLOAD_SHA@@", pay_sha).replace("@@BIN_SHA@@", bin_sha)
                .replace("@@GUARD_H@@", repr(a.guard)).replace("@@ITEMS_B64@@", items_b64)
                .replace("@@USER_TEMPLATE@@", mdl["user_template"]))
        cells.append((name, body.rstrip("\n") + "\n"))
    check("4 cells setup, run, check; no placeholder", [n for n, _ in cells] == ["setup", "run", "check"]
          and not any("@@" in b for _, b in cells))
    for name, body in cells:
        try: compile(body, name, "exec"); ok = True
        except SyntaxError: ok = False
        check(f"4 cell {name} compiles", ok)
    run = cells[1][1]
    check("2 run call args = A's V1 call", all(s in run for s in ("'--seq-batch', '8'", "'--state-dtype', 'auto'", "MDL['max_text_tokens']",
          "'--prefix', MDL['prefix']", "'--user-template', MDL['user_template']", "'--shrink-min'"))
          and not any(s in run for s in ("--pack", "--ubatch-div", "--prefetch")))
    md = ("# v21-H30 P0 (ours): GLM-5.3-Flash likelihood under three user turns\n\n300 train texts (top GLM mass) x "
          "(A's user turn | reconstructed prompt + A's turn | shuffled prompt + A's turn) in one run of A's V1 call "
          f"(ntl-segrun, public layer-segment GGUFs). Prompts: pjmathematician/ntl-train-prompts-reconstructed (CC BY-SA 4.0). "
          f"Quota cap {a.guard} h.\n")
    kag = {"accelerator": "nvidiaTeslaT4", "isInternetEnabled": False, "language": "python", "sourceType": "notebook", "isGpuEnabled": True}
    nb = {"cells": [{"cell_type": "markdown", "metadata": {}, "source": md}]
          + [{"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": b} for _, b in cells],
          "metadata": dict({k: v for k, v in nb_s.get("metadata", {}).items() if k != "kaggle"}, kaggle=kag),
          "nbformat": 4, "nbformat_minor": 4}
    check("3 ipynb metadata.kaggle trimmed (5 keys, no dockerImageVersionId / dataSources)", nb["metadata"]["kaggle"] == kag
          and "dockerImageVersionId" not in json.dumps(nb["metadata"]) and "dataSources" not in json.dumps(nb["metadata"]))
    meta = {"id": f"{OWNER}/{slug}", "title": slug, "code_file": f"{slug}.ipynb", "language": "python", "kernel_type": "notebook",
            "is_private": True, "enable_gpu": True, "enable_tpu": False, "enable_internet": False, "keywords": [],
            "dataset_sources": [FLASH], "kernel_sources": KERNELS, "competition_sources": ["name-that-llm"], "model_sources": [],
            "machine_shape": meta_s["machine_shape"]}
    check("3 private, GPU, no internet, no docker_image, T4 as A", meta["is_private"] and meta["enable_gpu"]
          and not meta["enable_internet"] and "docker_image" not in meta and meta["machine_shape"] == meta_s["machine_shape"] == "NvidiaTeslaT4")
    check("3 Flash segments + ntl-glm-prefix-ab are A's inputs", FLASH in meta_s["dataset_sources"] and set(KERNELS) <= set(meta_s["kernel_sources"]))
    d = HERE / f"kernel_p0{a.suffix}"; d.mkdir(exist_ok=True)
    for old in d.glob("*.ipynb"): old.unlink()
    nb_text = json.dumps(nb, ensure_ascii=False, indent=1) + "\n"
    (d / meta["code_file"]).write_text(nb_text); (d / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"{slug} notebook sha256 {hashlib.sha256(nb_text.encode()).hexdigest()[:12]} bytes {len(nb_text)}", flush=True)
    dl = f"out/v21/H30/kernel_out_p0{a.suffix}"
    timeout = round(max(a.guard + 0.55, 1.5), 2)
    req = dict(REQ, kind="kaggle_kernel", job_id=f"v21_h30_p0{a.suffix}", timeout_h=timeout,
               title=(f"v21-H30 P0 Flash 우도 300글 × 세 user 턴(A 꼬리말 · 되찾은 prompt · 섞은 prompt) 한 호출({slug}): "
                      f"A V1 호출 그대로 + users 한 줄 패치, 가드 {a.guard}h / T1 v21-H30 (ctx_d55beb514819)"),
               kernel_dir=f"analysis_v21/H30_v1prompt/kernel_p0{a.suffix}", download_dir=dl,
               outputs=[f"{dl}/h30/flash_features.csv", f"{dl}/h30/flash_scores.npz", f"{dl}/h30/summary.json"],
               done_marker="== H30 P0 DONE", fail_marker="H30 P0 FAIL")
    check("5 expq timeout >= 1.5 h (Kaggle wait included)", timeout >= 1.5, str(timeout))
    errs, _ = expq.validate(req, expq.Config(repo_root=str(ROOT)))
    check("5 expq.validate", not errs, str(errs))
    (HERE / "req").mkdir(exist_ok=True)
    (HERE / "req" / f"p0{a.suffix}.json").write_text(json.dumps(req, ensure_ascii=False, indent=2) + "\n")
    ok = all(results)
    print(f"== MAKE H30 {'PASS' if ok else 'FAIL'} ({sum(results)}/{len(results)}) ==", flush=True); sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
