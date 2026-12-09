"""v19-H6: build kernel_ApackD (slug ntl-v19-h6-apackd) = kernel_Dv20pr (D'') + V1 --pack (the v19-H5 change),
and the alternative kernel_ApackDc (slug ntl-v19-h6-apackdc) = ApackD + V1_COST row costs x 0.83. No network, no push.

ApackD (the card): one line of the V1 constants cell changes, V1_PACK False -> True. In Dv20pr that cell is cell 31
(Av20c's cell 28; D'' inserted three cells before it: d27b.py, d_blend.py, the 27B stage).
ApackDc (alternative for S1): also the V1_COST line, row_s_flash and row_s_glm53 x 0.83. Why: V1 chooses its texts
once, at its start, from V1_COST and the time left (prefix_variant_stage.py: fits = 1.1*(fixed + row_s*cum) <= left();
later re-plans only shrink). With unchanged V1_COST, --pack makes V1 faster but does not make it choose more texts, so
ApackD keeps D'''s cover (~817 texts). x 0.83 makes V1 choose ~984 texts (A's cover) in D'''s window (design.md 3).

Checks (all must hold, else FAIL), for each variant:
  1. every cell equals Dv20pr's except exactly the expected lines of cell 31 (old -> new)
  2. kernel-metadata.json equals Dv20pr's except id / title / code_file; no docker_image; inputs <= 50; private; GPU
  3. the flag reaches ntl-segrun (cell 34 -> stage cell 32 -> payload run_pipeline.py), ubatch-div stays 1
  4. the 27B stage (cells 28-30, D27_BUDGET_H 0.25) and the blend cell 37 are byte-identical to Dv20pr
  5. expq.validate(request) has no errors
Use: .venv/bin/python analysis_v19/H6_apackd/make_apackd.py 2>&1 | tee analysis_v19/H6_apackd/logs/make_apackd.log
"""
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

SRC = ROOT / "analysis_v19/H2_D/kernel_Dv20pr"
SRC_REQ = ROOT / "analysis_v19/H2_D/req/commit_Dv20pr.json"
OWNER = "blkbeansoymilk"
CELL = 31
PACK_OLD = "    V1_PACK, V1_UBATCH_DIV, V1_SEQ_BATCH, V1_PREFETCH = False, 1, 8, False\n"
PACK_NEW = ("    V1_PACK, V1_UBATCH_DIV, V1_SEQ_BATCH, V1_PREFETCH = True, 1, 8, False"
            "   # ours (v19-H5): --pack = one sub-batch per decode, no 2xT4 pipeline-parallel copy race (discussion 765688)\n")
COST_OLD = "    V1_COST = dict(fixed_s_flash=638.4, row_s_flash=0.01172, fixed_s_glm53=1325.7, row_s_glm53=0.019489)\n"
K = 0.83
COST_NEW = (f"    V1_COST = dict(fixed_s_flash=638.4, row_s_flash={0.01172 * K:.6f}, fixed_s_glm53=1325.7, row_s_glm53={0.019489 * K:.6f})"
            f"   # ours (v19-H6 ApackDc): row costs x {K} so V1 keeps A's ~980-text cover after the 0.25h 27B stage (--pack ~1.4x faster)\n")
REQUESTER = dict(requester_name="T1 v19-H6", requester_dispatch="ctx_a23e10c29e5f")
VARIANTS = {
    "ApackD": dict(slug="ntl-v19-h6-apackd", lines=[(PACK_OLD, PACK_NEW)],
                   title=("v19-H6 ApackD(A′+D″): Dv20pr(D″ = Av20 + 27B 0.25h를 V1 앞에, 여백 작은 비GLM 행 몫 0.15)에서 V1 상수 하나만 "
                          "V1_PACK False→True(H5와 같은 바꿈) 커밋 실행 — FAST_COMMIT 짧은 경로, 제출은 S1 / 실험 v19-H6 (ctx_a23e10c29e5f)")),
    "ApackDc": dict(slug="ntl-v19-h6-apackdc", lines=[(PACK_OLD, PACK_NEW), (COST_OLD, COST_NEW)],
                    title=("v19-H6 ApackDc(대안): ApackD + V1_COST 행 비용 ×0.83(27B 0.25h 뒤에도 V1 덮개 A 수준 약 980글) 커밋 실행 — "
                           "FAST_COMMIT 짧은 경로, 제출은 S1 / 실험 v19-H6 (ctx_a23e10c29e5f)")),
}
META_KEYS_CHANGED = {"id", "title", "code_file"}
results = []


def check(name, ok, detail=""):
    results.append(ok)
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f": {detail}" if detail else ""), flush=True)


def sha(b):
    return hashlib.sha256(b).hexdigest()


def src_of(c):
    s = c.get("source", "")
    return "".join(s) if isinstance(s, list) else s


def build(V, spec, meta_s, nb_bytes):
    print(f"---- {V} ({OWNER}/{spec['slug']}) ----", flush=True)
    base = json.loads(nb_bytes)
    nb = json.loads(nb_bytes)
    lines = src_of(nb["cells"][CELL]).splitlines(keepends=True)
    for old, new in spec["lines"]:
        check(f"cell {CELL} holds {old.strip()[:40]!r} exactly once", lines.count(old) == 1)
        lines[lines.index(old)] = new
    nb["cells"][CELL]["source"] = lines

    meta = dict(meta_s)
    meta.update(id=f"{OWNER}/{spec['slug']}", title=spec["slug"], code_file=f"{spec['slug']}.ipynb")
    meta.pop("docker_image", None)
    meta.pop("id_no", None)
    d = HERE / f"kernel_{V}"
    d.mkdir(exist_ok=True)
    for old in d.glob("*.ipynb"):
        old.unlink()
    text = json.dumps(nb, ensure_ascii=False, indent=1) + "\n"
    (d / meta["code_file"]).write_text(text, encoding="utf-8")
    (d / "kernel-metadata.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    # 1. diff against Dv20pr, re-reading what was written
    out = json.loads((d / meta["code_file"]).read_text(encoding="utf-8"))
    check("same cell count and types", len(out["cells"]) == len(base["cells"])
          and [c["cell_type"] for c in out["cells"]] == [c["cell_type"] for c in base["cells"]], f"{len(out['cells'])} cells")
    diffs = []
    for i, (a, b) in enumerate(zip(base["cells"], out["cells"])):
        la, lb = src_of(a).splitlines(keepends=True), src_of(b).splitlines(keepends=True)
        if la != lb:
            if len(la) != len(lb):
                diffs.append((i, "line count", len(la), len(lb)))
            else:
                diffs += [(i, k, x, y) for k, (x, y) in enumerate(zip(la, lb)) if x != y]
    want = sorted((old, new) for old, new in spec["lines"])
    check(f"changed lines = exactly {len(want)}, all in cell {CELL}",
          len(diffs) == len(want) and all(i == CELL for i, *_ in diffs) and sorted((x, y) for _, _, x, y in diffs) == want,
          "; ".join(f"cell {i} line {k}: {str(x).strip()[:60]!r} -> {str(y).strip()[:80]!r}" for i, k, x, y in diffs))
    check("notebook metadata unchanged", out.get("metadata") == base.get("metadata") and out.get("nbformat") == base.get("nbformat"))
    new_src = src_of(out["cells"][CELL])
    ns = {}
    exec(compile(re.search(r"V1_PACK, V1_UBATCH_DIV.*", new_src).group(0).split("#")[0].strip(), "c31", "exec"), ns)
    exec(compile(re.search(r"V1_COST = dict\(.*", new_src).group(0).split("#")[0].strip(), "c31b", "exec"), ns)
    check("new V1 constants", (ns["V1_PACK"], ns["V1_UBATCH_DIV"], ns["V1_SEQ_BATCH"], ns["V1_PREFETCH"]) == (True, 1, 8, False),
          str({k: ns[k] for k in ("V1_PACK", "V1_UBATCH_DIV", "V1_SEQ_BATCH", "V1_PREFETCH")}) + f" V1_COST {ns['V1_COST']}")

    # 2. metadata
    m2 = json.loads((d / "kernel-metadata.json").read_text(encoding="utf-8"))
    changed = {k for k in set(m2) | set(meta_s) if m2.get(k) != meta_s.get(k)} - {"docker_image", "id_no"}
    check("metadata differs only in id/title/code_file", changed == META_KEYS_CHANGED, str(sorted(changed)))
    n_in = sum(len(m2.get(k, [])) for k in ("dataset_sources", "kernel_sources", "model_sources", "competition_sources"))
    check("no docker_image, private, GPU, no internet, inputs <= 50", "docker_image" not in m2 and m2["is_private"] is True
          and m2["enable_gpu"] is True and m2["enable_internet"] is False and n_in <= 50, f"inputs {n_in}")

    # 3. the flag reaches ntl-segrun
    c34 = src_of(out["cells"][34])
    check("cell 34 appends --pack when V1_PACK, passes --ubatch-div V1_UBATCH_DIV and V1_COST",
          "_cmd += ['--pack'] if V1_PACK else []" in c34 and "'--ubatch-div', str(V1_UBATCH_DIV)" in c34
          and "--seq-batch', str(V1_SEQ_BATCH)" in c34 and "V1_COST" in c34)
    c32 = src_of(out["cells"][32])
    check("stage (cell 32) forwards --pack to run_pipeline.py; chooses texts once from row costs and time left",
          "ap.add_argument('--pack', action='store_true')" in c32 and re.search(r"if a\.pack:\n\s+cmd\.append\('--pack'\)", c32) is not None
          and "fits = 1.1 * (a.fixed_s_flash + a.fixed_s_glm53 + (a.row_s_flash + a.row_s_glm53) * cum) <= left()" in c32)
    c33 = src_of(out["cells"][33])
    raw = base64.b64decode(re.search(r'V1_PAYLOAD = "([^"]+)"', c33).group(1))
    pinned = re.search(r'hashlib\.sha256\(_raw\)\.hexdigest\(\) == "([0-9a-f]{64})"', c33).group(1)
    rp = tarfile.open(fileobj=io.BytesIO(raw), mode="r:gz").extractfile("run_pipeline.py").read().decode()
    check("V1 payload sha pinned and unchanged", sha(raw) == pinned, pinned[:12])
    check("run_pipeline.py forwards --pack to `ntl-segrun run`; with --pack the in-call shrink is off",
          re.search(r"if a\.pack:\n\s+cmd\.append\('--pack'\)", rp) is not None and "'--seq-batch', str(a.seq_batch)" in rp
          and "can_shrink = a.shrink_min > 0 and len(chunks) == 1 and not a.pack" in rp)

    # 4. D'' cells untouched
    same = all(src_of(out["cells"][i]) == src_of(base["cells"][i]) for i in (28, 29, 30, 37))
    check("27B cells 28-30 and blend cell 37 byte-identical to Dv20pr; D27_BUDGET_H = 0.25",
          same and "D27_BUDGET_H = 0.25" in src_of(out["cells"][30]))

    # 5. request
    r = json.loads(SRC_REQ.read_text(encoding="utf-8"))
    r.update(REQUESTER)
    r.update(title=spec["title"], job_id=f"v19_h6_{V.lower()}_commit", kernel_dir=f"analysis_v19/H6_apackd/kernel_{V}",
             download_dir=f"out/v19/H6/kernel_out_{V}", outputs=[f"out/v19/H6/kernel_out_{V}/submission.parquet"])
    (HERE / f"req/commit_{V}.json").write_text(json.dumps(r, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    errs, _ = expq.validate(r, expq.Config(repo_root=str(ROOT)))
    check("expq.validate", not errs, str(errs))

    rec = dict(variant=V, slug=meta["id"], base=str(SRC.relative_to(ROOT)), base_ipynb_sha256=sha(nb_bytes),
               ipynb_sha256=sha(text.encode()), changed_cell=CELL, lines=spec["lines"], inputs=n_in)
    (d / "make_record.json").write_text(json.dumps(rec, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(dict(rec, lines=len(spec["lines"])), ensure_ascii=False), flush=True)


def main():
    meta_s = json.loads((SRC / "kernel-metadata.json").read_text(encoding="utf-8"))
    nb_bytes = (SRC / meta_s["code_file"]).read_bytes()
    for V, spec in VARIANTS.items():
        build(V, spec, meta_s, nb_bytes)
    ok = all(results)
    print(f"== MAKE APACKD {'PASS' if ok else 'FAIL'} ({sum(results)}/{len(results)}) ==", flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
