"""v19-H5: build kernel_Apack (slug ntl-v19-h5-apack) = kernel_Av20c + V1 --pack, and its expq request. No network, no push.

The one change (cell 28, V1 constants): V1_PACK False -> True. Everything else (V1_SEQ_BATCH 8, V1_UBATCH_DIV 1,
V1_PREFETCH, V1_COST, deadline, cover cap) stays as in Av20c.
Why: on 2xT4 ntl-segrun (llama.cpp b12247 + segment patch) runs pipeline parallel; with --seq-batch 8 a decode splits
into more than 4 sub-batches and the GPU->GPU copy of sub-batch u+4 can overwrite the input slot sub-batch u still
reads (Kaggle discussion 765688, upstream fix llama.cpp 62d6c8cb). --pack gives one sub-batch per decode, so no slot
is reused; the discussion measured 0 differing rows against --seq-batch 1 and about 1.4x the rows/s (first segment).

Checks (all must hold, else FAIL):
  1. every cell of the new notebook equals Av20c's, except exactly one line of cell 28 (old line -> new line below)
  2. kernel-metadata.json equals Av20c's except id / title / code_file; no docker_image; inputs <= 50; is_private
  3. the flag reaches ntl-segrun: cell 31 appends '--pack' when V1_PACK, the stage (cell 29) forwards --pack to
     run_pipeline.py, run_pipeline.py (V1 payload, sha-pinned) forwards it to `ntl-segrun run`; ubatch-div stays 1
     (the stage doc says '--pack --ubatch-div 2: NOT exact on GPU')
  4. expq.validate(request) has no errors
Use: .venv/bin/python analysis_v19/H5_apack/make_apack.py 2>&1 | tee analysis_v19/H5_apack/logs/make_apack.log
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

SRC = ROOT / "analysis_v19/H3_pool20/kernel_Av20c"
SRC_REQ = ROOT / "analysis_v19/H3_pool20/req/commit_Av20c.json"
OWNER, SLUG, V = "blkbeansoymilk", "ntl-v19-h5-apack", "Apack"
CELL = 28
OLD_LINE = "    V1_PACK, V1_UBATCH_DIV, V1_SEQ_BATCH, V1_PREFETCH = False, 1, 8, False\n"
NEW_LINE = ("    V1_PACK, V1_UBATCH_DIV, V1_SEQ_BATCH, V1_PREFETCH = True, 1, 8, False"
            "   # ours (v19-H5): --pack = one sub-batch per decode, no 2xT4 pipeline-parallel copy race (discussion 765688)\n")
REQUESTER = dict(requester_name="S1", requester_dispatch="ctx_e33261833b1a")
TITLE = ("v19-H5 Apack: Av20c(A + Open Pool v20 사본)에서 V1 상수 하나만 V1_PACK False→True(ntl-segrun --pack: 2×T4 seq-batch 8 경합으로 "
         "깨지는 토큰 없앰·약 1.4배 빠름, 토론 765688) 커밋 실행 — FAST_COMMIT 짧은 경로(입력 장착 점검 + pool 판 assert + CPU 미리보기), 제출은 S1 / 실험 v19-H5 (ctx_030754ede0f5)")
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


def main():
    meta_s = json.loads((SRC / "kernel-metadata.json").read_text(encoding="utf-8"))
    nb_bytes = (SRC / meta_s["code_file"]).read_bytes()
    nb = json.loads(nb_bytes)
    base = json.loads(nb_bytes)
    lines = src_of(nb["cells"][CELL]).splitlines(keepends=True)
    check("cell 28 holds the old line exactly once", lines.count(OLD_LINE) == 1)
    lines[lines.index(OLD_LINE)] = NEW_LINE
    nb["cells"][CELL]["source"] = lines

    meta = dict(meta_s)
    meta.update(id=f"{OWNER}/{SLUG}", title=SLUG, code_file=f"{SLUG}.ipynb")
    meta.pop("docker_image", None)
    meta.pop("id_no", None)
    d = HERE / f"kernel_{V}"
    d.mkdir(exist_ok=True)
    for old in d.glob("*.ipynb"):
        old.unlink()
    text = json.dumps(nb, ensure_ascii=False, indent=1) + "\n"
    (d / meta["code_file"]).write_text(text, encoding="utf-8")
    (d / "kernel-metadata.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    # ---- 1. diff: re-read what was written, compare cell by cell and line by line with Av20c ----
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
    check("exactly one changed line, in cell 28, old -> new", diffs == [(CELL, diffs[0][1] if diffs else -1, OLD_LINE, NEW_LINE)],
          "; ".join(f"cell {i} line {k}: {x.strip()!r} -> {y.strip()!r}" for i, k, x, y in diffs))
    check("notebook metadata unchanged", out.get("metadata") == base.get("metadata") and out.get("nbformat") == base.get("nbformat"))
    new_src = src_of(out["cells"][CELL])
    ns = {}
    exec(compile(re.search(r"V1_PACK, V1_UBATCH_DIV.*", new_src).group(0).split("#")[0].strip(), "c28", "exec"), ns)
    check("new constants", (ns["V1_PACK"], ns["V1_UBATCH_DIV"], ns["V1_SEQ_BATCH"], ns["V1_PREFETCH"]) == (True, 1, 8, False),
          str({k: ns[k] for k in ("V1_PACK", "V1_UBATCH_DIV", "V1_SEQ_BATCH", "V1_PREFETCH")}))

    # ---- 2. metadata ----
    m2 = json.loads((d / "kernel-metadata.json").read_text(encoding="utf-8"))
    changed = {k for k in set(m2) | set(meta_s) if m2.get(k) != meta_s.get(k)} - {"docker_image", "id_no"}
    check("metadata differs only in id/title/code_file", changed == META_KEYS_CHANGED, str(sorted(changed)))
    n_in = sum(len(m2.get(k, [])) for k in ("dataset_sources", "kernel_sources", "model_sources", "competition_sources"))
    check("no docker_image, private, GPU, inputs <= 50", "docker_image" not in m2 and m2["is_private"] is True
          and m2["enable_gpu"] is True and n_in <= 50, f"inputs {n_in}")

    # ---- 3. the flag reaches ntl-segrun ----
    c31 = src_of(out["cells"][31])
    check("cell 31 appends --pack when V1_PACK and passes --ubatch-div V1_UBATCH_DIV",
          "_cmd += ['--pack'] if V1_PACK else []" in c31 and "'--ubatch-div', str(V1_UBATCH_DIV)" in c31 and "--seq-batch', str(V1_SEQ_BATCH)" in c31)
    c29 = src_of(out["cells"][29])
    check("stage (cell 29, written as v1_stage.py) forwards --pack to run_pipeline.py",
          "ap.add_argument('--pack', action='store_true')" in c29 and re.search(r"if a\.pack:\n\s+cmd\.append\('--pack'\)", c29) is not None)
    c30 = src_of(out["cells"][30])
    raw = base64.b64decode(re.search(r'V1_PAYLOAD = "([^"]+)"', c30).group(1))
    pinned = re.search(r'hashlib\.sha256\(_raw\)\.hexdigest\(\) == "([0-9a-f]{64})"', c30).group(1)
    rp = tarfile.open(fileobj=io.BytesIO(raw), mode="r:gz").extractfile("run_pipeline.py").read().decode()
    check("V1 payload sha pinned and unchanged", sha(raw) == pinned, pinned[:12])
    check("run_pipeline.py forwards --pack to `ntl-segrun run`",
          re.search(r"if a\.pack:\n\s+cmd\.append\('--pack'\)", rp) is not None and "'--seq-batch', str(a.seq_batch)" in rp)
    check("note: with --pack run_pipeline turns its in-call shrink off (stage-level GLM-5.3 replan stays)",
          "can_shrink = a.shrink_min > 0 and len(chunks) == 1 and not a.pack" in rp)

    # ---- 4. request ----
    r = json.loads(SRC_REQ.read_text(encoding="utf-8"))
    r.update(REQUESTER)
    r.update(title=TITLE, job_id="v19_h5_apack_commit", kernel_dir=f"analysis_v19/H5_apack/kernel_{V}",
             download_dir=f"out/v19/H5/kernel_out_{V}", outputs=[f"out/v19/H5/kernel_out_{V}/submission.parquet"])
    (HERE / "req").mkdir(exist_ok=True)
    (HERE / f"req/commit_{V}.json").write_text(json.dumps(r, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    errs, _ = expq.validate(r, expq.Config(repo_root=str(ROOT)))
    check("expq.validate", not errs, str(errs))

    rec = dict(variant=V, slug=meta["id"], base=str(SRC.relative_to(ROOT)), base_ipynb_sha256=sha(nb_bytes),
               ipynb_sha256=sha(text.encode()), changed_cell=CELL, old_line=OLD_LINE, new_line=NEW_LINE, inputs=n_in)
    (d / "make_record.json").write_text(json.dumps(rec, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(rec, ensure_ascii=False))
    ok = all(results)
    print(f"== MAKE APACK {'PASS' if ok else 'FAIL'} ({sum(results)}/{len(results)}) ==", flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
