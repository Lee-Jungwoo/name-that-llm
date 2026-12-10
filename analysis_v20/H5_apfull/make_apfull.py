"""v20-H5 (다): build kernel_Apfull (slug ntl-v20-h5-apfull) = A' (kernel_Apack) with the V1 train features and the 54-feature
head taken from our dataset blkbeansoymilk/ntl-v20h5-pbpack, and its expq commit request. No network, no push.

Changes against A' (and nothing else):
  cells 2, 5, 6  the input name "ntl-prefixb-full-115" -> "ntl-v20h5-pbpack" (one place each)
  cell 2         one added line (FAST_COMMIT path): our dataset holds the 5 files the stage reads
  cell 30        one added line after the payload is unpacked: V1_DIR/ll_model.json <- PB115_DIR/ll_model.json (same format and W)
  cell 29        only with --pb-temp t (R54 TEMP): `ll_18 = np.log(p18)` -> `ll_18 = log_softmax(np.log(p18) / t, 1)`
  metadata       id / title / code_file; dataset_sources lumibee/ntl-prefixb-full-115 -> blkbeansoymilk/ntl-v20h5-pbpack (same place)
Cell 8 finds PB115_DIR as the folder of the only paired_token_features.parquet, which is then ours. V1_PACK stays True (A').
Use: .venv/bin/python analysis_v20/H5_apfull/make_apfull.py [--pb-temp T] 2>&1 | tee analysis_v20/H5_apfull/logs/make_apfull.log
"""
import argparse, hashlib, json, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "tools/exp_queue"))
import expq  # noqa: E402

SRC = ROOT / "analysis_v19/H5_apack/kernel_Apack"
SRC_REQ = ROOT / "analysis_v19/H5_apack/req/commit_Apack.json"
OWNER, SLUG, V = "blkbeansoymilk", "ntl-v20-h5-apfull", "Apfull"
OLD_DS, NEW_DS = "lumibee/ntl-prefixb-full-115", "blkbeansoymilk/ntl-v20h5-pbpack"
OLD_NAME, NEW_NAME = '"ntl-prefixb-full-115"', '"ntl-v20h5-pbpack"'
C2_ANCHOR = "    assert not _absent and not _models, (_absent, _models)\n"
C2_ADD = ("    assert all(glob.glob('/kaggle/input/**/ntl-v20h5-pbpack/' + _f, recursive=True) for _f in ('flash_features.csv', 'glm53_features.csv', "
          "'paired_token_features.parquet', 'spec.json', 'll_model.json')), 'v20-H5: ntl-v20h5-pbpack files missing'   # ours (v20-H5)\n")
C30_ANCHOR = "    _stage_path.write_bytes(Path('/kaggle/working/prefix_variant_stage.py').read_bytes())\n"
C30_ADD = ("    _llm = json.loads((Path(PB115_DIR) / 'll_model.json').read_text()); assert _llm['format'] == 'ntl-v1-ll-model-1' and _llm['W'] == json.loads((V1_DIR / 'll_model.json').read_text())['W']; "
           "shutil.copy(Path(PB115_DIR) / 'll_model.json', V1_DIR / 'll_model.json')   # ours (v20-H5): 54-feature head refit on our --pack train features (only mean/scale/coef/intercept differ)\n")
C29_OLD = "    ll_18 = np.log(p18)\n"
REQUESTER = dict(requester_name="S1", requester_dispatch="ctx_e33261833b1a")
results = []


def check(name, ok, detail=""):
    results.append(bool(ok))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f": {detail}" if detail else ""), flush=True)


def src_of(c):
    s = c.get("source", "")
    return "".join(s) if isinstance(s, list) else s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pb-temp", type=float, default=0.0)
    a = ap.parse_args()
    meta_s = json.loads((SRC / "kernel-metadata.json").read_text(encoding="utf-8"))
    nb_bytes = (SRC / meta_s["code_file"]).read_bytes()
    nb, base = json.loads(nb_bytes), json.loads(nb_bytes)
    expect = {}
    for i in (2, 5, 6):
        s = src_of(nb["cells"][i])
        check(f"cell {i} holds the public input name once", s.count(OLD_NAME) == 1)
        s = s.replace(OLD_NAME, NEW_NAME)
        if i == 2:
            check("cell 2 anchor once", s.count(C2_ANCHOR) == 1)
            s = s.replace(C2_ANCHOR, C2_ANCHOR + C2_ADD)
        nb["cells"][i]["source"] = s.splitlines(keepends=True)
        expect[i] = s
    s = src_of(nb["cells"][30])
    check("cell 30 anchor once", s.count(C30_ANCHOR) == 1)
    nb["cells"][30]["source"] = s.replace(C30_ANCHOR, C30_ANCHOR + C30_ADD).splitlines(keepends=True)
    expect[30] = src_of(nb["cells"][30])
    if a.pb_temp:
        s = src_of(nb["cells"][29])
        check("cell 29 ll_18 line once", s.count(C29_OLD) == 1)
        nb["cells"][29]["source"] = s.replace(C29_OLD, f"    ll_18 = log_softmax(np.log(p18) / {a.pb_temp!r}, 1)   # ours (v20-H5, R54 TEMP)\n").splitlines(keepends=True)
        expect[29] = src_of(nb["cells"][29])

    meta = dict(meta_s)
    meta.update(id=f"{OWNER}/{SLUG}", title=SLUG, code_file=f"{SLUG}.ipynb")
    meta.pop("docker_image", None)
    meta.pop("id_no", None)
    ds = list(meta["dataset_sources"])
    check("metadata holds the public PB-115 dataset once", ds.count(OLD_DS) == 1)
    ds[ds.index(OLD_DS)] = NEW_DS
    meta["dataset_sources"] = ds
    d = HERE / f"kernel_{V}"
    d.mkdir(exist_ok=True)
    for old in d.glob("*.ipynb"):
        old.unlink()
    text = json.dumps(nb, ensure_ascii=False, indent=1) + "\n"
    (d / meta["code_file"]).write_text(text, encoding="utf-8")
    (d / "kernel-metadata.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    out = json.loads((d / meta["code_file"]).read_text(encoding="utf-8"))
    changed = [i for i, (x, y) in enumerate(zip(base["cells"], out["cells"])) if src_of(x) != src_of(y)]
    check("same cell count/types; changed cells exactly the planned ones", len(out["cells"]) == len(base["cells"])
          and [c["cell_type"] for c in out["cells"]] == [c["cell_type"] for c in base["cells"]] and changed == sorted(expect), str(changed))
    for i in sorted(expect):
        la, lb = src_of(base["cells"][i]).splitlines(), src_of(out["cells"][i]).splitlines()
        added = [x for x in lb if x not in la]
        removed = [x for x in la if x not in lb]
        print(f"  cell {i}: -{len(removed)} +{len(added)} lines", flush=True)
        check(f"cell {i} matches the plan", src_of(out["cells"][i]) == expect[i] and len(removed) <= 1 and len(added) <= 2)
    check("notebook metadata unchanged", out.get("metadata") == base.get("metadata"))
    for i in sorted(expect):
        body = src_of(out["cells"][i])
        if not body.startswith("%%"):
            try:
                compile(body, f"c{i}", "exec"); check(f"cell {i} compiles", True)
            except SyntaxError as e:
                check(f"cell {i} compiles", False, repr(e))
    check("V1_PACK stays True (A')", "V1_PACK, V1_UBATCH_DIV, V1_SEQ_BATCH, V1_PREFETCH = True, 1, 8, False" in src_of(out["cells"][28]))
    check("cell 8 PB115_DIR = folder of the only paired_token_features.parquet",
          "PB115_DIR = os.path.dirname(first('/kaggle/input/**/paired_token_features.parquet'))" in src_of(out["cells"][8]))
    m2 = json.loads((d / "kernel-metadata.json").read_text(encoding="utf-8"))
    diff = {k for k in set(m2) | set(meta_s) if m2.get(k) != meta_s.get(k)} - {"docker_image", "id_no"}
    check("metadata differs only in id/title/code_file/dataset_sources", diff == {"id", "title", "code_file", "dataset_sources"}, str(sorted(diff)))
    n_in = sum(len(m2.get(k, [])) for k in ("dataset_sources", "kernel_sources", "model_sources", "competition_sources"))
    check("no docker_image, private, GPU, inputs <= 50 (= A')", "docker_image" not in m2 and m2["is_private"] is True and m2["enable_gpu"]
          and n_in <= 50 and n_in == sum(len(meta_s.get(k, [])) for k in ("dataset_sources", "kernel_sources", "model_sources", "competition_sources")), f"inputs {n_in}")
    r = json.loads(SRC_REQ.read_text(encoding="utf-8"))
    r.update(REQUESTER)
    r.update(title=("v20-H5 Apfull(A′-full): A′(test V1 --pack)에서 PB-115 train 특징을 우리 --pack 재계산(blkbeansoymilk/ntl-v20h5-pbpack)으로, "
                    "54특징 머리를 그 특징에 다시 맞춘 ll_model.json으로 바꾼 커밋 실행 — FAST_COMMIT 짧은 경로, 제출은 S1 / T1 v20-H5 (ctx_90bd7533bba1)"
                    + (f" [R54 TEMP t={a.pb_temp}]" if a.pb_temp else "")),
             job_id="v20_h5_apfull_commit", kernel_dir=f"analysis_v20/H5_apfull/kernel_{V}", download_dir=f"out/v20/H5/kernel_out_{V}",
             outputs=[f"out/v20/H5/kernel_out_{V}/submission.parquet"], timeout_h=1.0)
    (HERE / "req").mkdir(exist_ok=True)
    (HERE / f"req/commit_{V}.json").write_text(json.dumps(r, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    errs, _ = expq.validate(r, expq.Config(repo_root=str(ROOT)))
    check("expq.validate", not errs, str(errs))
    rec = dict(variant=V, slug=meta["id"], base=str(SRC.relative_to(ROOT)), base_ipynb_sha256=hashlib.sha256(nb_bytes).hexdigest(),
               ipynb_sha256=hashlib.sha256(text.encode()).hexdigest(), changed_cells=changed, pb_temp=a.pb_temp, inputs=n_in)
    (d / "make_record.json").write_text(json.dumps(rec, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(rec), flush=True)
    ok = all(results)
    print(f"== MAKE APFULL {'PASS' if ok else 'FAIL'} ({sum(results)}/{len(results)}) ==", flush=True)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
