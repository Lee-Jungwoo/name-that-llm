"""v20-H21: build kernel_Av734b and its expq request (no network, no push).

Same rule as analysis_v20/H19_av734/make_av734.py (Av734p20, from analysis_v19/H3_pool20/make_v20.py), applied to the public 0.734
notebook's latest version (src/, lightningv08 CLI v51):
  1. kernel-metadata.json dataset_sources: crtproduction/name-that-llm-open-pool -> blkbeansoymilk/ntl-open-pool-v20 (same slot)
  2. code cells that name the slug "name-that-llm-open-pool" -> "ntl-open-pool-v20" (V51 has none in code)
  3. make_v20.ASSERT_CELL (same bytes): before the first pool read if there is one; V51 reads no pool, so right after the
     input-check cell ("Model inputs checked"). Runs in the commit (FAST_COMMIT) too.
Everything else stays byte-for-byte. docker_image / id_no dropped.

Use: .venv/bin/python -I analysis_v20/H21_av734b/make_av734b.py   (log: logs/make_av734b.log via tee)
"""
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "analysis_v19/H3_pool20"))
sys.path.insert(0, str(ROOT / "tools/exp_queue"))
import make_v20 as mk  # noqa: E402
import expq  # noqa: E402

REQUESTER = dict(requester_name="T1 v20-H21", requester_dispatch="ctx_33cde716b42e")
DONE = "rows: [245586] (v20 = 245,586)"
INPUT_CHECK = "print('Model inputs checked."
TIMEOUT_H = 1.0
VARIANTS = {
    "Av734b": dict(src=HERE / "src", slug="ntl-v20-h21-av734b", job="v20_h21_av734b",
                   title="v20-H21 Av734b: 공개 0.734 최신 판(lightningv08 CLI 판 51) 사본, Open Pool 칸만 우리 판 20(245,586행 assert; V51은 pool을 읽지 않음). "
                         "FAST_COMMIT 짧은 경로(입력 점검 + pool assert + CPU 미리보기), stop 1.0h, T4×2. 제출은 S1(Av734 LB 뒤)"),
}


def sha(b):
    return hashlib.sha256(b).hexdigest()


def assert_pos(cells):
    """(position, rule): before the first pool read if any, else right after the input-check cell."""
    code = [i for i, c in enumerate(cells) if c["cell_type"] == "code"]
    first = [i for i in code if mk.FIRST_READ in mk.src_of(cells[i])]
    if first:
        return first[0], "before first pool read"
    chk = [i for i in code if INPUT_CHECK in mk.src_of(cells[i])]
    assert len(chk) == 1, chk
    return chk[0] + 1, "after input check"


def build(v, cfg):
    meta_s = json.loads((cfg["src"] / "kernel-metadata.json").read_text(encoding="utf-8"))
    nb_bytes = (cfg["src"] / meta_s["code_file"]).read_bytes()
    nb = json.loads(nb_bytes)
    cells = nb["cells"]
    renamed = []
    for i, c in enumerate(cells):
        if c["cell_type"] == "code" and mk.OLD_SLUG in mk.src_of(c):
            c["source"] = mk.src_of(c).replace(mk.OLD_SLUG, mk.NEW_SLUG).splitlines(keepends=True)
            renamed.append(i)
    pos, rule = assert_pos(cells)
    cells[pos:pos] = [mk.code_cell(mk.ASSERT_CELL)]
    ds = list(meta_s["dataset_sources"])
    assert ds.count(mk.OLD_DS) == 1 and mk.NEW_DS not in ds, ds
    ds[ds.index(mk.OLD_DS)] = mk.NEW_DS
    meta = dict(meta_s)
    meta.update(id=f"{mk.OWNER}/{cfg['slug']}", title=cfg["slug"], code_file=f"{cfg['slug']}.ipynb", dataset_sources=ds, is_private=True)
    meta.pop("docker_image", None)
    meta.pop("id_no", None)
    d = HERE / f"kernel_{v}"
    d.mkdir(exist_ok=True)
    for old in d.glob("*.ipynb"):
        old.unlink()
    text = json.dumps(nb, ensure_ascii=False, indent=1) + "\n"
    (d / meta["code_file"]).write_text(text, encoding="utf-8")
    (d / "kernel-metadata.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    rec = dict(variant=v, slug=meta["id"], base=str(cfg["src"].relative_to(ROOT)), base_id=meta_s["id"], base_version=51,
               base_ipynb_sha256=sha(nb_bytes), base_cells=len(cells) - 1, out_cells=len(cells), ipynb_sha256=sha(text.encode()),
               renamed_cells=renamed, assert_cell=pos, assert_rule=rule,
               pool_old=mk.OLD_DS, pool_new=mk.NEW_DS, pool_rows=mk.POOL_ROWS, pool_sha256=mk.POOL_SHA256, n_datasets=len(ds))
    (d / "make_record.json").write_text(json.dumps(rec, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")

    r = dict(REQUESTER, kind="kaggle_kernel", title=cfg["title"], job_id=cfg["job"], kernel_dir=f"analysis_v20/H21_av734b/kernel_{v}",
             download_dir=f"out/v20/H21/kernel_out_{v}",
             outputs=[f"out/v20/H21/kernel_out_{v}/submission.parquet", f"out/v20/H21/kernel_out_{v}/variant-proof.json"],
             done_marker=DONE, fail_marker="H3 FAIL", timeout_h=TIMEOUT_H)
    (HERE / "req").mkdir(exist_ok=True)
    (HERE / f"req/{v.lower()}.json").write_text(json.dumps(r, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    errs, _ = expq.validate(r, expq.Config(repo_root=str(ROOT)))
    print(json.dumps(rec, ensure_ascii=False))
    print(f"{v} expq.validate errors: {errs}")
    print(f"== {v} VALIDATE {'PASS' if not errs else 'FAIL'} ==", flush=True)
    return not errs


def main():
    ok = all([build(v, cfg) for v, cfg in VARIANTS.items()])
    print("== MAKE AV734B " + ("PASS" if ok else "FAIL") + " ==")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
