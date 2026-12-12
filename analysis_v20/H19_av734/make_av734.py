"""v20-H19: build kernel_Av734p20 (and B plan kernel_S734p20) and their expq requests (no network, no push).

Same rule as analysis_v19/H3_pool20/make_v20.py (Av20c), applied to the public 0.734 notebook (src/, lightningv08 CLI v46)
and to the sanpier notebook (src_sanpier/, CLI v2):
  1. kernel-metadata.json dataset_sources: crtproduction/name-that-llm-open-pool -> blkbeansoymilk/ntl-open-pool-v20 (same slot)
  2. code cells that name the slug "name-that-llm-open-pool" -> "ntl-open-pool-v20" (mount checks)
  3. make_v20.ASSERT_CELL (same bytes) right before the cell that first reads ntl_open_pool.parquet:
     exactly one **/ntl_open_pool.parquet under /kaggle/input with 245,586 rows. Runs in the commit (FAST_COMMIT) too.
Everything else stays byte-for-byte (markdown, GLM mirror2 names, class-LM cells). docker_image / id_no dropped.

Use: .venv/bin/python -I analysis_v20/H19_av734/make_av734.py   (log: logs/make_av734.log via tee)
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

REQUESTER = dict(requester_name="T1 v20-H19", requester_dispatch="ctx_fc6939dedd10")
DONE = "rows: [245586] (v20 = 245,586)"
VARIANTS = {
    "Av734p20": dict(src=HERE / "src", slug="ntl-v20-h19-av734p20", job="v20_h19_av734p20",
                     title="v20-H19 Av734p20: 공개 0.734(lightningv08 CLI 판 46) 사본, Open Pool만 우리 판 20(245,586행 assert). "
                           "FAST_COMMIT 짧은 경로(입력 점검 + pool assert + CPU 미리보기), hard 1.2h, T4×2. 제출은 S1"),
    "S734p20": dict(src=HERE / "src_sanpier", slug="ntl-v20-h19-s734p20", job="v20_h19_s734p20",
                    title="v20-H19 B안 S734p20: sanpier 0.733/0.734 원판(CLI 판 2) 사본, Open Pool만 우리 판 20(245,586행 assert). "
                          "FAST_COMMIT 짧은 경로, hard 1.2h, T4×2. Av734p20 두 번 ≤ 0.730일 때만 S1 결정으로"),
}


def sha(b):
    return hashlib.sha256(b).hexdigest()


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
    pos = next(i for i, c in enumerate(cells) if c["cell_type"] == "code" and mk.FIRST_READ in mk.src_of(c))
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
    rec = dict(variant=v, slug=meta["id"], base=str(cfg["src"].relative_to(ROOT)), base_id=meta_s["id"], base_ipynb_sha256=sha(nb_bytes),
               base_cells=len(cells) - 1, out_cells=len(cells), ipynb_sha256=sha(text.encode()), renamed_cells=renamed, assert_cell=pos,
               pool_old=mk.OLD_DS, pool_new=mk.NEW_DS, pool_rows=mk.POOL_ROWS, pool_sha256=mk.POOL_SHA256, n_datasets=len(ds))
    (d / "make_record.json").write_text(json.dumps(rec, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")

    r = dict(REQUESTER, kind="kaggle_kernel", title=cfg["title"], job_id=cfg["job"], kernel_dir=f"analysis_v20/H19_av734/kernel_{v}",
             download_dir=f"out/v20/H19/kernel_out_{v}",
             outputs=[f"out/v20/H19/kernel_out_{v}/submission.parquet", f"out/v20/H19/kernel_out_{v}/variant-proof.json"],
             done_marker=DONE, fail_marker="H3 FAIL", timeout_h=1.2)
    (HERE / "req").mkdir(exist_ok=True)
    (HERE / f"req/{v.lower()}.json").write_text(json.dumps(r, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    errs, _ = expq.validate(r, expq.Config(repo_root=str(ROOT)))
    print(json.dumps(rec, ensure_ascii=False))
    print(f"{v} expq.validate errors: {errs}")
    print(f"== {v} VALIDATE {'PASS' if not errs else 'FAIL'} ==", flush=True)
    return not errs


def main():
    ok = all([build(v, cfg) for v, cfg in VARIANTS.items()])
    print("== MAKE AV734 " + ("PASS" if ok else "FAIL") + " ==")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
