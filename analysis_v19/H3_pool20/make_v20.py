"""v19-H3: build kernel_Av20 / kernel_Dv20 and their expq requests (no network, no push).

Each is the source kernel (A = analysis_v18/H6_public/kernel_A, D = analysis_v19/H2_D/kernel_D; both read only) with
the Open Pool input swapped to our private copy of Kaggle version 20:
  1. kernel-metadata.json dataset_sources: crtproduction/name-that-llm-open-pool -> blkbeansoymilk/ntl-open-pool-v20 (same slot)
  2. code cells whose mount checks name the slug: "name-that-llm-open-pool" -> "ntl-open-pool-v20" (cells 2, 5, 6)
  3. one new code cell in front of the cell that first reads ntl_open_pool.parquet (cell 7): exactly one
     **/ntl_open_pool.parquet under /kaggle/input and its row count == 245,586. It runs in the commit (FAST_COMMIT) too.
Markdown cells are left as they are (the authors' credits). docker_image is not pinned.

Writes kernel_<V>/{*.ipynb, kernel-metadata.json, make_record.json} and req/commit_<V>.json, then runs expq.validate.
Use: .venv/bin/python analysis_v19/H3_pool20/make_v20.py   (log: logs/make_v20.log via tee)
"""
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "tools/exp_queue"))
import expq  # noqa: E402

OWNER = "blkbeansoymilk"
OLD_DS = "crtproduction/name-that-llm-open-pool"
NEW_DS = f"{OWNER}/ntl-open-pool-v20"
OLD_SLUG, NEW_SLUG = OLD_DS.split("/")[1], NEW_DS.split("/")[1]
POOL_ROWS = 245586
POOL_SHA256 = "135ab360b3791ac776d051f2705d516d77bf98c6ebe792041ca601a4a76780ec"
FIRST_READ = "open_pool = pd.read_parquet(first('/kaggle/input/**/ntl_open_pool.parquet')"
REQUESTER = dict(requester_name="S1", requester_dispatch="ctx_e33261833b1a")
VARIANTS = {
    "Av20": dict(src=ROOT / "analysis_v18/H6_public/kernel_A", req=ROOT / "analysis_v18/H6_public/req/commit_A.json", slug="ntl-v19-h3-av20",
                 title="v19-H3 Av20: A(공개 0.730 사본)에서 Open Pool만 우리 비공개 판 20 사본(blkbeansoymilk/ntl-open-pool-v20, 245,586행 assert)으로 바꾼 커밋 실행 — "
                       "FAST_COMMIT 짧은 경로(입력 장착 점검 + pool 판 assert + CPU 미리보기), 제출은 S1 (A LB < 0.725일 때)"),
    "Dv20": dict(src=ROOT / "analysis_v19/H2_D/kernel_D", req=ROOT / "analysis_v19/H2_D/req/commit_D.json", slug="ntl-v19-h3-dv20",
                 title="v19-H3 Dv20: D(A + 공개 27B Run 6A-closest 몫 0.15)에서 Open Pool만 우리 비공개 판 20 사본(245,586행 assert)으로 바꾼 커밋 실행 — "
                       "FAST_COMMIT 짧은 경로(A 입력 점검 + pool 판 assert + 27B 입력 점검 + 섞기 selftest), 제출은 S1"),
}

ASSERT_CELL = '''# === v19-H3 (our cell): the Open Pool must be our private copy of Kaggle version 20 (245,586 rows) and the only one attached ===
import glob as _h3_glob, pyarrow.parquet as _h3_pq; _h3_pool = sorted(_h3_glob.glob('/kaggle/input/**/ntl_open_pool.parquet', recursive=True)); _h3_rows = [_h3_pq.ParquetFile(_p).metadata.num_rows for _p in _h3_pool]; print('H3 Open Pool files:', _h3_pool, 'rows:', _h3_rows, '(v20 = {rows:,})', flush=True)
assert _h3_rows == [{rows}], ('H3 FAIL: Open Pool is not exactly one v20 file', _h3_pool, _h3_rows)
'''.format(rows=POOL_ROWS)


def sha(b):
    return hashlib.sha256(b).hexdigest()


def src_of(c):
    s = c.get("source", "")
    return "".join(s) if isinstance(s, list) else s


def code_cell(text):
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": text.splitlines(keepends=True)}


def build(v, cfg):
    meta_s = json.loads((cfg["src"] / "kernel-metadata.json").read_text(encoding="utf-8"))
    nb_bytes = (cfg["src"] / meta_s["code_file"]).read_bytes()
    nb = json.loads(nb_bytes)
    cells = nb["cells"]
    renamed = []
    for i, c in enumerate(cells):
        if c["cell_type"] == "code" and OLD_SLUG in src_of(c):
            c["source"] = src_of(c).replace(OLD_SLUG, NEW_SLUG).splitlines(keepends=True)
            renamed.append(i)
    pos = next(i for i, c in enumerate(cells) if c["cell_type"] == "code" and FIRST_READ in src_of(c))
    cells[pos:pos] = [code_cell(ASSERT_CELL)]
    ds = list(meta_s["dataset_sources"])
    assert ds.count(OLD_DS) == 1 and NEW_DS not in ds, ds
    ds[ds.index(OLD_DS)] = NEW_DS
    meta = dict(meta_s)
    meta.update(id=f"{OWNER}/{cfg['slug']}", title=cfg["slug"], code_file=f"{cfg['slug']}.ipynb", dataset_sources=ds)
    meta.pop("docker_image", None)
    meta.pop("id_no", None)
    d = HERE / f"kernel_{v}"
    d.mkdir(exist_ok=True)
    for old in d.glob("*.ipynb"):
        old.unlink()
    text = json.dumps(nb, ensure_ascii=False, indent=1) + "\n"
    (d / meta["code_file"]).write_text(text, encoding="utf-8")
    (d / "kernel-metadata.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    rec = dict(variant=v, slug=meta["id"], base=str(cfg["src"].relative_to(ROOT)), base_ipynb_sha256=sha(nb_bytes), base_cells=len(cells) - 1,
               out_cells=len(cells), ipynb_sha256=sha(text.encode()), renamed_cells=renamed, assert_cell=pos, pool_old=OLD_DS, pool_new=NEW_DS,
               pool_rows=POOL_ROWS, pool_sha256=POOL_SHA256, pool_origin="crtproduction/name-that-llm-open-pool Kaggle version 20 (CC BY-SA 4.0)")
    (d / "make_record.json").write_text(json.dumps(rec, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")

    r = json.loads(cfg["req"].read_text(encoding="utf-8"))
    r.update(REQUESTER)
    r.update(title=cfg["title"], job_id=f"v19_h3_{v.lower()}_commit", kernel_dir=f"analysis_v19/H3_pool20/kernel_{v}",
             download_dir=f"out/v19/H3/kernel_out_{v}", outputs=[f"out/v19/H3/kernel_out_{v}/submission.parquet"])
    (HERE / "req").mkdir(exist_ok=True)
    (HERE / f"req/commit_{v}.json").write_text(json.dumps(r, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    errs, _ = expq.validate(r, expq.Config(repo_root=str(ROOT)))
    print(json.dumps(rec, ensure_ascii=False))
    print(f"{v} expq.validate errors: {errs}")
    print(f"== {v} VALIDATE {'PASS' if not errs else 'FAIL'} ==", flush=True)
    return not errs


def main():
    ok = all([build(v, cfg) for v, cfg in VARIANTS.items()])
    print("== MAKE V20 " + ("PASS" if ok else "FAIL") + " ==")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
