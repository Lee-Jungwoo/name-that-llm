"""v19-H9: build kernel_Av22c from analysis_v19/H3_pool20/kernel_Av20c (read only) — Open Pool back to the public
source crtproduction/name-that-llm-open-pool without a version (= Kaggle version 22, 348,023 rows).
Changes: (a) dataset_sources slot blkbeansoymilk/ntl-open-pool-v20 -> crtproduction/name-that-llm-open-pool and the
mount-check slug lists in the cells make_v20 renamed (2, 5, 6) back to name-that-llm-open-pool (else the check fails);
(b) the H3 assert cell (7): rows 245,586 -> 348,023 and the one file must sit under a name-that-llm-open-pool path;
(c) metadata id/title/code_file = ntl-v19-h9-av22c. Everything else byte-equal to Av20c (checked here).
Use: .venv/bin/python analysis_v19/H9_av22/make_av22c.py | tee analysis_v19/H9_av22/logs/make_av22c.log
"""
import difflib, hashlib, json, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "tools/exp_queue"))
import expq  # noqa: E402

SRC = ROOT / "analysis_v19/H3_pool20/kernel_Av20c"
OLD_DS, NEW_DS = "blkbeansoymilk/ntl-open-pool-v20", "crtproduction/name-that-llm-open-pool"
OLD_SLUG, NEW_SLUG = "ntl-open-pool-v20", "name-that-llm-open-pool"
SLUG = sys.argv[1] if len(sys.argv) > 1 else "ntl-v19-h9-av22c"
OUT = HERE / ("kernel_Av22c" if SLUG == "ntl-v19-h9-av22c" else "kernel_Av22c_" + SLUG.rsplit("-", 1)[1])
ROWS = 348023
OLD_ASSERT = '''# === v19-H3 (our cell): the Open Pool must be our private copy of Kaggle version 20 (245,586 rows) and the only one attached ===
import glob as _h3_glob, pyarrow.parquet as _h3_pq; _h3_pool = sorted(_h3_glob.glob('/kaggle/input/**/ntl_open_pool.parquet', recursive=True)); _h3_rows = [_h3_pq.ParquetFile(_p).metadata.num_rows for _p in _h3_pool]; print('H3 Open Pool files:', _h3_pool, 'rows:', _h3_rows, '(v20 = 245,586)', flush=True)
assert _h3_rows == [245586], ('H3 FAIL: Open Pool is not exactly one v20 file', _h3_pool, _h3_rows)
'''
NEW_ASSERT = '''# === v19-H9 (our cell): the Open Pool must be the public crtproduction/name-that-llm-open-pool, Kaggle version 22 (348,023 rows), and the only one attached ===
import glob as _h3_glob, pyarrow.parquet as _h3_pq; _h3_pool = sorted(_h3_glob.glob('/kaggle/input/**/ntl_open_pool.parquet', recursive=True)); _h3_rows = [_h3_pq.ParquetFile(_p).metadata.num_rows for _p in _h3_pool]; print('H9 Open Pool files:', _h3_pool, 'rows:', _h3_rows, '(v22 = 348,023)', flush=True)
assert _h3_rows == [348023] and 'name-that-llm-open-pool' in _h3_pool[0], ('H9 FAIL: Open Pool is not exactly one v22 file from name-that-llm-open-pool', _h3_pool, _h3_rows)
'''
src = lambda c: "".join(c["source"]) if isinstance(c["source"], list) else c["source"]
sha = lambda b: hashlib.sha256(b).hexdigest()

meta_s = json.loads((SRC / "kernel-metadata.json").read_text(encoding="utf-8"))
nb_bytes = (SRC / meta_s["code_file"]).read_bytes()
nb = json.loads(nb_bytes)
cells = nb["cells"]
renamed = []
for i, c in enumerate(cells):
    if c["cell_type"] == "code" and OLD_SLUG in src(c):
        c["source"] = src(c).replace(OLD_SLUG, NEW_SLUG).splitlines(keepends=True)
        renamed.append(i)
assert renamed == [2, 5, 6], renamed
assert src(cells[7]) == OLD_ASSERT
cells[7]["source"] = NEW_ASSERT.splitlines(keepends=True)
ds = list(meta_s["dataset_sources"])
assert ds.count(OLD_DS) == 1 and NEW_DS not in ds
ds[ds.index(OLD_DS)] = NEW_DS
meta = dict(meta_s)
meta.update(id=f"blkbeansoymilk/{SLUG}", title=SLUG, code_file=f"{SLUG}.ipynb", dataset_sources=ds)
meta.pop("docker_image", None); meta.pop("id_no", None)
OUT.mkdir(exist_ok=True)
for old in OUT.glob("*.ipynb"):
    old.unlink()
text = json.dumps(nb, ensure_ascii=False, indent=1) + "\n"
(OUT / meta["code_file"]).write_text(text, encoding="utf-8")
(OUT / "kernel-metadata.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

# --- diff check against Av20c ---
ok = True
def check(name, cond, d=""):
    global ok; ok &= bool(cond); print(f"{'PASS' if cond else 'FAIL'} {name} {d}", flush=True)
a = nb_bytes.decode().splitlines(); b = text.splitlines()
ch = [(op, a[i1:i2], b[j1:j2]) for op, i1, i2, j1, j2 in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes() if op != "equal"]
bad = []
for op, x, y in ch:
    for l1, l2 in zip(x, y):
        if l1.replace(OLD_SLUG, NEW_SLUG) != l2 and not ("245" in l1 or "v19-H3" in l1):
            bad.append((l1[:120], l2[:120]))
    if len(x) != len(y):
        bad.append(("len", len(x), len(y)))
print("changed line groups:", len(ch))
for op, x, y in ch:
    for l1, l2 in zip(x, y):
        print("  -", l1.strip()[:160]); print("  +", l2.strip()[:160])
check("N1 셀 수 같음", len(json.loads(nb_bytes)["cells"]) == len(cells), str(len(cells)))
check("N2 바뀐 줄은 slug 이름 줄과 assert 셀(7)뿐", not bad, str(bad))
nb0 = json.loads(nb_bytes)
other = [i for i, (c0, c1) in enumerate(zip(nb0["cells"], cells)) if i not in (2, 5, 6, 7) and json.dumps(c0, sort_keys=True) != json.dumps(c1, sort_keys=True)]
check("N3 셀 2·5·6·7 말고 같음", not other, str(other))
check("N4 노트북 metadata 같음", nb0["metadata"] == nb["metadata"])
md = {k for k in set(meta) | set(meta_s) if meta.get(k) != meta_s.get(k)}
check("M1 메타 차이 = id·title·code_file·dataset_sources", md == {"id", "title", "code_file", "dataset_sources"}, str(sorted(md)))
check("M2 dataset_sources 한 칸만", sum(x != y for x, y in zip(ds, meta_s["dataset_sources"])) == 1 and len(ds) == len(meta_s["dataset_sources"]))
n_in = len(ds) + len(meta.get("kernel_sources", [])) + len(meta.get("model_sources", [])) + len(meta.get("competition_sources", []))
check("M3 입력 ≤ 50", n_in <= 50, str(n_in))
check("M4 docker_image 없음·비공개·GPU·인터넷 끔", "docker_image" not in meta and meta["is_private"] and meta["enable_gpu"] and not meta["enable_internet"])
# assert cell on a fake input
import os, tempfile, pyarrow as pa, pyarrow.parquet as pq, glob as g
def run_cell(paths_rows):
    d = tempfile.mkdtemp()
    for p, n in paths_rows:
        os.makedirs(os.path.join(d, os.path.dirname(p)), exist_ok=True)
        pq.write_table(pa.table({"x": pa.array(range(n), pa.int32())}), os.path.join(d, p))
    code = NEW_ASSERT.replace("/kaggle/input", d)
    try:
        exec(code, {}); return True
    except AssertionError:
        return False
check("S1 판 22 한 파일 통과", run_cell([("datasets/crtproduction/name-that-llm-open-pool/ntl_open_pool.parquet", ROWS)]))
check("S2 행 수 245,586 실패", not run_cell([("name-that-llm-open-pool/ntl_open_pool.parquet", 245586)]))
check("S3 다른 경로 실패", not run_cell([("ntl-open-pool-v20/ntl_open_pool.parquet", ROWS)]))
check("S4 두 파일 실패", not run_cell([("name-that-llm-open-pool/ntl_open_pool.parquet", ROWS), ("x/ntl_open_pool.parquet", ROWS)]))

rec = dict(variant="Av22c", slug=meta["id"], base=str(SRC.relative_to(ROOT)), base_ipynb_sha256=sha(nb_bytes), ipynb_sha256=sha(text.encode()),
           renamed_cells=renamed, assert_cell=7, pool_old=OLD_DS, pool_new=NEW_DS + " (no version = Kaggle version 22)", pool_rows=ROWS,
           pool_origin="crtproduction/name-that-llm-open-pool Kaggle version 22 (CC BY-SA 4.0)")
(OUT / "make_record.json").write_text(json.dumps(rec, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
r = json.loads((ROOT / "analysis_v19/H3_pool20/req/commit_Av20c.json").read_text(encoding="utf-8"))
tag = OUT.name.replace("kernel_", "")
r.update(requester_name="T1 실험 v19-H9", requester_dispatch="ctx_425d479de832", job_id=f"v19_h9_{tag.lower()}_commit",
         title=f"v19-H9 {tag}: Av20c에서 Open Pool만 공개 원본 crtproduction/name-that-llm-open-pool 판 22(348,023행 assert)로 바꾼 커밋 실행 — FAST_COMMIT 짧은 경로, 제출은 S1",
         kernel_dir=str(OUT.relative_to(ROOT)), download_dir=f"out/v19/H9/kernel_out_{tag}", outputs=[f"out/v19/H9/kernel_out_{tag}/submission.parquet"])
rp = HERE / f"req/commit_{tag}.json"
rp.write_text(json.dumps(r, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
errs, _ = expq.validate(r, expq.Config(repo_root=str(ROOT)))
check("R1 expq.validate", not errs, str(errs))
print(json.dumps(rec, ensure_ascii=False))
print("== MAKE AV22C " + ("PASS" if ok else "FAIL") + " ==")
sys.exit(0 if ok else 1)
