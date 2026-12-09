"""v19-H3 check: Av20/Dv20 differ from A/D only in the Open Pool lines and the assert cell (no push).

N: notebook — same cell count + 1; the one new cell is make_v20.ASSERT_CELL right before the first pool read;
   every other cell equal to the source cell (type, metadata, outputs, source), except code cells whose only changed
   lines are the slug rename name-that-llm-open-pool -> ntl-open-pool-v20; markdown untouched; notebook metadata equal.
M: kernel-metadata — differs from the source only in id, title, code_file, dataset_sources; dataset_sources differs in
   exactly one slot (old pool -> our v20 copy); private, no internet, GPU T4, no docker_image / id_no.
R: request — differs from the source request only in requester, title, job_id, kernel_dir, download_dir, outputs;
   download_dir absent or empty; expq.validate no error.
S: assert cell run on a fake /kaggle/input: one v20 file passes, v20 + a second pool file fails, a wrong row count fails.
O (--online): our dataset blkbeansoymilk/ntl-open-pool-v20 is ready, private, holds ntl_open_pool.parquet with the v20 size.

Use: .venv/bin/python analysis_v19/H3_pool20/check_v20.py [--online]   (log: logs/check_v20.log via tee)
"""
import difflib
import json
import os
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import make_v20 as mk  # noqa: E402

ROOT = mk.ROOT
ok = True


def check(name, cond, detail=""):
    global ok
    ok &= bool(cond)
    print(f"{'PASS' if cond else 'FAIL'} {name} {detail}", flush=True)


def changed_lines(a, b):
    out = []
    for op in difflib.SequenceMatcher(None, a.splitlines(), b.splitlines(), autojunk=False).get_opcodes():
        if op[0] != "equal":
            out.append((op[0], a.splitlines()[op[1]:op[2]], b.splitlines()[op[3]:op[4]]))
    return out


def check_variant(v, cfg):
    ms = json.loads((cfg["src"] / "kernel-metadata.json").read_text(encoding="utf-8"))
    md = json.loads((HERE / f"kernel_{v}/kernel-metadata.json").read_text(encoding="utf-8"))
    ns = json.loads((cfg["src"] / ms["code_file"]).read_text(encoding="utf-8"))
    nd = json.loads((HERE / f"kernel_{v}" / md["code_file"]).read_text(encoding="utf-8"))
    cs, cd = ns["cells"], nd["cells"]
    rec = json.loads((HERE / f"kernel_{v}/make_record.json").read_text(encoding="utf-8"))
    print(f"--- {v}: {cfg['src'].relative_to(ROOT)} ({len(cs)} cells) -> kernel_{v} ({len(cd)} cells)")
    check(f"{v} N1 셀 수 = 원본 + 1", len(cd) == len(cs) + 1, f"{len(cs)} -> {len(cd)}")
    pos = next(i for i, c in enumerate(cs) if c["cell_type"] == "code" and mk.FIRST_READ in mk.src_of(c))
    check(f"{v} N2 새 셀 = assert 셀, 첫 pool 읽기 셀({pos}) 바로 앞", mk.src_of(cd[pos]) == mk.ASSERT_CELL and cd[pos]["cell_type"] == "code"
          and mk.src_of(cd[pos + 1]) == mk.src_of(cs[pos]) and rec["assert_cell"] == pos, f"자리 {pos}")
    kept = cd[:pos] + cd[pos + 1:]
    diffs = {}
    for i, (a, b) in enumerate(zip(cs, kept)):
        if json.dumps(a, sort_keys=True) != json.dumps(b, sort_keys=True):
            diffs[i] = (a, b)
    md_changed = [i for i, (a, _) in diffs.items() if a["cell_type"] != "code"]
    check(f"{v} N3 마크다운 셀 바뀜 0", not md_changed, md_changed)
    bad = []
    for i, (a, b) in diffs.items():
        if a["cell_type"] != b["cell_type"] or {k: x for k, x in a.items() if k != "source"} != {k: x for k, x in b.items() if k != "source"}:
            bad.append((i, "type/metadata/outputs"))
            continue
        for op, la, lb in changed_lines(mk.src_of(a), mk.src_of(b)):
            if not (op == "replace" and len(la) == len(lb) and all(mk.OLD_SLUG in x and y == x.replace(mk.OLD_SLUG, mk.NEW_SLUG) for x, y in zip(la, lb))):
                bad.append((i, op, la[:1], lb[:1]))
    check(f"{v} N4 바뀐 코드 셀의 바뀐 줄 = 슬러그 이름 한 단어뿐", not bad, f"바뀐 셀 {sorted(diffs)}; 어긋남 {bad[:3]}")
    n_lines = sum(len(lb) for a, b in diffs.values() for _, _, lb in changed_lines(mk.src_of(a), mk.src_of(b)))
    check(f"{v} N5 바뀐 셀 = 셀 2·5·6(장착 점검), 줄 3개", sorted(diffs) == [2, 5, 6] == rec["renamed_cells"] and n_lines == 3, f"줄 {n_lines}")
    check(f"{v} N6 옛 슬러그가 코드 셀에 남지 않음", not any(mk.OLD_SLUG in mk.src_of(c) for c in cd if c["cell_type"] == "code"))
    check(f"{v} N7 노트북 metadata·nbformat 같음", nd["metadata"] == ns["metadata"] and nd.get("nbformat") == ns.get("nbformat"))
    compile(mk.ASSERT_CELL, "ASSERT_CELL", "exec")
    check(f"{v} N8 assert 셀 컴파일됨, 실행 줄 2개", len([x for x in mk.ASSERT_CELL.splitlines() if x and not x.startswith("#")]) == 2)

    keys = sorted(k for k in set(ms) | set(md) if ms.get(k) != md.get(k))
    check(f"{v} M1 메타 차이 = code_file·dataset_sources·id·title", keys == ["code_file", "dataset_sources", "id", "title"], keys)
    da, db = ms["dataset_sources"], md["dataset_sources"]
    slot = [i for i, (x, y) in enumerate(zip(da, db)) if x != y]
    check(f"{v} M2 dataset_sources 한 칸만: {mk.OLD_DS} -> {mk.NEW_DS}", len(da) == len(db) and len(slot) == 1
          and da[slot[0]] == mk.OLD_DS and db[slot[0]] == mk.NEW_DS and db.count(mk.NEW_DS) == 1 and mk.OLD_DS not in db, f"칸 {slot}, {len(db)}개")
    check(f"{v} M3 id 우리 계정·새 슬러그", md["id"] == f"{mk.OWNER}/{cfg['slug']}" and md["title"] == cfg["slug"], md["id"])
    check(f"{v} M4 비공개·인터넷 끔·GPU·T4·docker_image·id_no 없음", md.get("is_private") is True and md.get("enable_internet") is False
          and md.get("enable_gpu") is True and md.get("machine_shape") == "NvidiaTeslaT4" and "docker_image" not in md and "id_no" not in md)
    check(f"{v} M5 code_file = 폴더의 노트북 하나", [p.name for p in (HERE / f"kernel_{v}").glob("*.ipynb")] == [md["code_file"]])

    rs = json.loads(cfg["req"].read_text(encoding="utf-8"))
    rd = json.loads((HERE / f"req/commit_{v}.json").read_text(encoding="utf-8"))
    rk = sorted(k for k in set(rs) | set(rd) if rs.get(k) != rd.get(k))
    want = sorted({"title", "job_id", "kernel_dir", "download_dir", "outputs"} | {k for k in mk.REQUESTER if rs.get(k) != mk.REQUESTER[k]})
    check(f"{v} R1 요청서 차이 키(원본 요청서 대비)", rk == want, rk)
    check(f"{v} R2 requester = S1 ctx_e33261833b1a, kind kaggle_kernel", rd["requester_name"] == "S1" and rd["requester_dispatch"] == "ctx_e33261833b1a"
          and rd["kind"] == "kaggle_kernel" and rd["kernel_dir"] == f"analysis_v19/H3_pool20/kernel_{v}")
    check(f"{v} R3 download_dir 비었거나 없음", not mk.expq.dir_nonempty(ROOT / rd["download_dir"]), rd["download_dir"])
    errs, _ = mk.expq.validate(rd, mk.expq.Config(repo_root=str(ROOT)))
    check(f"{v} R4 expq.validate 오류 0", errs == [], errs)


def check_assert_cell():
    pool = ROOT / "out/v19/H3/upload20/ntl_open_pool.parquet"
    if not pool.is_file():
        check("S0 v20 파일(out/v19/H3/upload20) 있음", False, str(pool))
        return
    code = mk.ASSERT_CELL

    def run(files):
        with tempfile.TemporaryDirectory() as td:
            for rel, src in files:
                p = Path(td) / rel
                p.parent.mkdir(parents=True, exist_ok=True)
                os.symlink(src, p)
            try:
                exec(compile(code.replace("/kaggle/input/", td + "/"), "assert_cell", "exec"), {})
                return True
            except AssertionError as e:
                print("   (기대한 실패)", str(e)[:160])
                return False

    check("S1 v20 파일 하나 → 통과", run([("datasets/blkbeansoymilk/ntl-open-pool-v20/ntl_open_pool.parquet", pool)]) is True)
    check("S2 v20 + 다른 pool 파일 하나 더 → 실패", run([("datasets/blkbeansoymilk/ntl-open-pool-v20/ntl_open_pool.parquet", pool),
                                                  ("datasets/crtproduction/name-that-llm-open-pool/ntl_open_pool.parquet", pool)]) is False)
    import pandas as pd
    with tempfile.TemporaryDirectory() as td2:
        small = Path(td2) / "small.parquet"
        pd.read_parquet(pool, columns=["model"]).head(1000).to_parquet(small)
        check("S3 행 수 다른 파일 하나 → 실패", run([("datasets/x/y/ntl_open_pool.parquet", small)]) is False)


def check_online():
    from kaggle.api.kaggle_api_extended import KaggleApi
    a = KaggleApi()
    a.authenticate()
    st = a.dataset_status(mk.NEW_DS)
    check("O1 데이터셋 상태 ready", str(st).lower() == "ready", st)
    files = {f.name: int(f.total_bytes) for f in (a.dataset_list_files(mk.NEW_DS).files or [])}
    size = (ROOT / "out/v19/H3/upload20/ntl_open_pool.parquet").stat().st_size
    check("O2 파일 = ntl_open_pool.parquet 하나, 크기 = 판 20", files == {"ntl_open_pool.parquet": size}, files)
    mine = [d for d in a.dataset_list(user=mk.OWNER, search="ntl-open-pool-v20") if d.ref == mk.NEW_DS]
    check("O3 목록에 있음, 라이선스 CC BY-SA 4.0", len(mine) == 1 and "BY-SA" in str(getattr(mine[0], "license_name", "")),
          [(d.ref, getattr(d, "license_name", None), getattr(d, "is_private", None)) for d in mine])
    try:
        meta = a.dataset_metadata_info(mk.NEW_DS) if hasattr(a, "dataset_metadata_info") else None
    except Exception as e:  # noqa: BLE001
        meta = repr(e)[:120]
    print("   metadata:", str(meta)[:300])


def main():
    for v, cfg in mk.VARIANTS.items():
        check_variant(v, cfg)
    print("--- assert cell selftest")
    check_assert_cell()
    if "--online" in sys.argv:
        print("--- online")
        check_online()
    print("== CHECK V20 " + ("PASS" if ok else "FAIL") + " ==")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
