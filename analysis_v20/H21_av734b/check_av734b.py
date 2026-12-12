"""v20-H21 check: kernel_Av734b differs from its public source (V51) only in the Open Pool slot and the assert cell.

Copy of analysis_v20/H19_av734/check_av734.py; changed: N2 (assert position rule of make_av734b: before the first pool read, else
right after the input-check cell), N5 (zero renamed code cells allowed: V51 names no pool in code), N8 (V51 class-LM tuple
CLM_W, STYLE_SCALE = 0.50, 0.50 and correct_crowding; mirror2 names in the GLM_FILES table of one cell), R1 (requester, timeout 1.0).

N1 cell count = source + 1; N2 the new cell = make_v20.ASSERT_CELL right before the first pool read; N3 markdown untouched;
N4 changed code lines are only the slug rename name-that-llm-open-pool -> ntl-open-pool-v20; N5 list of changed cells;
N6 old slug gone from code cells; N7 notebook metadata equal; N8 class-LM cell present as in the source (CLM_W 0.5, head sha) and
GLM mirror2 names kept.
M1 metadata differs only in id, title, code_file, dataset_sources, is_private, docker_image, id_no; M2 one dataset slot (pool);
M3 our id; M4 private, no internet, GPU T4, no docker_image / id_no; M5 one notebook in the folder; M6 sanpier/ntl-classlm-gpt4 attached.
R request: requester = this T1, kind kaggle_kernel, download_dir empty, expq.validate no error.
S assert cell on a fake /kaggle/input with our v20 file (data/open-pool-v13, sha256 checked): one file passes, two fail, wrong rows fail.

Use: .venv/bin/python -I analysis_v20/H21_av734b/check_av734b.py   (log: logs/check_av734b.log via tee)
"""
import hashlib
import json
import os
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import make_av734b as mb  # noqa: E402

mk = mb.mk
ROOT = mb.ROOT
POOL = ROOT / "data/open-pool-v13/ntl_open_pool.parquet"
ok = True


def check(name, cond, detail=""):
    global ok
    ok &= bool(cond)
    print(f"{'PASS' if cond else 'FAIL'} {name} {detail}", flush=True)


def changed_lines(a, b):
    import difflib
    out = []
    al, bl = a.splitlines(), b.splitlines()
    for op in difflib.SequenceMatcher(None, al, bl, autojunk=False).get_opcodes():
        if op[0] != "equal":
            out.append((op[0], al[op[1]:op[2]], bl[op[3]:op[4]]))
    return out


def check_variant(v, cfg):
    ms = json.loads((cfg["src"] / "kernel-metadata.json").read_text(encoding="utf-8"))
    kd = HERE / f"kernel_{v}"
    md = json.loads((kd / "kernel-metadata.json").read_text(encoding="utf-8"))
    ns = json.loads((cfg["src"] / ms["code_file"]).read_text(encoding="utf-8"))
    nd = json.loads((kd / md["code_file"]).read_text(encoding="utf-8"))
    cs, cd = ns["cells"], nd["cells"]
    rec = json.loads((kd / "make_record.json").read_text(encoding="utf-8"))
    print(f"--- {v}: {ms['id']} ({len(cs)} cells) -> {md['id']} ({len(cd)} cells)")
    check(f"{v} N1 셀 수 = 원본 + 1", len(cd) == len(cs) + 1, f"{len(cs)} -> {len(cd)}")
    pos, rule = mb.assert_pos(cs)
    check(f"{v} N2 새 셀 = assert 셀, 자리 규칙 '{rule}'({pos})", mk.src_of(cd[pos]) == mk.ASSERT_CELL and cd[pos]["cell_type"] == "code"
          and mk.src_of(cd[pos + 1]) == mk.src_of(cs[pos]) and rec["assert_cell"] == pos, f"자리 {pos}")
    kept = cd[:pos] + cd[pos + 1:]
    diffs = {i: (a, b) for i, (a, b) in enumerate(zip(cs, kept)) if json.dumps(a, sort_keys=True) != json.dumps(b, sort_keys=True)}
    md_changed = [i for i, (a, _) in diffs.items() if a["cell_type"] != "code"]
    check(f"{v} N3 마크다운 셀 바뀜 0", not md_changed, md_changed)
    bad, n_lines = [], 0
    for i, (a, b) in diffs.items():
        if a["cell_type"] != b["cell_type"] or {k: x for k, x in a.items() if k != "source"} != {k: x for k, x in b.items() if k != "source"}:
            bad.append((i, "type/metadata/outputs"))
            continue
        for op, la, lb in changed_lines(mk.src_of(a), mk.src_of(b)):
            n_lines += len(lb)
            if not (op == "replace" and len(la) == len(lb) and all(mk.OLD_SLUG in x and y == x.replace(mk.OLD_SLUG, mk.NEW_SLUG) for x, y in zip(la, lb))):
                bad.append((i, op, la[:1], lb[:1]))
    check(f"{v} N4 바뀐 코드 셀의 바뀐 줄 = 슬러그 이름 한 단어뿐", not bad, f"어긋남 {bad[:3]}")
    check(f"{v} N5 바뀐 셀 = make_record 목록(장착 점검)", sorted(diffs) == rec["renamed_cells"],
          f"셀 {sorted(diffs)}, 줄 {n_lines}")
    check(f"{v} N6 옛 슬러그가 코드 셀에 남지 않음", not any(mk.OLD_SLUG in mk.src_of(c) for c in cd if c["cell_type"] == "code"))
    check(f"{v} N7 노트북 metadata·nbformat 같음", nd["metadata"] == ns["metadata"] and nd.get("nbformat") == ns.get("nbformat"))
    clm_s = [mk.src_of(c) for c in cs if "CLM_ENABLED, CLM_W" in mk.src_of(c)]
    clm_d = [mk.src_of(c) for c in cd if "CLM_ENABLED, CLM_W" in mk.src_of(c)]
    import re
    w05 = re.compile(r"CLM_ENABLED, CLM_W, STYLE_SCALE = True, 0\.50, 0\.50\n")  # V51: CLM_W 0.50, STYLE_SCALE 0.50
    crowd = sum("def correct_crowding(" in x and "correct_crowding(_score4, _full_score4, _new, CLM_GPT4)" in x for x in clm_d)
    mirror2 = sum(mk.src_of(c).count(f"tbn12321/{n}") for c in cd if c["cell_type"] == "code"
                  for n in ("glm53-iq3xxs-segs-a-mirror2", "glm53-iq3xxs-segs-b-mirror2", "glm53-flash-iq3xxs-segs-mirror2"))
    check(f"{v} N8 class LM 셀 그대로(CLM_W 0.50 · STYLE_SCALE 0.50 · correct_crowding) · GLM mirror2 이름 그대로", len(clm_d) == 1 and clm_d == clm_s and w05.search(clm_d[0]) is not None and crowd == 1 and mirror2 >= 3,
          f"CLM 셀 {len(clm_d)}개, correct_crowding {crowd}, mirror2 이름 {mirror2}개")
    compile(mk.ASSERT_CELL, "ASSERT_CELL", "exec")

    keys = sorted(k for k in set(ms) | set(md) if ms.get(k) != md.get(k))
    allow = {"code_file", "dataset_sources", "id", "title", "is_private", "docker_image", "id_no"}
    check(f"{v} M1 메타 차이 ⊆ id·title·code_file·dataset_sources·is_private·docker_image·id_no", set(keys) <= allow, keys)
    da, db = ms["dataset_sources"], md["dataset_sources"]
    slot = [i for i, (x, y) in enumerate(zip(da, db)) if x != y]
    check(f"{v} M2 dataset_sources 한 칸만: {mk.OLD_DS} -> {mk.NEW_DS}", len(da) == len(db) and len(slot) == 1
          and da[slot[0]] == mk.OLD_DS and db[slot[0]] == mk.NEW_DS and db.count(mk.NEW_DS) == 1 and mk.OLD_DS not in db, f"칸 {slot}, {len(db)}개")
    check(f"{v} M3 id 우리 계정·새 슬러그", md["id"] == f"{mk.OWNER}/{cfg['slug']}" and md["title"] == cfg["slug"], md["id"])
    check(f"{v} M4 비공개·인터넷 끔·GPU·T4·docker_image·id_no 없음", md.get("is_private") is True and md.get("enable_internet") is False
          and md.get("enable_gpu") is True and md.get("machine_shape") == "NvidiaTeslaT4" and "docker_image" not in md and "id_no" not in md)
    check(f"{v} M5 code_file = 폴더의 노트북 하나", [p.name for p in kd.glob("*.ipynb")] == [md["code_file"]])
    check(f"{v} M6 sanpier/ntl-classlm-gpt4 · tbn12321 mirror2 3개 붙음, 원본과 같은 kernel·model 입력",
          "sanpier/ntl-classlm-gpt4" in db and sum(x.startswith("tbn12321/") for x in db) == 3
          and md["kernel_sources"] == ms["kernel_sources"] and md["model_sources"] == ms["model_sources"])

    rd = json.loads((HERE / f"req/{v.lower()}.json").read_text(encoding="utf-8"))
    check(f"{v} R1 요청자 = T1 v20-H21 ctx_33cde716b42e, kaggle_kernel, kernel_dir, timeout 1.0", rd["requester_dispatch"] == "ctx_33cde716b42e"
          and rd["kind"] == "kaggle_kernel" and rd["kernel_dir"] == f"analysis_v20/H21_av734b/kernel_{v}" and rd["timeout_h"] == 1.0)
    check(f"{v} R2 download_dir 비었거나 없음", not mk.expq.dir_nonempty(ROOT / rd["download_dir"]), rd["download_dir"])
    errs, _ = mk.expq.validate(rd, mk.expq.Config(repo_root=str(ROOT)))
    check(f"{v} R3 expq.validate 오류 0", errs == [], errs)


def check_assert_cell():
    h = hashlib.sha256(POOL.read_bytes()).hexdigest() if POOL.is_file() else None
    check("S0 v20 파일 sha256 = 우리 사본(135ab360…)", h == mk.POOL_SHA256, f"{POOL.relative_to(ROOT)} {h}")
    if h != mk.POOL_SHA256:
        return

    def run(files):
        with tempfile.TemporaryDirectory() as td:
            for rel, src in files:
                p = Path(td) / rel
                p.parent.mkdir(parents=True, exist_ok=True)
                os.symlink(src, p)
            try:
                exec(compile(mk.ASSERT_CELL.replace("/kaggle/input/", td + "/"), "assert_cell", "exec"), {})
                return True
            except AssertionError as e:
                print("   (기대한 실패)", str(e)[:160])
                return False

    check("S1 v20 파일 하나 → 통과", run([("datasets/blkbeansoymilk/ntl-open-pool-v20/ntl_open_pool.parquet", POOL)]) is True)
    check("S2 v20 + 다른 pool 파일 하나 더 → 실패", run([("datasets/blkbeansoymilk/ntl-open-pool-v20/ntl_open_pool.parquet", POOL),
                                                  ("datasets/crtproduction/name-that-llm-open-pool/ntl_open_pool.parquet", POOL)]) is False)
    import pandas as pd
    with tempfile.TemporaryDirectory() as td2:
        small = Path(td2) / "small.parquet"
        pd.read_parquet(POOL, columns=["model"]).head(1000).to_parquet(small)
        check("S3 행 수 다른 파일 하나 → 실패", run([("datasets/x/y/ntl_open_pool.parquet", small)]) is False)


def main():
    for v, cfg in mb.VARIANTS.items():
        check_variant(v, cfg)
    print("--- assert cell selftest")
    check_assert_cell()
    print("== CHECK AV734B " + ("PASS" if ok else "FAIL") + " ==")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
