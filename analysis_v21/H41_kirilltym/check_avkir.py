"""v21-H41 check: kernel_Avkir (V27) and kernel_Avkir31 (V31) differ from their kirilltym source only in kernel metadata and
the trimmed ipynb metadata.kaggle block.

N1 same cell count, every cell identical (source, type, metadata, outputs); N2 notebook metadata identical except metadata.kaggle,
which is the 5-key block; N3 no Open Pool: no code cell names open_pool / open-pool and no pool slug in the sources (the copy
needs no pool pin); N4 switches as published (V27: MIX_FROM 10, USE_STREAMED_GLM / USE_KIMI / USE_ATLAS True, GLM_ALPHA 0.55,
CLM_W 0.60; V31: MIX_FROM 10, USE_STREAMED_GLM True, GLM_ALPHA 0.55, GLM_OFFSET 0.50, CLM_W 0.60); N5 every %%writefile .py module compiles; N6 FAST_COMMIT dry run on CPU: the four unguarded code cells (V27: 2, 13, 60, 88; V31: 2, 13, 55, 64)
run against a fake /kaggle/input holding the competition train.csv + 3-row public test.csv, print the done marker and write a
valid 3-row submission; with KAGGLE_IS_COMPETITION_RERUN set, or one changed test byte, the fast path is refused.
M1 metadata differs only in id, title, code_file, is_private, docker_image, id_no; M2 the 35 / 25 sources identical (V27 Kimi p7 version 2);
M3 our id; M4 private, no internet, GPU, T4, no docker_image / id_no; M5 one notebook in the folder.
R request: requester = this T1 (ctx_0271051d399b), kind kaggle_kernel, download_dir empty, expq.validate no error, NOT queued.
X (V31 only): V31 vs V27 = Kimi and ATLAS cells / inputs removed, the rest of the modules byte-equal except v1_stage.py
(adjust_glm + --glm-offset), paired_reader.py (Kimi reserve removed) and check_glm.py (--family-only).

Use: .venv/bin/python -I analysis_v21/H41_kirilltym/check_avkir.py   (log: logs/check_avkir.log via tee)
"""
import contextlib
import io
import json
import os
import re
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import make_avkir as mb  # noqa: E402

ROOT = mb.ROOT
COMP = ROOT / "data/name-that-llm"
ok = True


def check(name, cond, detail=""):
    global ok
    ok &= bool(cond)
    print(f"{'PASS' if cond else 'FAIL'} {name} {detail}", flush=True)


def src_of(c):
    return "".join(c["source"]) if isinstance(c["source"], list) else c["source"]


def unguarded(cells):
    return [i for i, c in enumerate(cells) if c["cell_type"] == "code" and not src_of(c).startswith(("%%writefile", "if not FAST_COMMIT"))]


def fast_commit_run(cells, env_rerun=False, tamper=False):
    """Exec the unguarded cells with /kaggle paths moved to a temp dir. Returns (stdout, submission frame or None, FAST_COMMIT)."""
    import pandas as pd
    with tempfile.TemporaryDirectory() as td:
        comp = Path(td) / "input/competitions/name-that-llm"
        comp.mkdir(parents=True)
        os.symlink(COMP / "train.csv", comp / "train.csv")
        test = (COMP / "test.csv").read_bytes()
        if tamper:
            test = test.replace(b"The more efficiently", b"The more efficiently ", 1)
        (comp / "test.csv").write_bytes(test)
        (Path(td) / "working").mkdir()
        g = {"display": lambda x: print(x.to_string() if hasattr(x, "to_string") else x)}
        old = os.environ.pop("KAGGLE_IS_COMPETITION_RERUN", None)
        if env_rerun:
            os.environ["KAGGLE_IS_COMPETITION_RERUN"] = "1"
        out = io.StringIO()
        try:
            with contextlib.redirect_stdout(out):
                for i in unguarded(cells):
                    s = src_of(cells[i]).replace("/kaggle/input", f"{td}/input").replace("/kaggle/working", f"{td}/working")
                    if i != 2 and not g.get("FAST_COMMIT"):
                        break  # a scoring run checks the 35 mounts next (cell 13) and runs the models; not simulated
                    exec(compile(s, f"cell{i}", "exec"), g)
            sub = pd.read_parquet(Path(td) / "working/submission.parquet") if (Path(td) / "working/submission.parquet").exists() else None
        finally:
            os.environ.pop("KAGGLE_IS_COMPETITION_RERUN", None)
            if old is not None:
                os.environ["KAGGLE_IS_COMPETITION_RERUN"] = old
        return out.getvalue(), sub, g.get("FAST_COMMIT")


SWITCHES = {"Avkir": {"MIX_FROM": "10", "USE_STREAMED_GLM": "True", "USE_KIMI": "True", "USE_ATLAS": "True", "GLM_ALPHA": "0.55", "CLM_W": "0.60"},
            "Avkir31": {"MIX_FROM": "10", "USE_STREAMED_GLM": "True", "GLM_ALPHA": "0.55", "GLM_OFFSET": "0.50", "CLM_W": "0.60"}}


def check_variant(v, cfg):
    ms = json.loads((cfg["src"] / "kernel-metadata.json").read_text(encoding="utf-8"))
    kd = HERE / f"kernel_{v}"
    md = json.loads((kd / "kernel-metadata.json").read_text(encoding="utf-8"))
    ns = json.loads((cfg["src"] / ms["code_file"]).read_text(encoding="utf-8"))
    nd = json.loads((kd / md["code_file"]).read_text(encoding="utf-8"))
    cs, cd = ns["cells"], nd["cells"]
    print(f"--- {ms['id']} ({len(cs)} cells) -> {md['id']} ({len(cd)} cells)")
    check(f"{v} N1 셀 수 같음 · 모든 셀(소스 · 형 · metadata · outputs) 같음", len(cs) == len(cd) and all(a == b for a, b in zip(cs, cd)),
          f"{len(cs)} -> {len(cd)}, 다른 셀 {[i for i, (a, b) in enumerate(zip(cs, cd)) if a != b][:5]}")
    rest_s = {k: v for k, v in ns["metadata"].items() if k != "kaggle"}
    rest_d = {k: v for k, v in nd["metadata"].items() if k != "kaggle"}
    check(f"{v} N2 노트북 metadata 같음(kaggle 칸 빼고) · kaggle 칸 = 5열쇠 꼴 · nbformat 같음", rest_s == rest_d and nd["metadata"]["kaggle"] == mb.KAGGLE_META
          and (nd.get("nbformat"), nd.get("nbformat_minor")) == (ns.get("nbformat"), ns.get("nbformat_minor")), nd["metadata"]["kaggle"])
    code = [src_of(c) for c in cd if c["cell_type"] == "code"]
    pool_code = [i for i, c in enumerate(cd) if c["cell_type"] == "code" and re.search(r"open[_-]pool", src_of(c), re.I)]
    srcs = md["dataset_sources"] + md["kernel_sources"] + md["model_sources"]
    check(f"{v} N3 Open Pool 없음: 코드 셀 open_pool/open-pool 0개 · 입력에 pool 슬러그 0개(고정할 칸 없음)", not pool_code and not any("pool" in s for s in srcs),
          f"코드 셀 {pool_code}, 입력 {[s for s in srcs if 'pool' in s]}")
    c2 = src_of(cd[2])
    want = SWITCHES[v]
    got = {k: (re.search(rf"^{k} = ([^\s#]+)", c2, re.M) or [None, None])[1] for k in want}
    check(f"{v} N4 스위치 = 공개 판 그대로", got == want, got)
    bad = []
    for c in cd:
        s = src_of(c)
        if c["cell_type"] == "code" and s.startswith("%%writefile") and s.split("\n", 1)[0].split()[1].endswith(".py"):
            try:
                compile(s.split("\n", 1)[1], s.split("\n", 1)[0].split()[1], "exec")
            except SyntaxError as e:
                bad.append((s.split("\n", 1)[0], str(e)))
    n_py = sum(1 for c in cd if c["cell_type"] == "code" and src_of(c).startswith("%%writefile") and src_of(c).split("\n", 1)[0].split()[1].endswith(".py"))
    check(f"{v} N5 %%writefile .py 모듈 모두 컴파일", not bad, f"{n_py}개, 실패 {bad[:2]}")
    out, sub, fc = fast_commit_run(cd)
    check(f"{v} N6a FAST_COMMIT 흉내: 공개 3행 → 빠른 길 · done 표지 · 3행 제출 · 18 라벨 안", fc is True and mb.DONE in out and sub is not None
          and sub.columns.tolist() == ["id", "model"] and len(sub) == 3, out.strip().splitlines()[:1] + out.strip().splitlines()[-4:-3])
    _, _, fc_r = fast_commit_run(cd, env_rerun=True)
    _, _, fc_t = fast_commit_run(cd, tamper=True)
    check(f"{v} N6b 채점 런(KAGGLE_IS_COMPETITION_RERUN) · test 한 바이트 바뀜 → 빠른 길 거부", fc_r is False and fc_t is False, f"rerun {fc_r}, tamper {fc_t}")

    keys = sorted(k for k in set(ms) | set(md) if ms.get(k) != md.get(k))
    allow = {"code_file", "id", "title", "is_private", "docker_image", "id_no"}
    check(f"{v} M1 메타 차이 ⊆ id · title · code_file · is_private · docker_image · id_no", set(keys) <= allow, keys)
    same = all(md[k] == ms[k] for k in ("dataset_sources", "kernel_sources", "model_sources", "competition_sources"))
    n_in = len(md["competition_sources"]) + len(srcs)
    check(f"{v} M2 입력 {cfg['n_inputs']}개 원본과 같음(V27: Kimi p7 판 2)", same and n_in == cfg["n_inputs"]
          and (v != "Avkir" or "andy2709/kimi-k3-int3-t4/PyTorch/int3-t4-p7/2" in md["model_sources"]), f"{n_in}개")
    check(f"{v} M3 id 우리 계정 · 새 슬러그", md["id"] == f"{mb.OWNER}/{cfg['slug']}" and md["title"] == cfg["slug"], md["id"])
    check(f"{v} M4 비공개 · 인터넷 끔 · GPU · T4 · docker_image · id_no 없음", md.get("is_private") is True and md.get("enable_internet") is False
          and md.get("enable_gpu") is True and md.get("machine_shape") == "NvidiaTeslaT4" and "docker_image" not in md and "id_no" not in md)
    check(f"{v} M5 code_file = 폴더의 노트북 하나", [p.name for p in kd.glob("*.ipynb")] == [md["code_file"]])

    rd = json.loads((HERE / f"req/{v.lower()}.json").read_text(encoding="utf-8"))
    check(f"{v} R1 요청자 = T1 v21-H41 ctx_0271051d399b, kaggle_kernel, kernel_dir, 0.5h", rd["requester_dispatch"] == "ctx_0271051d399b"
          and rd["kind"] == "kaggle_kernel" and rd["kernel_dir"] == f"analysis_v21/H41_kirilltym/kernel_{v}" and rd["timeout_h"] == 0.5)
    check(f"{v} R2 download_dir 비었거나 없음", not mb.expq.dir_nonempty(ROOT / rd["download_dir"]), rd["download_dir"])
    errs, _ = mb.expq.validate(rd, mb.expq.Config(repo_root=str(ROOT)))
    check(f"{v} R3 expq.validate 오류 0", errs == [], errs)
    queued = list((ROOT / "out/expq").rglob(f"*{cfg['job']}*")) if (ROOT / "out/expq").is_dir() else []
    check(f"{v} R4 expq에 넣지 않음(push는 S1 결정 뒤)", not queued, [str(p) for p in queued][:2])


def check_v31_vs_v27():
    import filecmp
    a, b = HERE / "nbfiles", HERE / "nbfiles31"
    names_a = {p.name for p in a.iterdir() if p.is_file()}
    names_b = {p.name for p in b.iterdir() if p.is_file()}
    gone = sorted(names_a - names_b)
    diff = sorted(n for n in names_a & names_b if not filecmp.cmp(a / n, b / n, shallow=False))
    want_gone = {"atlas_duel.py", "atlas_rules.py", "check_duels.py", "check_kimi_plan.py", "compare_weights.html", "duel_apply.py",
                 "duel_worker.py", "kimi_apply.py", "kimi_plan.py", "kimi_reader.py", "kimi_worker.py"}
    check("X1 V31 − V27: 빠진 파일 = Kimi · ATLAS 11개, 새 파일 0", set(gone) == want_gone and not (names_b - names_a), gone)
    check("X2 V31 − V27: 바뀐 모듈 = v1_stage · paired_reader · check_glm 셋뿐", diff == ["check_glm.py", "paired_reader.py", "v1_stage.py"], diff)


def main():
    for v, cfg in mb.VARIANTS.items():
        check_variant(v, cfg)
    check_v31_vs_v27()
    print("== CHECK AVKIR " + ("PASS" if ok else "FAIL") + " ==")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
