"""v18-H7 C′ 커널 틀 점검 (push 전, 네트워크 없음). make_kernel_cp.py가 만든 판이 원본 V22와 어떻게 다른지 센다.

- 원본 셀 중 바뀐 셀 = infer.py 셀(ext 종류 한 덩어리 더함)과 MODELS 셀(q25_14·deb → h11) 둘뿐, 그 둘의 차이도 정확히 그 줄들뿐
- 더한 셀: MODELS 셀 바로 앞 셋(h6_h11.py·h7_ext.py 파일 그대로 + 실행 셀 상수 = design 4.2), 끝 셀 = H6 정리·완료 표시
- 메타데이터: 우리 계정·비공개·인터넷 끔·T4, docker_image·id_no 없음, 출처 = 원본 + 우리 H11 데이터셋
- 지금 expq 가드로는 push가 막힘(12-10 00:00 전 안전장치)
사용: .venv/bin/python -I analysis_v18/H7_beyond73/check_kernel_cp.py
"""
import difflib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "analysis_v18/H6_public"))
sys.path.insert(0, str(ROOT / "tools/exp_queue"))
import make_kernel_cp as cp  # noqa: E402
import make_kernel as mk  # noqa: E402

ok = True


def check(name, cond, detail=""):
    global ok
    ok &= bool(cond)
    print(f"{'PASS' if cond else 'FAIL'} {name} {detail}", flush=True)


def src_of(c):
    s = c.get("source", "")
    return "".join(s) if isinstance(s, list) else s


def changed_lines(a, b):
    return [x for x in difflib.unified_diff(a.split("\n"), b.split("\n"), lineterm="", n=0) if x[:1] in "+-" and x[:3] not in ("+++", "---")]


def main():
    ms = json.loads((cp.SRC / "kernel-metadata.json").read_text())
    md = json.loads((cp.OUT / "kernel-metadata.json").read_text())
    ns = json.loads((cp.SRC / ms["code_file"]).read_text())["cells"]
    nd = json.loads((cp.OUT / md["code_file"]).read_text())["cells"]
    rec = json.loads((cp.OUT / "make_record.json").read_text())
    ins = rec["inserted"]
    body = [c for i, c in enumerate(nd[:-1]) if i not in ins]
    check("K1 원본 셀 수 그대로", len(body) == len(ns), f"{len(body)} / {len(ns)}")
    diff = [i for i, (a, b) in enumerate(zip(ns, body)) if a["cell_type"] != b["cell_type"] or src_of(a) != src_of(b)]
    check("K2 바뀐 원본 셀 = infer.py 셀·MODELS 셀 둘", diff == rec["changed_src_cells"] and len(diff) == 2, str(diff))
    i_inf, i_mod = rec["changed_src_cells"]
    d_inf = changed_lines(src_of(ns[i_inf]), src_of(body[i_inf]))
    exp_inf = ["-" + cp.INFER_ANCHOR] + ["+" + x for x in cp.INFER_NEW.split("\n")]
    check("K3 infer.py 차이 = RUNNERS 줄 → run_ext + RUNNERS(ext) 뿐", d_inf == exp_inf, f"{len(d_inf)}줄")
    d_mod = changed_lines(src_of(ns[i_mod]), src_of(body[i_mod]))
    exp_mod = ["-" + x for x in cp.MODELS_OLD.rstrip("\n").split("\n")] + ["+" + x for x in cp.MODELS_NEW.rstrip("\n").split("\n")]
    check("K4 MODELS 차이 = q25_14·deb 세 줄 → h11 한 줄 뿐", d_mod == exp_mod, f"{len(d_mod)}줄")
    check("K5 더한 셀 셋 = MODELS 셀 바로 앞", ins == [i_mod, i_mod + 1, i_mod + 2] and "MODELS = [" in src_of(nd[i_mod + 3]), str(ins))
    check("K6 더한 셀 내용 = h6_h11.py·h7_ext.py 파일 그대로",
          src_of(nd[i_mod]) == "%%writefile h6_h11.py\n" + (ROOT / "analysis_v18/H6_public/h6_h11.py").read_text()
          and src_of(nd[i_mod + 1]) == "%%writefile h7_ext.py\n" + (HERE / "h7_ext.py").read_text())
    run = src_of(nd[i_mod + 2])
    check("K7 실행 셀 상수 = design 4.2 (w 2.0, fold 1, 1.5h)", f"CP_W = {cp.CP_W!r}" in run and f"CP_FOLDS = {cp.CP_FOLDS!r}" in run
          and f"CP_STOP_H = {cp.CP_STOP_H!r}" in run and cp.CP_W == 2.0 and cp.CP_FOLDS == 1 and cp.CP_STOP_H == 1.5)
    check("K8 실행 셀이 쓰는 npz = MODELS h11 path", repr(cp.EXT_PATH) in run and repr(cp.EXT_PATH) in src_of(nd[i_mod + 3]))
    check("K9 끝 셀 = H6 정리·완료 표시", "== H6 KERNEL DONE ==" in src_of(nd[-1]))
    # MODELS 가중: A 합 10.5 그대로, 이름
    stub = {k: k for k in ("B14", "B8", "BL", "B25_14", "AQ14V5", "AQ8V5", "ALL8V5", "OQ4", "N14B", "Q25_14", "DEB")}
    stub.update(N14BC=dict(keep=27, layers=[1], max_len=384, eos_id=1), Q25_14C=dict(keep=32, layers=[1], max_len=384, eos_id=1), LAYERS=[1])
    def models_of(cell):
        s = src_of(cell)
        a = s.index("    MODELS = [")
        b = s.index("    ]\n", a) + 6
        g = dict(stub)
        exec("\n".join(x[4:] for x in s[a:b].split("\n")), g)  # noqa: S102  (우리가 만든 셀의 목록 리터럴만)
        return g["MODELS"]
    ma, mc = models_of(ns[i_mod]), models_of(nd[i_mod + 3])
    wa = {m["name"]: m["w"] for m in ma}
    wc = {m["name"]: m["w"] for m in mc}
    check("K10 판독기 = A − q25_14 − deb + h11, 나머지 가중 그대로, 합 같음",
          set(wa) - set(wc) == {"q25_14", "deb"} and set(wc) - set(wa) == {"h11"} and all(wa[k] == wc[k] for k in wa if k in wc)
          and abs(sum(wa.values()) - sum(wc.values())) < 1e-9, f"A {wa} / C′ {wc}")
    # 메타데이터
    check("M1 id 우리 계정·새 slug", md["id"] == f"blkbeansoymilk/{cp.SLUG}" and md["title"] == cp.SLUG, md["id"])
    check("M2 비공개·인터넷 끔·GPU·T4", md.get("is_private") is True and md.get("enable_internet") is False and md.get("enable_gpu") is True
          and md.get("machine_shape") == "NvidiaTeslaT4")
    check("M3 docker_image·id_no 없음", "docker_image" not in md and "id_no" not in md)
    same = all(list(ms.get(k, [])) + (mk.B_DATASETS if k == "dataset_sources" else []) == md.get(k, []) for k in mk.SOURCE_KEYS)
    check("M4 출처 = 원본 + 우리 H11 데이터셋", same, str({k: len(md.get(k, [])) for k in mk.SOURCE_KEYS}))
    import expq  # noqa: E402
    bad = expq.check_sources(md)
    check("G1 지금 expq 가드로는 push가 막힘(12-10 00:00 전 안전장치)", len(bad) > 0, f"남의 출처 {len(bad)}개")
    print(f"판정: {'PASS' if ok else 'FAIL'} (Cp, {md['id']}, 셀 {len(ns)} -> {len(nd)})")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
