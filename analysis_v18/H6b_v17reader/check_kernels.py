"""v18-H6b 커널 틀 점검 (push 전, 네트워크 없음, design 2장 4번).

Bp  : 원본(V22) 셀 36개 그대로 + V1 앞 셀 셋 + 끝 셀. H6 kernel_B와 비교해 다른 셀은 판독기 스크립트 셀(= h6b_v17.py)·실행 셀(= H6 B 셀에서 이름 셋만)·끝 셀 출처 문구뿐.
Cpp : 원본 셀 중 바뀐 것은 infer.py(ext 칸, H7 C′와 같은 글자)·MODELS 셀 둘. MODELS = 원본에서 q14v5만 빠지고 v17h1 ext w 3.0(plain 가중 합 10.5 그대로).
Cppw: 같은 방식, MODELS = 원본에서 q25_14·deb가 빠지고 v17h1 ext w 2.0 (= H7 kernel_Cp의 h11 칸 자리).
공통: 메타데이터(우리 계정 새 slug, 비공개, 인터넷 끔, GPU T4, docker_image·id_no 없음, 출처 = 원본 + 우리 데이터셋 둘), 지금 expq 가드로 push 막힘(G1).
사용: .venv/bin/python -I analysis_v18/H6b_v17reader/check_kernels.py Bp|Cpp|Cppw
"""
import ast
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
H6 = ROOT / "analysis_v18/H6_public"
H7 = ROOT / "analysis_v18/H7_beyond73"
for p in (H6, H7, HERE, ROOT / "tools/exp_queue"):
    sys.path.insert(0, str(p))
import make_kernel as mk  # noqa: E402
import make_kernel_cp as cp  # noqa: E402
import make_kernel_bp as bp  # noqa: E402
import make_kernel_cpp as cpp  # noqa: E402

ok = True


def check(name, cond, detail=""):
    global ok
    ok &= bool(cond)
    print(f"{'PASS' if cond else 'FAIL'} {name} {detail}", flush=True)


def src_of(c):
    s = c.get("source", "")
    return "".join(s) if isinstance(s, list) else s


def members(cell_src):
    """MODELS 리스트의 (name, type, w, twin, gauss)."""
    tree = ast.parse(cell_src)
    out = []
    for n in ast.walk(tree):
        if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") == "MODELS":
            for d in n.value.elts:
                kv = {k.value: (v.value if isinstance(v, ast.Constant) else ast.unparse(v)) for k, v in zip(d.keys, d.values)}
                out.append(kv)
    return out


def main():
    v = sys.argv[1]
    if v == "Bp":
        out, slug = bp.OUT, bp.SLUG
    else:
        out, slug = cpp.VARIANTS[v]["out"], cpp.VARIANTS[v]["slug"]
    src = mk.VARIANTS["A"]["src"]
    ms = json.loads((src / "kernel-metadata.json").read_text())
    md = json.loads((out / "kernel-metadata.json").read_text())
    ns = json.loads((src / ms["code_file"]).read_text())["cells"]
    nd = json.loads((out / md["code_file"]).read_text())["cells"]
    rec = json.loads((out / "make_record.json").read_text())
    ins = rec["inserted"]
    body = [c for i, c in enumerate(nd[:-1]) if i not in ins]
    check("K1 원본 셀 수 그대로", len(body) == len(ns), f"{len(body)} / {len(ns)}")
    diff = [i for i, (a, b) in enumerate(zip(ns, body)) if a["cell_type"] != b["cell_type"] or src_of(a) != src_of(b)]
    reader = (HERE / "h6b_v17.py").read_text()
    check("K2 판독기 스크립트 셀 = h6b_v17.py 그대로(make_v17_reader.py 출력)", src_of(nd[ins[0]]) == "%%writefile h6b_v17.py\n" + reader)
    check("K3 끝 셀 = H6 정리·완료 표시(== H6 KERNEL DONE ==)", "== H6 KERNEL DONE ==" in src_of(nd[-1]) and nd[-1]["cell_type"] == "code")
    if v == "Bp":
        check("K4 원본 셀 중 바뀐 셀 0", not diff, str(diff))
        kb = json.loads((H6 / "kernel_B/ntl-v18-h6-b.ipynb").read_text())["cells"]
        dif_b = [i for i, (a, b) in enumerate(zip(kb, nd)) if src_of(a) != src_of(b)]
        check("K5 H6 kernel_B와 다른 셀 = 판독기·실행·끝 셀 셋뿐, 셀 수 같음", len(kb) == len(nd) and dif_b == [ins[0], ins[2], len(nd) - 1], str(dif_b))
        pos = next(i for i, c in enumerate(ns) if c["cell_type"] == "code" and "V1_ENABLED" in src_of(c))
        check("K6 셀 셋이 첫 V1 셀 바로 앞", ins == [pos, pos + 1, pos + 2] and "V1_ENABLED" in src_of(nd[pos + 3]), f"{ins}")
        check("K7 섞기 셀 = H6 h6_mix.py 그대로", src_of(nd[ins[1]]) == "%%writefile h6_mix.py\n" + (H6 / "h6_mix.py").read_text())
        run = src_of(nd[ins[2]])
        hb = src_of(kb[ins[2]])
        norm = run.replace("'h6b_v17.py'", "'h6_h11.py'").replace("'/kaggle/temp/h6b_v17.npz'", "'/kaggle/temp/h6_h11.npz'")
        check("K8 실행 셀 = H6 B 실행 셀에서 스크립트·npz 이름(머리 주석 빼고)만 다름, 상수 w 0.10·fold 3·7.3h",
              norm.split("\n", 2)[2] == hb.split("\n", 1)[1] and "H6_W = 0.1\n" in run and "H6_MAX_FOLDS = 3\n" in run and "H6_STOP_H = 7.3\n" in run
              and run.count("'h6b_v17.py'") == 2 and "h6_h11.py'" not in run)
        extra = bp.DATASETS
    else:
        c = cpp.VARIANTS[v]
        check("K4 원본 셀 중 바뀐 셀 = infer.py·MODELS 둘", diff == [22, 25], str(diff))
        kcp = json.loads((H7 / "kernel_Cp/ntl-v18-h7-cp.ipynb").read_text())["cells"]
        i_inf = rec["changed_src_cells"][0]
        check("K5 바뀐 infer.py 셀 = H7 kernel_Cp의 것과 같은 글자(ext 칸)", src_of(nd[i_inf]) == src_of(kcp[i_inf]))
        i_mod = ins[-1] + 1
        m0 = members(src_of(ns[25]))
        m1 = members(src_of(nd[i_mod]))
        gone = {"Cpp": ["q14v5"], "Cppw": ["q25_14", "deb"]}[v]
        keep0 = [m for m in m0 if m["name"] not in gone]
        keep1 = [m for m in m1 if m["name"] != "v17h1"]
        v17 = [m for m in m1 if m["name"] == "v17h1"]
        w0, w1 = sum(m["w"] for m in m0), sum(m["w"] for m in m1)
        check(f"K6 MODELS: {gone} 빠짐, 나머지 칸 원문 그대로, v17h1 ext 한 칸 w {c['w']} 경로 {cpp.EXT_PATH}",
              keep0 == keep1 and len(v17) == 1 and v17[0]["type"] == "ext" and v17[0]["w"] == c["w"] and v17[0]["path"] == cpp.EXT_PATH
              and not any(m["name"] in gone for m in m1), str([m["name"] for m in m1]))
        check("K7 판독기 plain 가중 합 그대로(10.5)", abs(w0 - w1) < 1e-9 and abs(w1 - 10.5) < 1e-9, f"{w0} → {w1}")
        mod_rest = src_of(nd[i_mod]).replace(cpp.models_new(v), c["old"])
        check("K8 MODELS 셀의 다른 줄(infer 명령 인자 등) 원문 그대로", mod_rest == src_of(ns[25]))
        check("K9 ext 셀 = H7 h7_ext.py 그대로", src_of(nd[ins[1]]) == "%%writefile h7_ext.py\n" + (H7 / "h7_ext.py").read_text())
        run = src_of(nd[ins[2]])
        check(f"K10 실행 셀 상수 CPP_FOLDS {c['folds']}·CPP_STOP_H {c['stop_h']}·CPP_W {c['w']}, 표시 READY/DEGENERATE, h6b_v17.py",
              f"CPP_FOLDS = {c['folds']!r}\n" in run and f"CPP_STOP_H = {c['stop_h']!r}\n" in run and f"CPP_W = {c['w']!r}\n" in run
              and "== H6b CPP V17 READY ==" in run and "== H6b CPP DEGENERATE" in run and "'h6b_v17.py'" in run and repr(cpp.EXT_PATH) in run)
        h7run = src_of(kcp[ins[2]])
        norm = (run.replace("CPP_", "CP_").replace("'h6b_v17.py'", "'h6_h11.py'").replace(repr(cpp.EXT_PATH), repr(cp.EXT_PATH))
                .replace("v17h1=_h7_json", "h11=_h7_json").replace("'H6b C″ base'", "'H7 C′ base'").replace("'H6b C″ record'", "'H7 C′ record'")
                .replace("'== H6b CPP V17 READY =='", "'== H7 CP H11 READY =='")
                .replace("'== H6b CPP DEGENERATE (v17h1 member will be dropped; do not submit) =='", "'== H7 CP DEGENERATE (h11 member will be dropped; do not submit) =='"))
        strip = lambda s: "\n".join(l for l in s.splitlines() if not l.lstrip().startswith("#") and not l.startswith("CP_"))  # noqa: E731
        check("K11 실행 셀 코드 = H7 C′ 실행 셀에서 이름·표시·상수만 다름", strip(norm) == strip(h7run))
        extra = cpp.DATASETS
    owner = md["id"].split("/")[0]
    check("M1 id 우리 계정·새 slug", owner == "blkbeansoymilk" and md["id"].endswith(slug) and md["title"] == slug, md["id"])
    check("M2 비공개·인터넷 끔·GPU·T4", md.get("is_private") is True and md.get("enable_internet") is False and md.get("enable_gpu") is True
          and md.get("machine_shape") == "NvidiaTeslaT4")
    check("M3 docker_image·id_no 없음", "docker_image" not in md and "id_no" not in md)
    same = all([x for x in ms.get(k, []) if str(x).strip()] + (extra if k == "dataset_sources" else []) == md.get(k, []) for k in mk.SOURCE_KEYS)
    check("M4 출처 = 원본 + 우리 데이터셋 둘(ntl-v15-h11-weights 토크나이저, ntl-v17-h1-weights), 빈 slug 0", same and
          not any(not str(x).strip() for k in mk.SOURCE_KEYS for x in md.get(k, [])), str({k: len(md.get(k, [])) for k in mk.SOURCE_KEYS}))
    check("M5 14B 몸통 = 공식 Kaggle Models qwen-lm/qwen-3 14b-base", "qwen-lm/qwen-3/Transformers/14b-base/1" in md["model_sources"])
    import expq  # noqa: E402
    bad = expq.check_sources(md)
    ours_bad = [b for b in bad if "blkbeansoymilk" in str(b)]
    check("G1 지금 expq 가드로는 push가 막힘(남의 출처 > 0; 12-10 00:00 전 안전장치), 우리 출처는 막힘 목록에 없음", len(bad) > 0 and not ours_bad,
          f"남의 출처 {len(bad)}개")
    print(f"판정: {'PASS' if ok else 'FAIL'} ({v}, {md['id']}, 셀 {len(ns)} -> {len(nd)})")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
