"""v18-H6 커널 틀 점검 (push 전, 네트워크 없음). make_kernel.py가 만든 판이 원본과 어떻게 다른지 센다.

- 원본 셀 중 바뀐 셀 수(목표 0), 더한 셀의 자리·내용(A: 끝 1개, B: V1 앞 3개 + 끝 1개, 내용 = h6_h11.py·h6_mix.py 파일 그대로)
- 메타데이터: id가 우리 계정, is_private true, docker_image·id_no 없음, 인터넷 끔, T4, 출처 = 원본(빈 slug 없음) (+ B는 우리 H11 데이터셋)
- 지금 expq 가드(source_allowlist.json)로는 push가 막히는지(남의 출처 수 > 0 이어야 함; 12-10 00:00 전 안전장치)

사용: .venv/bin/python analysis_v18/H6_public/check_kernel.py A|Ap|B
"""
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "tools/exp_queue"))
import make_kernel as mk  # noqa: E402

ok = True


def check(name, cond, detail=""):
    global ok
    ok &= bool(cond)
    print(f"{'PASS' if cond else 'FAIL'} {name} {detail}", flush=True)


def src_of(c):
    s = c.get("source", "")
    return "".join(s) if isinstance(s, list) else s


def main():
    v = sys.argv[1]
    cfg = mk.VARIANTS[v]
    ms = json.loads((cfg["src"] / "kernel-metadata.json").read_text())
    md = json.loads((cfg["out"] / "kernel-metadata.json").read_text())
    ns = json.loads((cfg["src"] / ms["code_file"]).read_text())["cells"]
    nd = json.loads((cfg["out"] / md["code_file"]).read_text())["cells"]
    rec = json.loads((cfg["out"] / "make_record.json").read_text())
    ins = rec["inserted"]
    body = [c for i, c in enumerate(nd[:-1]) if i not in ins]
    check("K1 원본 셀 수 그대로", len(body) == len(ns), f"{len(body)} / {len(ns)}")
    diff = [i for i, (a, b) in enumerate(zip(ns, body)) if a["cell_type"] != b["cell_type"] or src_of(a) != src_of(b)]
    check("K2 원본 셀 중 바뀐 셀 0", not diff, str(diff))
    ha = hashlib.sha256("\x00".join(src_of(c) for c in ns if c["cell_type"] == "code").encode()).hexdigest()
    hb = hashlib.sha256("\x00".join(src_of(c) for c in body if c["cell_type"] == "code").encode()).hexdigest()
    check("K3 원본 코드 셀 sha256 같음", ha == hb, f"{ha[:16]} / {hb[:16]}")
    check("K4 끝 셀 = H6 정리·완료 표시", "== H6 KERNEL DONE ==" in src_of(nd[-1]) and nd[-1]["cell_type"] == "code")
    if v == "B":
        pos = next(i for i, c in enumerate(ns) if c["cell_type"] == "code" and "V1_ENABLED" in src_of(c))
        check("K5 B 셀 셋이 첫 V1 셀 바로 앞", ins == [pos, pos + 1, pos + 2] and "V1_ENABLED" in src_of(nd[pos + 3]), f"{ins}, V1 원래 자리 {pos}")
        check("K6 B 셀 내용 = h6_h11.py·h6_mix.py 파일 그대로", src_of(nd[pos]) == "%%writefile h6_h11.py\n" + (HERE / "h6_h11.py").read_text()
              and src_of(nd[pos + 1]) == "%%writefile h6_mix.py\n" + (HERE / "h6_mix.py").read_text())
        run = src_of(nd[pos + 2])
        check("K7 B 실행 셀 상수 = design 6.2 (w 0.10, fold 3, 7.3h)", f"H6_W = {mk.B_W!r}" in run and f"H6_MAX_FOLDS = {mk.B_MAX_FOLDS!r}" in run
              and f"H6_STOP_H = {mk.B_STOP_H!r}" in run and mk.B_W == 0.10 and mk.B_MAX_FOLDS == 3 and mk.B_STOP_H == 7.3)
        prev = src_of(nd[pos - 1])
        check("K8 B 앞 셀 = 공개 Stage 1 끝(submission 점검, total 출력)", "print('total'" in prev and "submission = pd.read_parquet(OUT)" in prev)
    owner = md["id"].split("/")[0]
    check("M1 id 우리 계정·새 slug", owner == "blkbeansoymilk" and md["id"].endswith(cfg["slug"]) and md["title"] == cfg["slug"], md["id"])
    check("M2 비공개·인터넷 끔·GPU·T4", md.get("is_private") is True and md.get("enable_internet") is False and md.get("enable_gpu") is True
          and md.get("machine_shape") == "NvidiaTeslaT4")
    check("M3 docker_image·id_no 없음", "docker_image" not in md and "id_no" not in md)
    extra = mk.B_DATASETS if v == "B" else []
    same = all([x for x in ms.get(k, []) if str(x).strip()] + (extra if k == "dataset_sources" else []) == md.get(k, []) for k in mk.SOURCE_KEYS)
    check("M4 출처 = 원본(+ B는 우리 H11 데이터셋), 빈 slug 0", same and not any(not str(x).strip() for k in mk.SOURCE_KEYS for x in md.get(k, [])),
          str({k: len(md.get(k, [])) for k in mk.SOURCE_KEYS}))
    check("M5 code_file = 노트북 하나", md["code_file"].endswith(".ipynb") and (cfg["out"] / md["code_file"]).is_file())
    import expq  # noqa: E402
    bad = expq.check_sources(md)
    check("G1 지금 expq 가드로는 push가 막힘(남의 출처 > 0; 12-10 00:00 전 안전장치)", len(bad) > 0, f"남의 출처 {len(bad)}개")
    print(f"판정: {'PASS' if ok else 'FAIL'} ({v}, {md['id']}, 셀 {len(ns)} -> {len(nd)})")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
