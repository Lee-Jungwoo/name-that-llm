"""v14-H39 복사본 동일성 점검 (design 4.1-3).

받은 원본 ipynb와 우리 복사본 ipynb를 비교한다.
- 마지막 추가 셀을 뺀 모든 셀(코드·마크다운)의 종류와 소스가 같은지, 바뀐 코드 셀 수(목표 0)
- 추가된 셀이 정확히 1개이고 끝에 있는지
- 메타데이터 차이 목록

사용: .venv/bin/python -I analysis_v14/H39_top_rerun/check_copy.py <원본 폴더> <복사본 폴더>
"""
import hashlib
import json
import sys
from pathlib import Path


def src(cell):
    s = cell.get("source", "")
    return "".join(s) if isinstance(s, list) else s


def main():
    a_dir, b_dir = Path(sys.argv[1]), Path(sys.argv[2])
    ma = json.loads((a_dir / "kernel-metadata.json").read_text())
    mb = json.loads((b_dir / "kernel-metadata.json").read_text())
    na = json.loads((a_dir / ma["code_file"]).read_text())
    nb = json.loads((b_dir / mb["code_file"]).read_text())
    ca, cb = na["cells"], nb["cells"]
    print(f"원본 {ma['id']}: 셀 {len(ca)} (코드 {sum(c['cell_type'] == 'code' for c in ca)})")
    print(f"복사본 {mb['id']}: 셀 {len(cb)} (코드 {sum(c['cell_type'] == 'code' for c in cb)})")
    added = len(cb) - len(ca)
    print(f"추가된 셀 수: {added} (목표 1)")
    changed_code, changed_other = [], []
    for i, (x, y) in enumerate(zip(ca, cb)):
        if x["cell_type"] != y["cell_type"] or src(x) != src(y):
            (changed_code if x["cell_type"] == "code" else changed_other).append(i)
    print(f"바뀐 코드 셀 수(추가 셀 제외): {len(changed_code)} {changed_code}")
    print(f"바뀐 그 밖의 셀 수: {len(changed_other)} {changed_other}")
    ha = hashlib.sha256("\x00".join(src(c) for c in ca if c["cell_type"] == "code").encode()).hexdigest()
    hb = hashlib.sha256("\x00".join(src(c) for c in cb[:len(ca)] if c["cell_type"] == "code").encode()).hexdigest()
    print(f"앞 코드 셀 소스 sha256: 원본 {ha[:16]} / 복사본 {hb[:16]} -> {'같음' if ha == hb else '다름'}")
    last = cb[-1] if cb else {}
    print(f"끝 셀: 종류 {last.get('cell_type')}, H39 표시 {'== H39 RERUN DONE ==' in src(last)}")
    print("메타데이터 차이:")
    for k in sorted(set(ma) | set(mb)):
        va, vb = ma.get(k, "<없음>"), mb.get(k, "<없음>")
        if va != vb:
            if isinstance(va, list) and isinstance(vb, list):
                print(f"  {k}: 뺀 것 {[v for v in va if v not in vb]}, 더한 것 {[v for v in vb if v not in va]}")
            else:
                print(f"  {k}: {va!r} -> {vb!r}")
    ok = added == 1 and not changed_code and not changed_other and ha == hb
    print(f"판정: {'바뀐 셀 0 (통과)' if ok else '불통과'}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
