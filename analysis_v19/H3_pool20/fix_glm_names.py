"""커널 점검 셀(_SLUGS 목록)의 GLM 장착 이름을 철회된 jamesliebel mirror 이름에서 실제로 붙이는 jinghengwu 이름으로 바꿉니다.
V22 본 코드는 GLM 조각을 파일 이름 glob(glm53_iq3xxs-seg*.gguf)으로 찾으므로 장착 이름과 상관없음. 바꾸는 곳은 '_SLUGS'가 든 점검 셀의 목록 문자열만.
사용: python fix_glm_names.py <kernel_dir> [...]
"""
import json, sys, pathlib
MAP = {'"glm53-iq3xxs-segs-a-mirror"': '"ntl-glm53-iq3xxs-segs-a"',
       '"glm53-iq3xxs-segs-b-mirror"': '"ntl-glm53-iq3xxs-segs-b"',
       '"glm53-flash-iq3xxs-segs-mirror"': '"ntl-flash-iq3xxs-segs"'}
for d in sys.argv[1:]:
    d = pathlib.Path(d)
    meta = json.loads((d / "kernel-metadata.json").read_text())
    for s in ("jinghengwu/ntl-glm53-iq3xxs-segs-a", "jinghengwu/ntl-glm53-iq3xxs-segs-b", "jinghengwu/ntl-flash-iq3xxs-segs"):
        assert s in meta["dataset_sources"], (d, s)
    nbp = d / meta["code_file"]
    nb = json.loads(nbp.read_text())
    changed = []
    for i, c in enumerate(nb["cells"]):
        src = "".join(c["source"])
        if "_SLUGS" not in src:
            continue
        new = src
        for k, v in MAP.items():
            # 목록 줄에서만: '_m={' 정렬용 사전(키 뒤에 ':')은 건드리지 않음
            new = new.replace(k + ",", v + ",").replace(k + "]", v + "]").replace(k + "\n", v + "\n")
        if new != src:
            c["source"] = new.splitlines(keepends=True)
            changed.append(i)
    nbp.write_text(json.dumps(nb, ensure_ascii=False, indent=1) + "\n")
    left = [i for i, c in enumerate(nb["cells"]) if "_SLUGS" in "".join(c["source"]) and any(
        (k + x) in "".join(c["source"]) for k in MAP for x in (",", "]", "\n"))]
    print(d, "바꾼 셀", changed, "남은 mirror 목록 셀", left)
    assert changed and not left
