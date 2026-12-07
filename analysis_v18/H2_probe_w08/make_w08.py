"""v18-H2 (가): H11 가중 탐침 커널 만들기 (design.md 가.2).

push한 v16-H7 스크립트 커널(analysis_v16/H7_ens14b/kernel_h7_s/ntl-v16-h7-s.py, 읽기만)에서
설정 넷 줄(h3s_cfgs·h3s_mix·b3_x_T·h3s_expect)과 머리 주석 한 줄만 바꿔 kernel_w08_s/ntl-v18-h2-w08-s.py를 씁니다.
h3s_cfgs에서 바꾸는 것은 ii_h9_h14·i_h9_h14의 mix·T_full·expect·desc뿐 (값은 select_w08.py → h2_w08_config.json).
메타: v16-H7 메타에서 id·title·code_file만 바꿈.

사용: .venv/bin/python -I analysis_v18/H2_probe_w08/make_w08.py > analysis_v18/H2_probe_w08/logs/make_w08.log
"""
import ast
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
SRC = ROOT / "analysis_v16/H7_ens14b/kernel_h7_s/ntl-v16-h7-s.py"
SRC_META = SRC.parent / "kernel-metadata.json"
CONF = json.loads((HERE / "h2_w08_config.json").read_text(encoding="utf-8"))
assert CONF["pick"]["source"] == "r25_probe_fixed" and CONF["w"] == [0.0, 0.0, 0.2, 0.8] and CONF["standin"] is False
OWN = "blkbeansoymilk"
NAME = "ntl-v18-h2-w08-s"

src_bytes = SRC.read_bytes()
lines = src_bytes.decode("utf-8").splitlines(keepends=True)


def one(prefix):
    idx = [i for i, l in enumerate(lines) if l.startswith(prefix)]
    assert len(idx) == 1, (prefix, idx)
    return idx[0]


i_cfgs, i_mix, i_xt, i_exp = one("    h3s_cfgs={"), one("    h3s_mix={"), one("    b3_x_T={"), one("    h3s_expect={")
cfgs = ast.literal_eval(lines[i_cfgs].strip()[len("h3s_cfgs="):].rstrip(","))
W = dict(zip(("4B", "H3m", "H9", "H14"), CONF["w"]))
for tag in ("ii_h9_h14", "i_h9_h14"):
    c, n = cfgs[tag], CONF["cfgs"][tag]
    assert n["mix"] == W, (tag, n["mix"])
    h3 = "H3m 두 시드 fold 10개 평균" if tag.startswith("ii") else "H3m seed 42 fold 5개 평균"
    c.update(mix=n["mix"], T_full=n["T_full"], expect=n["expect"],
             desc=f"4B {W['4B']:.3f} / {h3} {W['H3m']:.3f} / H9 fold 5개 평균 {W['H9']:.3f} / H11(14B) fold 평균 {W['H14']:.3f} + clean3 X (v18-H2 R25 탐침 고정 가중)")
for tag in cfgs:
    if not tag.endswith("_h9_h14"):
        n = CONF["cfgs"][tag]
        assert all(cfgs[tag][k] == n[k] for k in ("mix", "T_full", "expect")), tag
c0 = cfgs["ii_h9_h14"]
out = list(lines)
out[0] = f"# {NAME}: v18-H2 (가) H11 가중 탐침 = ntl-v16-h7-s.py(md5 {hashlib.md5(src_bytes).hexdigest()})의 설정 넷 줄만 바꾼 사본 (H9 0.2 / H11 0.8). 만든 곳: analysis_v18/H2_probe_w08/make_w08.py\n"
out[i_cfgs] = f"    h3s_cfgs={cfgs!r},\n"
out[i_mix] = lines[i_mix].replace(lines[i_mix].split("=", 1)[1].split("  #")[0], f"{c0['mix']!r},")
out[i_xt] = lines[i_xt].replace(lines[i_xt].split("=", 1)[1].split("  #")[0], f"{c0['T_full']!r},")
out[i_exp] = lines[i_exp].replace(lines[i_exp].split("=", 1)[1].split("  #")[0], f"{c0['expect']!r},")
script = "".join(out)
ast.parse(script)
kdir = HERE / "kernel_w08_s"
kdir.mkdir(exist_ok=True)
spath = kdir / f"{NAME}.py"
spath.write_text(script, encoding="utf-8")
meta = json.loads(SRC_META.read_text(encoding="utf-8"))
assert meta["id"] == f"{OWN}/ntl-v16-h7-s" and "docker_image" not in meta
meta.update(id=f"{OWN}/{NAME}", title=NAME, code_file=spath.name)
(kdir / "kernel-metadata.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
changed = [i for i, (a, b) in enumerate(zip(lines, out)) if a != b]
print(f"원본 {SRC.relative_to(ROOT)} md5 {hashlib.md5(src_bytes).hexdigest()} 줄 {len(lines)}")
print(f"저장 {spath.relative_to(ROOT)} md5 {hashlib.md5(spath.read_bytes()).hexdigest()} 줄 {len(out)} | 바뀐 줄 번호(1부터) {[i + 1 for i in changed]}")
for i in changed[1:]:
    if i != i_cfgs:
        print(f"  {i + 1}: {lines[i].rstrip()[:200]}\n   → {out[i].rstrip()[:200]}")
print(f"  ii_h9_h14 = {c0['mix']} T {c0['T_full']} 기대 {c0['expect']} | {c0['desc']}")
print(json.dumps(meta, indent=2, ensure_ascii=False))
print("### MAKE_W08 끝")
