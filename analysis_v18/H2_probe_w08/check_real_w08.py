"""v18-H2 (가): push 앞 점검 (design.md 가.2). 1코어, 몇 초.

1 탐침 스크립트 = push한 v16-H7 스크립트(git에 커밋된 판과 같은 바이트) + 설정 넷 줄·주석만 다름(줄 수 같음)
2 메타 = v16-H7 메타에서 id·title·code_file만 다름 (docker_image 없음, 데이터셋 우리 계정, 모델 qwen-lm/qwen-3 공식, kernel_sources 없음)
3 h3s_cfgs: *_h9_h14 둘의 mix = H9 0.2 / H11 0.8, 그 밖 여섯은 v16-H7 스크립트 값과 같음(desc 포함), 구성 키·seeds·oof_file·h9·h14 같음
4 설정 값 = select_w08.py(h2_w08_config.json): h3s_mix·b3_x_T·h3s_expect = ii_h9_h14 값
사용: .venv/bin/python -I analysis_v18/H2_probe_w08/check_real_w08.py > analysis_v18/H2_probe_w08/logs/check_real_w08.log  (끝 '### W08 CHECK 끝', 실패 'W08 CHECK 실패')
"""
import ast
import difflib
import hashlib
import json
import re
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
ok = True


def check(name, cond, detail=""):
    global ok
    ok &= bool(cond)
    print(f"{'PASS' if cond else 'FAIL'} {name} {detail}", flush=True)


S = ROOT / "analysis_v16/H7_ens14b/kernel_h7_s/ntl-v16-h7-s.py"
R = HERE / "kernel_w08_s/ntl-v18-h2-w08-s.py"
git_s = subprocess.run(["git", "show", "HEAD:analysis_v16/H7_ens14b/kernel_h7_s/ntl-v16-h7-s.py"], cwd=ROOT, capture_output=True).stdout
check("0 v16-H7 스크립트 = git 커밋 판 (push한 판)", git_s == S.read_bytes(), f"md5 {hashlib.md5(S.read_bytes()).hexdigest()}")
a, b = S.read_text(encoding="utf-8").splitlines(), R.read_text(encoding="utf-8").splitlines()
CFG_LINE = re.compile(r"^\s*(h3s_cfgs|h3s_mix|b3_x_T|h3s_expect)=")
diff = [(t, l) for t, l in ((d[0], d[2:]) for d in difflib.ndiff(a, b)) if t in "+-"]
other = [(t, l[:140]) for t, l in diff if not CFG_LINE.match(l) and not l.startswith("#")]
check("1 탐침 스크립트 = v16-H7 스크립트 + 설정 줄·주석만 다름 (줄 수 같음)", len(a) == len(b) and not other, f"줄 {len(a)} / {len(b)}, 다른 줄 {len(diff)}개, 설정·주석 아닌 것 {other[:4]}")
for t, l in diff:
    print(f"  {t} {l[:200]}")
m_s, m_r = (json.loads((p.parent / "kernel-metadata.json").read_text()) for p in (S, R))
OWN = "blkbeansoymilk/"
same_rest = {k: v for k, v in m_s.items() if k not in ("id", "title", "code_file")} == {k: v for k, v in m_r.items() if k not in ("id", "title", "code_file")}
check("2 메타: v16-H7 메타와 id·title·code_file만 다름, 새 슬러그, script·GPU·인터넷 끔·docker_image 없음, 데이터셋 우리 계정, 모델 qwen-lm/qwen-3 공식, kernel_sources 없음",
      same_rest and m_r["id"] == OWN + "ntl-v18-h2-w08-s" and m_r["code_file"] == R.name and m_r["kernel_type"] == "script" and m_r["enable_gpu"] is True
      and m_r.get("enable_internet") is False and m_r["is_private"] is True and "docker_image" not in m_r and all(d.startswith(OWN) for d in m_r["dataset_sources"])
      and all(x.startswith("qwen-lm/qwen-3/") for x in m_r["model_sources"]) and not m_r.get("kernel_sources"),
      json.dumps({k: m_r.get(k) for k in ("id", "dataset_sources", "model_sources", "kernel_sources")}))


def cfg_vals(lines):
    out = {}
    for l in lines:
        m = CFG_LINE.match(l)
        if m:
            out[m.group(1)] = ast.literal_eval(l.split("=", 1)[1].split("  #")[0].strip().rstrip(","))
    return out


vs, vr = cfg_vals(a), cfg_vals(b)
cs, cr = vs["h3s_cfgs"], vr["h3s_cfgs"]
W = {"4B": 0.0, "H3m": 0.0, "H9": 0.2, "H14": 0.8}
c3 = (set(cs) == set(cr) and all(cr[t]["mix"] == W for t in ("ii_h9_h14", "i_h9_h14"))
      and all(cr[t] == cs[t] for t in cs if not t.endswith("_h9_h14"))
      and all({k: v for k, v in cr[t].items() if k not in ("mix", "T_full", "expect", "desc")} == {k: v for k, v in cs[t].items() if k not in ("mix", "T_full", "expect", "desc")} for t in cs))
check("3 h3s_cfgs: *_h9_h14 mix = H9 0.2 / H11 0.8, 그 밖 여섯 = v16-H7 그대로, 구성 키·seeds·oof_file·h9·h14 같음", c3,
      f"ii_h9_h14 {cr['ii_h9_h14']['mix']} SK {cr['ii_h9_h14']['expect']['sk']} (H7 {cs['ii_h9_h14']['mix']} {cs['ii_h9_h14']['expect']['sk']})")
conf = json.loads((HERE / "h2_w08_config.json").read_text())
n = conf["cfgs"]["ii_h9_h14"]
check("4 설정 값 = select_w08 (h2_w08_config.json): h3s_mix·b3_x_T·h3s_expect = ii_h9_h14, cfgs 두 곳 T·기대값 같음",
      vr["h3s_mix"] == n["mix"] == W and vr["b3_x_T"] == n["T_full"] and vr["h3s_expect"] == n["expect"]
      and all(cr[t]["T_full"] == conf["cfgs"][t]["T_full"] and cr[t]["expect"] == conf["cfgs"][t]["expect"] for t in ("ii_h9_h14", "i_h9_h14")),
      f"mix {vr['h3s_mix']} T {vr['b3_x_T']} 기대 {vr['h3s_expect']}")
print(f"탐침 스크립트 md5 {hashlib.md5(R.read_bytes()).hexdigest()}")
print("### W08 CHECK 끝" if ok else "== W08 CHECK 실패 ==")
raise SystemExit(0 if ok else 1)
