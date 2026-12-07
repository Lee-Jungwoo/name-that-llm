"""v17-H1 커널: push 앞 빠른 점검 (V17H1이 온 뒤, select_k → make_k 다음). 1코어, 1분 안. v18-H2 check_real_ll.py 사본.

진짜 판 커널(kernel_k_s/ntl-v17-h1-k-s.py, k_config.json)은 CPU smoke를 통과한 틀 판(kernel_k_s_standin, k_config_standin.json)과
같은 생성기·같은 V17H1 셀에서 나오므로, 두 스크립트가 **설정 줄(h3s_cfgs·h3s_mix·b3_x_T·h3s_expect, 바꾸기면 h14_run)과 주석만** 다른지 봅니다.
더해서: 메타(id·소스·docker_image 없음·우리 계정/Qwen 공식만), 진짜 V17H1 어댑터 5개 키 = H11 어댑터 키, 올린 폴더 inode = 원본, Kaggle 파일 목록.
사용: out/venv_torch/venv/bin/python -I analysis_v17/H1_14b_ep2/kernel/check_real_k.py   (끝 '### K REAL CHECK 끝', 실패 '== K REAL CHECK 실패 ==')
"""
import difflib
import hashlib
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
ok = True


def check(name, cond, detail=""):
    global ok
    ok &= bool(cond)
    print(f"{'PASS' if cond else 'FAIL'} {name} {detail}", flush=True)


def md5(p):
    return hashlib.md5(Path(p).read_bytes()).hexdigest()


conf = json.loads((HERE / "k_config.json").read_text())
R, S = HERE / "kernel_k_s/ntl-v17-h1-k-s.py", HERE / "kernel_k_s_standin/ntl-v17-h1-k-s.py"
print(f"진짜 {R.relative_to(ROOT)} md5 {md5(R)} | 틀 {S.relative_to(ROOT)} md5 {md5(S)} | mode {conf['mode']}")
a, b = S.read_text(encoding="utf-8").splitlines(), R.read_text(encoding="utf-8").splitlines()
CFG_LINE = re.compile(r"^\s*(h3s_cfgs|h3s_mix|b3_x_T|h3s_expect" + ("|h14_run" if conf["mode"] == "replace" else "") + r")=")
diff = [(t, l) for t, l in ((d[0], d[2:]) for d in difflib.ndiff(a, b)) if t in "+-"]
# 머리말(셀 0은 마크다운이라 스크립트에 없음)과 스크립트 첫 줄의 노트북 md5 주석은 주석으로 셈
other = [(t, l[:140]) for t, l in diff if not CFG_LINE.match(l) and not l.lstrip().startswith("#")]
check("1 진짜 스크립트 = smoke 통과 틀 스크립트 + 설정 줄·주석만 다름 (줄 수 같음)", len(a) == len(b) and not other, f"다른 줄 {len(diff)}개, 설정·주석 아닌 것 {other[:4]}")
for t, l in diff:
    if CFG_LINE.match(l):
        print(f"  {t} {l[:220]}")
NB_S = HERE / "kernel_k_standin/ntl-v17-h1-k.ipynb"
smoke = (HERE / "logs/smoke_k_standin.log").read_text(encoding="utf-8")
check("0 틀 노트북이 마지막 smoke(logs/smoke_k_standin.log)가 통과한 바로 그 판", "== SMOKE K 끝 ==" in smoke and not re.search(r"^FAIL ", smoke, flags=re.M) and md5(NB_S) in smoke
      and md5(HERE / "k_cell_h17.py") in smoke, f"틀 md5 {md5(NB_S)}")
m_r, m_s = (json.loads((p.parent / "kernel-metadata.json").read_text()) for p in (R, S))
OWN = "blkbeansoymilk/"
check("2 메타: id ntl-v17-h1-k-s·script·GPU·인터넷 끔·docker_image 없음, 틀과 같은 소스, 데이터셋은 우리 계정(V17H1·H11·H9 포함), 모델은 qwen-lm/qwen-3 공식, 커널 소스 없음",
      m_r == m_s and m_r["id"] == OWN + "ntl-v17-h1-k-s" and m_r["kernel_type"] == "script" and m_r["enable_gpu"] is True and m_r.get("enable_internet") is False
      and "docker_image" not in m_r and all(d.startswith(OWN) for d in m_r["dataset_sources"]) and all(x.startswith("qwen-lm/qwen-3/") for x in m_r["model_sources"])
      and not m_r.get("kernel_sources") and {OWN + "ntl-v17-h1-weights", OWN + "ntl-v15-h11-weights", OWN + "ntl-v15-h9-weights"} <= set(m_r["dataset_sources"]),
      json.dumps({k: m_r.get(k) for k in ("id", "dataset_sources", "model_sources", "kernel_sources")}))
check("3 k_config.json: 진짜(standin False), V17H1 경로 out/v17/H1/oof.npz, 가중 합 1, 모든 몫 > 0, 단독·nested 실패 기준 통과",
      conf["standin"] is False and conf["v17"].startswith("out/v17/H1/oof.npz") and abs(sum(conf["w"]) - 1) < 1e-9 and all(conf["w"])
      and conf["pick"]["v17_ba"] >= 0.6376 and conf["pick"]["nested_add_minus_v18"] >= 0 and (conf["mode"] == "add" or conf["pick"]["nested_rep_minus_v18"] >= 0),
      f"mode {conf['mode']} 가중 {conf['names']} {conf['w']} 고름 {conf['pick'].get('source')}")
import torch  # noqa: E402
ref = sorted(torch.load(ROOT / "out/v15/H11/run_main/ntl_lora_v15h11_fold0_s42.pt", map_location="cpu", weights_only=True, mmap=True)["state"])
H = ROOT / "out/v17/H1"
res = {}
for k in range(5):
    ck = torch.load(H / f"run_main/ntl_lora_v17h1_fold{k}_s42.pt", map_location="cpu", weights_only=True, mmap=True)
    st = ck["state"]
    res[k] = (sorted(st) == ref, sum(v.numel() for v in st.values()), int(ck["seed"]), int(ck["fold"]))
check("4 진짜 V17H1 어댑터 5개: 키 = H11 어댑터 키(커널 14B 판독기 이름), 14,974,994개, seed 42, fold k", all(r[0] and r[1] == 14974994 and r[2:] == (42, k) for k, r in res.items()), str(res))
ds = H / "v17ds"
want = {f"ntl_lora_v17h1_fold{k}_s42.pt": H / f"run_main/ntl_lora_v17h1_fold{k}_s42.pt" for k in range(5)}
want["ntl_lora_v17h1_oof.npz"] = H / "oof.npz"
same = {n: (ds / n).exists() and ((ds / n).stat().st_ino == p.stat().st_ino or md5(ds / n) == md5(p)) for n, p in want.items()}
check("5 올린 폴더 out/v17/H1/v17ds = 원본(하드 링크 같은 inode 또는 md5 같음) 6개", all(same.values()), str(same))
check("6 k_config.json을 만든 V17H1 OOF md5 = 올린 OOF", conf.get("v17_md5") == md5(want["ntl_lora_v17h1_oof.npz"]))
files = H / "v17ds_files.txt"
check("7 Kaggle 데이터셋 파일 목록에 6개(어댑터 5·OOF)", files.exists() and all(n in files.read_text() for n in want))
print("### K REAL CHECK 끝" if ok else "== K REAL CHECK 실패 ==")
sys.exit(0 if ok else 1)
