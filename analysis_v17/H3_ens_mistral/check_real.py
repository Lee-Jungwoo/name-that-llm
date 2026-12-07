"""v17-H3: push 앞 빠른 점검 (H6가 온 뒤). 1코어, 1분 안.

진짜 판 커널(kernel_h3_s/ntl-v17-h3-s.py, h3_config.json)은 CPU smoke를 통과한 틀 판(kernel_h3_s_standin, h3_config_standin.json)과
같은 생성기·같은 H6 셀에서 나오므로, 두 스크립트가 **설정 넷 줄(h3s_cfgs·h3s_mix·b3_x_T·h3s_expect)과 주석만** 다른지 봅니다.
더해서: 메타(id·소스·docker_image 없음·우리 계정/Qwen 공식만, Mistral은 우리 데이터셋 사본), 진짜 H6 어댑터 5개의 학습 파라미터 키 = smoke 가짜 어댑터 키
(커널 H6 판독기의 이름), 업로드 폴더(out/v17/H3/h6ds)의 inode = 원본, Kaggle 파일 목록.
사용: .venv/bin/python -I analysis_v17/H3_ens_mistral/check_real.py   (끝 표시 '### H3 REAL CHECK 끝', 실패 '== H3 REAL CHECK 실패 ==')
"""
import difflib
import hashlib
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
ok = True


def check(name, cond, detail=""):
    global ok
    ok &= bool(cond)
    print(f"{'PASS' if cond else 'FAIL'} {name} {detail}", flush=True)


def md5(p):
    return hashlib.md5(Path(p).read_bytes()).hexdigest()


R, S = HERE / "kernel_h3_s/ntl-v17-h3-s.py", HERE / "kernel_h3_s_standin/ntl-v17-h3-s.py"
print(f"진짜 {R.relative_to(ROOT)} md5 {md5(R)} | 틀 {S.relative_to(ROOT)} md5 {md5(S)}")
a, b = S.read_text(encoding="utf-8").splitlines(), R.read_text(encoding="utf-8").splitlines()
CFG_LINE = re.compile(r"^\s*(h3s_cfgs|h3s_mix|b3_x_T|h3s_expect)=")
diff = [(t, l) for t, l in ((d[0], d[2:]) for d in difflib.ndiff(a, b)) if t in "+-"]
other = [(t, l[:140]) for t, l in diff if not CFG_LINE.match(l) and not l.startswith("#")]
check("1 진짜 스크립트 = smoke 통과 틀 스크립트 + 설정 넷 줄·주석만 다름 (줄 수 같음)", len(a) == len(b) and not other,
      f"다른 줄 {len(diff)}개, 설정·주석 아닌 것 {other[:4]}")
for t, l in diff:
    if CFG_LINE.match(l):
        print(f"  {t} {l[:220]}")
NB_S = HERE / "kernel_h3_standin/ntl-v17-h3.ipynb"
smoke = (HERE / "logs/smoke_h3_standin.log").read_text(encoding="utf-8")
check("0 틀 노트북이 마지막 smoke(logs/smoke_h3_standin.log)가 통과한 바로 그 판", "== SMOKE H3 끝 ==" in smoke and not re.search(r"^FAIL ", smoke, flags=re.M) and md5(NB_S) in smoke
      and md5(HERE / "h3_cell_mi.py") in smoke, f"틀 md5 {md5(NB_S)}")
m_r, m_s = (json.loads((p.parent / "kernel-metadata.json").read_text()) for p in (R, S))
OWN = "blkbeansoymilk/"
check("2 메타: id ntl-v17-h3-s·script·GPU·인터넷 끔·docker_image 없음, 틀과 같은 소스, 데이터셋은 우리 계정(H6 어댑터·Mistral 사본 포함), 모델은 qwen-lm/qwen-3 공식, 커널 소스 없음",
      m_r == m_s and m_r["id"] == OWN + "ntl-v17-h3-s" and m_r["kernel_type"] == "script" and m_r["enable_gpu"] is True and m_r.get("enable_internet") is False
      and "docker_image" not in m_r and all(d.startswith(OWN) for d in m_r["dataset_sources"]) and all(x.startswith("qwen-lm/qwen-3/") for x in m_r["model_sources"])
      and not m_r.get("kernel_sources") and {OWN + "ntl-v16-h6-weights", OWN + "ntl-mistral-7b-v03-base", OWN + "ntl-v15-h11-weights", OWN + "ntl-v15-h9-weights"} <= set(m_r["dataset_sources"]),
      json.dumps({k: m_r.get(k) for k in ("id", "dataset_sources", "model_sources", "kernel_sources")}))
conf = json.loads((HERE / "h3_config.json").read_text())
check("3 h3_config.json: 진짜(standin False), H6 경로 out/v16/H6/ntl_lora_v16h6_oof.npz, 가중 합 1, H6 몫 > 0", conf["standin"] is False
      and conf["h6"].startswith("out/v16/H6/ntl_lora_v16h6_oof.npz") and abs(sum(conf["w"]) - 1) < 1e-9 and conf["w"][1] > 0, f"가중 H9/H6/H11 {conf['w']} 고름 {conf['pick'].get('source')}")
import torch  # noqa: E402
fake = sorted(Path(ROOT / "out/v17/H3").glob("smoke_*/input/datasets/blkbeansoymilk/ntl-v16-h6-weights/ntl_lora_v16h6_fold0_s42.pt"))
keys_file = HERE / "logs/mi_trainable_keys.txt"
if fake:
    kf = sorted(torch.load(fake[0], map_location="cpu", weights_only=True)["state"])
    keys_file.write_text("\n".join(kf) + "\n")
kf = keys_file.read_text().split()
H6 = ROOT / "out/v16/H6"
AD = H6 / "run_main" if (H6 / "run_main/ntl_lora_v16h6_fold0_s42.pt").exists() else H6
res = {}
for k in range(5):
    ck = torch.load(AD / f"ntl_lora_v16h6_fold{k}_s42.pt", map_location="cpu", weights_only=True, mmap=True)
    st = ck["state"]
    res[k] = (sorted(st) == kf, sum(v.numel() for v in st.values()), int(ck["seed"]), int(ck["fold"]))
check("4 진짜 H6 어댑터 5개: 키 = 커널 H6 판독기 학습 파라미터 이름(smoke), 10,878,994개, seed 42, fold k",
      all(r[0] and r[1] == 10878994 and r[2:] == (42, k) for k, r in res.items()), f"{res} | 키 {len(kf)}개 | 자리 {AD.relative_to(ROOT)}")
ds = ROOT / "out/v17/H3/h6ds"
want = {f"ntl_lora_v16h6_fold{k}_s42.pt": AD / f"ntl_lora_v16h6_fold{k}_s42.pt" for k in range(5)}
want["ntl_lora_v16h6_oof.npz"] = H6 / "ntl_lora_v16h6_oof.npz"
same = {n: (ds / n).exists() and ((ds / n).stat().st_ino == p.stat().st_ino or md5(ds / n) == md5(p)) for n, p in want.items()}
check("5 올린 폴더 out/v17/H3/h6ds = 원본(하드 링크 같은 inode, 원본을 받기 도구가 다시 써서 inode가 바뀐 것은 md5 같음) 6개", all(same.values()), str(same))
cmd5 = md5(want["ntl_lora_v16h6_oof.npz"])
check("6 h3_config.json을 만든 H6 OOF md5 = 올린 OOF", conf.get("h6_md5") == cmd5, f"{conf.get('h6_md5')} / {cmd5}")
files = ROOT / "out/v17/H3/h6ds_files.txt"
check("7 Kaggle 데이터셋 파일 목록에 6개(어댑터 5·OOF)", files.exists() and all(n in files.read_text() for n in want))
print("### H3 REAL CHECK 끝" if ok else "== H3 REAL CHECK 실패 ==")
sys.exit(0 if ok else 1)
