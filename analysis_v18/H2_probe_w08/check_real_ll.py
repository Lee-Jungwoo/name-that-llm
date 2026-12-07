"""v18-H2: push 앞 빠른 점검 (H5가 온 뒤). 1코어, 1분 안.

진짜 판 커널(kernel_ll_s/ntl-v18-h2-ll-s.py, ll_config.json)은 CPU smoke를 통과한 틀 판(kernel_ll_s_standin, ll_config_standin.json)과
같은 생성기·같은 H5 셀에서 나오므로, 두 스크립트가 **설정 넷 줄(h3s_cfgs·h3s_mix·b3_x_T·h3s_expect)과 주석만** 다른지 봅니다.
더해서: 메타(id·소스·docker_image 없음·우리 계정/Qwen 공식만, Llama은 우리 데이터셋 사본), 진짜 H5 어댑터 5개의 학습 파라미터 키 = smoke 가짜 어댑터 키
(커널 H5 판독기의 이름), 업로드 폴더(out/v18/H2/h5ds)의 inode = 원본, Kaggle 파일 목록.
사용: .venv/bin/python -I analysis_v18/H2_probe_w08/check_real_ll.py   (끝 표시 '### LL REAL CHECK 끝', 실패 '== LL REAL CHECK 실패 ==')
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


R, S = HERE / "kernel_ll_s/ntl-v18-h2-ll-s.py", HERE / "kernel_ll_s_standin/ntl-v18-h2-ll-s.py"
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
NB_S = HERE / "kernel_ll_standin/ntl-v18-h2-ll.ipynb"
smoke = (HERE / "logs/smoke_ll_standin.log").read_text(encoding="utf-8")
check("0 틀 노트북이 마지막 smoke(logs/smoke_ll_standin.log)가 통과한 바로 그 판", "== SMOKE LL 끝 ==" in smoke and not re.search(r"^FAIL ", smoke, flags=re.M) and md5(NB_S) in smoke
      and md5(HERE / "h2_cell_ll.py") in smoke, f"틀 md5 {md5(NB_S)}")
m_r, m_s = (json.loads((p.parent / "kernel-metadata.json").read_text()) for p in (R, S))
OWN = "blkbeansoymilk/"
check("2 메타: id ntl-v18-h2-ll-s·script·GPU·인터넷 끔·docker_image 없음, 틀과 같은 소스, 데이터셋은 우리 계정(H5 어댑터·Llama 사본 포함), 모델은 qwen-lm/qwen-3 공식, 커널 소스 없음",
      m_r == m_s and m_r["id"] == OWN + "ntl-v18-h2-ll-s" and m_r["kernel_type"] == "script" and m_r["enable_gpu"] is True and m_r.get("enable_internet") is False
      and "docker_image" not in m_r and all(d.startswith(OWN) for d in m_r["dataset_sources"]) and all(x.startswith("qwen-lm/qwen-3/") for x in m_r["model_sources"])
      and not m_r.get("kernel_sources") and {OWN + "ntl-v16-h5-weights", OWN + "ntl-llama31-8b-base", OWN + "ntl-v15-h11-weights", OWN + "ntl-v15-h9-weights"} <= set(m_r["dataset_sources"]),
      json.dumps({k: m_r.get(k) for k in ("id", "dataset_sources", "model_sources", "kernel_sources")}))
conf = json.loads((HERE / "ll_config.json").read_text())
check("3 ll_config.json: 진짜(standin False), H5 경로 out/v16/H5/oof.npz, 가중 합 1, H5 몫 > 0, 실패 기준 통과", conf["standin"] is False
      and conf["h5"].startswith("out/v16/H5/oof.npz") and conf["pick"].get("r23_fail") is False and abs(sum(conf["w"]) - 1) < 1e-9 and conf["w"][1] > 0, f"가중 H9/H5/H11 {conf['w']} 고름 {conf['pick'].get('source')}")
import torch  # noqa: E402
fake = sorted(Path(ROOT / "out/v18/H2").glob("smoke_*/input/datasets/blkbeansoymilk/ntl-v16-h5-weights/ntl_lora_v16h5_fold0_s42.pt"))
keys_file = HERE / "logs/ll_trainable_keys.txt"
if fake:
    kf = sorted(torch.load(fake[0], map_location="cpu", weights_only=True)["state"])
    keys_file.write_text("\n".join(kf) + "\n")
kf = keys_file.read_text().split()
H5 = ROOT / "out/v16/H5"
AD = H5 / "run_main" if (H5 / "run_main/ntl_lora_v16h5_fold0_s42.pt").exists() else H5
res = {}
for k in range(5):
    ck = torch.load(AD / f"ntl_lora_v16h5_fold{k}_s42.pt", map_location="cpu", weights_only=True, mmap=True)
    st = ck["state"]
    res[k] = (sorted(st) == kf, sum(v.numel() for v in st.values()), int(ck["seed"]), int(ck["fold"]))
check("4 진짜 H5 어댑터 5개: 키 = 커널 H5 판독기 학습 파라미터 이름(smoke), 10,878,994개, seed 42, fold k",
      all(r[0] and r[1] == 10878994 and r[2:] == (42, k) for k, r in res.items()), f"{res} | 키 {len(kf)}개 | 자리 {AD.relative_to(ROOT)}")
ds = ROOT / "out/v18/H2/h5ds"
want = {f"ntl_lora_v16h5_fold{k}_s42.pt": AD / f"ntl_lora_v16h5_fold{k}_s42.pt" for k in range(5)}
want["ntl_lora_v16h5_oof.npz"] = H5 / "oof.npz"   # PC train_h5.py 산출 이름 → 데이터셋에서는 ntl_lora_v16h5_oof.npz
same = {n: (ds / n).exists() and ((ds / n).stat().st_ino == p.stat().st_ino or md5(ds / n) == md5(p)) for n, p in want.items()}
check("5 올린 폴더 out/v18/H2/h5ds = 원본(하드 링크 같은 inode, 원본을 받기 도구가 다시 써서 inode가 바뀐 것은 md5 같음) 6개", all(same.values()), str(same))
cmd5 = md5(want["ntl_lora_v16h5_oof.npz"])
check("6 ll_config.json을 만든 H5 OOF md5 = 올린 OOF", conf.get("h5_md5") == cmd5, f"{conf.get('h5_md5')} / {cmd5}")
files = ROOT / "out/v18/H2/h5ds_files.txt"
check("7 Kaggle 데이터셋 파일 목록에 6개(어댑터 5·OOF)", files.exists() and all(n in files.read_text() for n in want))
print("### LL REAL CHECK 끝" if ok else "== LL REAL CHECK 실패 ==")
sys.exit(0 if ok else 1)
