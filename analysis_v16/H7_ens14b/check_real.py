"""v16-H7: push 앞 빠른 점검 (H11이 온 뒤 1시간 안 push, S1 msg_e924b28f49f9). 1코어, 1분 안.

진짜 판 커널(kernel_h7_s/ntl-v16-h7-s.py, h7_config.json)은 CPU smoke를 통과한 틀 판(kernel_h7_s_standin, h7_config_standin.json)과
같은 생성기·같은 14B 셀에서 나오므로, 두 스크립트가 **설정 넷 줄(h3s_cfgs·h3s_mix·b3_x_T·h3s_expect)과 머리 주석만** 다른지 봅니다.
더해서: 메타(id·소스·docker_image 없음·우리 계정/Qwen 공식만), 진짜 H11 어댑터 5개의 학습 파라미터 키 = smoke 가짜 어댑터 키(커널 14B 판독기의 이름),
업로드 폴더(out/v16/H7/h11ds)의 md5 = 원본, 토크나이저 두 파일 md5.
사용: .venv/bin/python -I analysis_v16/H7_ens14b/check_real.py   (끝 표시 '### H7 REAL CHECK 끝', 실패 'H7 REAL CHECK 실패')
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


R, S = HERE / "kernel_h7_s/ntl-v16-h7-s.py", HERE / "kernel_h7_s_standin/ntl-v16-h7-s.py"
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
NB_S = HERE / "kernel_h7_standin/ntl-v16-h7.ipynb"
smoke = (HERE / "logs/smoke_h7_standin.log").read_text(encoding="utf-8")
check("0 틀 노트북이 마지막 smoke(logs/smoke_h7_standin.log)가 통과한 바로 그 판", "== SMOKE H7 끝 ==" in smoke and "FAIL " not in smoke and md5(NB_S) in smoke
      and md5(HERE / "h7_cell_h14.py") in smoke, f"틀 md5 {md5(NB_S)}")
m_r, m_s = (json.loads((p.parent / "kernel-metadata.json").read_text()) for p in (R, S))
OWN = "blkbeansoymilk/"
check("2 메타: id ntl-v16-h7-s·script·GPU·인터넷 끔·docker_image 없음, 틀과 같은 소스, 데이터셋은 우리 계정, 모델은 qwen-lm/qwen-3 공식, 커널 소스 없음",
      m_r == m_s and m_r["id"] == OWN + "ntl-v16-h7-s" and m_r["kernel_type"] == "script" and m_r["enable_gpu"] is True and m_r.get("enable_internet") is False
      and "docker_image" not in m_r and all(d.startswith(OWN) for d in m_r["dataset_sources"]) and all(x.startswith("qwen-lm/qwen-3/") for x in m_r["model_sources"])
      and not m_r.get("kernel_sources") and OWN + "ntl-v15-h11-weights" in m_r["dataset_sources"], json.dumps({k: m_r.get(k) for k in ("id", "dataset_sources", "model_sources", "kernel_sources")}))
conf = json.loads((HERE / "h7_config.json").read_text())
check("3 h7_config.json: 진짜(standin False), H11 경로 out/v15/H11/oof.npz, 가중 합 1", conf["standin"] is False and conf["h11"].startswith("out/v15/H11/oof.npz")
      and abs(sum(conf["w"]) - 1) < 1e-9, f"가중 {conf['w']} 고름 {conf.get('pick')}")
# 어댑터 키 = 커널 14B 판독기 이름 (smoke 가짜 어댑터가 커널의 named_parameters로 만든 키)
sys.path.insert(0, str(ROOT))
import torch  # noqa: E402
fake = sorted(Path(ROOT / "out/v16/H7").glob("smoke_*/input/datasets/blkbeansoymilk/ntl-v15-h11-weights/ntl_lora_v15h11_fold0_s42.pt"))
keys_file = HERE / "logs/h14_trainable_keys.txt"
if fake:
    kf = sorted(torch.load(fake[0], map_location="cpu", weights_only=True)["state"])
    keys_file.write_text("\n".join(kf) + "\n")
kf = keys_file.read_text().split()
src = ROOT / "out/v15/H11/run_main"
res = {}
for k in range(5):
    ck = torch.load(src / f"ntl_lora_v15h11_fold{k}_s42.pt", map_location="cpu", weights_only=True, mmap=True)
    st = ck["state"]
    res[k] = (sorted(st) == kf, sum(v.numel() for v in st.values()), int(ck["seed"]), int(ck["fold"]))
check("4 진짜 H11 어댑터 5개: 키 = 커널 14B 판독기 학습 파라미터 이름(smoke), 14,974,994개, seed 42, fold k",
      all(r[0] and r[1] == 14974994 and r[2:] == (42, k) for k, r in res.items()), f"{res} | 키 {len(kf)}개")
ds = ROOT / "out/v16/H7/h11ds"
want = {f"ntl_lora_v15h11_fold{k}_s42.pt": src / f"ntl_lora_v15h11_fold{k}_s42.pt" for k in range(5)}
want["ntl_lora_v15h11_oof.npz"] = ROOT / "out/v15/H11/oof.npz"
same = {n: (ds / n).exists() and (ds / n).stat().st_ino == p.stat().st_ino for n, p in want.items()}
tok = {f: md5(ds / f) if (ds / f).exists() else None for f in ("ntl_v15h11_tokenizer.json", "ntl_v15h11_tokenizer_config.json")}
check("5 올린 폴더 out/v16/H7/h11ds = 원본(하드 링크 같은 inode) 6개 + H11 토크나이저 두 파일 md5",
      all(same.values()) and tok == {"ntl_v15h11_tokenizer.json": "3f99a313c3754208a7f3acfccadc53cd", "ntl_v15h11_tokenizer_config.json": "5a655ca7878bcd7dd398020de8f7df9b"},
      f"{same} {tok}")
files = (ROOT / "out/v16/H7/h11ds_files.txt")
check("6 Kaggle 데이터셋 파일 목록에 8개(어댑터 5·OOF·토크나이저 2)", files.exists() and all(n in files.read_text() for n in list(want) + list(tok)))
print("### H7 REAL CHECK 끝" if ok else "== H7 REAL CHECK 실패 ==")
sys.exit(0 if ok else 1)
