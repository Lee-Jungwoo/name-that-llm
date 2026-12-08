"""실험 v18-H4 Colab 이어 하기 CPU smoke: 실행 사본 train_h4v18c_run.py를 작은 무작위 Qwen3로 돌려 코드 경로만 봅니다(숫자는 의미 없음).
CPU에서는 nf4·bf16 경로를 돌릴 수 없습니다(GPU 전용). 그 경로는 PC가 10,802스텝까지 돌렸고, VM 1의 T2·T6과 이어 하기 점검(±0.02)이 봅니다.
(v15-H6c smoke_cpu.py 틀)

- 가짜 저장소 뿌리(H4C_ROOT): oof_v4·oof_v10·대회 데이터·풀 D·대리 행 파일 2개를 심볼릭 링크로. 실행 사본은 그 안에 복사. 실제 out/v18/H4는 건드리지 않음.
- 작은 모델: out/v18/H4/smoke/tiny (PC smoke가 seed 0으로 새로 만든 무작위 Qwen3, 40층·은닉 64, 실제 Qwen3-14B-Base 토크나이저; 남의 가중치 아님) 복사.
- Stage 1: T3는 실제 풀 D 137,473행 전체(묶음 md5·대리 행 겹침 0), 학습은 64행(h5_smoke_limit), 가짜 탐침 값으로 P2(4 x 2) -> 8스텝.
  곡선 점 5 BA는 가짜 0.60, 검증 손실은 가짜 내림값(작은 모델에서 멈춤 규칙이 걸리지 않게).
순서:
  A. 처음 실행, 3스텝에서 끊음(PC 멈춤 흉내) -> 체크포인트 3/8, "== H4v18 FAIL ==" 종료 코드 1
  B. 이어 하기 점검(step 3, 기준 손실 100) -> "== H4v18 RESUME MISMATCH ==" 종료 코드 4, 체크포인트 md5 그대로, H4c_resume_check.json ok False
  C. 이어 하기 점검 기본값(step 10,802) -> "점검 안 함", NTL_STOP_AT 이미 지남 -> 첫 갱신 경계에서 VM 멈춤, 체크포인트 3/8 다시 저장, "== H4v18 VM STOP ==" 종료 코드 3
  D. 이어 하기 점검(step 3, 허용 1000) "맞음", NTL_STOP_AT 5분 뒤(여유 0), fold 필요 분 1000 -> Stage 1 끝(곡선 8점), Stage-1만 로짓, fold 0 앞에서 VM STOP(3)
  E. NTL_STOP_AT 없음 -> Stage 2 fold 0~4 -> oof.npz (2699 x 18), test (3 x 18), fold = oof_v4, "== H4v18 MAIN GPU DONE =="
  배치 순서 해시 줄이 A·D에서 같음. 이어 하기 줄 "체크포인트에서 이어 하기: 3/8"과 "탐침 결과를 씁니다"가 C·D에 있음.
  G. VM 스크립트 문법(py_compile, bash -n), make_h4v18c_run.py가 저장소 사본과 같은 파일을 만듦.
사용: <python> -I smoke_cpu_h4c.py <작업 폴더(새 폴더)>
"""
import hashlib, json, os, py_compile, re, shutil, subprocess, sys, time
from pathlib import Path

import numpy as np

T0 = time.time()
ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
WORK = Path(sys.argv[1]).resolve()
assert not WORK.exists() or not any(WORK.iterdir()), f"{WORK}는 빈 새 폴더여야 합니다."
WORK.mkdir(parents=True, exist_ok=True)
PY = sys.executable
THREADS = os.environ.get("SMOKE_THREADS", "2")
ok = True


def check(name, cond, detail=""):
    global ok
    ok &= bool(cond)
    print(f"{'PASS' if cond else 'FAIL'} {name} {detail}", flush=True)


def md5(p):
    return hashlib.md5(Path(p).read_bytes()).hexdigest()


# G0. 실행 사본 다시 만들기
RUNPY = WORK / "train_h4v18c_run.py"
p = subprocess.run([PY, str(HERE / "make_h4v18c_run.py"), str(HERE / "train_h4v18.py"), str(RUNPY)], capture_output=True, text=True)
print(p.stdout.strip(), p.stderr[-500:], flush=True)
check("G0 make_h4v18c_run.py -> 저장소 train_h4v18c_run.py와 같음", p.returncode == 0 and md5(RUNPY) == md5(HERE / "train_h4v18c_run.py"), md5(RUNPY))

# 0. 가짜 저장소 뿌리
R = WORK / "root"
for rel in ("analysis_v4/oof_v4.npz", "analysis_v10/oof_v10.npz", "data/name-that-llm", "out/v18/H4/h4v18_stage1_pool.parquet",
            "out/v14/H41/proxy/h41_proxy.parquet", "out/v15/R7/proxy/r7_proxy.parquet"):
    (R / rel).parent.mkdir(parents=True, exist_ok=True)
    os.symlink(ROOT / rel, R / rel)
(R / "analysis_v18/H4_14b_data").mkdir(parents=True)
shutil.copy2(RUNPY, R / "analysis_v18/H4_14b_data/train_h4v18c_run.py")
TINY = WORK / "tiny"
shutil.copytree(ROOT / "out/v18/H4/smoke/tiny", TINY)
TOK_MD5 = {"tokenizer.json": "3f99a313c3754208a7f3acfccadc53cd", "tokenizer_config.json": "5a655ca7878bcd7dd398020de8f7df9b"}  # PC 설계 2장
for f, m in TOK_MD5.items():
    check(f"토크나이저 {f} md5 = PC 설계 2장", md5(TINY / f) == m, md5(TINY / f))
c = json.load(open(TINY / "config.json"))
H, nq, nkv, hd, L = c["hidden_size"], c["num_attention_heads"], c["num_key_value_heads"], c["head_dim"], c["num_hidden_layers"]
per = 16 * (H + nq * hd) + 2 * 16 * (H + nkv * hd) + 16 * (nq * hd + H)
n_tr = per * 27 + 8 * 2 * H + H * 8 * 18 + 18
EXPECT = dict(model_type="qwen3", hidden_size=H, num_hidden_layers=L, keep=27, n_linear4bit=0, n_lora=108, n_trainable=n_tr, missing=0, unexpected=144)
print(f"작은 모델 hidden {H}, 층 {L}, 헤드 {nq}(KV {nkv}, head_dim {hd}) -> 기대 학습 파라미터 {n_tr:,}", flush=True)

FAKE_LOSS = {str(j): round(2.0 - 0.1 * j, 2) for j in range(1, 9)}
BASE_CFG = dict(force_lora=True, h5_expect=EXPECT, h5_smoke_limit=64, h5_fake_probe=dict(P1=5.0, P2=6.0, P3=8.0, P4=5.0),
                h5_fake_s_per_step=dict(P1=4.8, P2=4.0, P3=4.5, P4=5.7), h4_fake_val_ba={"5": 0.60}, h5_fake_val_loss=FAKE_LOSS)
OUTD = R / "out/v18/H4"
W0 = OUTD / "run_main"
CK = W0 / "ntl_lora_v18h4_stage1_ckpt.pt"


def run(tag, cfg=None, env=None):
    e = dict(os.environ, H4C_ROOT=str(R), NTL_BASE_MODEL=str(TINY), NTL_CFG=json.dumps(dict(BASE_CFG, **(cfg or {}))), CUDA_VISIBLE_DEVICES="",
             OMP_NUM_THREADS=THREADS, MKL_NUM_THREADS=THREADS, TOKENIZERS_PARALLELISM="false", HF_HUB_OFFLINE="1", PYTHONUNBUFFERED="1")
    for k in ("NTL_STOP_AT", "NTL_WORK", "NTL_OUT", "NTL_INPUT", "H4C_FOLD_MIN_CPU"):
        e.pop(k, None)
    e.update(env or {})
    t = time.time()
    p = subprocess.run([PY, "-W", "ignore", str(R / "analysis_v18/H4_14b_data/train_h4v18c_run.py"), "--stage", "main", "--struct", "L27A-Q14"],
                       capture_output=True, text=True, env=e, cwd=str(R))
    txt = p.stdout + p.stderr
    (WORK / f"{tag}.log").write_text(txt)
    print(f"--- {tag}: 종료 코드 {p.returncode}, {time.time() - t:.0f}초, 로그 {WORK / (tag + '.log')}", flush=True)
    for pat in (r"^\[stage1\] H4c .*", r"^H4c .*", r"^== H4v18 .*", r"^\[stage1\] 체크포인트.*", r"^\[stage1\] 시간 예산.*", r"^탐침 결과를 씁니다.*",
                r"^\[probe\] 고른 설정.*", r"^T3 .*", r"^\[H4v18 곡선\] .*", r"^합친 OOF BA.*", r"^Traceback.*", r"^\w*Error.*"):
        for line in re.findall(pat, txt, re.M):
            print("   ", line[:300], flush=True)
    return p.returncode, txt


def ck_step():
    import torch
    return torch.load(CK, map_location="cpu", weights_only=False)["step"]


# A. 처음 실행, 3스텝에서 끊음
rc, A = run("A_first", dict(h5_smoke_stop_step=3))
check("A 종료 코드 1, FAIL 표시, 체크포인트 3/8", rc == 1 and "== H4v18 FAIL ==" in A and CK.exists() and ck_step() == 3, f"rc {rc}")
hA = re.findall(r"H4c 배치 순서 해시: .* -> (\w+)", A)
check("A 배치 순서 해시 줄, 탐침 P2 (4 x 2)", len(hA) == 1 and "[probe] 고른 설정: P2" in A, hA)
m3 = re.search(r"^T3 .*대리 행 파일 겹침 (\{.*?\}) .* -> True", A, re.M)
check("A T3 137,473행·묶음 md5 True, 대리 행 파일 2개 겹침 0 (None 아님)", m3 is not None and "137,473행 (기대 137,473)" in A
      and m3.group(1) == "{'out/v14/H41/proxy/h41_proxy.parquet': 0, 'out/v15/R7/proxy/r7_proxy.parquet': 0}", m3.group(1) if m3 else None)
check("A 시작 줄에 H4c 표시", "== H4v18 시작 (H4c Colab 실행 사본, NTL_STOP_AT None)" in A)
m_ck = md5(CK)

# B. 이어 하기 점검 어긋남
RCK = dict(step=3, ref_step=3, ref_loss=100.0, ref_ba=0.5, tol=0.02)
rc, B = run("B_mismatch", dict(h4c_resume_check=RCK))
rj = json.loads((W0 / "H4c_resume_check.json").read_text()) if (W0 / "H4c_resume_check.json").exists() else {}
check("B 종료 코드 4, RESUME MISMATCH, 체크포인트 그대로, json ok False", rc == 4 and "== H4v18 RESUME MISMATCH ==" in B and "-> 어긋남" in B
      and md5(CK) == m_ck and rj.get("ok") is False and "체크포인트에서 이어 하기" not in B, f"rc {rc} {rj}")

# C. 점검 기본값(10,802) -> 안 함, VM 끝 지남 -> 바로 멈춤
rc, C = run("C_vmstop", None, env=dict(NTL_STOP_AT=str(int(time.time()) - 1)))
check("C 이어 하기 점검 안 함(스텝 3 != 10802)", "H4c 이어 하기 점검 안 함: 체크포인트 스텝 3 != 10802" in C)
check("C 종료 코드 3, VM STOP, 체크포인트 3/8, 이어 하기·탐침 줄", rc == 3 and "== H4v18 VM STOP ==" in C and "H4c VM 멈춤" in C and ck_step() == 3
      and "체크포인트에서 이어 하기: 3/8" in C and "탐침 결과를 씁니다" in C and "== H4v18 FAIL ==" not in C, f"rc {rc}")

# D. 이어 하기 맞음, Stage 1 끝, fold 0 앞에서 VM STOP
rc, D = run("D_resume_ok", dict(h4c_resume_check=dict(RCK, tol=1000.0), h4c_stop_margin_min=0),
            env=dict(NTL_STOP_AT=str(int(time.time()) + 300), H4C_FOLD_MIN_CPU="1000"))
hD = re.findall(r"H4c 배치 순서 해시: .* -> (\w+)", D)
pts = [json.loads(l) for l in open(W0 / "ntl_lora_v18h4_stage1_val.jsonl")]
check("D 이어 하기 점검 맞음, Stage 1 완료, fold 0 앞 VM STOP(3)", rc == 3 and "-> 맞음" in D and "[stage1] 완료" in D and "fold 0 시작 전" in D
      and "체크포인트에서 이어 하기: 3/8" in D and (W0 / "ntl_lora_v18h4_stage1.pt").exists() and (W0 / "ntl_lora_v18h4_stage1only_fold0.npz").exists(), f"rc {rc}")
check("D 곡선 8점 (스텝 1..8, D가 낸 점 4~8 모두 계속), 배치 순서 해시 A와 같음", sorted({q["step"] for q in pts}) == list(range(1, 9))
      and len(re.findall(r"^\[H4v18 곡선\] .*멈춤 규칙: 계속$", D, re.M)) == 5 and hD == hA, (hA, hD))

# E. 끝까지
rc, E = run("E_done")
oz = np.load(OUTD / "oof.npz") if (OUTD / "oof.npz").exists() else None
v4 = np.load(ROOT / "analysis_v4/oof_v4.npz", allow_pickle=True)
check("E MAIN DONE, oof (2699 x 18), test (3 x 18), fold = oof_v4, fold 5개 시작 줄", rc == 0 and "== H4v18 MAIN GPU DONE ==" in E and oz is not None
      and oz["oof"].shape == (2699, 18) and oz["test"].shape == (3, 18) and (oz["fold"] == v4["fold"]).all()
      and len(re.findall(r"^H4c seed 42 fold \d 시작", E, re.M)) == 5 and "저장된 Stage 1 가중치를 사용합니다" in E, f"rc {rc}")
gj = json.loads((OUTD / "h4v18_gpu_main.json").read_text())
check("E gpu json에 H4c_resume 점검(D, ok True)이 남음", gj["checks"].get("H4c_resume", {}).get("ok") is True, gj["checks"].get("H4c_resume"))

# G. VM 스크립트 문법
CD = HERE / "colab"
bad = []
for f in sorted(CD.glob("*.py")):
    try:
        py_compile.compile(str(f), doraise=True, cfile=str(WORK / (f.name + "c")))
    except py_compile.PyCompileError as e_:
        bad.append((f.name, str(e_)[:200]))
for f in sorted(CD.glob("*.sh")):
    if subprocess.run(["bash", "-n", str(f)]).returncode != 0:
        bad.append((f.name, "bash -n"))
check("G colab/*.py py_compile, colab/*.sh bash -n", not bad, bad)

print(f"### H4c SMOKE {'통과' if ok else '실패'} | {time.time() - T0:.0f}초", flush=True)
sys.exit(0 if ok else 1)
