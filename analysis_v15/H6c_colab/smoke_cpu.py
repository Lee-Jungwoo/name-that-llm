"""실험 v15-H6c CPU smoke: Colab 실행 사본 train_h6c_run.py를 작은 가짜 Qwen3로 돌려 코드 경로만 봅니다(숫자는 의미 없음, 1코어).
CPU에서는 nf4·bf16 경로를 돌릴 수 없습니다(GPU 전용). 그 경로는 PC가 이미 돌렸고, VM 1의 T2·T6과 이어 하기 점검이 봅니다.

- 가짜 저장소 뿌리(H6C_ROOT): oof_v4·oof_v10·대회 데이터·Open Pool 고정판·v12-H6 표본 rows를 심볼릭 링크로. 실행 사본은 그 안에 복사.
- 작은 모델: out/v12/H4/cpu_check/tiny_qwen3(무작위 Qwen3Model 18층, hidden 32) + 실제 Qwen3-14B-Base 토크나이저(공식 revision 0b0bd373, md5는 PC 설계 2.1절과 비교).
- Stage 1 행 64개(h3_smoke_limit), 가짜 탐침 값으로 P2(4 x 2)를 고름 -> Stage 1 8스텝.
순서:
  A. p0 처음 실행, 3스텝에서 끊음(PC 멈춤 흉내) -> 체크포인트 3/8, "== H6c FAIL ==" 종료 코드 1
  B. 이어 하기 점검 띠 [100, 200] -> 2스텝 뒤 "== H6c RESUME MISMATCH ==" 종료 코드 4, 체크포인트 md5 그대로
  C. NTL_STOP_AT 이미 지남 -> 첫 갱신 경계에서 "H6c VM 멈춤", 체크포인트 3/8 다시 저장, "== H6c VM STOP ==" 종료 코드 3
  D. 띠 [0, 100], NTL_STOP_AT 5분 뒤(멈춤 여유 0), fold 필요 분 1000 -> 이어 하기 점검 "맞음", Stage 1 끝(곡선 8점), Stage-1만 로짓, fold 0 앞에서 VM STOP(3)
  E. NTL_STOP_AT 없음 -> Stage 2 fold 0 -> "== H6c P0 GPU DONE ==", h6_p0_fold0_logits.npz(L_42, S1), h6_p0_L42.npz, p0_decision_h6c.py 판정 줄
  F. main: 풀 전체 T3 230,950행, 탐침(가짜) -> Stage 1 -> fold 0~4 -> oof.npz (2699 x 18), test (3 x 18), "== H6c MAIN GPU DONE =="
  배치 순서 해시 줄이 A·D에서 같음.
사용: <python> -I smoke_cpu.py <실행 사본 .py> <작업 폴더(새 폴더)> <토크나이저 폴더>
"""
import hashlib, json, os, re, shutil, subprocess, sys, time
from pathlib import Path

import numpy as np

T0 = time.time()
ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
RUNPY, WORK, TOKD = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve(), Path(sys.argv[3]).resolve()
assert not WORK.exists() or not any(WORK.iterdir()), f"{WORK}는 빈 새 폴더여야 합니다."
WORK.mkdir(parents=True, exist_ok=True)
PY = sys.executable
ok = True


def check(name, cond, detail=""):
    global ok
    ok &= bool(cond)
    print(f"{'PASS' if cond else 'FAIL'} {name} {detail}", flush=True)


def md5(p):
    return hashlib.md5(Path(p).read_bytes()).hexdigest()


# 0. 가짜 저장소 뿌리
R = WORK / "root"
for rel in ("analysis_v4/oof_v4.npz", "analysis_v10/oof_v10.npz", "data/name-that-llm", "data/open-pool/ntl_open_pool.parquet",
            "out/v12/H6/stage1/ntl_lora_v12h6_8b_stage1_rows.npz"):
    (R / rel).parent.mkdir(parents=True, exist_ok=True)
    os.symlink(ROOT / rel, R / rel)
(R / "analysis_v15/H6c_colab").mkdir(parents=True)
shutil.copy2(RUNPY, R / "analysis_v15/H6c_colab/train_h6c_run.py")
TOK_MD5 = {"tokenizer.json": "3f99a313c3754208a7f3acfccadc53cd", "tokenizer_config.json": "5a655ca7878bcd7dd398020de8f7df9b"}  # PC 설계 2.1절
for f, m in TOK_MD5.items():
    check(f"토크나이저 {f} md5 = PC 설계 2.1절", md5(TOKD / f) == m, md5(TOKD / f))
TINY = WORK / "tiny"
TINY.mkdir()
for f in ("config.json", "model.safetensors"):
    shutil.copy2(ROOT / "out/v12/H4/cpu_check/tiny_qwen3" / f, TINY / f)
for f in TOK_MD5:
    shutil.copy2(TOKD / f, TINY / f)
c = json.load(open(TINY / "config.json"))
hd, H, nq, nkv, L = c["head_dim"], c["hidden_size"], c["num_attention_heads"], c["num_key_value_heads"], c["num_hidden_layers"]
r = 16
per_layer = r * (H + nq * hd) + 2 * r * (H + nkv * hd) + r * (nq * hd + H)
n_tr = per_layer * 18 + 2 * H * 7 + H * 7 * 18 + 18
EXPECT = dict(model_type="qwen3", hidden_size=H, num_hidden_layers=L, keep=18, n_linear4bit=0, n_lora=72, n_trainable=n_tr, missing=0, unexpected=0)
print(f"작은 모델 hidden {H}, 층 {L}, 헤드 {nq}(KV {nkv}) -> 기대 학습 파라미터 {n_tr:,}", flush=True)

BASE_CFG = dict(force_lora=True, h3_expect=EXPECT, h3_smoke_limit=64, h3_fake_probe=dict(P1=5.0, P2=6.0, P3=8.0, P4=5.0),
                h3_fake_s_per_step=dict(P1=4.8, P2=4.0, P3=4.5, P4=5.7))
OUTD = R / "out/v15/H6c"
W0 = OUTD / "run_p0"
CK = W0 / "ntl_lora_v15h6_stage1_ckpt.pt"


def run(tag, stage, cfg=None, env=None):
    e = dict(os.environ, H6C_ROOT=str(R), NTL_BASE_MODEL=str(TINY), NTL_CFG=json.dumps(dict(BASE_CFG, **(cfg or {}))),
             OMP_NUM_THREADS="1", TOKENIZERS_PARALLELISM="false", HF_HUB_OFFLINE="1", PYTHONUNBUFFERED="1")
    e.pop("NTL_STOP_AT", None)
    e.update(env or {})
    t = time.time()
    p = subprocess.run([PY, "-W", "ignore", str(R / "analysis_v15/H6c_colab/train_h6c_run.py"), "--stage", stage],
                       capture_output=True, text=True, env=e)
    txt = p.stdout + p.stderr
    (WORK / f"{tag}.log").write_text(txt)
    print(f"--- {tag}: 종료 코드 {p.returncode}, {time.time() - t:.0f}초, 로그 {WORK / (tag + '.log')}", flush=True)
    for pat in (r"^\[stage1\] H6c .*", r"^H6c 이어 하기 점검.*", r"^== H6c .*", r"^\[stage1\] 체크포인트.*", r"^\[stage1\] 시간 예산.*", r"^H6c seed .*",
                r"^\[probe\] 고른 설정.*", r"^Traceback.*", r"^\w*Error.*"):
        for line in re.findall(pat, txt, re.M):
            print("   ", line[:260], flush=True)
    return p.returncode, txt


def ck_step():
    import torch
    return torch.load(CK, map_location="cpu", weights_only=False)["step"]


# A. 처음 실행, 3스텝에서 끊음
rc, A = run("A_p0_first", "p0", dict(h3_smoke_stop_step=3))
check("A 종료 코드 1, FAIL 표시, 체크포인트 3/8", rc == 1 and "== H6c FAIL ==" in A and CK.exists() and ck_step() == 3, f"rc {rc}")
hA = re.findall(r"H6c 배치 순서 해시: .* -> (\w+)", A)
check("A 배치 순서 해시 줄, 탐침 P2", len(hA) == 1 and "[probe] 고른 설정: P2" in A, hA)
m_ck = md5(CK)

# B. 이어 하기 어긋남
RC = dict(step=3, n=2, lo=100.0, hi=200.0, pc_loss=[2.0, 2.1])
rc, B = run("B_p0_mismatch", "p0", dict(h6c_resume_check=RC))
check("B 종료 코드 4, RESUME MISMATCH, 체크포인트 그대로", rc == 4 and "== H6c RESUME MISMATCH ==" in B and "-> 어긋남" in B and md5(CK) == m_ck, f"rc {rc}")

# C. VM 끝 지남 -> 바로 멈춤
rc, C = run("C_p0_vmstop", "p0", dict(h6c_resume_check=dict(RC, lo=0.0, hi=100.0)), env=dict(NTL_STOP_AT=str(int(time.time()) - 1)))
check("C 종료 코드 3, VM STOP, 체크포인트 3/8", rc == 3 and "== H6c VM STOP ==" in C and "H6c VM 멈춤" in C and ck_step() == 3, f"rc {rc}")

# D. 이어 하기 맞음, Stage 1 끝, fold 0 앞에서 VM STOP
rc, D = run("D_p0_resume_ok", "p0", dict(h6c_resume_check=dict(RC, lo=0.0, hi=100.0), h6c_stop_margin_min=0),
            env=dict(NTL_STOP_AT=str(int(time.time()) + 300), H6C_FOLD_MIN_CPU="1000"))
hD = re.findall(r"H6c 배치 순서 해시: .* -> (\w+)", D)
pts = [json.loads(l) for l in open(W0 / "ntl_lora_v15h6_stage1_val.jsonl")]
check("D 이어 하기 점검 맞음, Stage 1 완료, fold 0 앞 VM STOP(3)", rc == 3 and "-> 맞음" in D and "[stage1] 완료" in D and "fold 0 시작 전" in D
      and (W0 / "ntl_lora_v15h6_stage1.pt").exists() and (W0 / "ntl_lora_v15h6_stage1only_fold0.npz").exists(), f"rc {rc}")
check("D 곡선 8점 (스텝 1..8), 배치 순서 해시 A와 같음", sorted({p["step"] for p in pts}) == list(range(1, 9)) and hD == hA, (hA, hD))

# E. P0 끝
rc, E = run("E_p0_done", "p0", dict(h6c_resume_check=dict(RC, lo=0.0, hi=100.0)))
z = np.load(OUTD / "h6_p0_fold0_logits.npz")
check("E P0 DONE, fold 0 로짓 (540 x 18) L_42·S1, h6_p0_L42.npz", rc == 0 and "== H6c P0 GPU DONE ==" in E and z["L_42"].shape == (540, 18)
      and z["S1"].shape == (540, 18) and (OUTD / "h6_p0_L42.npz").exists(), f"rc {rc}")
p = subprocess.run([PY, "-I", str(HERE / "p0_decision_h6c.py"), "--npz", str(OUTD / "h6_p0_fold0_logits.npz"),
                    "--curve", str(W0 / "ntl_lora_v15h6_stage1_val.jsonl")], capture_output=True, text=True)
print(p.stdout[-900:], p.stderr[-500:], flush=True)
check("E p0_decision_h6c.py 판정 줄", p.returncode == 0 and "P0 판정 입력:" in p.stdout and "### H6c P0 DECISION 끝" in p.stdout)

# F. main
rc, F_ = run("F_main", "main")
oz = np.load(OUTD / "oof.npz") if (OUTD / "oof.npz").exists() else None
v4 = np.load(ROOT / "analysis_v4/oof_v4.npz", allow_pickle=True)
check("F MAIN DONE, T3 230,950행, oof (2699 x 18), test (3 x 18), fold = oof_v4", rc == 0 and "== H6c MAIN GPU DONE ==" in F_ and "230,950행 (기대 230,950)" in F_
      and oz is not None and oz["oof"].shape == (2699, 18) and oz["test"].shape == (3, 18) and (oz["fold"] == v4["fold"]).all(), f"rc {rc}")
check("F 본 학습 시간 점검 28시간·r 1.166 쓰임", '"main_budget_h": 28.0' in F_ and '"h3_speed_ratio": 1.166' in F_)

print(f"### H6c SMOKE {'통과' if ok else '실패'} | {time.time() - T0:.0f}초", flush=True)
sys.exit(0 if ok else 1)
