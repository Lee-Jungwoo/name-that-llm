"""v16-H1 CPU smoke (design.md 4장): train_h1.py를 작은 무작위 Qwen3(30층, hidden 32)로 돌려 코드 경로만 봅니다(숫자는 의미 없음).
GPU·bitsandbytes가 없어 nf4는 fp32 nn.Linear, fp16은 CPU autocast fp16 + GradScaler("cpu"). 데이터 병렬은 torchrun + gloo 2프로세스.
Stage 1·Stage 2 학습 행은 h3_smoke_limit 64로 자름 → Stage 1 8갱신(곡선 8점), Stage 2 fold마다 16갱신.

A  한 프로세스, fp32, dropout 0, 끝까지                           → 기준
B  2프로세스, 같은 설정                                          → S4: Stage 1·OOF가 A와 같음, 탐침 Q3·Q4 동률 → Q4
C  2프로세스, 스텝 3에서 끊음(STOP 경로)                          → 상태 stop, 체크포인트(배치 해시·rank 수)
C2 C 출력을 새 폴더로 복사(다음 커널 판), 멈춤 시각 0.5h 뒤       → Stage 1 이어 끝, Stage 2 fold 0 앞에서 stop (S5)
C3 C2 출력을 새 폴더로 복사, 멈춤 없음                           → 끝, Stage 1·OOF가 B와 같음 (S5)
D  C 출력 복사 + 체크포인트 해시 바꿈                             → 이어 하기 멈춤(FAIL)
E  2프로세스, fp16(cpu autocast) + GradScaler, dropout 기본, NaN 주입(스텝 2), 기울기 inf 주입(스텝 4), 스텝 6에서 끊음 → S2·S3·S7(F1·F2 줄)
E2 E 이어 하기(fp16) → 끝
F  2프로세스, 가짜 검증 손실 두 점 연속 오름 → CURVE STOP 점 4 (S6)
G  한 프로세스, 점 2 NaN → CURVE STOP 점 2;  H 한 프로세스, 50% > 25% → CURVE STOP 점 4
I  한 프로세스, fp16 점검 가짜 최대 |h| 40,000 → FP16 STOP (S7)
사용: <python> -I smoke_cpu.py <train_h1.py> <작업 폴더(새 폴더)> <토크나이저 폴더>
"""
import ast, hashlib, json, math, os, re, shutil, subprocess, sys, time
from contextlib import nullcontext
from pathlib import Path

import numpy as np

T0 = time.time()
ROOT = Path(__file__).resolve().parents[2]
RUNPY, WORK, TOKD = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve(), Path(sys.argv[3]).resolve()
assert not WORK.exists() or not any(WORK.iterdir()), f"{WORK}는 빈 새 폴더여야 합니다."
WORK.mkdir(parents=True, exist_ok=True)
PY = sys.executable
ok = True
TAG = "v16h1"


def check(name, cond, detail=""):
    global ok
    ok &= bool(cond)
    print(f"{'PASS' if cond else 'FAIL'} {name} {detail}", flush=True)


# 0. 가짜 저장소 뿌리(H1_ROOT), 30층 작은 Qwen3
R = WORK / "root"
for rel in ("analysis_v4/oof_v4.npz", "analysis_v10/oof_v10.npz", "data/open-pool/ntl_open_pool.parquet"):
    (R / rel).parent.mkdir(parents=True, exist_ok=True)
    os.symlink(ROOT / rel, R / rel)
RUN = R / "train_h1.py"
shutil.copy(RUNPY, RUN)
MODEL = WORK / "tiny30"
import torch
from torch import nn
from transformers import AutoConfig, Qwen3Model

cfg = AutoConfig.from_pretrained(ROOT / "out/v12/H4/cpu_check/tiny_qwen3")
cfg.num_hidden_layers = 30
cfg.layer_types = ["full_attention"] * 30
torch.manual_seed(0)
Qwen3Model(cfg).save_pretrained(MODEL)
for n, m in {"tokenizer.json": "3f99a313c3754208a7f3acfccadc53cd", "tokenizer_config.json": "5a655ca7878bcd7dd398020de8f7df9b"}.items():
    assert hashlib.md5((TOKD / n).read_bytes()).hexdigest() == m, f"{TOKD / n} md5가 v15-H3 기록과 다릅니다."
    shutil.copy(TOKD / n, MODEL / n)

tree = ast.parse(RUN.read_text(encoding="utf-8"))
CFG = dict(keep_layers=27, quant_4bit=False, lora_r=16, lora_alpha=32, lora_dropout=0.05, lora_targets=["q_proj", "k_proj", "v_proj", "o_proj"],
           depths=[3, 6, 9, 13, 18, 22, 27], head_dropout=0.1)
g = dict(torch=torch, nn=nn, math=math, time=time, os=os, re=re, CFG=CFG, nullcontext=nullcontext)
for node in tree.body:
    if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in {"LoRALinear", "add_lora", "StyleClassifier", "load_trunk"}:
        exec(compile(ast.Module([node], []), "train_h1.py", "exec"), g)
trunk, info = g["load_trunk"](str(MODEL), torch.device("cpu"))
trunk.norm = nn.Identity()
n_lora = g["add_lora"](trunk, tuple(CFG["lora_targets"]))
n_tr = sum(p.numel() for p in g["StyleClassifier"](trunk, CFG["depths"], 18, None).parameters() if p.requires_grad)
h_, kv_, hd_ = cfg.hidden_size, cfg.num_key_value_heads * cfg.head_dim, cfg.num_attention_heads * cfg.head_dim
per_layer = 16 * (h_ + hd_) + 16 * (h_ + kv_) * 2 + 16 * (hd_ + h_)
formula = per_layer * 27 + 2 * h_ * 7 + h_ * 7 * 18 + 18
check("S1 구조: LoRA 108, 학습 파라미터 = 식", n_lora == 108 and n_tr == formula, (n_lora, n_tr, formula))
check("S1 몸통 남긴 층 27, 남는 키 3층 x 11", info["keep"] == 27 and len(info["unexpected"]) == 33 and not info["missing"],
      (info["keep"], len(info["unexpected"]), len(info["missing"])))
del trunk
EXPECT_T2 = dict(model_type="qwen3", hidden_size=32, num_hidden_layers=30, keep=27, n_linear4bit=0, n_lora=108, n_trainable=n_tr, missing=0, unexpected=33)
FAKE = dict(h3_fake_probe={k: 1.0 for k in ("Q1", "Q2", "Q3", "Q4", "Q5")},
            h3_fake_s_per_step={"Q1": 2.0, "Q2": 2.0, "Q3": 1.00, "Q4": 1.03, "Q5": 2.0})
EXACT = dict(lora_dropout=0.0, head_dropout=0.0, h1_fp16_check=False)  # 결과 비교용 (dropout 없음, fp32)


def env_for(d, cfg_extra=None, **env):
    c = dict(force_lora=True, h3_smoke_limit=64, h3_expect=EXPECT_T2, **FAKE)
    c.update(cfg_extra or {})
    e = dict(os.environ, H1_ROOT=str(R), NTL_INPUT=str(ROOT / "data"), NTL_WORK=str(d / "run"), NTL_OUT=str(d / "out"), NTL_BASE_MODEL=str(MODEL),
             NTL_CFG=json.dumps(c), PYTHONUNBUFFERED="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", TOKENIZERS_PARALLELISM="false")
    e.pop("NTL_STOP_AT", None)
    e.update({k: str(v) for k, v in env.items()})
    return e


def run(tag, d, world, cfg_extra=None, **env):
    log = WORK / f"{tag}.log"
    t = time.time()
    if world == 1:
        cmd = [PY, "-I", "-W", "ignore", str(RUN), "--stage", "main", "--struct", "L27A"]
    else:
        cmd = [PY, "-W", "ignore", "-m", "torch.distributed.run", "--standalone", f"--nproc_per_node={world}", str(RUN), "--stage", "main", "--struct", "L27A"]
    rc = subprocess.run(cmd, env=env_for(d, cfg_extra, **env), cwd=str(WORK), stdout=open(log, "w"), stderr=subprocess.STDOUT).returncode
    txt = log.read_text(encoding="utf-8")
    r1 = d / "run" / "rank1.log"
    print(f"--- {tag}: rank {world}개, 종료 코드 {rc}, {(time.time() - t) / 60:.1f}분, 로그 {log}" + (f" (rank 1: {r1})" if world > 1 else ""), flush=True)
    for l in txt.splitlines():
        if re.match(r"(== H1|H1 |T[0-9] |\[probe\] 고른|\[stage1\] (체크포인트|H1|T6|커널|완료|비정상|GradScaler 넘침)|\[stage1-val\] H1|stage2-fold\d-s\d+: (fold|저장된)|합친 OOF|Traceback|AssertionError|.*Error:)", l):
            print("   ", l[:260])
    st = json.loads((d / "out" / "h1_status.json").read_text()) if (d / "out" / "h1_status.json").exists() else None
    return rc, txt, st


def state(d, name):
    return torch.load(d / "run" / name, map_location="cpu", weights_only=False)


def maxdiff(sa, sb):
    return max(float((sa[k].float() - sb[k].float()).abs().max()) for k in sa)


def newdir(t, src=None):
    d = WORK / t
    if src is not None:
        shutil.copytree(src, d)  # 다음 커널 판: 앞 판 출력(run·out) 전체를 이어 받음
        (d / "out" / "h1_status.json").unlink(missing_ok=True)
    else:
        d.mkdir()
    return d


S1F, CKF = f"ntl_lora_{TAG}_stage1.pt", f"ntl_lora_{TAG}_stage1_ckpt.pt"
SKIP_AD = os.environ.get("H1_SMOKE_FROM") == "E"

if not SKIP_AD:
    # A
    dA = newdir("A")
    rc, tA, sA = run("A_single_fp32", dA, 1, EXACT)
    check("A 끝(상태 done, 종료 코드 0)", rc == 0 and sA and sA["status"] == "done" and "== H1 TRAIN DONE ==" in tA, sA)
    check("A T2 Linear4bit 0 / LoRA 108", re.search(r"^T2 .*Linear4bit 0 / LoRA 층 108 .*-> True", tA, re.M) is not None)
    check("A T3 230,950행 (행 md5 58d29eed…)", "230,950행 (기대 230,950)" in tA and "행 md5 58d29eeda2a767fca6fe003c90a3df50" in tA)
    check("A 배치 해시 줄", re.search(r"\[stage1\] H1 epoch 1 배치 순서 해시 \w{12} \(기대 8b9c46e8121a", tA) is not None)
    check("A 탐침 Q1~Q5, 5% 안 동률 Q3·Q4 → Q4 (누적 4, checkpointing 끔)",
          "후보 ['Q1', 'Q2', 'Q3', 'Q4', 'Q5']" in tA and re.search(r"\[probe\] 고른 설정: Q4 .*\['Q3', 'Q4'\].*마이크로 배치 2 x 누적 4, checkpointing False", tA) is not None)
    check("A 곡선 발산 규칙 8점 통과", len(re.findall(r"H1 발산 규칙 점 \d/8: 통과", tA)) == 8)
    zA = np.load(dA / "out" / "oof.npz")
    check("S8 oof.npz 키·모양", sorted(zA.files) == sorted(["oof", "test", "y", "fold", "ids", "test_ids", "labels"]) and zA["oof"].shape == (2699, 18)
          and zA["test"].shape[1] == 18, (sorted(zA.files), zA["oof"].shape))

    # B
    dB = newdir("B")
    rc, tB, sB = run("B_ddp2_fp32", dB, 2, EXACT)
    check("B 끝(2프로세스)", rc == 0 and sB and sB["status"] == "done" and sB["world"] == 2, sB)
    check("B rank별 초기값 같음, 마이크로 1 x 누적 4", "H1 rank별 학습 파라미터 합" in tB and "-> 같음 True" in tB
          and re.search(r"\[probe\] 고른 설정: Q4 .*마이크로 배치 1 x 누적 4", tB) is not None)
    check("B rank 1 로그 따로", (dB / "run" / "rank1.log").exists() and "rank 1/2" in (dB / "run" / "rank1.log").read_text())
    dA1, dB1 = maxdiff(state(dA, S1F)["state"], state(dB, S1F)["state"]), None
    zB = np.load(dB / "out" / "oof.npz")
    dB1 = float(np.abs(zA["oof"] - zB["oof"]).max())
    check("S4 데이터 병렬 = 한 프로세스 (Stage 1 가중치 최대 차이 < 1e-5)", dA1 < 1e-5, f"{dA1:.2e}")
    check("S4 OOF 로짓 최대 차이 < 1e-3", dB1 < 1e-3, f"{dB1:.2e}")

    # C, C2, C3
    dC = newdir("C")
    rc, tC, sC = run("C_ddp2_stop3", dC, 2, dict(EXACT, h3_smoke_stop_step=3))
    ck = torch.load(dC / "run" / CKF, map_location="cpu", weights_only=False)
    check("C 스텝 3에서 stop, 체크포인트(스텝 3, 해시, rank 2, 전역 8)", rc == 0 and sC and sC["status"] == "stop" and "== H1 STOP == Stage 1 체크포인트 저장 뒤 멈춤 (3/8스텝)" in tC
          and ck["step"] == 3 and len(ck["h1_batch_hash"]) == 12 and ck["world"] == 2 and ck["global_batch"] == 8, (sC, ck["step"], ck.get("h1_batch_hash")))
    dC2 = newdir("C2", dC)
    rc, tC2, sC2 = run("C2_resume_stop_s2", dC2, 2, EXACT, NTL_STOP_AT=time.time() + 0.5 * 3600)
    check("C2 이어 하기 3/8, 해시 같음", "[stage1] 체크포인트에서 이어 하기: 3/8" in tC2 and re.search(r"배치 순서 해시 (\w+) .*\(체크포인트 \1\)", tC2) is not None)
    check("C2 Stage 1 끝 → Stage 2 fold 0 앞에서 stop (남은 < 0.6h)", rc == 0 and sC2 and sC2["status"] == "stop" and sC2.get("phase") == "stage2"
          and sC2.get("next_fold") == 0 and (dC2 / "run" / S1F).exists(), sC2)
    dS = maxdiff(state(dB, S1F)["state"], state(dC2, S1F)["state"])
    check("S5 끊고 이은 Stage 1 = 끊지 않은 Stage 1 (최대 차이 < 1e-6)", dS < 1e-6, f"{dS:.2e}")
    dC3 = newdir("C3", dC2)
    rc, tC3, sC3 = run("C3_resume_s2", dC3, 2, EXACT)
    check("C3 Stage 1 읽기만 → Stage 2 끝", rc == 0 and sC3 and sC3["status"] == "done" and "저장된 Stage 1 가중치를 사용합니다(앞 판 출력)" in tC3, sC3)
    zC3 = np.load(dC3 / "out" / "oof.npz")
    dO = float(np.abs(zC3["oof"] - zB["oof"]).max())
    check("S5 이어 한 OOF = 끊지 않은 OOF (최대 차이 < 1e-5)", dO < 1e-5, f"{dO:.2e}")

    # D
    dD = newdir("D", dC)
    ckd = torch.load(dD / "run" / CKF, map_location="cpu", weights_only=False)
    ckd["h1_batch_hash"] = "000000000000"
    torch.save(ckd, dD / "run" / CKF)
    rc, tD, sD = run("D_bad_hash", dD, 2, EXACT)
    check("D 해시가 다르면 이어 하기 멈춤", rc != 0 and "H1: 이어 하기 배치 순서가 체크포인트와 다릅니다" in tD and "== H1 FAIL ==" in tD, rc)

else:
    print("A~D 건너뜀 (H1_SMOKE_FROM=E: 같은 코드로 앞 실행에서 통과, logs/smoke_cpu_try2.log)", flush=True)

# E, E2 (fp16 경로)
dE = newdir("E")
FP = dict(h1_cpu_amp=True, h1_smoke_nan_steps=[2], h1_smoke_inf_grad_steps=[4], stage1_skip_max=0.5)  # 8스텝 smoke라 1% 규칙은 1개로도 걸림 → 0.5
rc, tE, sE = run("E_ddp2_fp16", dE, 2, dict(FP, h3_smoke_stop_step=6))
check("S7 F1·F2 줄 (fp16 점검 통과)", re.search(r"^H1 F1 fp16 넘침 점검: 64행.* -> True", tE, re.M) is not None and "H1 F2 fp16 대 bf16 풀링 상대 차이" in tE)
check("S2 T6 autocast float16, GradScaler True", re.search(r"\[stage1\] T6 autocast torch.float16 \| GradScaler True .*-> True", tE) is not None)
check("S3 NaN 손실 전역 배치 3을 모든 rank가 버림", "[stage1] 비정상 손실: 전역 배치 3을 모든 rank가 버림 (누적 1)" in tE)
check("S3 기울기 inf → GradScaler가 갱신 5 건너뜀, 스케일 반으로", re.search(r"GradScaler 넘침: 갱신 5 건너뜀, 스케일 (\d+) -> (\d+)", tE) is not None
      and (lambda m: int(m.group(1)) == 2 * int(m.group(2)))(re.search(r"GradScaler 넘침: 갱신 5 건너뜀, 스케일 (\d+) -> (\d+)", tE)))
n_sk = len(re.findall(r"GradScaler 넘침: 갱신 \d+ 건너뜀", tE))
cke = torch.load(dE / "run" / CKF, map_location="cpu", weights_only=False)
SC_E = cke["scaler"].get("scale")
check("S2 체크포인트에 GradScaler 상태(스케일 < 65536)·넘침 건너뜀 수 = 로그 줄 수·NaN 버림 1", rc == 0 and sE and sE["status"] == "stop" and SC_E is not None and SC_E < 65536
      and cke["h1_scaler_skips"] == n_sk >= 1 and cke["skipped"] == 1, (cke["scaler"], cke.get("h1_scaler_skips"), n_sk, cke.get("skipped")))
dE2 = newdir("E2", dE)
rc, tE2, sE2 = run("E2_resume_fp16", dE2, 2, dict(FP, h1_smoke_nan_steps=None, h1_smoke_inf_grad_steps=None))
check("E2 fp16 이어 하기(스케일 32768) → 끝", rc == 0 and sE2 and sE2["status"] == "done" and f"GradScaler 스케일 {SC_E}" in tE2
      and "H1 F1" not in tE2, sE2)

# F, G, H (발산)
dF = newdir("F")
rc, tF, sF = run("F_ddp2_rise2", dF, 2, dict(EXACT, h1_fake_val_losses={"1": 2.0, "2": 1.9, "3": 2.0, "4": 2.1}))
check("S6 두 점 연속 오름 → CURVE STOP 점 4 (2프로세스, 체크포인트 저장)", rc == 0 and sF and sF["status"] == "diverge" and sF.get("point") == 4
      and "== H1 CURVE STOP == 발산 점 4: 검증 손실 두 점 연속 오름" in tF and (dF / "run" / CKF).exists(), sF)
dG = newdir("G")
rc, tG, sG = run("G_nan", dG, 1, dict(EXACT, h1_fake_val_losses={"2": "nan"}))
check("S6 검증 손실 NaN → CURVE STOP 점 2", rc == 0 and sG and sG["status"] == "diverge" and sG.get("point") == 2, sG)
dH = newdir("H")
rc, tH, sH = run("H_50gt25", dH, 1, dict(EXACT, h1_fake_val_losses={"1": 2.0, "2": 1.5, "3": 1.4, "4": 1.6}))
check("S6 50% > 25% → CURVE STOP 점 4", rc == 0 and sH and sH["status"] == "diverge" and sH.get("point") == 4 and "50% 점 검증 손실 1.6000 > 25% 점 1.5000" in tH, sH)

# I (fp16 멈춤)
dI = newdir("I")
rc, tI, sI = run("I_fp16_stop", dI, 1, dict(h1_cpu_amp=True, h1_fake_hmax=40000.0))
check("S7 최대 |h| 40,000 → FP16 STOP, 학습 안 함", rc == 0 and sI and sI["status"] == "fp16" and "== H1 FP16 STOP ==" in tI
      and not (dI / "run" / CKF).exists() and "[probe]" not in tI, sI)

print(f"### H1 SMOKE {'통과' if ok else '실패'} ({(time.time() - T0) / 60:.1f}분)", flush=True)
sys.exit(0 if ok else 1)
