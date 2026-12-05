"""v15-H9 CPU smoke (design.md 5장): 실행 사본 train_h9_run.py를 작은 무작위 Qwen3(18층, hidden 32)로 돌려 코드 경로만 봅니다(숫자는 의미 없음).
틀: analysis_v15/R9b_h3m_seed3/smoke_cpu.py. CPU에는 bf16 몸통·autocast가 없습니다(GPU 경로는 VM의 첫 로그 줄로 봄).
Stage 1 행·Stage 2 학습 행은 h3_smoke_limit 64로 자름 → Stage 1 = 2 epoch x 8 = 16스텝, 곡선 16점(epoch 1 끝 8, epoch 2 중간 12).

A  처음 실행: 탐침 6후보(가짜 값, P3 1.00 / P5 1.03 → 5% 안 동률이면 P5), Stage 1을 스텝 6에서 끊음 → "== H9 STOP ==" 종료 코드 3,
   체크포인트에 배치 해시, "H9 시간 예상" 줄, 앞 VM 합 25h면 "== H9 BUDGET WARN =="
   (A 뒤 작업 폴더를 V·D·E·F로 복사)
B  이어 하기(H9_FORCE_CKPT=1 = GPU가 작아진 경우): 스텝 6부터, 배치 해시 같음, checkpointing 켬, epoch 1 끝 가중치 저장,
   R1 결정 줄이 나와도 학습 계속, epoch 2 중간 줄, 16/16 끝 → Stage 2는 끝 가중치(ep2), fold 0·1 뒤 fold 2 앞에서 멈춤(종료 코드 3)
C  이어 하기: Stage 1은 읽기만, fold 0·1 읽기만, 2~4 학습, OOF 키·모양, T9 fp16 경로(CPU에서 강제), "== H9 TRAIN DONE =="
V  VM 시간: NTL_STOP_AT이 곧이면 첫 갱신 전에 체크포인트 저장 뒤 "== H9 STOP ==" (스텝 그대로 6)
D  체크포인트 배치 해시를 바꾸면 이어 하기에서 멈춤("== H9 FAIL ==")
E  H9_STOP_AFTER_EP1=1 (epoch 1 전): 스텝 8에서 멈추고 Stage 2는 epoch 1 끝 가중치(md5 같음), choice ep1
F  스텝 10에서 끊고(epoch 1 지남) H9_STOP_AFTER_EP1=1로 다시: Stage 1을 돌리지 않고 바로 epoch 1 끝 가중치로 Stage 2
사용: <python> -I smoke_cpu.py <실행 사본 .py> <작업 폴더(새 폴더)> <토크나이저 폴더>
"""
import ast, hashlib, json, math, os, re, shutil, subprocess, sys, time
from contextlib import nullcontext
from pathlib import Path

import numpy as np

T0 = time.time()
ROOT = Path(__file__).resolve().parents[2]
RUNPY, WORK, TOKD = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve(), Path(sys.argv[3]).resolve()
PART2 = len(sys.argv) > 4 and sys.argv[4] == "part2"  # 1부가 시간 제한에 걸린 뒤 C2·V·D·E·F만 (A 뒤 복사본 사용)
DA = WORK / "wA"
if PART2:
    assert all((WORK / f"w{t}" / "ntl_lora_v15h9_stage1_ckpt.pt").exists() for t in "VDEF"), "2부에는 1부 A 뒤 복사본 wV·wD·wE·wF가 필요합니다."
    # 1부가 V·D를 돌다 끊겼을 수 있으므로, 1부가 손대지 않은 wF(A 직후 상태)를 wP로 두고 V·D·E·F를 모두 wP에서 다시 만듦
    if not (WORK / "wP").exists():
        shutil.copytree(WORK / "wF", WORK / "wP")
    for _t in "VDEF":
        shutil.rmtree(WORK / f"w{_t}")
        shutil.copytree(WORK / "wP", WORK / f"w{_t}")
else:
    assert not WORK.exists() or not any(WORK.iterdir()), f"{WORK}는 빈 새 폴더여야 합니다."
WORK.mkdir(parents=True, exist_ok=True)
PY = sys.executable
ok = True


def check(name, cond, detail=""):
    global ok
    ok &= bool(cond)
    print(f"{'PASS' if cond else 'FAIL'} {name} {detail}", flush=True)


# 0. 가짜 저장소 뿌리(H9_ROOT), 작은 모델
R = WORK / "root"
for rel in [] if PART2 else ("analysis_v4/oof_v4.npz", "analysis_v10/oof_v10.npz", "data/open-pool/ntl_open_pool.parquet"):
    (R / rel).parent.mkdir(parents=True, exist_ok=True)
    os.symlink(ROOT / rel, R / rel)
RUN = R / "analysis_v15/H9_8b_2ep_bf16/train_h9_run.py"
RUN.parent.mkdir(parents=True, exist_ok=True)
shutil.copy(RUNPY, RUN)
MODEL = WORK / "tiny_qwen3"
if not PART2:
    shutil.copytree(ROOT / "out/v12/H4/cpu_check/tiny_qwen3", MODEL)
for n, m in {"tokenizer.json": "3f99a313c3754208a7f3acfccadc53cd", "tokenizer_config.json": "5a655ca7878bcd7dd398020de8f7df9b"}.items():
    assert hashlib.md5((TOKD / n).read_bytes()).hexdigest() == m, f"{TOKD / n} md5가 v15-H3 기록과 다릅니다."
    shutil.copy(TOKD / n, MODEL / n)
(MODEL / "chat_template.jinja").unlink(missing_ok=True)

import torch
from torch import nn

tree = ast.parse(RUN.read_text(encoding="utf-8"))
CFG = dict(keep_layers=18, quant_4bit=False, lora_r=16, lora_alpha=32, lora_dropout=0.05, lora_targets=["q_proj", "k_proj", "v_proj", "o_proj"],
           depths=[2, 4, 6, 9, 12, 15, 18])
g = dict(torch=torch, nn=nn, math=math, time=time, os=os, re=re, CFG=CFG, nullcontext=nullcontext)
for node in tree.body:
    if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in {"LoRALinear", "add_lora", "StyleClassifier", "load_trunk"}:
        exec(compile(ast.Module([node], []), "train_h9_run.py", "exec"), g)
trunk, info = g["load_trunk"](str(MODEL), torch.device("cpu"))
trunk.norm = nn.Identity()
g["add_lora"](trunk, tuple(CFG["lora_targets"]))
n_tr = sum(p.numel() for p in g["StyleClassifier"](trunk, CFG["depths"], 18, None).parameters() if p.requires_grad)
del trunk
EXPECT_T2 = dict(model_type="qwen3", hidden_size=32, num_hidden_layers=18, keep=18, n_linear4bit=0, n_lora=72, n_trainable=n_tr, missing=0, unexpected=0)
FAKE = dict(h3_fake_probe={k: 1.0 for k in ("P1", "P2", "P3", "P4", "P5", "P6")},
            h3_fake_s_per_step={"P1": 2.0, "P2": 2.0, "P3": 1.00, "P4": 2.0, "P5": 1.03, "P6": 2.0})


def env_for(d, cfg_extra=None, **env):
    cfg = dict(force_lora=True, h3_smoke_limit=64, h3_expect=EXPECT_T2, **FAKE)
    cfg.update(cfg_extra or {})
    e = dict(os.environ, H9_ROOT=str(R), NTL_INPUT=str(ROOT / "data"), NTL_WORK=str(d), NTL_OUT=str(d), NTL_BASE_MODEL=str(MODEL),
             NTL_CFG=json.dumps(cfg), H9_VM_START=str(time.time()), PYTHONUNBUFFERED="1")
    e.update({k: str(v) for k, v in env.items()})
    return e


def run(tag, d, cfg_extra=None, **env):
    log = WORK / f"{tag}.log"
    t = time.time()
    rc = subprocess.run([PY, "-I", "-W", "ignore", str(RUN), "--stage", "main", "--struct", "L18A"], env=env_for(d, cfg_extra, **env), cwd=str(WORK),
                        stdout=open(log, "w"), stderr=subprocess.STDOUT).returncode
    txt = log.read_text(encoding="utf-8")
    print(f"--- {tag}: 종료 코드 {rc}, {(time.time() - t) / 60:.1f}분, 로그 {log}", flush=True)
    for l in txt.splitlines():
        if re.match(r"(== H9|H9 |T[0-9] |T9|\[probe\] 고른|\[stage1\] (체크포인트|H9|T6|시간 예산|완료)|\[stage1-val\]|stage2-fold\d-s\d+: (fold|저장된)|합친 OOF|Traceback|AssertionError|.*Error:)", l):
            print("   ", l[:250])
    return rc, txt


def md5(p):
    return hashlib.md5(Path(p).read_bytes()).hexdigest()


def val_steps(d):
    p = d / "ntl_lora_v15h9_stage1_val.jsonl"
    return [json.loads(l)["step"] for l in open(p)] if p.exists() else []


if not PART2:  # 2부(part2)는 A 뒤 복사해 둔 wV·wD·wE·wF로 V·D·E·F만
    # A
    DA = WORK / "wA"
    DA.mkdir()
    rc, txtA = run("A_first_stop6", DA, dict(h3_smoke_stop_step=6), H9_GPU_USED_H=25)
    check("A H9 설정 줄 True", re.search(r"^H9 설정 .* -> True", txtA, re.M) is not None)
    check("A T2 Linear4bit 0, LoRA 72", re.search(r"^T2 .*Linear4bit 0 / LoRA 층 72 .*-> True", txtA, re.M) is not None)
    check("A T3 230,950행", "T3 Stage 1 데이터 (full): 230,950행 (기대 230,950)" in txtA)
    check("A 탐침 6후보, 5% 안 동률 P3·P5 → P5(checkpointing 끔)", "후보 ['P1', 'P2', 'P3', 'P4', 'P5', 'P6']" in txtA
          and re.search(r"\[probe\] 고른 설정: P5 .*\['P3', 'P5'\].*checkpointing False", txtA) is not None)
    check("A epoch 1 배치 해시 줄", re.search(r"\[stage1\] H9 epoch 1 배치 순서 해시 \w{12}$", txtA, re.M) is not None)
    check("A 시간 예상 줄 + 앞 VM 25h → BUDGET WARN", re.search(r"^H9 시간 예상 \| cpu \| Stage 1 .*초/스텝 .*남은 Stage 1 .*GPU 합 예상 .*넘음", txtA, re.M) is not None
          and "== H9 BUDGET WARN ==" in txtA)
    ck = torch.load(DA / "ntl_lora_v15h9_stage1_ckpt.pt", map_location="cpu", weights_only=False)
    check("A 스텝 6에서 STOP(종료 코드 3), 체크포인트 스텝 6·배치 해시·n_steps 16", rc == 3 and "== H9 STOP == Stage 1 체크포인트 저장 뒤 멈춤 (6/16스텝)" in txtA
          and ck["step"] == 6 and ck["n_steps"] == 16 and len(ck.get("h9_batch_hash", "")) == 12, (ck["step"], ck["n_steps"], ck.get("h9_batch_hash")))
    check("A 곡선 점 = 스텝 6까지 [1..6]", val_steps(DA) == [1, 2, 3, 4, 5, 6], val_steps(DA))
    for t in ("V", "D", "E", "F"):
        shutil.copytree(DA, WORK / f"w{t}")

    # B
    rc, txtB = run("B_resume_ep2", DA, None, H9_FORCE_CKPT=1, H9_CPU_STOP_FOLD=2)
    check("B 체크포인트에서 이어 하기 6/16, 배치 해시 같음", "[stage1] 체크포인트에서 이어 하기: 6/16" in txtB
          and re.search(r"\[stage1\] H9 epoch 1 배치 순서 해시 (\w+) \(체크포인트 \1\)", txtB) is not None)
    check("B GPU 바뀜 → checkpointing 켬, T6 checkpointing True", "H9 GPU 바뀜" in txtB and re.search(r"\[stage1\] T6 .*gradient checkpointing True", txtB) is not None)
    check("B epoch 1 끝 줄(스텝 8), epoch 1 가중치 저장", re.search(r"^H9 epoch 1 끝 \| 스텝 8/16 .*R1 문턱 0.45407", txtB, re.M) is not None
          and (DA / "ntl_lora_v15h9_stage1_ep1.pt").exists())
    r1 = "== H9 DECISION R1 ==" in txtB
    check("B R1 결정 줄이 나와도 학습 계속(epoch 2 중간 12, 끝 16)", re.search(r"^H9 epoch 2 중간 \| 스텝 12/16", txtB, re.M) is not None
          and "[stage1] 완료: 16스텝" in txtB, f"(R1 줄 {r1}, R2 줄 {'== H9 DECISION R2 ==' in txtB})")
    check("B 곡선 16점 = 1..16", val_steps(DA) == list(range(1, 17)), val_steps(DA))
    check("B T4 16/16 (2 epoch 식)", re.search(r"^T4 Stage 1 스텝 16/16 .*-> True", txtB, re.M) is not None)
    ch = json.loads((DA / "h9_stage1_choice.json").read_text())
    check("B choice ep2, Stage 1 가중치 ≠ epoch 1 가중치", ch["use"] == "ep2" and md5(DA / "ntl_lora_v15h9_stage1.pt") != md5(DA / "ntl_lora_v15h9_stage1_ep1.pt"), ch)
    check("B fold 0·1 뒤 fold 2 앞에서 STOP(종료 코드 3)", rc == 3 and "== H9 STOP == seed 42 fold 2 시작 전" in txtB
          and sorted(p.name for p in DA.glob("ntl_lora_v15h9_fold*_s42.pt")) == ["ntl_lora_v15h9_fold0_s42.pt", "ntl_lora_v15h9_fold1_s42.pt"])
    gj = json.load(open(DA / "h9_gpu.json"))
    check("B warmup = max(1, ⌊16/20⌋) = 1, 2 epoch", gj["run"]["stage1"]["warmup"] == 1 and gj["run"]["stage1"]["epochs"] == 2 and gj["run"]["stage1"]["n_steps"] == 16)
    w0 = md5(DA / "ntl_lora_v15h9_fold0_s42.pt")

    # C
    rc, txtC = run("C_finish", DA, None, H9_CPU_FP16=1)
    check("C Stage 1 읽기만, fold 0·1 읽기만, 2~4 학습, 끝 표시", rc == 0 and "저장된 Stage 1 가중치를 사용합니다" in txtC and "[stage1]" not in txtC
          and "stage2-fold0-s42: 저장된 가중치·조각" in txtC and "stage2-fold1-s42: 저장된 가중치·조각" in txtC
          and "[stage2-fold2-s42] 학습 행" in txtC and "[stage2-fold4-s42] 학습 행" in txtC and "== H9 TRAIN DONE ==" in txtC)
    check("C fold 0 가중치 그대로", md5(DA / "ntl_lora_v15h9_fold0_s42.pt") == w0)
    z = np.load(DA / "ntl_lora_v15h9_oof.npz")
    h3 = np.load(ROOT / "out/v15/H3/oof.npz")
    check("C OOF 키·모양·ids·fold·y·labels = H3m oof.npz", sorted(z.files) == sorted(h3.files) and z["oof"].shape == (2699, 18) and np.isfinite(z["oof"]).all()
          and all((z[k] == h3[k]).all() for k in ("ids", "fold", "y", "test_ids", "labels")))
    f16 = np.load(DA / "h9_fp16_check.npz")
    check("C T9 fp16 경로(CPU 강제): 줄 5개 + 전체 줄, npz", len(re.findall(r"^T9 fold \d: 1순위 일치", txtC, re.M)) == 5 and "T9 fp16 일치 (Kaggle T4" in txtC
          and f16["oof16"].shape == (2699, 18), float(f16["agree"]))

# C2 (2부만): 1부 C가 T9 fold 4에서 시간 제한에 끊김 → 모든 fold를 읽기만 하고 OOF 다시 합치기·T9(CPU는 fold마다 앞 24행)·끝 표시
if PART2:
    rc, txtC2 = run("C2_finish_t9", DA, None, H9_CPU_FP16=1, H9_CPU_FP16_ROWS=24)
    check("C2 Stage 1·fold 0~4 모두 읽기만, 끝 표시", rc == 0 and "저장된 Stage 1 가중치를 사용합니다" in txtC2 and "[stage1]" not in txtC2
          and all(f"stage2-fold{k}-s42: 저장된 가중치·조각" in txtC2 for k in range(5)) and "학습 행" not in txtC2 and "== H9 TRAIN DONE ==" in txtC2)
    z = np.load(DA / "ntl_lora_v15h9_oof.npz")
    h3 = np.load(ROOT / "out/v15/H3/oof.npz")
    check("C2 OOF 키·모양·ids·fold·y·labels = H3m oof.npz", sorted(z.files) == sorted(h3.files) and z["oof"].shape == (2699, 18) and np.isfinite(z["oof"]).all()
          and all((z[k] == h3[k]).all() for k in ("ids", "fold", "y", "test_ids", "labels")))
    f16 = np.load(DA / "h9_fp16_check.npz")
    gj = json.load(open(DA / "h9_gpu.json"))
    check("C2 T9 fp16 경로: fold 줄 5개 + 전체 줄, npz(fold마다 24행), CHECKS T9", len(re.findall(r"^T9 fold \d: 1순위 일치", txtC2, re.M)) == 5
          and "T9 fp16 일치 (Kaggle T4" in txtC2 and f16["oof16"].shape == (2699, 18) and int((~np.isnan(f16["oof16"]).any(1)).sum()) == 120
          and "T9" in gj["checks"], float(f16["agree"]))

# V
DV = WORK / "wV"
rc, txtV = run("V_vm_stop", DV, None, NTL_STOP_AT=time.time() + 20, H9_STOP_MARGIN_MIN=0.1)
ckv = torch.load(DV / "ntl_lora_v15h9_stage1_ckpt.pt", map_location="cpu", weights_only=False)
check("V NTL_STOP_AT → 이어 한 자리(6)에서 체크포인트 저장 뒤 STOP(종료 코드 3)", rc == 3 and "[stage1] 시간 예산 도달, 6/16 스텝에서 중단" in txtV
      and "== H9 STOP == Stage 1 체크포인트 저장 뒤 멈춤 (6/16스텝)" in txtV and ckv["step"] == 6)

# D
DD = WORK / "wD"
ckd = torch.load(DD / "ntl_lora_v15h9_stage1_ckpt.pt", map_location="cpu", weights_only=False)
ckd["h9_batch_hash"] = "000000000000"
torch.save(ckd, DD / "ntl_lora_v15h9_stage1_ckpt.pt")
rc, txtD = run("D_bad_hash", DD)
check("D 배치 해시 다름 → 멈춤", rc != 0 and "이어 하기 배치 순서가 체크포인트와 다릅니다" in txtD and "== H9 FAIL ==" in txtD)

# E
DE = WORK / "wE"
rc, txtE = run("E_stop_after_ep1", DE, None, H9_STOP_AFTER_EP1=1, H9_CPU_STOP_FOLD=1)
che = json.loads((DE / "h9_stage1_choice.json").read_text())
check("E 스텝 8에서 멈춤, Stage 1 가중치 = epoch 1 끝, choice ep1", "[stage1] H9_STOP_AFTER_EP1: 8/16 스텝에서 끝" in txtE and che["use"] == "ep1"
      and md5(DE / "ntl_lora_v15h9_stage1.pt") == md5(DE / "ntl_lora_v15h9_stage1_ep1.pt") and "T4 Stage 1 (H9_STOP_AFTER_EP1): 8/16" in txtE, che)
check("E Stage 2 fold 0 뒤 STOP(종료 코드 3)", rc == 3 and "== H9 STOP == seed 42 fold 1 시작 전" in txtE and (DE / "ntl_lora_v15h9_fold0_s42.pt").exists())

# F
DF = WORK / "wF"
rc1, txtF1 = run("F1_stop10", DF, dict(h3_smoke_stop_step=10))
rc, txtF = run("F2_stop_after_ep1_late", DF, None, H9_STOP_AFTER_EP1=1, H9_CPU_STOP_FOLD=1)
chf = json.loads((DF / "h9_stage1_choice.json").read_text())
check("F1 epoch 1을 지나 10에서 STOP", rc1 == 3 and "H9 epoch 1 끝 | 스텝 8/16" in txtF1 and "(10/16스텝)" in txtF1)
check("F2 Stage 1을 돌리지 않고 epoch 1 가중치로 Stage 2", "H9 이어 하기: Stage 1 가중치 = epoch 1 끝" in txtF and "[stage1]" not in txtF and chf["use"] == "ep1"
      and md5(DF / "ntl_lora_v15h9_stage1.pt") == md5(DF / "ntl_lora_v15h9_stage1_ep1.pt") and rc == 3 and (DF / "ntl_lora_v15h9_fold0_s42.pt").exists())

print(f"### H9 SMOKE {'통과' if ok else '실패'} | {(time.time() - T0) / 60:.1f}분", flush=True)
print("### H9 SMOKE 끝", flush=True)
sys.exit(0 if ok else 1)
