"""재는 일 v15-R9b CPU smoke (design.md 4.1절): 실행 사본 train_r9b_run.py를 작은 가짜 Qwen3로 돌려 코드 경로만 봅니다(숫자는 의미 없음).
틀: analysis_v15/R3_8b_seed/smoke_cpu.py. CPU에서는 fp16·nf4 경로를 돌릴 수 없습니다(GPU 전용, VM의 REF가 봄).

- 모델: out/v12/H4/cpu_check/tiny_qwen3(무작위 Qwen3Model, 18층, hidden 32)을 작업 폴더로 복사하고 토크나이저만 실제 Qwen3-8B-Base 것으로 바꿈.
- Stage 1 가중치: 실행 사본의 LoRALinear·add_lora·StyleClassifier·load_trunk를 AST로 꺼내 작은 모델에 LoRA를 붙이고, B 행렬을 작은 난수로 채워
  ntl_lora_v15h3_stage1.pt 이름으로 저장(md5 기대값은 R9B_S1_MD5_CPU로 넘김). probe.json은 실제 out/v15/H3/run_main/probe.json(P3 8 x 1).
- Stage 2 학습 행은 h3_smoke_limit(32)로 자름(fold마다 8스텝). REF는 4스텝.
순서:
  D. REF 기본 기대값(PC 로그 54·108스텝) → 그 스텝이 없어 "== R9b REF FAIL ==", 종료 코드 1, seed 2042는 돌지 않음
  A. REF 기대값 = D 로그의 값 → "== R9b REF OK ==", "R9b 시간 예상" 줄, fold 0·1 학습 → fold 2 앞에서 "== R9b STOP ==" 종료 코드 3
  (CPU는 시드 [2042, 3042] 둘만, GPU는 [2042, 3042, 4042])
  B. R9B_REF=0 다시 실행 → seed 2042 fold 0·1은 저장된 것을 읽기만, 2042 fold 2~4와 3042 fold 0~4 학습, 시드마다 합친 OOF(2,699 x 18), 키·ids·fold·y·labels가 H3m oof.npz·oof_v4·oof_v10과 같음, 끝 표시
  C. Stage 1 md5 기대값이 실제 8B Stage 1 값이면 T3b에서 멈춤
  R. 비교 규칙: A 로그에 기대값만 바꿔 같음·가까움·다름
  M. mean_seeds.py: 같은 OOF 셋의 평균 = 그 OOF, 둘이면 멈춤
사용: <python> -I smoke_cpu.py <실행 사본 .py> <작업 폴더(새 폴더)> <토크나이저 폴더>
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


def check(name, cond, detail=""):
    global ok
    ok &= bool(cond)
    print(f"{'PASS' if cond else 'FAIL'} {name} {detail}", flush=True)


# 0. 가짜 저장소 뿌리(R9B_ROOT), 작은 모델, Stage 1
R = WORK / "root"
for rel in ("analysis_v4/oof_v4.npz", "analysis_v10/oof_v10.npz"):
    (R / rel).parent.mkdir(parents=True, exist_ok=True)
    os.symlink(ROOT / rel, R / rel)
RUN = R / "analysis_v15/R9b_h3m_seed3/train_r9b_run.py"
RUN.parent.mkdir(parents=True, exist_ok=True)
shutil.copy(RUNPY, RUN)
MODEL = WORK / "tiny_qwen3"
shutil.copytree(ROOT / "out/v12/H4/cpu_check/tiny_qwen3", MODEL)
for n, m in {"tokenizer.json": "3f99a313c3754208a7f3acfccadc53cd", "tokenizer_config.json": "5a655ca7878bcd7dd398020de8f7df9b"}.items():
    assert hashlib.md5((TOKD / n).read_bytes()).hexdigest() == m, f"{TOKD / n} md5가 v15-H3 기록과 다릅니다."
    shutil.copy(TOKD / n, MODEL / n)
(MODEL / "chat_template.jinja").unlink(missing_ok=True)

import torch
from torch import nn

tree = ast.parse(RUN.read_text(encoding="utf-8"))
CFG = dict(keep_layers=18, quant_4bit=True, lora_r=16, lora_alpha=32, lora_dropout=0.05, lora_targets=["q_proj", "k_proj", "v_proj", "o_proj"],
           depths=[2, 4, 6, 9, 12, 15, 18])
g = dict(torch=torch, nn=nn, math=math, time=time, os=os, re=re, CFG=CFG, nullcontext=nullcontext)
want = {"LoRALinear", "add_lora", "StyleClassifier", "load_trunk", "trainable_state"}
for node in tree.body:
    if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in want:
        exec(compile(ast.Module([node], []), "train_r9b_run.py", "exec"), g)
trunk, info = g["load_trunk"](str(MODEL), torch.device("cpu"))
trunk.norm = nn.Identity()
torch.manual_seed(7)
n_lora = g["add_lora"](trunk, tuple(CFG["lora_targets"]))
model = g["StyleClassifier"](trunk, CFG["depths"], 18, None)
with torch.no_grad():
    for m in model.modules():
        if isinstance(m, g["LoRALinear"]):
            m.B.weight.normal_(0, 0.02)
state = g["trainable_state"](model)
n_tr = sum(p.numel() for p in model.parameters() if p.requires_grad)
D = WORK / "work"
D.mkdir()
S1 = D / "ntl_lora_v15h3_stage1.pt"
torch.save({"state": state, "cfg": {"echo_input": True, "struct": "L18A", "lora_pool_mode": "full"}, "labels": None}, S1)
shutil.copy(ROOT / "out/v15/H3/run_main/probe.json", D / "probe.json")
S1_MD5 = hashlib.md5(S1.read_bytes()).hexdigest()
print(f"작은 Stage 1: LoRA {n_lora}층, 학습 파라미터 {n_tr:,}개, md5 {S1_MD5} | {(time.time() - T0) / 60:.1f}분", flush=True)
EXPECT_T2 = dict(model_type="qwen3", hidden_size=32, num_hidden_layers=18, keep=18, n_linear4bit=0, n_lora=72, n_trainable=n_tr, missing=0, unexpected=0)
BASE_ENV = dict(os.environ, R9B_ROOT=str(R), NTL_INPUT=str(ROOT / "data"), NTL_WORK=str(D), NTL_OUT=str(D), NTL_BASE_MODEL=str(MODEL),
                NTL_CFG=json.dumps({"lora_stage2_seeds": [2042, 3042], "force_lora": True, "h3_smoke_limit": 32, "h3_expect": EXPECT_T2}),
                R9B_S1_MD5_CPU=S1_MD5, R9B_REF_STEPS_CPU="4", R9B_VM_START=str(time.time()), PYTHONUNBUFFERED="1")


def run(tag, **env):
    e = dict(BASE_ENV, **{k: str(v) for k, v in env.items()})
    log = WORK / f"{tag}.log"
    t = time.time()
    rc = subprocess.run([PY, "-I", "-W", "ignore", str(RUN), "--stage", "main", "--struct", "L18A"], env=e, cwd=str(WORK),
                        stdout=open(log, "w"), stderr=subprocess.STDOUT).returncode
    txt = log.read_text(encoding="utf-8")
    print(f"--- {tag}: 종료 코드 {rc}, {(time.time() - t) / 60:.1f}분, 로그 {log}", flush=True)
    for l in txt.splitlines():
        if re.match(r"(== R9b|R9b |T3b|T6 |\[stage2-fold\d-s\d+\] (T6|첫 epoch|R9b REF)|stage2-fold\d-s\d+: (fold|저장된)|합친 OOF|Traceback|AssertionError|.*Error:)", l):
            print("   ", l[:260])
    return rc, txt


# D
rc, txt = run("D_ref_default", R9B_REF=1)
check("D REF 기본 기대값 → FAIL, 종료 코드 1", rc == 1 and "== R9b REF FAIL ==" in txt and "로그 줄을 찾지 못함" in txt)
check("D seed 2042는 돌지 않음", "stage2-fold0-s2042" not in txt and not list(D.glob("*_s2042.pt")))
check("D T3b 통과 (작은 Stage 1 md5, 실제 probe.json md5)", re.search(r"^T3b .* md5 .*고른 설정 P3 \| Stage 2 시드 \[2042, 3042\]", txt, re.M) is not None)
check("D 탐침 설정 8 x 1, checkpointing True", "P3 마이크로 배치 8 x 누적 1, checkpointing True" in txt)
h = re.search(r"\[stage2-fold0-s42\] 첫 epoch 배치 순서 해시: seed 42 (\w+) / 실행 seed 42 (\w+)", txt)
gn = re.search(r"\[stage2-fold0-s42\] T6 .*첫 갱신 LoRA B grad norm ([\d.e+-]+)", txt)
ls = dict(re.findall(r"\[stage2-fold0-s42\] (\d+)/\d+ loss ([\d.]+)", txt))
check("D 해시 두 값 같음(seed 42), grad norm·손실 줄", h is not None and h.group(1) == h.group(2) and gn is not None and {"2", "4"} <= set(ls), (ls,))
EXP = {"hash": h.group(1), "grad": float(gn.group(1)), "loss": {"2": float(ls["2"]), "4": float(ls["4"])}}

# A
rc, txtA = run("A_ref_ok_stop", R9B_REF=1, R9B_REF_EXPECT_CPU=json.dumps(EXP), R9B_CPU_STOP_FOLD=2)
check("A REF 같음(같은 CPU 실행)", "== R9b REF OK ==" in txtA and re.search(r"^R9b REF 비교 .*손실 차이 최대 0\.000", txtA, re.M) is not None)
check("A 시간 예상 줄(두 시드 10개)", re.search(r"^R9b 시간 예상 \| .*초/스텝 .*남은 fold \[\(2042, 0\), .*\(3042, 4\)\]", txtA, re.M) is not None)
check("A REF는 가중치를 저장하지 않음", not list(D.glob("*_s42.pt")) and not list(D.glob("*oof_fold*_s42.npz")))
check("A fold 0·1 학습 뒤 fold 2 앞에서 STOP, 종료 코드 3", rc == 3 and "== R9b STOP == seed 2042 fold 2 시작 전" in txtA
      and sorted(p.name for p in D.glob("*_s2042.pt")) == ["ntl_lora_v15h3_fold0_s2042.pt", "ntl_lora_v15h3_fold1_s2042.pt"])
hA = re.search(r"\[stage2-fold0-s2042\] 첫 epoch 배치 순서 해시: seed 42 (\w+) / 실행 seed 2042 (\w+)", txtA)
check("A seed 2042 해시가 seed 42 해시와 다름", hA is not None and hA.group(1) == EXP["hash"] and hA.group(2) != hA.group(1), hA.groups() if hA else None)
check("A T6 CPU 경로 통과(amp_ok·scaler_ok)", re.search(r"\[stage2-fold0-s2042\] T6 autocast None \| GradScaler False .*-> True", txtA) is not None)
check("A fold 0 학습 행에 fold 0 지문 0개", "[stage2-fold0-s2042] 학습 행 32개 | fold 0 행과 겹치는 행 번호 0개 | fold 0 지문(md5)과 같은 학습 지문 0개 -> True" in txtA)
check("A epoch 1 BA 줄(중간 점검)", "[stage2-fold0-s2042] epoch 1/2 끝: fold 0 BA" in txtA)
w0 = hashlib.md5((D / "ntl_lora_v15h3_fold0_s2042.pt").read_bytes()).hexdigest()

# B
rc, txtB = run("B_resume", R9B_REF=0)
check("B 이어 하기: REF 안 함, fold 0·1 읽기만, 2~4 학습, 끝 표시", rc == 0 and "R9b REF: 이 실행에서는 하지 않음" in txtB
      and "stage2-fold0-s2042: 저장된 가중치·조각" in txtB and "stage2-fold1-s2042: 저장된 가중치·조각" in txtB
      and "[stage2-fold2-s2042] 학습 행" in txtB and "[stage2-fold4-s2042] 학습 행" in txtB and "[stage2-fold0-s2042] 학습 행" not in txtB
      and "[stage2-fold0-s3042] 학습 행" in txtB and "[stage2-fold4-s3042] 학습 행" in txtB
      and txtB.index("R9b seed 2042 합친 OOF BA") < txtB.index("[stage2-fold0-s3042] 학습 행") and "R9b seed 3042 합친 OOF BA" in txtB
      and "== R9b TRAIN DONE ==" in txtB)
check("B fold 0 가중치 그대로", hashlib.md5((D / "ntl_lora_v15h3_fold0_s2042.pt").read_bytes()).hexdigest() == w0)
z = np.load(D / "ntl_lora_v15r9b_s2042_oof.npz")
z3 = np.load(D / "ntl_lora_v15r9b_s3042_oof.npz")
check("B 두 시드 OOF가 서로 다름", not np.allclose(z["oof"], z3["oof"]) and all((z[k] == z3[k]).all() for k in ("ids", "fold", "y")))
h3 = np.load(ROOT / "out/v15/H3/oof.npz")
v4, v10 = np.load(ROOT / "analysis_v4/oof_v4.npz", allow_pickle=True), np.load(ROOT / "analysis_v10/oof_v10.npz", allow_pickle=True)
check("B 합친 OOF 키·모양", sorted(z.files) == sorted(h3.files) and z["oof"].shape == (2699, 18) and z["test"].shape == h3["test"].shape
      and np.isfinite(z["oof"]).all(), (sorted(z.files), z["oof"].shape))
check("B ids·fold·y·test_ids·labels = H3m oof.npz, fold = oof_v4, ids·y = oof_v10",
      all((z[k] == h3[k]).all() for k in ("ids", "fold", "y", "test_ids", "labels")) and (z["fold"] == v4["fold"]).all()
      and (z["ids"] == v10["ids"].astype(str)).all() and (z["y"] == v10["y"]).all())
check("B r9b_gpu.json에 REF 기록과 T3b", (lambda j: j["run"]["r9b_ref"]["state"] == "OK" and j["checks"]["T3b"]["ok"])(json.load(open(D / "r9b_gpu.json"))))

# C
rc, txtC = run("C_bad_s1", R9B_REF=0, R9B_S1_MD5_CPU="9087ff0e8b1426e67f1b6b1ba90b0a82")
check("C 다른 Stage 1 md5 → T3b에서 멈춤", rc != 0 and "R9b T3b 실패" in txtC and "== R9b FAIL ==" in txtC)

# R: 비교 규칙
g2 = dict(re=re, math=math, R9B={"ref_name": "stage2-fold0-s42"})
for node in tree.body:
    if isinstance(node, ast.FunctionDef) and node.name == "r9b_ref_compare":
        exec(compile(ast.Module([node], []), "train_r9b_run.py", "exec"), g2)
cmp = g2["r9b_ref_compare"]
cases = [("같음", EXP, "OK"),
         ("grad +0.5%, 손실 +0.004", dict(EXP, grad=EXP["grad"] * 1.005, loss={k: v + 0.004 for k, v in EXP["loss"].items()}), "OK"),
         ("grad +5%", dict(EXP, grad=EXP["grad"] * 1.05), "NEAR"),
         ("손실 +0.03", dict(EXP, loss={k: v + 0.03 for k, v in EXP["loss"].items()}), "NEAR"),
         ("grad +12%", dict(EXP, grad=EXP["grad"] * 1.12), "FAIL"),
         ("손실 +0.08", dict(EXP, loss={k: v + 0.08 for k, v in EXP["loss"].items()}), "FAIL"),
         ("해시 다름", dict(EXP, hash="000000000000"), "FAIL")]
for nm, e, w in cases:
    st, line = cmp(txtA, e)
    check(f"R 비교 규칙 {nm} → {w}", st == w, f"({st}) {line[:150]}")

# M: mean_seeds.py
mo = WORK / "mean_same.npz"
f2 = str(D / "ntl_lora_v15r9b_s2042_oof.npz")
p = subprocess.run([PY, "-I", str(ROOT / "analysis_v15/R9b_h3m_seed3/mean_seeds.py"), "--files", f"a={f2}", f"b={f2}", f"c={f2}", "--out", str(mo)],
                   capture_output=True, text=True)
print("   ", p.stdout.strip().replace("\n", "\n    "), p.stderr[-500:])
zm = np.load(mo)
check("M 같은 OOF 셋의 평균 = 그 OOF", p.returncode == 0 and "== R9B MEAN DONE ==" in p.stdout and np.allclose(zm["oof"], z["oof"], atol=1e-6)
      and np.allclose(zm["test"], z["test"], atol=1e-6) and all((zm[k] == z[k]).all() for k in ("ids", "fold", "y", "test_ids", "labels")))
p2 = subprocess.run([PY, "-I", str(ROOT / "analysis_v15/R9b_h3m_seed3/mean_seeds.py"), "--files", f"a={f2}", f"b={f2}", "--out", str(WORK / "m2.npz")],
                    capture_output=True, text=True)
check("M 시드 둘이면 멈춤", p2.returncode != 0 and "최소 셋" in p2.stderr)

print(f"### R9b SMOKE {'통과' if ok else '실패'} | {(time.time() - T0) / 60:.1f}분", flush=True)
print("### R9b SMOKE 끝", flush=True)
sys.exit(0 if ok else 1)
