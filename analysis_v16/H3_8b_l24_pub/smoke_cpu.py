"""실험 v16-H3 CPU smoke (design.md 5장): 실행 사본 train_v16h3_run.py를 작은 무작위 Qwen3(36층, hidden 32)로 돌려 바뀐 코드 경로만 봅니다(숫자는 의미 없음).
틀: analysis_v15/H9_8b_2ep_bf16/smoke_cpu.py. CPU에는 bf16 몸통·autocast가 없습니다(GPU 경로는 VM의 첫 로그 줄로 봄).
작은 모델은 v12-H4 tiny_qwen3(18층) config를 36층으로 늘려 seed 0 무작위 초기화로 새로 만듭니다(학습된 가중치 아님).
Stage 1 행·Stage 2 학습 행은 h3_smoke_limit 160 → Stage 1 = 20스텝(warmup 10% = 2), 곡선 8점(스텝 3·5·8·10·13·15·18·20).

A   처음 실행: 설정 줄 True, T2(LoRA 96, 깊이 8개), 탐침 P3·P5만(가짜 값, 5% 안 동률 → P5), lr 줄(갱신 1 = 1e-4 x 1/2, 머리 x5),
    스텝 9에서 끊음 → "== V16H3 STOP ==" 종료 코드 3, 체크포인트 배치 해시. 곡선 점 1~3(가짜 손실 2.0·1.9·1.8). A 뒤 작업 폴더를 D1·D2·D3으로 복사
B   이어 하기: 배치 해시 같음, 점 4에서 한 번 오름(1.85, H3m 모양)·뒤로 내림 → 멈추지 않음, 20/20, T4, choice end, warmup 2,
    Stage 2 fold 0~4, OOF 키·모양 = H3m oof.npz, T9 경로(CPU 강제, fold마다 앞 24행), "== V16H3 TRAIN DONE =="
D1  점 4·5 두 점 연속 오름(1.85 → 1.9) → 점 5에서 "== V16H3 DIVERGE STOP ==" 종료 코드 6
D2  점 4 손실 1.95 > 점 2 1.9 (50% > 25%, 한 번만 오름) → 점 4에서 멈춤
D3  점 4 손실 NaN → 점 4에서 멈춤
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
TAG = "v16h3"


def check(name, cond, detail=""):
    global ok
    ok &= bool(cond)
    print(f"{'PASS' if cond else 'FAIL'} {name} {detail}", flush=True)


# 0. 가짜 저장소 뿌리(H9_ROOT), 작은 36층 모델
R = WORK / "root"
for rel in ("analysis_v4/oof_v4.npz", "analysis_v10/oof_v10.npz", "data/open-pool/ntl_open_pool.parquet"):
    (R / rel).parent.mkdir(parents=True, exist_ok=True)
    os.symlink(ROOT / rel, R / rel)
RUN = R / "analysis_v16/H3_8b_l24_pub/train_v16h3_run.py"
RUN.parent.mkdir(parents=True, exist_ok=True)
shutil.copy(RUNPY, RUN)

import torch
from torch import nn
from transformers import AutoConfig, AutoModel

MODEL = WORK / "tiny_qwen3_36"
cfg36 = AutoConfig.from_pretrained(ROOT / "out/v12/H4/cpu_check/tiny_qwen3")
cfg36.num_hidden_layers = 36
cfg36.layer_types = ["full_attention"] * 36
torch.manual_seed(0)
AutoModel.from_config(cfg36).save_pretrained(MODEL)
for n, m in {"tokenizer.json": "3f99a313c3754208a7f3acfccadc53cd", "tokenizer_config.json": "5a655ca7878bcd7dd398020de8f7df9b"}.items():
    assert hashlib.md5((TOKD / n).read_bytes()).hexdigest() == m, f"{TOKD / n} md5가 v15-H3 기록과 다릅니다."
    shutil.copy(TOKD / n, MODEL / n)

tree = ast.parse(RUN.read_text(encoding="utf-8"))
CFG = dict(keep_layers=24, quant_4bit=False, lora_r=16, lora_alpha=32, lora_dropout=0.05, lora_targets=["q_proj", "k_proj", "v_proj", "o_proj"],
           depths=[2, 4, 6, 8, 12, 16, 20, 24])
g = dict(torch=torch, nn=nn, math=math, time=time, os=os, re=re, CFG=CFG, nullcontext=nullcontext)
for node in tree.body:
    if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in {"LoRALinear", "add_lora", "StyleClassifier", "load_trunk"}:
        exec(compile(ast.Module([node], []), "train_v16h3_run.py", "exec"), g)
trunk, info = g["load_trunk"](str(MODEL), torch.device("cpu"))
trunk.norm = nn.Identity()
n_lora = g["add_lora"](trunk, tuple(CFG["lora_targets"]))
n_tr = sum(p.numel() for p in g["StyleClassifier"](trunk, CFG["depths"], 18, None).parameters() if p.requires_grad)
print(f"작은 모델: 남긴 층 {len(trunk.layers)} / LoRA {n_lora} / 학습 파라미터 {n_tr:,} / 남는 키 {len(info['unexpected'])}", flush=True)
del trunk
EXPECT_T2 = dict(model_type="qwen3", hidden_size=32, num_hidden_layers=36, keep=24, n_linear4bit=0, n_lora=96, n_trainable=n_tr, missing=0,
                 unexpected=len(info["unexpected"]))
FAKE = dict(h3_fake_probe={"P3": 1.0, "P5": 1.0}, h3_fake_s_per_step={"P3": 1.00, "P5": 1.03})
DESC = {"1": 2.0, "2": 1.9, "3": 1.8}


def env_for(d, cfg_extra=None, **env):
    cfg = dict(force_lora=True, h3_smoke_limit=160, h3_expect=EXPECT_T2, **FAKE)
    cfg.update(cfg_extra or {})
    e = dict(os.environ, H9_ROOT=str(R), NTL_INPUT=str(ROOT / "data"), NTL_WORK=str(d), NTL_OUT=str(d), NTL_BASE_MODEL=str(MODEL),
             NTL_CFG=json.dumps(cfg), H9_VM_START=str(time.time()), PYTHONUNBUFFERED="1")
    e.update({k: str(v) for k, v in env.items()})
    return e


def run(tag, d, cfg_extra=None, **env):
    log = WORK / f"{tag}.log"
    t = time.time()
    rc = subprocess.run([PY, "-I", "-W", "ignore", str(RUN), "--stage", "main", "--struct", "L24A"], env=env_for(d, cfg_extra, **env), cwd=str(WORK),
                        stdout=open(log, "w"), stderr=subprocess.STDOUT).returncode
    txt = log.read_text(encoding="utf-8")
    print(f"--- {tag}: 종료 코드 {rc}, {(time.time() - t) / 60:.1f}분, 로그 {log}", flush=True)
    for l in txt.splitlines():
        if re.match(r"(== V16H3|V16H3 |H9 |T[0-9] |T9|LoRA 층|\[probe\] (고른|Stage 1 데이터)|\[stage1\] (체크포인트|H9|T6|시간 예산|완료|V16H3)|\[stage1-val\]|"
                    r"stage2-fold\d-s\d+: (fold|저장된)|합친 OOF|Traceback|AssertionError|.*Error:)", l):
            print("   ", l[:260])
    return rc, txt


def val_steps(d):
    p = d / f"ntl_lora_{TAG}_stage1_val.jsonl"
    return [json.loads(l)["step"] for l in open(p)] if p.exists() else []


# A
DA = WORK / "wA"
DA.mkdir()
rc, txtA = run("A_first_stop9", DA, dict(h3_smoke_stop_step=9, v16h3_smoke_fake_val_loss=DESC))
check("A V16H3 설정 줄 True (24층·깊이 8개·lr 1e-4·warmup 0.1·1 epoch·8점·P3/P5·예산 8h)",
      re.search(r"^V16H3 설정 .*'keep': 24.*'depths': \[2, 4, 6, 8, 12, 16, 20, 24\].*-> True", txtA, re.M) is not None)
check("A T2 Linear4bit 0, LoRA 96, 학습 파라미터 = 작은 모델 식", re.search(rf"^T2 .*Linear4bit 0 / LoRA 층 96 / 학습 파라미터 {n_tr:,} .*-> True", txtA, re.M) is not None)
check("A LoRA 층 96개, 깊이 8개", re.search(r"^LoRA 층 96개 .*깊이 \[2, 4, 6, 8, 12, 16, 20, 24\]", txtA, re.M) is not None)
check("A T3 230,950행", "T3 Stage 1 데이터 (full): 230,950행 (기대 230,950)" in txtA)
check("A 탐침 후보 P3·P5만, 5% 안 동률 → P5", "후보 ['P3', 'P5']" in txtA and re.search(r"\[probe\] 고른 설정: P5 .*\['P5', 'P3'\]|\[probe\] 고른 설정: P5 .*\['P3', 'P5'\]", txtA) is not None)
check("A epoch 1 배치 해시 줄", re.search(r"\[stage1\] H9 epoch 1 배치 순서 해시 \w{12}$", txtA, re.M) is not None)
lr1 = re.search(r"\[stage1\] V16H3 lr 갱신 1/20: 몸통 ([\d.e+-]+) / 머리 ([\d.e+-]+) \(lr 0.0001, warmup 2스텝 = 10.0%\)", txtA)
lr2 = re.search(r"\[stage1\] V16H3 lr 갱신 2/20: 몸통 ([\d.e+-]+) ", txtA)
exp2 = 1e-4 * 1.0 * 0.5 * (1 + math.cos(math.pi * 1 / 20))
check("A lr 일정: 갱신 1 = 1e-4 x (1/2) = 5e-5, 머리 x5, 갱신 2 = 1e-4 x cos 일정 (warmup 2 = 10%)",
      lr1 is not None and abs(float(lr1.group(1)) - 5e-5) < 1e-9 and abs(float(lr1.group(2)) - 2.5e-4) < 1e-9 and lr2 is not None and abs(float(lr2.group(1)) - exp2) < 1e-8,
      (lr1.groups() if lr1 else None, lr2.group(1) if lr2 else None, f"{exp2:.4e}"))
ck = torch.load(DA / f"ntl_lora_{TAG}_stage1_ckpt.pt", map_location="cpu", weights_only=False)
check("A 스텝 9에서 STOP(종료 코드 3), 체크포인트 스텝 9·배치 해시·n_steps 20", rc == 3 and "== V16H3 STOP == Stage 1 체크포인트 저장 뒤 멈춤 (9/20스텝)" in txtA
      and ck["step"] == 9 and ck["n_steps"] == 20 and len(ck.get("h9_batch_hash", "")) == 12, (ck["step"], ck["n_steps"], ck.get("h9_batch_hash")))
check("A 곡선 점 = 스텝 3·5·8, 점마다 '계속'", val_steps(DA) == [3, 5, 8] and len(re.findall(r"^V16H3 곡선 점 \d/8 .*-> 계속", txtA, re.M)) == 3, val_steps(DA))
for t in ("D1", "D2", "D3"):
    shutil.copytree(DA, WORK / f"w{t}")

# B (H3m 모양: 점 4에서 한 번 오른 뒤 내림 → 멈추지 않음)
FB = dict(DESC, **{"4": 1.85, "5": 1.7, "6": 1.6, "7": 1.5, "8": 1.4})
rc, txtB = run("B_resume_finish", DA, dict(v16h3_smoke_fake_val_loss=FB), H9_CPU_FP16=1, H9_CPU_FP16_ROWS=24)
check("B 체크포인트에서 이어 하기 9/20, 배치 해시 같음", "[stage1] 체크포인트에서 이어 하기: 9/20" in txtB
      and re.search(r"\[stage1\] H9 epoch 1 배치 순서 해시 (\w+) \(체크포인트 \1\)", txtB) is not None)
check("B 곡선 점 4(한 번 오름)·5~8 모두 '계속', 곡선 8점 = 3,5,8,10,13,15,18,20",
      len(re.findall(r"^V16H3 곡선 점 \d/8 .*-> 계속", txtB, re.M)) == 5 and "DIVERGE" not in txtB and val_steps(DA) == [3, 5, 8, 10, 13, 15, 18, 20], val_steps(DA))
check("B H3m 참고 값 줄(점 4 = 1.3625 / 0.4741)", "참고 H3m 같은 지점 손실 1.3625 BA 0.4741" in txtB)
check("B T4 Stage 1 20/20", re.search(r"^T4 Stage 1 스텝 20/20 .*warmup 2 .*-> True", txtB, re.M) is not None)
ch = json.loads((DA / "v16h3_stage1_choice.json").read_text())
check("B choice end, epoch 1 가중치 파일 없음", ch["use"] == "end" and not (DA / f"ntl_lora_{TAG}_stage1_ep1.pt").exists(), ch)
check("B Stage 2 fold 0~4 학습, 끝 표시", rc == 0 and all(f"[stage2-fold{k}-s42] 학습 행" in txtB for k in range(5)) and "== V16H3 TRAIN DONE ==" in txtB
      and sorted(p.name for p in DA.glob(f"ntl_lora_{TAG}_fold*_s42.pt")) == [f"ntl_lora_{TAG}_fold{k}_s42.pt" for k in range(5)])
gj = json.load(open(DA / "v16h3_gpu.json"))
st1 = gj["run"]["stage1"]
st2 = gj["run"].get("stage2-fold0-s42", {})
check("B warmup: Stage 1 2 = int(20 x 0.10), Stage 2 = max(1, ⌊n/20⌋), 1 epoch, lr 기록", st1["warmup"] == 2 and st1["epochs"] == 1 and st1["n_steps"] == 20
      and st2.get("warmup") == max(1, st2.get("n_steps", 0) // 20) and set(gj["run"].get("v16h3_lr", {})) >= {"0", "1"}, (st1["warmup"], st2.get("warmup"), st2.get("n_steps")))
check("B 발산 점검 기록 8점 모두 ok", sorted(gj["checks"].get("V16H3_div", {}), key=int) == [str(j) for j in range(1, 9)]
      and all(v["ok"] for v in gj["checks"]["V16H3_div"].values()))
z = np.load(DA / f"ntl_lora_{TAG}_oof.npz")
h3 = np.load(ROOT / "out/v15/H3/oof.npz")
check("B OOF 키·모양·ids·fold·y·labels = H3m oof.npz", sorted(z.files) == sorted(h3.files) and z["oof"].shape == (2699, 18) and np.isfinite(z["oof"]).all()
      and all((z[k] == h3[k]).all() for k in ("ids", "fold", "y", "test_ids", "labels")))
f16 = np.load(DA / "v16h3_fp16_check.npz")
check("B T9 fp16 경로(CPU 강제): fold 줄 5개 + 전체 줄, npz(fold마다 24행)", len(re.findall(r"^T9 fold \d: 1순위 일치", txtB, re.M)) == 5 and "T9 fp16 일치 (Kaggle T4" in txtB
      and f16["oof16"].shape == (2699, 18) and int((~np.isnan(f16["oof16"]).any(1)).sum()) == 120, float(f16["agree"]))

# D1·D2·D3 (A 뒤 복사본에서 이어 함)
for t, fv, j, why in (("D1", dict(DESC, **{"4": 1.85, "5": 1.9}), 5, "두 점 연속 오름"),
                      ("D2", dict(DESC, **{"4": 1.95}), 4, "50% 점 검증 손실 1.9500 > 25% 점 1.9000"),
                      ("D3", dict(DESC, **{"4": float("nan")}), 4, "NaN·inf")):
    d = WORK / f"w{t}"
    rc, txt = run(f"{t}_diverge", d, dict(v16h3_smoke_fake_val_loss=fv))
    check(f"{t} 점 {j}에서 발산 멈춤({why}), 종료 코드 6, 이어 하기 표시 없음", rc == 6 and re.search(rf"^== V16H3 DIVERGE STOP == 곡선 점 {j}: .*{re.escape(why)}", txt, re.M) is not None
          and "== V16H3 STOP ==" not in txt and "== V16H3 TRAIN DONE ==" not in txt and not (d / f"ntl_lora_{TAG}_stage1.pt").exists())

print(f"### V16H3 SMOKE {'통과' if ok else '실패'} | {(time.time() - T0) / 60:.1f}분", flush=True)
print("### V16H3 SMOKE 끝", flush=True)
sys.exit(0 if ok else 1)
