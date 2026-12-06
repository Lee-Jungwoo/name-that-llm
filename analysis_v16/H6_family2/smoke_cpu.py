"""실험 v16-H6 CPU smoke (design.md 7장): 실행 사본 train_v16h6_run.py를 작은 무작위 Mistral(32층, hidden 32)로 돌려 바뀐 코드 경로만 봅니다(숫자는 의미 없음).
틀: analysis_v16/H3_8b_l24_pub/smoke_cpu.py. CPU에는 bf16 몸통·autocast가 없습니다(GPU 경로는 VM의 첫 로그 줄로 봄).
작은 모델은 MistralConfig(32층, hidden 32, 머리 4 / KV 2, 어휘 32,768)를 seed 0 무작위 초기화로 새로 만듭니다(학습된 가중치 아님).
토크나이저는 공식 Mistral-7B-v0.3(revision caa1feb0) 파일 그대로(md5 확인). Stage 1 = 160행 → 20스텝(warmup 2), 곡선 8점(스텝 3·5·8·10·13·15·18·20).

A   처음 실행: 설정 줄 True, T2(mistral, LoRA 96, 남는 키), T5(BOS 1, 두 번째 사본만, 잘림 ≤ 1%), T5b, 탐침 P3·P5만, lr 줄, 스텝 9에서 STOP(종료 코드 3),
    곡선 점 1~3(가짜 손실 2.0·1.9·1.8, 가짜 학습 EMA 3.0·2.9·2.8, 점 1 가짜 BA 0.10), 곡선 파일에 train_ema 칸. A 뒤 작업 폴더를 D·E 칸으로 복사
B   이어 하기 → 끝: 점 4에서 검증 손실 한 번 오름(1.85, 학습 EMA 내려감), BA 0.5 → 멈추지 않음, Stage 2 fold 0~4, OOF = H3m 키·모양, T9, TRAIN DONE
D1  점 4·5 두 점 연속 오름 + 학습 EMA 오름(2.8 → 2.95) → 점 5에서 DIVERGE STOP 종료 코드 6
D1′ 점 4·5 두 점 연속 오름 + 학습 EMA 내려감 → "기록만 하고 계속", 스텝 14에서 STOP(종료 코드 3)
D2  점 4 손실 1.95 > 점 2 1.9 + 학습 EMA 2.9 → 2.95 → 점 4에서 멈춤
D3  점 4 손실 NaN + 학습 EMA 오름 → 점 4에서 멈춤
E   점 4 BA 0.13 < 점 1 BA 0.10 + 0.04 → CURVE STOP 종료 코드 6
E′  점 4 BA 0.15 → 계속, 스텝 11에서 STOP(종료 코드 3)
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
TAG = "v16h6"


def check(name, cond, detail=""):
    global ok
    ok &= bool(cond)
    print(f"{'PASS' if cond else 'FAIL'} {name} {detail}", flush=True)


# 0. 가짜 저장소 뿌리(H9_ROOT), 작은 32층 Mistral
R = WORK / "root"
for rel in ("analysis_v4/oof_v4.npz", "analysis_v10/oof_v10.npz", "data/open-pool/ntl_open_pool.parquet"):
    (R / rel).parent.mkdir(parents=True, exist_ok=True)
    os.symlink(ROOT / rel, R / rel)
RUN = R / "analysis_v16/H6_family2/train_v16h6_run.py"
RUN.parent.mkdir(parents=True, exist_ok=True)
shutil.copy(RUNPY, RUN)

import torch
from torch import nn
from transformers import AutoModel, MistralConfig

MODEL = WORK / "tiny_mistral_32"
cfg32 = MistralConfig(vocab_size=32768, hidden_size=32, intermediate_size=64, num_hidden_layers=32, num_attention_heads=4, num_key_value_heads=2,
                      max_position_embeddings=2048, rope_theta=1e6, sliding_window=None, bos_token_id=1, eos_token_id=2, tie_word_embeddings=False)
torch.manual_seed(0)
AutoModel.from_config(cfg32).save_pretrained(MODEL)
for n, m in {"tokenizer.json": "32d192f59838957494261e9ae868506b", "tokenizer_config.json": "c4103b11a988818d399e4082a1bd7d5c",
             "special_tokens_map.json": "e60ae4706e691cf378545ad0bd042f6f", "tokenizer.model": "2bbc01eba250283314fdbd53d05de94b"}.items():
    assert hashlib.md5((TOKD / n).read_bytes()).hexdigest() == m, f"{TOKD / n} md5가 design.md 2.1 기록과 다릅니다."
    shutil.copy(TOKD / n, MODEL / n)

tree = ast.parse(RUN.read_text(encoding="utf-8"))
CFG = dict(keep_layers=24, quant_4bit=False, lora_r=16, lora_alpha=32, lora_dropout=0.05, lora_targets=["q_proj", "k_proj", "v_proj", "o_proj"],
           depths=[2, 4, 6, 8, 12, 16, 20, 24])
g = dict(torch=torch, nn=nn, math=math, time=time, os=os, re=re, CFG=CFG, nullcontext=nullcontext)
for node in tree.body:
    if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in {"LoRALinear", "add_lora", "StyleClassifier", "load_trunk"}:
        exec(compile(ast.Module([node], []), "train_v16h6_run.py", "exec"), g)
trunk, info = g["load_trunk"](str(MODEL), torch.device("cpu"))
trunk.norm = nn.Identity()
n_lora = g["add_lora"](trunk, tuple(CFG["lora_targets"]))
n_tr = sum(p.numel() for p in g["StyleClassifier"](trunk, CFG["depths"], 18, None).parameters() if p.requires_grad)
print(f"작은 모델: {info['model_class']} 남긴 층 {len(trunk.layers)} / LoRA {n_lora} / 학습 파라미터 {n_tr:,} / 남는 키 {len(info['unexpected'])} "
      f"(예 {info['unexpected'][:2]})", flush=True)
check("0 작은 모델 MistralModel, 남는 키 = 층 24~31 x 9 (lm_head 없음: AutoModel로 저장)", info["model_class"] == "MistralModel" and len(info["unexpected"]) == 8 * 9,
      len(info["unexpected"]))
del trunk
EXPECT_T2 = dict(model_type="mistral", hidden_size=32, num_hidden_layers=32, keep=24, n_linear4bit=0, n_lora=96, n_trainable=n_tr, missing=0,
                 unexpected=len(info["unexpected"]))
FAKE = dict(h3_fake_probe={"P3": 1.0, "P5": 1.0}, h3_fake_s_per_step={"P3": 1.00, "P5": 1.03})
DESC = {"1": 2.0, "2": 1.9, "3": 1.8}
TE = {"1": 3.0, "2": 2.9, "3": 2.8}
BA1 = {"1": 0.10}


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
        if re.match(r"(== V16H6|V16H6 |H9 |T[0-9] |T5b |T9|LoRA 층|\[tok\] |\[probe\] (고른|Stage 1 데이터)|\[stage1\] (체크포인트|H9|T6|시간 예산|완료|V16H6)|\[stage1-val\]|"
                    r"stage2-fold\d-s\d+: (fold|저장된)|합친 OOF|Traceback|AssertionError|.*Error:)", l):
            print("   ", l[:300])
    return rc, txt


def val_pts(d):
    p = d / f"ntl_lora_{TAG}_stage1_val.jsonl"
    return [json.loads(l) for l in open(p)] if p.exists() else []


# A
DA = WORK / "wA"
DA.mkdir()
rc, txtA = run("A_first_stop9", DA, dict(h3_smoke_stop_step=9, v16h6_smoke_fake_val_loss=DESC, v16h6_smoke_fake_train_ema=TE, v16h6_smoke_fake_val_ba=BA1))
check("A V16H6 설정 줄 True (24층·깊이 8개·lr 1e-4·warmup 0.1·1 epoch·8점·P3/P5·예산 10h·mistral·BOS 1·패딩 2)",
      re.search(r"^V16H6 설정 .*'keep': 24.*'budget': 10\.0, 'model_type': 'mistral', 'bos': 1, 'pad': 2\} -> True", txtA, re.M) is not None)
check("A T2 Linear4bit 0, LoRA 96, 학습 파라미터 = 작은 모델 식, mistral", re.search(rf"^T2 .*몸통 MistralModel .*model_type mistral .*Linear4bit 0 / LoRA 층 96 / 학습 파라미터 {n_tr:,} .*-> True", txtA, re.M) is not None)
check("A T5b 토크나이저 id(BOS <s>, 패딩 </s>, '\\n\\n' = [29473, 781, 781], Hello world, 어휘 32,768) True", re.search(r"^T5b Mistral 토크나이저 .*-> True", txtA, re.M) is not None)
check("A T5 BOS 1 첫 토큰·두 번째 사본만·train 잘림 9개(≤ 1%) True", re.search(r"^T5 train 2,699행: 사본당 383토큰 넘어 잘린 지문 9개 \| 첫 토큰 1 True .*두 번째 사본만 True .*-> True", txtA, re.M) is not None)
check("A echo 구분 [29473, 781, 781]", "echo True 구분 [29473, 781, 781]" in txtA)
check("A T3 230,950행", "T3 Stage 1 데이터 (full): 230,950행 (기대 230,950)" in txtA)
check("A 탐침 후보 P3·P5만, 5% 안 동률 → P5", "후보 ['P3', 'P5']" in txtA and re.search(r"\[probe\] 고른 설정: P5 ", txtA) is not None)
lr1 = re.search(r"\[stage1\] V16H6 lr 갱신 1/20: 몸통 ([\d.e+-]+) / 머리 ([\d.e+-]+) \(lr 0.0001, warmup 2스텝 = 10.0%\)", txtA)
check("A lr 일정: 갱신 1 = 1e-4 x (1/2) = 5e-5, 머리 x5", lr1 is not None and abs(float(lr1.group(1)) - 5e-5) < 1e-9 and abs(float(lr1.group(2)) - 2.5e-4) < 1e-9,
      lr1.groups() if lr1 else None)
ck = torch.load(DA / f"ntl_lora_{TAG}_stage1_ckpt.pt", map_location="cpu", weights_only=False)
check("A 스텝 9에서 STOP(종료 코드 3), 체크포인트 스텝 9·n_steps 20", rc == 3 and "== V16H6 STOP == Stage 1 체크포인트 저장 뒤 멈춤 (9/20스텝)" in txtA
      and ck["step"] == 9 and ck["n_steps"] == 20, (ck["step"], ck["n_steps"]))
pA = val_pts(DA)
check("A 곡선 점 = 스텝 3·5·8, '계속', 곡선 파일 train_ema_mean = 가짜 값, 점 1 BA 0.10",
      [d["step"] for d in pA] == [3, 5, 8] and [d["train_ema_mean"] for d in pA] == [3.0, 2.9, 2.8] and pA[0]["val_ba"] == 0.10
      and all(d["train_ema_n"] >= 1 for d in pA) and len(re.findall(r"^V16H6 곡선 점 \d/8 .*-> 계속", txtA, re.M)) == 3, [(d["step"], d["train_ema_mean"], d["train_ema_n"]) for d in pA])
for t in ("D1", "D1p", "D2", "D3", "E", "Ep"):
    shutil.copytree(DA, WORK / f"w{t}")

# B (H3m 모양: 점 4에서 한 번 오른 뒤 내림, 학습 EMA 내려감, BA 0.5)
FB = dict(DESC, **{"4": 1.85, "5": 1.7, "6": 1.6, "7": 1.5, "8": 1.4})
rc, txtB = run("B_resume_finish", DA, dict(v16h6_smoke_fake_val_loss=FB, v16h6_smoke_fake_val_ba={"4": 0.5}), H9_CPU_FP16=1, H9_CPU_FP16_ROWS=24)
check("B 체크포인트에서 이어 하기 9/20, 배치 해시 같음", "[stage1] 체크포인트에서 이어 하기: 9/20" in txtB
      and re.search(r"\[stage1\] H9 epoch 1 배치 순서 해시 (\w+) \(체크포인트 \1\)", txtB) is not None)
check("B 곡선 점 4~8 '계속', 곡선 8점 = 3,5,8,10,13,15,18,20, 점 4~8 학습 EMA 실제 값(유한)",
      len(re.findall(r"^V16H6 곡선 점 \d/8 .*-> 계속", txtB, re.M)) == 5 and "DIVERGE" not in txtB and "CURVE STOP" not in txtB
      and [d["step"] for d in val_pts(DA)] == [3, 5, 8, 10, 13, 15, 18, 20]
      and all(d["train_ema_mean"] is not None and math.isfinite(d["train_ema_mean"]) for d in val_pts(DA)[3:]),
      [(d["step"], d["train_ema_mean"]) for d in val_pts(DA)])
check("B H3m 참고 값 줄(점 4 = 1.3625 / 0.4741)", "참고 H3m 같은 지점 손실 1.3625 BA 0.4741" in txtB)
check("B T4 Stage 1 20/20", re.search(r"^T4 Stage 1 스텝 20/20 .*warmup 2 .*-> True", txtB, re.M) is not None)
ch = json.loads((DA / "v16h6_stage1_choice.json").read_text())
check("B choice end", ch["use"] == "end", ch)
check("B Stage 2 fold 0~4 학습, 끝 표시", rc == 0 and all(f"[stage2-fold{k}-s42] 학습 행" in txtB for k in range(5)) and "== V16H6 TRAIN DONE ==" in txtB
      and sorted(p.name for p in DA.glob(f"ntl_lora_{TAG}_fold*_s42.pt")) == [f"ntl_lora_{TAG}_fold{k}_s42.pt" for k in range(5)])
gj = json.load(open(DA / "v16h6_gpu.json"))
st1 = gj["run"]["stage1"]
check("B warmup Stage 1 2 = int(20 x 0.10), 1 epoch", st1["warmup"] == 2 and st1["epochs"] == 1 and st1["n_steps"] == 20, (st1["warmup"], st1["n_steps"]))
check("B 멈춤 점검 기록 8점 모두 ok, T5b 기록", sorted(gj["checks"].get("V16H6_div", {}), key=int) == [str(j) for j in range(1, 9)]
      and all(v["ok"] for v in gj["checks"]["V16H6_div"].values()) and gj["checks"].get("T5b", {}).get("ok") is True)
z = np.load(DA / f"ntl_lora_{TAG}_oof.npz")
h3 = np.load(ROOT / "out/v15/H3/oof.npz")
check("B OOF 키·모양·ids·fold·y·labels = H3m oof.npz", sorted(z.files) == sorted(h3.files) and z["oof"].shape == (2699, 18) and np.isfinite(z["oof"]).all()
      and all((z[k] == h3[k]).all() for k in ("ids", "fold", "y", "test_ids", "labels")))
f16 = np.load(DA / "v16h6_fp16_check.npz")
check("B T9 fp16 경로(CPU 강제): fold 줄 5개 + 전체 줄", len(re.findall(r"^T9 fold \d: 1순위 일치", txtB, re.M)) == 5 and "T9 fp16 일치 (Kaggle T4" in txtB
      and f16["oof16"].shape == (2699, 18) and int((~np.isnan(f16["oof16"]).any(1)).sum()) == 120, float(f16["agree"]))

# D·E (A 뒤 복사본에서 이어 함). 점 4 BA는 E 칸 말고는 0.5 (곡선 출구가 안 걸리게)
OKBA = {"4": 0.5}
cases = (
    ("D1", dict(DESC, **{"4": 1.85, "5": 1.9}), {"4": 2.85, "5": 2.95}, OKBA, None, "DIVERGE", 5, "두 점 연속 오름"),
    ("D1p", dict(DESC, **{"4": 1.85, "5": 1.9}), {"4": 2.7, "5": 2.6}, OKBA, 14, "RECORD", 5, "두 점 연속 오름"),
    ("D2", dict(DESC, **{"4": 1.95}), {"4": 2.95}, OKBA, None, "DIVERGE", 4, "50% 점 검증 손실 1.9500 > 25% 점 1.9000"),
    ("D3", dict(DESC, **{"4": float("nan")}), {"4": 2.95}, OKBA, None, "DIVERGE", 4, "NaN·inf"),
    ("E", dict(DESC, **{"4": 1.7}), {"4": 2.7}, {"4": 0.13}, None, "CURVE", 4, "R1′ 50% 점 BA 0.1300 < 12.5% 점 BA 0.1000 + 0.04"),
    ("Ep", dict(DESC, **{"4": 1.7}), {"4": 2.7}, {"4": 0.15}, 11, "GO", 4, ""),
)
for t, fv, fte, fba, stop, kind, j, why in cases:
    d = WORK / f"w{t}"
    extra = dict(v16h6_smoke_fake_val_loss=fv, v16h6_smoke_fake_train_ema=fte, v16h6_smoke_fake_val_ba=fba)
    if stop:
        extra["h3_smoke_stop_step"] = stop
    rc, txt = run(f"{t}_{kind.lower()}", d, extra)
    nos1 = not (d / f"ntl_lora_{TAG}_stage1.pt").exists() and "== V16H6 TRAIN DONE ==" not in txt
    if kind in ("DIVERGE", "CURVE"):
        mark = "DIVERGE STOP" if kind == "DIVERGE" else "CURVE STOP"
        check(f"{t} 점 {j}에서 {mark}({why}), 종료 코드 6, 이어 하기 표시 없음", rc == 6 and re.search(rf"^== V16H6 {mark} == 곡선 점 {j}: .*{re.escape(why)}", txt, re.M) is not None
              and "== V16H6 STOP ==" not in txt and nos1)
    elif kind == "RECORD":
        check(f"{t} 점 {j} 두 점 오름 + 학습 EMA 내려감 → 기록만·계속, 스텝 {stop}에서 STOP(종료 코드 3)", rc == 3 and "DIVERGE" not in txt
              and re.search(rf"^V16H6 발산 점검 점 {j}: 검증 손실 조건은 맞지만 학습 EMA가 내려가 기록만 하고 계속: .*{re.escape(why)}", txt, re.M) is not None
              and re.search(rf"^V16H6 곡선 점 {j}/8 .*-> 계속", txt, re.M) is not None and nos1)
    else:
        check(f"{t} 점 4 BA 0.15 ≥ 0.14 → 계속, 스텝 {stop}에서 STOP(종료 코드 3)", rc == 3 and "CURVE STOP" not in txt and "DIVERGE" not in txt
              and re.search(r"^V16H6 곡선 점 4/8 .*BA 0\.1500.*-> 계속", txt, re.M) is not None and nos1)

print(f"### V16H6 SMOKE {'통과' if ok else '실패'} | {(time.time() - T0) / 60:.1f}분", flush=True)
print("### V16H6 SMOKE 끝", flush=True)
sys.exit(0 if ok else 1)
