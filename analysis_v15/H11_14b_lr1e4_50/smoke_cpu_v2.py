"""실험 v15-H11 2판 CPU smoke (design.md 12장: 발산 멈춤은 학습 EMA도 오를 때만). 아래는 1판 머리말 (design.md 10장 판: 14B 앞 27층 L27A, 곡선은 기록만·발산 멈춤): H8b에서 바뀐 경로만 봅니다(1코어, 숫자는 의미 없음).
나머지 경로(이어 하기, VM STOP, Stage 2 5 fold, fp16 점검)는 H8 smoke(analysis_v15/H8_14b_bf16/logs/smoke_cpu.log, 통과)와 같은 코드입니다.
- 작은 모델: 14B처럼 40층인 무작위 Qwen3Model(hidden 32, 이 smoke가 seed 0으로 만듦, 외부 가중치 없음) -> 앞 27층, LoRA 108개, 깊이 8개, 남는 키 13 x 11 = 143 (T2; lm_head가 없어 실제 14B의 144보다 1 적음)
- Stage 1은 실제 풀 전체로 T3(230,950행, 행 md5 = H3m)를 본 뒤 64행으로 자름 -> 4 x 2(가짜 탐침 P2)로 8스텝, 곡선 점 j = 스텝.
- 발산 규칙 경로는 검증 손실을 h11_smoke_fake_val_loss로 덮어써 봄(본 실행은 None). 곡선 BA 기준(H3m 0.4537·0.4741 - 0.03)은 본 값 그대로 -> 작은 모델 BA는 늘 아래 -> 기록만.
순서 (모두 --stage main, 실행마다 따로 만든 작업 폴더):
  E. 예산 0.1시간 -> 0.7로 줄이지 않고(BUDGET FRAC 줄 없음) "== H8 BUDGET STOP ==" 종료 코드 5. T2(27층)·T3
  P. 검증 손실 줄어듦(3.0, 2.9, 2.8, 2.7, 2.6) -> 점 2·4 BA는 기록만, 발산 없음, 5스텝에서 smoke 끊음(종료 코드 1, 체크포인트 5/8)
  D1. 3.0, 2.5, 2.6, 2.7 -> 점 3은 한 번 오름이라 계속, 점 4에서 두 점 연속 오름 + 50% > 25%로 CURVE STOP(6)
  D2. 3.0, 2.5, 2.4, 2.55 -> 점 4에서 50% > 25%만으로 CURVE STOP(6) (연속 오름 아님)
  D3. 점 2를 NaN처럼 -> 점 2에서 CURVE STOP(6)
사용: <python> -I smoke_cpu.py <실행 사본 .py> <작업 폴더(새 폴더)> <토크나이저 폴더>
"""
import hashlib, json, math, os, re, shutil, subprocess, sys, time
from pathlib import Path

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


def md5(p):
    return hashlib.md5(Path(p).read_bytes()).hexdigest()


R = WORK / "root"
for rel in ("analysis_v4/oof_v4.npz", "analysis_v10/oof_v10.npz", "data/name-that-llm", "data/open-pool/ntl_open_pool.parquet"):
    (R / rel).parent.mkdir(parents=True, exist_ok=True)
    os.symlink(ROOT / rel, R / rel)
(R / "analysis_v15/H11_14b_lr1e4_50").mkdir(parents=True)
import torch
from transformers import Qwen3Config, Qwen3Model
RP = R / "analysis_v15/H11_14b_lr1e4_50/train_h11_run.py"
shutil.copy2(RUNPY, RP)
TOK_MD5 = {"tokenizer.json": "3f99a313c3754208a7f3acfccadc53cd", "tokenizer_config.json": "5a655ca7878bcd7dd398020de8f7df9b"}  # H6 PC 설계 2.1절
for f, m in TOK_MD5.items():
    check(f"토크나이저 {f} md5 = H6 PC 설계 2.1절", md5(TOKD / f) == m, md5(TOKD / f))
TINY = WORK / "tiny"
TINY.mkdir()
c0 = json.load(open(ROOT / "out/v12/H4/cpu_check/tiny_qwen3/config.json"))  # 18층 작은 모델 설정을 40층으로
c0.update(num_hidden_layers=40, layer_types=["full_attention"] * 40)
c0.pop("architectures", None)
torch.manual_seed(0)
Qwen3Model(Qwen3Config(**{k: v for k, v in c0.items() if k not in ("dtype", "transformers_version")})).save_pretrained(TINY, safe_serialization=True)
for f in TOK_MD5:
    shutil.copy2(TOKD / f, TINY / f)
c = json.load(open(TINY / "config.json"))
hd, H, nq, nkv, L = c["head_dim"], c["hidden_size"], c["num_attention_heads"], c["num_key_value_heads"], c["num_hidden_layers"]
r = 16
per_layer = r * (H + nq * hd) + 2 * r * (H + nkv * hd) + r * (nq * hd + H)
n_tr = per_layer * 27 + 2 * H * 8 + H * 8 * 18 + 18
EXPECT = dict(model_type="qwen3", hidden_size=H, num_hidden_layers=L, keep=27, n_linear4bit=0, n_lora=108, n_trainable=n_tr, missing=0, unexpected=13 * 11)  # 작은 모델은 lm_head가 없어 +1 없음(실제 14B는 13 x 11 + lm_head 1 = 144)
print(f"작은 모델 hidden {H}, 층 {L} -> 앞 27층, 기대 학습 파라미터 {n_tr:,}, 남는 키 143(lm_head 없음)", flush=True)

BASE_CFG = dict(force_lora=True, h3_expect=EXPECT, h3_smoke_limit=64,
                h3_fake_probe=dict(P1=5.0, P2=6.0, P3=8.0, P4=5.0, P5=7.0, P6=9.0, P7=6.5), h3_fake_oom=["P6"],
                h3_fake_s_per_step=dict(P1=4.8, P2=4.0, P3=4.5, P4=5.7, P5=4.1, P6=3.0, P7=4.3), h6c_infer_rows_per_s=1e9,
                stage1_budget_h=10.0)
# 예산 식: (8 + 2700) x 4 / 3600 x 1.1 = 3.31시간 <= 기본 main_budget_h 7.0 -> stage1_frac 1.0, 8스텝


def run(tag, cfg=None, wtag=None):
    wd, od = WORK / f"{wtag or tag}_work", WORK / f"{wtag or tag}_out"
    e = dict(os.environ, H6C_ROOT=str(R), NTL_BASE_MODEL=str(TINY), NTL_CFG=json.dumps(dict(BASE_CFG, **(cfg or {}))), NTL_WORK=str(wd), NTL_OUT=str(od),
             OMP_NUM_THREADS="1", TOKENIZERS_PARALLELISM="false", HF_HUB_OFFLINE="1", PYTHONUNBUFFERED="1")
    e.pop("NTL_STOP_AT", None)
    t = time.time()
    p = subprocess.run([PY, "-W", "ignore", str(RP), "--stage", "main"], capture_output=True, text=True, env=e)
    txt = p.stdout + p.stderr
    (WORK / f"{tag}.log").write_text(txt)
    print(f"--- {tag}: 종료 코드 {p.returncode}, {time.time() - t:.0f}초, 로그 {WORK / (tag + '.log')}", flush=True)
    for pat in (r"^T[23] .*", r"^LoRA 층 .*", r"^H11 .*", r"^== H8 .*", r"^H8 .*", r"^\[stage1-val\].*", r"^\[stage1\] 체크포인트.*", r"^\[probe\] (고른 설정|멈춤).*", r"^Traceback.*", r"^\w*Error.*"):
        for line in re.findall(pat, txt, re.M):
            print("   ", line[:300], flush=True)
    return p.returncode, txt, wd, od


import sys as _s
CASES = _s.argv[4].split(",")


def curve(wd):
    return [json.loads(l) for l in open(wd / "ntl_lora_v15h11_stage1_val.jsonl")]


if "G" in CASES:
    # G1. 실제 학습 EMA 경로: 곡선 파일에 train_ema_mean(구간 평균)·n·from이 적힘. 3스텝에서 smoke 끊음 (체크포인트 3/8)
    rc, G1, wd, od = run("G1_real_ema", dict(h11_train_ema_given=None, h11_smoke_fake_val_loss={"1": 3.0, "2": 2.5, "3": 2.6}, h3_smoke_stop_step=3))
    cv = curve(wd)
    check("G1 종료 코드 1, 곡선 3점에 학습 EMA 구간 평균(유한)·n>0·앞 점 스텝, CURVE STOP 없음",
          rc == 1 and len(cv) == 3 and all(p_.get("train_ema_mean") is not None and math.isfinite(p_["train_ema_mean"]) and p_["train_ema_n"] > 0 for p_ in cv)
          and [p_["train_ema_from"] for p_ in cv] == [0, cv[0]["step"], cv[1]["step"]] and "CURVE STOP" not in G1,
          [(p_["step"], p_.get("train_ema_mean"), p_.get("train_ema_n"), p_.get("train_ema_from")) for p_ in cv])
    # G2. 1판 VM처럼 곡선 파일의 학습 EMA를 지우고 이어 하기 -> h11_train_ema_given이 점 1·2를 채움. 점 4: 두 점 연속 오름 + 50% > 25%지만 학습 EMA 내려감 -> 기록만, 5스텝에서 끊음
    lines = [json.loads(l) for l in open(wd / "ntl_lora_v15h11_stage1_val.jsonl")]
    with open(wd / "ntl_lora_v15h11_stage1_val.jsonl", "w") as f:
        for d in lines:
            f.write(json.dumps({k: v for k, v in d.items() if not k.startswith("train_ema")}) + "\n")
    rc, G2, wd2, od2 = run("G2_resume_given", dict(h11_train_ema_given={"1": 3.0, "2": 2.8}, h11_smoke_fake_val_loss={"4": 2.7, "5": 2.6},
                                                   h11_smoke_fake_train_ema={"4": 2.5, "5": 2.4}, h3_smoke_stop_step=5), wtag="G1_real_ema")
    check("G2 이어 하기(3스텝부터), 점 4 두 이유 모두 기록만(학습 EMA 점 2 2.8 -> 점 4 2.5, 점 2는 given), CURVE STOP 없음, 종료 코드 1",
          rc == 1 and "CURVE STOP" not in G2 and re.search(r"^H11 발산 점검 점 4: 검증 손실 조건은 맞지만 학습 EMA가 내려가 기록만 하고 계속 \(H11 2판\): 검증 손실 두 점 연속 오름 2\.5000 -> 2\.6000 -> 2\.7000 \| 학습 EMA 점 2 2\.8 -> 점 4 2\.5; 50% 점 검증 손실 2\.7000 > 25% 점 2\.5000 \| 학습 EMA 점 2 2\.8 -> 점 4 2\.5$", G2, re.M) is not None
          and re.search(r"^H11 발산 점검 점 4/8 .*-> 계속 \| 학습 EMA 구간 평균 \[\(1, 3\.0\), \(2, 2\.8\), \(3, None\), \(4, 2\.5\)\]$", G2, re.M) is not None, f"rc {rc}")
if "B" in CASES:
    # B. 검증 두 점 연속 오름 + 50% > 25%이고 학습 EMA도 오름 -> CURVE STOP(6), 이유 2개
    rc, B, wd, od = run("B_both_rise", dict(h11_smoke_fake_val_loss={"1": 3.0, "2": 2.5, "3": 2.6, "4": 2.7}, h11_smoke_fake_train_ema={"1": 3.0, "2": 2.8, "3": 2.9, "4": 3.0}))
    g = json.load(open(od / "h11_gpu_main.json"))
    check("B 점 4 CURVE STOP(6), 이유 2개(학습 EMA 점 2 2.8 -> 점 4 3.0), 기록만 없음", rc == 6 and "== H8 CURVE STOP == H11 발산 점 4" in B
          and len(g["checks"]["H11_div"]["4"]["why"]) == 2 and g["checks"]["H11_div"]["4"]["record_only"] == [] and "학습 EMA 점 2 2.8 -> 점 4 3.0" in B, f"rc {rc}")
    # C. 점 2 NaN처럼 + 학습 EMA 내려감 -> 기록만, 3스텝에서 끊음 / C2. 학습 EMA 오름 -> CURVE STOP(6)
    rc, C, wd, od = run("C_nan_train_down", dict(h11_smoke_fake_nan_j=2, h11_smoke_fake_val_loss={"1": 3.0, "2": 2.9, "3": 2.8}, h11_smoke_fake_train_ema={"1": 3.0, "2": 2.9}, h3_smoke_stop_step=3))
    check("C NaN이지만 학습 EMA 3.0 -> 2.9 내려감: 기록만, CURVE STOP 없음, 종료 코드 1", rc == 1 and "CURVE STOP" not in C
          and re.search(r"^H11 발산 점검 점 2: 검증 손실 조건은 맞지만 .*NaN·inf\) \| 학습 EMA 점 1 3\.0 -> 점 2 2\.9$", C, re.M) is not None, f"rc {rc}")
    rc, C2, wd, od = run("C2_nan_train_up", dict(h11_smoke_fake_nan_j=2, h11_smoke_fake_train_ema={"1": 3.0, "2": 3.1}))
    check("C2 NaN + 학습 EMA 3.0 -> 3.1 오름: 점 2 CURVE STOP(6)", rc == 6 and "== H8 CURVE STOP == H11 발산 점 2" in C2, f"rc {rc}")

print(f"### H11 2판 SMOKE {CASES} {'통과' if ok else '실패'} | {time.time() - T0:.0f}초", flush=True)
sys.exit(0 if ok else 1)
