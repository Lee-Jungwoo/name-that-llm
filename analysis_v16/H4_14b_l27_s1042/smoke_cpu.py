"""실험 v16-H4 CPU smoke (design.md): H11에서 바뀐 seed 경로만 봅니다(1코어, 숫자는 의미 없음). H11 smoke(analysis_v15/H11_14b_lr1e4_50/smoke_cpu.py 틀)를 줄인 것.
- 한 번 실행(S): Stage 1 8스텝 -> Stage 2 fold 0~4 시드 1042 -> 합치기 -> fp16 점검 -> "== H8 MAIN GPU DONE ==".
  본 것: 시작 줄·gpu json의 seed 1042·Stage 2 시드 [1042]·tag v16h4, Stage 1 배치 순서 해시가 H11 smoke(seed 42, 같은 64행·4 x 2)의 5bfee905cb21과 다름,
  fold 가중치·조각 이름 _s1042, 조각 seed 1042, OOF fold = oof_v4 fold(분할은 seed와 무관), fp16 점검 기록.
아래는 H11 smoke 머리말 그대로(작은 모델·T2 설명):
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
import hashlib, json, os, re, shutil, subprocess, sys, time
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
(R / "analysis_v16/H4_14b_l27_s1042").mkdir(parents=True)
import torch
from transformers import Qwen3Config, Qwen3Model
RP = R / "analysis_v16/H4_14b_l27_s1042/train_h4_run.py"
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


def run(tag, cfg=None):
    wd, od = WORK / f"{tag}_work", WORK / f"{tag}_out"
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


# S. seed 1042로 끝까지
rc, S, wd, od = run("S_seed1042_done", dict(h11_smoke_fake_val_loss={str(j): 3.0 - 0.1 * j for j in range(1, 9)}))  # 작은 모델의 실제 검증 손실이 발산 규칙에 걸리지 않게 줄어드는 값으로
check("S 종료 코드 0, MAIN GPU DONE, CURVE·BUDGET STOP 없음", rc == 0 and re.search(r"^== H8 MAIN GPU DONE ==", S, re.M) is not None and "CURVE STOP" not in S and "BUDGET STOP" not in S, f"rc {rc}")
check("S 시작 줄 v16-H4 seed 1042, Stage 2 시드 [1042], H11 27층 문구", "(v16-H4: seed 1042, Stage 2 시드 [1042]) (H11: 14B 앞 27층" in S)
check("S T2 앞 27층·LoRA 108 -> True", re.search(r"^T2 .*-> True", S, re.M) is not None, re.findall(r"^T2 .*", S, re.M)[:1])
h = re.findall(r"H6c 배치 순서 해시: seed (\d+) .* -> (\w+)", S)
check("S Stage 1 배치 순서 해시 seed 1042, H11 smoke seed 42 해시 5bfee905cb21과 다름", len(h) == 1 and h[0][0] == "1042" and h[0][1] != "5bfee905cb21", h)
g = json.load(open(od / "h4_gpu_main.json"))
check("S gpu json seed 1042·stage2 seed 1042·seeds [1042]·tag v16h4·keep 27·lr 1e-4·warmup 10%·예산 9.0·발산 멈춤 켬",
      g["cfg"]["seed"] == 1042 and g["cfg"]["lora_stage2_seed"] == 1042 and g["cfg"]["lora_stage2_seeds"] == [1042] and g["cfg"]["lora_file_tag"] == "v16h4"
      and g["cfg"]["keep_layers"] == 27 and g["cfg"]["stage1_lr"] == 1e-4 and g["cfg"]["h8b_stage1_warmup_frac"] == 0.10 and g["cfg"]["main_budget_h"] == 9.0
      and g["cfg"]["h11_div_stop"] is True, {k: g["cfg"].get(k) for k in ("seed", "lora_stage2_seed", "lora_stage2_seeds", "lora_file_tag")})
import numpy as np
fw = sorted(p.name for p in wd.glob("ntl_lora_v16h4_fold*_s*.pt"))
fp = sorted(p.name for p in wd.glob("ntl_lora_v16h4_oof_fold*_s*.npz"))
check("S fold 가중치·조각 5개씩 모두 _s1042", fw == [f"ntl_lora_v16h4_fold{k}_s1042.pt" for k in range(5)] and fp == [f"ntl_lora_v16h4_oof_fold{k}_s1042.npz" for k in range(5)], (fw, fp))
check("S 조각 seed 1042", all(int(np.load(wd / f)["seed"]) == 1042 for f in fp))
v4 = np.load(ROOT / "analysis_v4/oof_v4.npz", allow_pickle=True)
oo = np.load(od / "oof.npz", allow_pickle=True) if (od / "oof.npz").exists() else None
check("S OOF fold = oof_v4 fold True 줄, oof.npz 있음", "OOF fold = oof_v4 fold True" in S and oo is not None, sorted(oo.files) if oo is not None else None)
check("S fp16 점검 줄", re.search(r"^H8 fp16 추론 점검 .*", S, re.M) is not None, re.findall(r"^H8 fp16 추론 점검 .{0,120}", S, re.M)[:1])

print(f"### v16-H4 SMOKE {'통과' if ok else '실패'} | {time.time() - T0:.0f}초", flush=True)
sys.exit(0 if ok else 1)
