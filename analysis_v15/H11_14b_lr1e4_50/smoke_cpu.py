"""실험 v15-H11 CPU smoke (design.md 10장 판: 14B 앞 27층 L27A, 곡선은 기록만·발산 멈춤): H8b에서 바뀐 경로만 봅니다(1코어, 숫자는 의미 없음).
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


# E. 예산 넘음 -> 0.7로 줄이지 않고 BUDGET STOP
rc, E, wd, od = run("E_budget_stop", dict(main_budget_h=0.1))
check("E 종료 코드 5, BUDGET STOP, BUDGET FRAC 줄 없음, 체크포인트 없음", rc == 5 and "== H8 BUDGET STOP ==" in E and "== H8 BUDGET FRAC" not in E
      and not (wd / "ntl_lora_v15h11_stage1_ckpt.pt").exists(), f"rc {rc}")
check("E T3 230,950행, 행 md5 = H3m True", "230,950행 (기대 230,950)" in E and "행 md5 = H3m 58d29eed… True" in E)
check("E 시작 줄 H11 (27층·깊이 8개·기록만·발산 멈춤, 예산 9.0 기본값을 0.1로 덮음)", "H11: 14B 앞 27층 깊이 [2, 4, 6, 8, 12, 16, 20, 27], 곡선은 기록만·발산 멈춤, 예산 0.1시간" in E)

check("E T2 앞 27층·LoRA 108·학습 파라미터·남는 키 143 -> True, 깊이 8개", re.search(r"^T2 .*-> True", E, re.M) is not None
      and "깊이 [2, 4, 6, 8, 12, 16, 20, 27]" in E, re.findall(r"^T2 .*", E, re.M)[:1])


def curve(wd):
    return [json.loads(l) for l in open(wd / "ntl_lora_v15h11_stage1_val.jsonl")]


# P. 발산 없음 -> 계속 (5스텝에서 smoke 끊음)
rc, P, wd, od = run("P_pass", dict(h11_smoke_fake_val_loss={"1": 3.0, "2": 2.9, "3": 2.8, "4": 2.7, "5": 2.6}, h3_smoke_stop_step=5))
ck = torch.load(wd / "ntl_lora_v15h11_stage1_ckpt.pt", map_location="cpu", weights_only=False) if (wd / "ntl_lora_v15h11_stage1_ckpt.pt").exists() else None
check("P 점 2·4 BA 기록만, 발산 점검 5번 모두 계속, CURVE STOP 없음, 종료 코드 1, 체크포인트 5/8",
      rc == 1 and len(re.findall(r"^H8 곡선 점검 점 [24]/8 .*기록만 하고 계속", P, re.M)) == 2 and len(re.findall(r"^H11 발산 점검 점 \d/8 .*-> 계속$", P, re.M)) == 5
      and "CURVE STOP" not in P and ck is not None and (ck["step"], ck["n_steps"]) == (5, 8), f"rc {rc} ck {None if ck is None else (ck['step'], ck['n_steps'])}")
check("P 곡선 파일 손실이 덮어쓴 값", [p["val_loss"] for p in curve(wd)] == [3.0, 2.9, 2.8, 2.7, 2.6], [p["val_loss"] for p in curve(wd)])

# D1. 두 점 연속 오름 (+ 50% > 25%)
rc, D1, wd, od = run("D1_rise2", dict(h11_smoke_fake_val_loss={"1": 3.0, "2": 2.5, "3": 2.6, "4": 2.7}))
check("D1 점 3 계속(한 번 오름), 점 4 두 점 연속 오름·50% > 25%로 CURVE STOP(6)", rc == 6 and re.search(r"^H11 발산 점검 점 3/8 .*-> 계속$", D1, re.M) is not None
      and "== H8 CURVE STOP == H11 발산 점 4" in D1 and "두 점 연속 오름 2.5000 -> 2.6000 -> 2.7000" in D1 and "50% 점 검증 손실 2.7000 > 25% 점 2.5000" in D1, f"rc {rc}")
g = json.load(open(od / "h11_gpu_main.json"))
check("D1 gpu json H11_div 점 4 ok False, 이유 2개, tag v15h11, keep 27, lr 1e-4, warmup 10%, 예산 9.0, frac 1.0",
      g["checks"]["H11_div"]["4"]["ok"] is False and len(g["checks"]["H11_div"]["4"]["why"]) == 2 and g["cfg"]["lora_file_tag"] == "v15h11"
      and g["cfg"]["keep_layers"] == 27 and g["cfg"]["stage1_lr"] == 1e-4 and g["cfg"]["h8b_stage1_warmup_frac"] == 0.10 and g["cfg"]["main_budget_h"] == 9.0
      and g["cfg"]["stage1_frac"] == 1.0, g["checks"].get("H11_div", {}).get("4"))

# D2. 50% > 25%만
rc, D2, wd, od = run("D2_50gt25", dict(h11_smoke_fake_val_loss={"1": 3.0, "2": 2.5, "3": 2.4, "4": 2.55}))
check("D2 점 4 50% > 25%만으로 CURVE STOP(6), 연속 오름 아님", rc == 6 and "== H8 CURVE STOP == H11 발산 점 4" in D2 and "50% 점 검증 손실 2.5500 > 25% 점 2.5000" in D2
      and "두 점 연속 오름" not in D2, f"rc {rc}")

# D3. NaN
rc, D3, wd, od = run("D3_nan", dict(h11_smoke_fake_nan_j=2))
check("D3 점 2 NaN으로 CURVE STOP(6)", rc == 6 and "== H8 CURVE STOP == H11 발산 점 2" in D3 and "NaN·inf" in D3, f"rc {rc}")
hs = [re.findall(r"H6c 배치 순서 해시: .* -> (\w+)", t) for t in (P, D1, D2, D3)]
check("P·D1·D2·D3 배치 순서 해시 같음", all(h == hs[0] for h in hs) and len(hs[0]) == 1, hs)

print(f"### H11 SMOKE {'통과' if ok else '실패'} | {time.time() - T0:.0f}초", flush=True)
sys.exit(0 if ok else 1)
