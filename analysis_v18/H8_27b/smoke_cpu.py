"""실험 v18-H8 CPU smoke (design.md 6장): H11 2판에서 바뀐 경로만 봅니다(1코어, 숫자는 의미 없음).
나머지 경로(이어 하기, VM STOP, Stage 2 5 fold, fp16 점검)는 H11·H8 smoke와 같은 코드입니다.
- 작은 모델: 공식 Qwen3.8-27B와 같은 꼴(Qwen3_5ForConditionalGeneration, 언어 64층 = 16 x (선형 3 + 전체 1), 시각 1블록)인
  무작위 모델(hidden 32, seed 0, 외부 가중치 없음) -> save_pretrained -> prep_text_ckpt.py로 앞 32층 텍스트 몸통.
- 토크나이저: 공식 Qwen3.8 토크나이저 파일(가중치 없음, tokenizer.json sha256 = HF LFS 0997f410…).
- Stage 1은 실제 풀 전체로 T3(230,950행, 행 md5 = H3m)를 본 뒤 64행으로 자름 -> 4 x 2(가짜 탐침 P2)로 8스텝, 곡선 점 j = 스텝.
- R23·R1′ 경로는 BA를 h8x_smoke_fake_ba로, 발산 경로는 검증 손실·학습 EMA를 덮어써 봄(본 실행은 모두 None).
순서 (모두 --stage main, 실행마다 따로 만든 작업 폴더):
  K. 작은 모델 키 꼴 = 공식 index 키 꼴(층 번호를 뺀 이름 집합), 뽑은 폴더 = 앞 32층·임베딩·norm, 텐서 바이트 md5 같음
  E. 예산 0.1시간 -> BUDGET STOP(5). T2(qwen3_5_text, 원래 64, 남김 32, LoRA 104 = 선형 72 + 전체 32, 학습 파라미터 식, 누락·남는 키 0)
  P. BA 점 1 0.10 / 점 4 0.20 / 점 5 0.60, 손실 줄어듦 -> R1′·R23·발산 모두 계속, 5스텝에서 끊음(종료 코드 1, 체크포인트 5/8)
  X1. 점 1 0.30 / 점 4 0.32 -> R1′로 CURVE STOP(6) at 점 4
  X2. 점 1 0.10 / 점 4 0.20 / 점 5 0.52 -> R23으로 CURVE STOP(6) at 점 5
  D. 손실 3.0, 2.5, 2.6, 2.7 + 학습 EMA 오름 -> 발산 CURVE STOP(6) at 점 4 (R1′은 통과)
사용: <python> -I smoke_cpu.py <실행 사본 .py> <작업 폴더(새 폴더)> <토크나이저 폴더> <공식 meta.json> <prep_text_ckpt.py>
"""
import hashlib, json, os, re, shutil, subprocess, sys, time
from pathlib import Path

T0 = time.time()
ROOT = Path(__file__).resolve().parents[2]
RUNPY, WORK, TOKD, META, PREP = (Path(a).resolve() for a in sys.argv[1:6])
assert not WORK.exists() or not any(WORK.iterdir()), f"{WORK}는 빈 새 폴더여야 합니다."
WORK.mkdir(parents=True, exist_ok=True)
PY = sys.executable
ok = True


def check(name, cond, detail=""):
    global ok
    ok &= bool(cond)
    print(f"{'PASS' if cond else 'FAIL'} {name} {detail}", flush=True)


R = WORK / "root"
for rel in ("analysis_v4/oof_v4.npz", "analysis_v10/oof_v10.npz", "data/name-that-llm", "data/open-pool/ntl_open_pool.parquet"):
    (R / rel).parent.mkdir(parents=True, exist_ok=True)
    os.symlink(ROOT / rel, R / rel)
(R / "analysis_v18/H8_27b").mkdir(parents=True)
import torch
from safetensors import safe_open
from transformers import Qwen3_5Config, Qwen3_5ForConditionalGeneration

RP = R / "analysis_v18/H8_27b/train_h8x_run.py"
shutil.copy2(RUNPY, RP)
sha = hashlib.sha256((TOKD / "tokenizer.json").read_bytes()).hexdigest()
check("토크나이저 tokenizer.json sha256 = 공식 LFS", sha == "0997f410c57a1f4e53b09e4be8f4a172d90edd9564368fb0847030937229b9f3", sha[:12])

# ---- 작은 VLM (공식 config에서 크기만 줄임)
meta = json.load(open(META))
off = json.load(open(META.parent / "config.json"))
tc, vc = dict(off["text_config"]), dict(off["vision_config"])
tc.update(hidden_size=32, intermediate_size=64, num_attention_heads=2, num_key_value_heads=1, head_dim=16,
          linear_num_key_heads=2, linear_num_value_heads=4, linear_key_head_dim=8, linear_value_head_dim=8)
vc.update(depth=1, hidden_size=16, intermediate_size=32, num_heads=2, out_hidden_size=32)
torch.manual_seed(0)
cfg = Qwen3_5Config(text_config=tc, vision_config=vc, **{k: v for k, v in off.items() if k not in ("text_config", "vision_config", "transformers_version", "architectures")})
VLM, TXT = WORK / "tiny_vlm", WORK / "tiny_text32"
Qwen3_5ForConditionalGeneration(cfg).save_pretrained(VLM, safe_serialization=True)
for f in ("tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt"):
    shutil.copy2(TOKD / f, VLM / f)


def shape_names(keys):  # 층 번호를 뺀 이름 (언어·시각 블록)
    return sorted({re.sub(r"\.(layers|blocks)\.\d+\.", r".\1.N.", k) for k in keys})


tiny_keys = []
for f in VLM.glob("*.safetensors"):
    with safe_open(f, "pt") as g:
        tiny_keys += list(g.keys())
off_names, tiny_names = shape_names(meta["shapes"]), shape_names(tiny_keys)
lang = lambda ns: [n for n in ns if n.startswith("model.language_model.")]
check("K 작은 모델 언어 키 꼴 = 공식 index 언어 키 꼴", lang(off_names) == lang(tiny_names), f"{len(lang(off_names))}개, 차이 {sorted(set(lang(off_names)) ^ set(lang(tiny_names)))[:4]}")
p = subprocess.run([PY, "-I", "-W", "ignore", str(PREP), str(VLM), str(TXT), "32"], capture_output=True, text=True)
print(p.stdout.strip(), p.stderr.strip()[-300:] if p.returncode else "", flush=True)
mf = json.load(open(TXT / "prep_manifest.json")) if (TXT / "prep_manifest.json").exists() else {}
lay = {int(m.group(1)) for k in mf.get("tensor_md5", {}) for m in [re.match(r"layers\.(\d+)\.", k)] if m}
check("K prep: 종료 0, 앞 32층(0~31)·embed_tokens·norm만, 바이트 md5 같음, config qwen3_5_text 64층",
      p.returncode == 0 and mf.get("ok") and lay == set(range(32)) and {"embed_tokens.weight", "norm.weight"} <= set(mf["tensor_md5"])
      and not any(k.startswith(("visual", "mtp", "lm_head")) for k in mf["tensor_md5"])
      and json.load(open(TXT / "config.json"))["model_type"] == "qwen3_5_text" and json.load(open(TXT / "config.json"))["num_hidden_layers"] == 64,
      f"키 {mf.get('n_keys')}")

# ---- 기대 T2 (작은 모델 config에서 식으로)
H = tc["hidden_size"]
kd, vd = tc["linear_num_key_heads"] * tc["linear_key_head_dim"], tc["linear_num_value_heads"] * tc["linear_value_head_dim"]
qo, kvo = tc["num_attention_heads"] * tc["head_dim"], tc["num_key_value_heads"] * tc["head_dim"]
r = 16
lin = r * (H + 2 * kd + vd) + r * (H + vd) + r * (vd + H)
full = r * (H + 2 * qo) + 2 * r * (H + kvo) + r * (qo + H)
LT = tc["layer_types"][:32]
n_lin, n_full = LT.count("linear_attention"), LT.count("full_attention")
n_tr = lin * n_lin + full * n_full + 2 * H * 8 + H * 8 * 18 + 18
EXPECT = dict(model_type="qwen3_5_text", hidden_size=H, num_hidden_layers=64, keep=32, n_linear4bit=0, n_lora=3 * n_lin + 4 * n_full, n_trainable=n_tr, missing=0, unexpected=0)
print(f"작은 모델 hidden {H}, 앞 32층(선형 {n_lin}·전체 {n_full}), 기대 LoRA {EXPECT['n_lora']}개, 학습 파라미터 {n_tr:,}", flush=True)
# 실제 27B 값 대조(식이 같은지): 선형 606,208 x 24 + 전체 655,360 x 8 + 81,920 + 737,298 = 20,611,090
H_, kd_, vd_, qo_, kvo_ = 5120, 2048, 6144, 12288 // 2, 1024
lin_ = r * (H_ + 2 * kd_ + vd_) + r * (H_ + vd_) + r * (vd_ + H_)
full_ = r * (H_ + 2 * qo_) + 2 * r * (H_ + kvo_) + r * (qo_ + H_)
check("식 대조: 27B 학습 파라미터 = 20,611,090 (STRUCTS L32Q)", lin_ * 24 + full_ * 8 + 2 * H_ * 8 + H_ * 8 * 18 + 18 == 20611090, f"{lin_} {full_}")

BASE_CFG = dict(force_lora=True, h3_expect=EXPECT, h3_smoke_limit=64,
                h3_fake_probe=dict(P1=5.0, P2=6.0, P3=8.0, P4=5.0, P5=7.0, P6=9.0, P7=6.5), h3_fake_oom=["P6"],
                h3_fake_s_per_step=dict(P1=4.8, P2=4.0, P3=4.5, P4=5.7, P5=4.1, P6=3.0, P7=4.3), h6c_infer_rows_per_s=1e9,
                stage1_budget_h=10.0)
# 예산 식: (8 + 2700) x 4 / 3600 x 1.1 = 3.31시간 <= main_budget_h 14.0 -> stage1_frac 1.0, 8스텝
TAG = "v18h8"


def run(tag, cfg=None):
    wd, od = WORK / f"{tag}_work", WORK / f"{tag}_out"
    e = dict(os.environ, H6C_ROOT=str(R), NTL_BASE_MODEL=str(TXT), NTL_CFG=json.dumps(dict(BASE_CFG, **(cfg or {}))), NTL_WORK=str(wd), NTL_OUT=str(od),
             OMP_NUM_THREADS="1", TOKENIZERS_PARALLELISM="false", HF_HUB_OFFLINE="1", PYTHONUNBUFFERED="1")
    e.pop("NTL_STOP_AT", None)
    t = time.time()
    p = subprocess.run([PY, "-W", "ignore", str(RP), "--stage", "main"], capture_output=True, text=True, env=e)
    txt = p.stdout + p.stderr
    (WORK / f"{tag}.log").write_text(txt)
    print(f"--- {tag}: 종료 코드 {p.returncode}, {time.time() - t:.0f}초, 로그 {WORK / (tag + '.log')}", flush=True)
    for pat in (r"^T[23] .*", r"^LoRA 층 .*", r"^H8x .*", r"^H11 .*", r"^== H8 .*", r"^H8 .*", r"^\[stage1-val\].*", r"^\[stage1\] 체크포인트.*",
                r"^\[probe\] (고른 설정|멈춤).*", r"^Traceback.*", r"^\w*Error.*"):
        for line in re.findall(pat, txt, re.M):
            print("   ", line[:300], flush=True)
    return p.returncode, txt, wd, od


# E. 예산 넘음
rc, E, wd, od = run("E_budget_stop", dict(main_budget_h=0.1))
check("E 종료 코드 5, BUDGET STOP, BUDGET FRAC 줄 없음, 체크포인트 없음", rc == 5 and "== H8 BUDGET STOP ==" in E and "== H8 BUDGET FRAC" not in E
      and not (wd / f"ntl_lora_{TAG}_stage1_ckpt.pt").exists(), f"rc {rc}")
check("E T3 230,950행, 행 md5 = H3m True", "230,950행 (기대 230,950)" in E and "행 md5 = H3m 58d29eed… True" in E)
check("E 시작 줄 H8x (27B 앞 32층·깊이 8개, 예산 0.1)", "H8x: Qwen3.8-27B 앞 32층 깊이 [2, 5, 7, 9, 14, 19, 24, 32], R23·R1′ 출구·발산 멈춤, 예산 0.1시간" in E)
check("E T2 -> True (qwen3_5_text·64→32·LoRA·학습 파라미터·누락 0·남는 키 0), 몸통 Qwen3_5TextModel, layer_types 32개",
      re.search(r"^T2 .*몸통 Qwen3_5TextModel / layer_types 32개 .*-> True", E, re.M) is not None, re.findall(r"^T2 .*", E, re.M)[:1])
check("E LoRA 종류별: q·k·v·o 각 8, in_proj_qkv·in_proj_z·out_proj 각 24",
      re.search(r"종류별 \{'q_proj': 8, 'k_proj': 8, 'v_proj': 8, 'o_proj': 8, 'in_proj_qkv': 24, 'in_proj_z': 24, 'out_proj': 24\}", E) is not None)
check("E 선형 어텐션 빠른 길 기록 줄", re.search(r"^H8x 선형 어텐션 빠른 길: \{'fla': (True|False), 'causal_conv1d': (True|False), 'kernels': (True|False)\}", E, re.M) is not None)
check("E 토크나이저 접두 248044가 모든 입력의 첫 토큰, 구분 [271]", "접두 248044이 모든 입력의 첫 토큰 True" in E and "구분 [271]" in E)


def curve(wd):
    return [json.loads(l) for l in open(wd / f"ntl_lora_{TAG}_stage1_val.jsonl")]


GOOD = {"1": 0.10, "4": 0.20, "5": 0.60}
# P. 모두 통과
rc, P_, wd, od = run("P_pass", dict(h8x_smoke_fake_ba=GOOD, h11_smoke_fake_val_loss={"1": 3.0, "2": 2.9, "3": 2.8, "4": 2.7, "5": 2.6}, h3_smoke_stop_step=5))
ck = torch.load(wd / f"ntl_lora_{TAG}_stage1_ckpt.pt", map_location="cpu", weights_only=False) if (wd / f"ntl_lora_{TAG}_stage1_ckpt.pt").exists() else None
check("P R1′ 점 4 계속, R23 점 5 계속, 발산 5번 계속, CURVE STOP 없음, 종료 코드 1, 체크포인트 5/8",
      rc == 1 and "H8x R1′ 50% 출구: 점 4 BA 0.2000 vs 점 1 BA 0.1000 + 0.04 = 0.1400 -> 계속" in P_
      and re.search(r"^H8 곡선 점검 점 5/8 .*BA 0.6000 vs H3m 0.5407 - 0.01 = 0.5307 -> 계속", P_, re.M) is not None
      and len(re.findall(r"^H11 발산 점검 점 \d/8 .*-> 계속", P_, re.M)) == 5 and "CURVE STOP" not in P_
      and ck is not None and (ck["step"], ck["n_steps"]) == (5, 8), f"rc {rc} ck {None if ck is None else (ck['step'], ck['n_steps'])}")
check("P 곡선 파일 BA·손실이 덮어쓴 값", [round(p["val_ba"], 4) for p in curve(wd)][0] == 0.1 and [p["val_loss"] for p in curve(wd)] == [3.0, 2.9, 2.8, 2.7, 2.6],
      [(round(p["val_ba"], 3), p["val_loss"]) for p in curve(wd)])

# X1. R1′
rc, X1, wd, od = run("X1_exit50", dict(h8x_smoke_fake_ba={"1": 0.30, "4": 0.32}))
check("X1 점 4 R1′ CURVE STOP(6)", rc == 6 and "== H8 CURVE STOP == H8x R1′ 점 4 BA 0.3200 < 0.3400" in X1, f"rc {rc}")
g = json.load(open(od / "h8x_gpu_main.json"))
check("X1 gpu json H8x_exit50 ok False, tag v18h8, keep 32, lr 1e-4, warmup 10%, 예산 14.0, frac 1.0, given 없음",
      g["checks"].get("H8x_exit50", {}).get("ok") is False and g["cfg"]["lora_file_tag"] == TAG and g["cfg"]["keep_layers"] == 32
      and g["cfg"]["stage1_lr"] == 1e-4 and g["cfg"]["h8b_stage1_warmup_frac"] == 0.10 and g["cfg"]["main_budget_h"] == 14.0
      and g["cfg"]["stage1_frac"] == 1.0 and g["cfg"]["h11_train_ema_given"] is None, g["checks"].get("H8x_exit50"))

# X2. R23
rc, X2, wd, od = run("X2_r23", dict(h8x_smoke_fake_ba={"1": 0.10, "4": 0.20, "5": 0.52}))
check("X2 점 4 R1′ 계속, 점 5 R23 CURVE STOP(6)", rc == 6 and "-> 계속" in X2 and "== H8 CURVE STOP == 점 5 BA 0.5200 < 0.5307" in X2, f"rc {rc}")

# D. 발산 (학습 EMA도 오름)
rc, D, wd, od = run("D_div", dict(h8x_smoke_fake_ba=GOOD, h11_smoke_fake_val_loss={"1": 3.0, "2": 2.5, "3": 2.6, "4": 2.7},
                                    h11_smoke_fake_train_ema={"1": 2.3, "2": 2.0, "3": 2.1, "4": 2.2}))
check("D 점 4 R1′ 계속 뒤 발산(두 점 연속 오름 + 50% > 25%, 학습 EMA 오름) CURVE STOP(6)",
      rc == 6 and "== H8 CURVE STOP == H11 발산 점 4" in D and "두 점 연속 오름 2.5000 -> 2.6000 -> 2.7000" in D and "H8x R1′ 50% 출구: 점 4 BA 0.2000" in D, f"rc {rc}")
hs = [re.findall(r"H6c 배치 순서 해시: .* -> (\w+)", t) for t in (P_, X1, X2, D)]
check("P·X1·X2·D 배치 순서 해시 같음", all(h == hs[0] for h in hs) and len(hs[0]) == 1, hs)

print(f"### H8x SMOKE {'통과' if ok else '실패'} | {time.time() - T0:.0f}초", flush=True)
sys.exit(0 if ok else 1)
