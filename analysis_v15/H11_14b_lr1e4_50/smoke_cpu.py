"""실험 v15-H11 CPU smoke: H8b에서 바뀐 경로만 봅니다(작은 가짜 Qwen3, 1코어, 숫자는 의미 없음). H8 smoke_cpu.py를 줄인 것.
나머지 경로(이어 하기, VM STOP, Stage 2 5 fold, fp16 점검)는 H8 smoke(analysis_v15/H8_14b_bf16/logs/smoke_cpu.log, 통과)와 같은 코드입니다.
Stage 1은 실제 풀 전체로 T3(230,950행, 행 md5 = H3m)를 본 뒤 64행으로 자름 -> 4 x 2(가짜 탐침 P2)로 8스텝, 곡선 점 j = 스텝.
순서 (모두 --stage main, 실행마다 따로 만든 작업 폴더):
  E. 예산 0.1시간 -> 0.7로 줄이지 않고(BUDGET FRAC 줄 없음) "== H8 BUDGET STOP ==" 종료 코드 5
  B1. 곡선 기준 높게(점 2·4 = 2.0) -> 점 2(25%)는 "기록만 하고 계속", 점 4(50%)에서 "== H8 CURVE STOP ==" 종료 코드 6
  B2. 점 2 = 2.0, 점 4 = -1.0 -> 점 2 기록만, 점 4 계속, 5스텝에서 smoke 끊음(종료 코드 1, 체크포인트 5/8), CURVE STOP 없음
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
RP = R / "analysis_v15/H11_14b_lr1e4_50/train_h11_run.py"
shutil.copy2(RUNPY, RP)
TOK_MD5 = {"tokenizer.json": "3f99a313c3754208a7f3acfccadc53cd", "tokenizer_config.json": "5a655ca7878bcd7dd398020de8f7df9b"}  # H6 PC 설계 2.1절
for f, m in TOK_MD5.items():
    check(f"토크나이저 {f} md5 = H6 PC 설계 2.1절", md5(TOKD / f) == m, md5(TOKD / f))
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
    for pat in (r"^T3 .*", r"^== H8 .*", r"^H8 .*", r"^\[stage1-val\].*", r"^\[stage1\] 체크포인트.*", r"^\[probe\] (고른 설정|멈춤).*", r"^Traceback.*", r"^\w*Error.*"):
        for line in re.findall(pat, txt, re.M):
            print("   ", line[:300], flush=True)
    return p.returncode, txt, wd, od


# E. 예산 넘음 -> 0.7로 줄이지 않고 BUDGET STOP
rc, E, wd, od = run("E_budget_stop", dict(main_budget_h=0.1))
check("E 종료 코드 5, BUDGET STOP, BUDGET FRAC 줄 없음, 체크포인트 없음", rc == 5 and "== H8 BUDGET STOP ==" in E and "== H8 BUDGET FRAC" not in E
      and not (wd / "ntl_lora_v15h11_stage1_ckpt.pt").exists(), f"rc {rc}")
check("E T3 230,950행, 행 md5 = H3m True", "230,950행 (기대 230,950)" in E and "행 md5 = H3m 58d29eed… True" in E)
check("E 시작 줄 H11 (예산 7.0 기본값을 0.1로 덮음)", "H11: 곡선 멈춤은 50% 점만, 예산 0.1시간" in E)

# B1. 25% 기준 아래 -> 기록만, 50% 기준 아래 -> 멈춤
rc, B1, wd, od = run("B1_25rec_50stop", dict(h8_curve_stop={"2": 2.0, "4": 2.0, "margin": 0.03}))
check("B1 점 2 기록만·계속, 점 4 CURVE STOP(6), stage1_frac 1.0 8스텝", rc == 6 and re.search(r"^H8 곡선 점검 점 2/8 .*기준 아래, 기록만 하고 계속", B1, re.M) is not None
      and re.search(r"^H8 곡선 점검 점 4/8 .*-> 멈춤$", B1, re.M) is not None and "== H8 CURVE STOP == 점 4" in B1 and "== H8 CURVE STOP == 점 2" not in B1
      and "== H8 BUDGET FRAC" not in B1, f"rc {rc}")
g = json.load(open(od / "h11_gpu_main.json"))
hc = g["checks"].get("H8_curve", {})
check("B1 h11_gpu_main.json 곡선 기록: 점 2 ok False record_only True, 점 4 ok False record_only False, tag v15h11, lr 1e-4, warmup 10%",
      hc.get("2", {}).get("record_only") is True and hc["2"]["ok"] is False and hc.get("4", {}).get("record_only") is False and hc["4"]["ok"] is False
      and g["cfg"]["lora_file_tag"] == "v15h11" and g["cfg"]["stage1_lr"] == 1e-4 and g["cfg"]["h8b_stage1_warmup_frac"] == 0.10
      and g["cfg"]["stage1_frac"] == 1.0 and g["cfg"]["h8_frac_fallback"] is None, hc)
pts = [json.loads(l) for l in open(wd / "ntl_lora_v15h11_stage1_val.jsonl")]
check("B1 곡선 jsonl 점 스텝 1~4", [p["step"] for p in pts] == [1, 2, 3, 4], [p["step"] for p in pts])

# B2. 25% 기록만, 50% 통과 -> 계속 (5스텝에서 smoke 끊음)
rc, B2, wd, od = run("B2_25rec_50pass", dict(h8_curve_stop={"2": 2.0, "4": -1.0, "margin": 0.03}, h3_smoke_stop_step=5))
import torch
ck = torch.load(wd / "ntl_lora_v15h11_stage1_ckpt.pt", map_location="cpu", weights_only=False) if (wd / "ntl_lora_v15h11_stage1_ckpt.pt").exists() else None
check("B2 점 2 기록만, 점 4 계속, CURVE STOP 없음, 5스텝에서 끊음(종료 코드 1, 체크포인트 5/8)", rc == 1 and re.search(r"^H8 곡선 점검 점 2/8 .*기록만 하고 계속", B2, re.M) is not None
      and re.search(r"^H8 곡선 점검 점 4/8 .*-> 계속$", B2, re.M) is not None and "CURVE STOP" not in B2 and ck is not None and (ck["step"], ck["n_steps"]) == (5, 8),
      f"rc {rc} ck {None if ck is None else (ck['step'], ck['n_steps'])}")
hA = re.findall(r"H6c 배치 순서 해시: .* -> (\w+)", B1)
hB = re.findall(r"H6c 배치 순서 해시: .* -> (\w+)", B2)
check("B1·B2 배치 순서 해시 같음", hA == hB and len(hA) == 1, (hA, hB))

print(f"### H11 SMOKE {'통과' if ok else '실패'} | {time.time() - T0:.0f}초", flush=True)
sys.exit(0 if ok else 1)
