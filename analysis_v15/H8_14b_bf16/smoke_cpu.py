"""실험 v15-H8 CPU smoke: 실행 사본 train_h8_run.py를 작은 가짜 Qwen3로 돌려 코드 경로만 봅니다(숫자는 의미 없음, 1코어).
CPU에서는 bf16 GPU 경로(백본 bf16 읽기, T2 dtype 점검, 메모리 한도)를 돌릴 수 없습니다. 그 경로는 VM 1의 T2·T6·T7 줄이 봅니다.

- 가짜 저장소 뿌리(H6C_ROOT): oof_v4·oof_v10·대회 데이터·Open Pool 고정판을 심볼릭 링크로. 실행 사본은 그 안에 복사.
- 작은 모델: out/v12/H4/cpu_check/tiny_qwen3(무작위 Qwen3Model 18층, hidden 32) + 실제 Qwen3-14B-Base 토크나이저(revision 0b0bd373).
- Stage 1은 실제 풀 전체로 T3(230,950행, 행 md5 = H3m 58d29eed…)를 본 뒤 64행으로 자름(h3_smoke_limit). 가짜 탐침 값(P6은 가짜 OOM)으로 P2(4 x 2)를 고름.
순서 (모두 --stage main):
  E. 예산 0.1시간 -> frac 0.7로도 넘음 -> "== H8 BUDGET STOP ==" 종료 코드 5 (따로 만든 작업 폴더)
  A. 예산 3.3085시간 -> 1.0은 넘고 0.7은 맞음 -> "== H8 BUDGET FRAC 0.7 ==", Stage 1 6스텝 중 2스텝에서 끊음 -> 체크포인트 2/6, FAIL(1), probe.json stage1_frac 0.7
  B. 곡선 기준 높게(점 4 = 2.0) -> probe.json의 frac 0.7을 읽고 이어 함 -> 점 4(스텝 3)에서 "== H8 CURVE STOP ==" 종료 코드 6
  C. 곡선 기준 낮게, NTL_STOP_AT 5분 뒤(멈춤 여유 0), fold 필요 분 1000 -> Stage 1 끝(곡선), fold 0 앞에서 "== H8 VM STOP ==" 종료 코드 3
  D. NTL_STOP_AT 없음 -> fold 0~4 -> oof.npz (2699 x 18), test (3 x 18), fp16 추론 점검 줄·h8_fp16_check.npz, "== H8 MAIN GPU DONE =="
  배치 순서 해시 줄이 A·B·C에서 같음.
사용: <python> -I smoke_cpu.py <실행 사본 .py> <작업 폴더(새 폴더)> <토크나이저 폴더>
"""
import hashlib, json, os, re, shutil, subprocess, sys, time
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


def md5(p):
    return hashlib.md5(Path(p).read_bytes()).hexdigest()


# 0. 가짜 저장소 뿌리
R = WORK / "root"
for rel in ("analysis_v4/oof_v4.npz", "analysis_v10/oof_v10.npz", "data/name-that-llm", "data/open-pool/ntl_open_pool.parquet"):
    (R / rel).parent.mkdir(parents=True, exist_ok=True)
    os.symlink(ROOT / rel, R / rel)
(R / "analysis_v15/H8_14b_bf16").mkdir(parents=True)
RP = R / "analysis_v15/H8_14b_bf16/train_h8_run.py"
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
print(f"작은 모델 hidden {H}, 층 {L}, 헤드 {nq}(KV {nkv}) -> 기대 학습 파라미터 {n_tr:,}", flush=True)

# 가짜 탐침: P2 4.0 s/스텝(P5 4.1은 5% 안이지만 동률 순서상 P2), P6 가짜 OOM. 예측 행/초는 아주 크게(예측 시간 ~0)
BASE_CFG = dict(force_lora=True, h3_expect=EXPECT, h3_smoke_limit=64,
                h3_fake_probe=dict(P1=5.0, P2=6.0, P3=8.0, P4=5.0, P5=7.0, P6=9.0, P7=6.5), h3_fake_oom=["P6"],
                h3_fake_s_per_step=dict(P1=4.8, P2=4.0, P3=4.5, P4=5.7, P5=4.1, P6=3.0, P7=4.3), h6c_infer_rows_per_s=1e9,
                h8_curve_stop={"2": -1.0, "4": -1.0, "margin": 0.03},
                stage1_budget_h=10.0)  # smoke 예산(3.3085) - (Stage 2 3.0 + 0.5)이 음수라 Stage 1 시간 예산은 따로 줌 (첫 smoke 실패 원인)
# 예산 식 (탐침 P2 4.0 s/스텝, 64행 -> Stage 1 8스텝(frac 0.7이면 6), Stage 2 5 fold x 540스텝, r 1.10):
#   1.0: (8 + 2700) x 4 / 3600 x 1.1 = 3.30978시간, 0.7: (6 + 2700) x 4 / 3600 x 1.1 = 3.30733시간 -> 한도 3.3085면 1.0만 넘음
BUDGET_A = 3.3085
OUTD = R / "out/v15/H8"
W = OUTD / "run_main"
CK = W / "ntl_lora_v15h8_stage1_ckpt.pt"


def run(tag, cfg=None, env=None):
    e = dict(os.environ, H6C_ROOT=str(R), NTL_BASE_MODEL=str(TINY), NTL_CFG=json.dumps(dict(BASE_CFG, **(cfg or {}))),
             OMP_NUM_THREADS="1", TOKENIZERS_PARALLELISM="false", HF_HUB_OFFLINE="1", PYTHONUNBUFFERED="1")
    e.pop("NTL_STOP_AT", None)
    e.update(env or {})
    t = time.time()
    p = subprocess.run([PY, "-W", "ignore", str(RP), "--stage", "main"], capture_output=True, text=True, env=e)
    txt = p.stdout + p.stderr
    (WORK / f"{tag}.log").write_text(txt)
    print(f"--- {tag}: 종료 코드 {p.returncode}, {time.time() - t:.0f}초, 로그 {WORK / (tag + '.log')}", flush=True)
    for pat in (r"^T3 .*", r"^\[stage1\] H6c .*", r"^== H8 .*", r"^H8 .*", r"^\[stage1\] 체크포인트.*", r"^\[stage1\] 시간 예산.*", r"^H6c seed .*",
                r"^\[probe\] (고른 설정|멈춤|P6).*", r"^합친 OOF BA.*", r"^Traceback.*", r"^\w*Error.*"):
        for line in re.findall(pat, txt, re.M):
            print("   ", line[:300], flush=True)
    return p.returncode, txt


def ck():
    import torch
    d = torch.load(CK, map_location="cpu", weights_only=False)
    return d["step"], d["n_steps"], d["frac"]


# E. 예산 0.1시간 -> 멈춤 (따로 만든 작업 폴더)
WE, OE = WORK / "e_work", WORK / "e_out"
rc, E = run("E_budget_stop", dict(main_budget_h=0.1), env=dict(NTL_WORK=str(WE), NTL_OUT=str(OE)))
check("E 종료 코드 5, BUDGET FRAC 0.7 줄(그래도 넘음), BUDGET STOP, 체크포인트 없음", rc == 5 and "== H8 BUDGET STOP ==" in E and "그래도 넘음" in E
      and not (WE / "ntl_lora_v15h8_stage1_ckpt.pt").exists(), f"rc {rc}")
check("E T3 230,950행, 행 md5 = H3m True", "230,950행 (기대 230,950)" in E and "행 md5 = H3m 58d29eed… True" in E)
check("E P6 가짜 OOM 처리", re.search(r"^\[probe\] P6 .*OOM True", E, re.M) is not None)

# A. 1.0은 넘고 0.7은 맞음 -> 0.7로 시작, 2스텝에서 끊음
rc, A = run("A_first_frac07", dict(main_budget_h=BUDGET_A, h3_smoke_stop_step=2))
check("A BUDGET FRAC 0.7(맞음), 탐침 P2, 종료 코드 1, 체크포인트 2/6 frac 0.7", rc == 1 and "== H8 BUDGET FRAC 0.7 ==" in A and "맞음, 이 값으로 시작" in A
      and "[probe] 고른 설정: P2" in A and CK.exists() and ck() == (2, 6, 0.7), f"rc {rc} {ck() if CK.exists() else None}")
pj = json.load(open(W / "probe.json"))
check("A probe.json stage1_frac 0.7, h8_frac_auto 기록, 후보 7개", pj.get("stage1_frac") == 0.7 and (pj.get("h8_frac_auto") or {}).get("fits") is True
      and len(pj["candidates"]) == 7, pj.get("h8_frac_auto"))
hA = re.findall(r"H6c 배치 순서 해시: .* -> (\w+)", A)
check("A T6 점검 되살림(grad_ckpt·grad_norm_pos·attn_pos)", re.search(r"^\[stage1\] T6 .*-> True", A, re.M) is not None)

# B. 곡선 멈춤
rc, B = run("B_curve_stop", dict(main_budget_h=BUDGET_A, h8_curve_stop={"2": 2.0, "4": 2.0, "margin": 0.03}))
hB = re.findall(r"H6c 배치 순서 해시: .* -> (\w+)", B)
check("B probe.json frac 0.7 읽음, 이어 하기 2/6, 곡선 점 4에서 CURVE STOP(6)", rc == 6 and "probe.json의 stage1_frac 0.7을 씁니다" in B
      and "체크포인트에서 이어 하기: 2/6" in B and "== H8 CURVE STOP == 점 4" in B and "-> 멈춤" in B, f"rc {rc}")

# C. Stage 1 끝, fold 0 앞에서 VM STOP
rc, C = run("C_vmstop_before_fold0", dict(main_budget_h=BUDGET_A, h6c_stop_margin_min=0),
            env=dict(NTL_STOP_AT=str(int(time.time()) + 300), H6C_FOLD_MIN_CPU="1000"))
hC = re.findall(r"H6c 배치 순서 해시: .* -> (\w+)", C)
pts = [json.loads(l) for l in open(W / "ntl_lora_v15h8_stage1_val.jsonl")]
check("C 곡선 점검 계속, Stage 1 완료(6스텝, 앞 70%), fold 0 앞 VM STOP(3)", rc == 3 and "H8 곡선 점검 점 4" in C and "-> 계속" in C and "[stage1] 완료: 6스텝" in C
      and "== H8 VM STOP == seed 42 fold 0 시작 전" in C and (W / "ntl_lora_v15h8_stage1.pt").exists(), f"rc {rc}")
check("C 곡선 점 스텝 {1..6}, 배치 순서 해시 A·B·C 같음", sorted({p["step"] for p in pts}) == [1, 2, 3, 4, 5, 6] and hA == hB == hC and len(hA) == 1, (hA, hB, hC))

# D. 끝까지
rc, D = run("D_main_done", dict(main_budget_h=BUDGET_A))
oz = np.load(OUTD / "oof.npz") if (OUTD / "oof.npz").exists() else None
v4 = np.load(ROOT / "analysis_v4/oof_v4.npz", allow_pickle=True)
check("D MAIN DONE, oof (2699 x 18), test (3 x 18), fold = oof_v4, fold 어댑터 5개", rc == 0 and "== H8 MAIN GPU DONE ==" in D and oz is not None
      and oz["oof"].shape == (2699, 18) and oz["test"].shape == (3, 18) and (oz["fold"] == v4["fold"]).all()
      and all((W / f"ntl_lora_v15h8_fold{k}_s42.pt").exists() for k in range(5)), f"rc {rc}")
g = json.load(open(OUTD / "h8_gpu_main.json"))
fp = g["checks"].get("H8_fp16", {})
check("D fp16 추론 점검 줄·npz·기록(오류 없음)", "H8 fp16 추론 점검 (fold 0 540행" in D and (OUTD / "h8_fp16_check.npz").exists() and fp.get("done") and "error" not in fp
      and fp.get("rows") == 540, fp)
check("D r 1.10, tag v15h8, 곡선 기록 점 4, stage1_frac 0.7", g["cfg"]["h3_speed_ratio"] == 1.1 and g["cfg"]["lora_file_tag"] == "v15h8"
      and set(g["checks"].get("H8_curve", {})) == {"4"} and g["cfg"]["stage1_frac"] == 0.7, (g["cfg"]["stage1_frac"], g["checks"].get("H8_curve")))

print(f"### H8 SMOKE {'통과' if ok else '실패'} | {time.time() - T0:.0f}초", flush=True)
sys.exit(0 if ok else 1)
