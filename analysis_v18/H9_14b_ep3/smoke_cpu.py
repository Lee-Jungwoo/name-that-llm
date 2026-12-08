"""실험 v18-H9 CPU smoke (design.md 7장): v17-H1 smoke_cpu.py 복사. v17-H1과 다른 것(시작 가중치 자리 out/v17/H1·md5, 배치 seed 44, tag v18h9, 끝 점검 문구)과
v17-H1 경로 전체(시작 점검·탐침 복사·R17·Stage 1 끝 점검·이어 하기)를 다시 봅니다. 아래는 v17-H1 판 설명(H11 자리 -> V17H1 자리).
정적 점검 S: 실행 사본 기본 설정(v17_init_path·md5·기대·seed·상한·probe 경로)이 design.md 2장 값인지.
L4 판(design.md 12장): A가 만든 probe를 V17H1 자리에는 P3 8 x 1로(A100 실물과 같게) 둠. B1·B2(A100 길, dropout 0)와
L1(L4: 탐침 P2 4 x 2, probe_l4.json, 2스텝 끊음) -> L2(A100 길 8 x 1로 이어 4스텝 끊음) -> L3(L4로 이어 끝까지) 사슬을 비교: 배치 순서 해시 같음,
Stage 1 가중치·학습 EMA·Stage 2 OOF가 B 사슬과 같음(부동소수 오차 안).
# 1차(7802181) 실패 원인: smoke 틀이 B2에 B1과 다른 산출 폴더를 줘서 B1이 쓴 gpu json(V17_init)을 못 이어 받음. 학습 코드 문제 아님(B1 gpu json에 V17_init ok True 있음). 2차에서 B2 = B1 산출 폴더.
- 작은 모델: 14B처럼 40층인 무작위 Qwen3Model(hidden 32, seed 0, 외부 가중치 없음) -> 앞 27층(T2, 남는 키 143). Stage 1은 실제 풀로 T3를 본 뒤 64행 -> 8스텝, 곡선 점 j = 스텝.
순서 (모두 --stage main):
  A. 시작 가중치 만들기 = 처음부터(v17_init_path·v17_probe_path None, 가짜 탐침) Stage 1 8스텝 -> Stage 1 끝 점검(상한 -1)에서 멈춤:
     "v17-H1 Stage 1 끝 점검 … 멈춤", "== H8 CURVE STOP == v17-H1 Stage 1 끝", 종료 코드 6, Stage 1 가중치는 저장, fold 가중치 0개.
     A의 Stage 1 가중치·probe.json을 smoke 뿌리의 out/v15/H11/run_main/ntl_lora_v15h11_stage1.pt·probe.json 자리에 둠(= 본 실행의 H11 파일 자리).
  E. 시작 점검 어긋남(기대 BA 0.999) -> "v17-H1 시작 가중치 … -> False", AssertionError, Stage 1 스텝 줄 없음.
  C. R17: 검증 손실 2.5, 2.6, 2.7, 2.8 + 학습 EMA 오름 -> 점 3의 '두 점 연속 오름'은 "50% 전은 기록만"으로 계속, 점 4에서 CURVE STOP(6).
  B1. 본 경로: 시작 가중치(md5·시작 점검 BA = A 끝 BA) + H11 probe 복사(탐침 줄 없음) + lr 5e-5·warmup 5%·배치 seed 43 -> 4스텝에서 smoke 끊음(체크포인트 4/8).
  B2. 같은 작업 폴더에서 이어 하기 -> 시작 가중치를 다시 읽지 않음 -> Stage 1 끝 점검 "Stage 2로 계속" -> Stage 2 fold 0~4 s42 -> 합치기 -> fp16 점검 -> DONE.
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
(R / "analysis_v18/H9_14b_ep3").mkdir(parents=True)
import numpy as np
import torch
from transformers import Qwen3Config, Qwen3Model
RP = R / "analysis_v18/H9_14b_ep3/train_v18h9_run.py"
shutil.copy2(RUNPY, RP)
_src = RP.read_text(encoding="utf-8")
for k, v in (('v17_init_path="out/v17/H1/run_main/ntl_lora_v17h1_stage1.pt"', None), ('v17_init_md5="2870ce631362d9044d1a2746fd5719e4"', None),
             ('v17_init_expect={"loss": 1.0191, "ba": 0.6222, "tol": 0.02}', None), ('v17_probe_path="out/v17/H1/run_main/probe.json"', None),
             ('v17_probe_md5="a6b4f076b4d1a776f3c314eb58e21993"', None), ('v17_stage1_batch_seed=44,', None), ('v17_stage1_end_max_loss=1.0191,', None),
             ('stage1_lr=5e-5,', None), ('h8b_stage1_warmup_frac=0.05,', None), ('stage1_budget_h=8.0,', None), ('lora_file_tag="v18h9",', None),
             ('str(ROOT / "out/v18/H9/run_main")', None), ('OUT_DIR / "v18h9_gpu_main.json"', None), ('v18_order_bs=8,', None),
             ('v18_l4={"cands": ["P2"], "max_gib": 21.0, "budget_mult": 1.2, "probe_file": "probe_l4.json", "predict_bs": 4},', None), ('torch.cuda.empty_cache()\n    ids_list, starts = tokenize_all(tok, texts)', None), ('v18_force_gpu=None,', None)):
    check(f"S 실행 사본 기본 설정 {k}", _src.count(k) == 1)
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
EXPECT = dict(model_type="qwen3", hidden_size=H, num_hidden_layers=L, keep=27, n_linear4bit=0, n_lora=108, n_trainable=n_tr, missing=0, unexpected=13 * 11)
print(f"작은 모델 hidden {H}, 층 {L} -> 앞 27층, 기대 학습 파라미터 {n_tr:,}, 남는 키 143(lm_head 없음)", flush=True)

BASE_CFG = dict(force_lora=True, h3_expect=EXPECT, h3_smoke_limit=64,
                h3_fake_probe=dict(P1=5.0, P2=6.0, P3=8.0, P4=5.0, P5=7.0, P6=9.0, P7=6.5), h3_fake_oom=["P6"],
                h3_fake_s_per_step=dict(P1=4.8, P2=4.0, P3=4.5, P4=5.7, P5=4.1, P6=3.0, P7=4.3), h6c_infer_rows_per_s=1e9,
                stage1_budget_h=10.0)
DOWN = {str(j): 3.0 - 0.1 * j for j in range(1, 9)}  # 작은 모델의 실제 검증 손실이 발산 규칙에 걸리지 않게 줄어드는 값


def run(tag, cfg=None, wd=None, od=None):
    wd, od = wd or WORK / f"{tag}_work", od or WORK / f"{tag}_out"  # 이어 하기(B2)는 B1과 같은 폴더 = VM이 gpu json·작업 폴더를 되돌려 받는 것과 같음
    e = dict(os.environ, H6C_ROOT=str(R), NTL_BASE_MODEL=str(TINY), NTL_CFG=json.dumps(dict(BASE_CFG, **(cfg or {}))), NTL_WORK=str(wd), NTL_OUT=str(od),
             OMP_NUM_THREADS="1", TOKENIZERS_PARALLELISM="false", HF_HUB_OFFLINE="1", PYTHONUNBUFFERED="1")
    e.pop("NTL_STOP_AT", None)
    t = time.time()
    p = subprocess.run([PY, "-W", "ignore", str(RP), "--stage", "main"], capture_output=True, text=True, env=e)
    txt = p.stdout + p.stderr
    (WORK / f"{tag}.log").write_text(txt)
    print(f"--- {tag}: 종료 코드 {p.returncode}, {time.time() - t:.0f}초, 로그 {WORK / (tag + '.log')}", flush=True)
    for pat in (r"^== H8 시작 .{0,160}", r"^T[23] .*", r"^v17-H1 .*", r"^탐침 결과를 씁니다.*", r"^H11 .*", r"^== H8 .*", r"^\[stage1-val\].*", r"^\[stage1\] (체크포인트|H6c 배치).*",
                r"^\[probe\] (고른 설정|멈춤).*", r"^Traceback.*", r"^\w*Error.*"):
        for line in re.findall(pat, txt, re.M):
            print("   ", line[:300], flush=True)
    return p.returncode, txt, wd, od


# A. 시작 가중치 만들기(처음부터) + Stage 1 끝 점검 멈춤
rc, A, wa, oa = run("A_init_endstop", dict(v17_init_path=None, v17_probe_path=None, v17_stage1_end_max_loss=-1.0, h11_smoke_fake_val_loss=DOWN))
st_a, pr_a, cv_a = wa / "ntl_lora_v18h9_stage1.pt", wa / "probe.json", wa / "ntl_lora_v18h9_stage1_val.jsonl"
check("A 종료 코드 6, Stage 1 끝 점검 멈춤 줄, CURVE STOP v17-H1 줄", rc == 6 and re.search(r"^v17-H1 Stage 1 끝 점검: .* -> 멈춤", A, re.M) is not None
      and re.search(r"^== H8 CURVE STOP == v17-H1 Stage 1 끝 검증 손실 .* > 앞 epoch 끝 -1\.0", A, re.M) is not None, f"rc {rc}")
check("A 탐침을 함([probe] 고른 설정), 시작 가중치 줄 없음", re.search(r"^\[probe\] 고른 설정", A, re.M) is not None and "v17-H1 시작 가중치" not in A)
check("A Stage 1 가중치·probe.json 있음, fold 가중치 0개", st_a.exists() and pr_a.exists() and not list(wa.glob("ntl_lora_v18h9_fold*")))
ga = json.load(open(oa / "v18h9_gpu_main.json"))
check("A gpu json V17_end ok False", ga["checks"].get("V17_end", {}).get("ok") is False, ga["checks"].get("V17_end"))
last_a = [json.loads(l) for l in open(cv_a)][-1]
A_BA = float(last_a["val_ba"])
H11W = R / "out/v17/H1/run_main"  # v18-H9: 시작 가중치 자리 = V17H1
H11W.mkdir(parents=True)
shutil.copy2(st_a, H11W / "ntl_lora_v17h1_stage1.pt")
_pj = json.load(open(pr_a))  # v18-H9: V17H1 자리 probe는 실물처럼 P3 8 x 1 (A의 가짜 탐침은 P2 4 x 2를 고름)
check("A 탐침이 P2 4 x 2를 고름(순서 배치 8로 처음부터)", _pj.get("chosen") == "P2" and (_pj["batch_size"], _pj["grad_accum"]) == (4, 2), (_pj.get("chosen"), _pj.get("batch_size"), _pj.get("grad_accum")))
_pj.update(chosen="P3", batch_size=8, grad_accum=1, lora_grad_ckpt=True)
json.dump(_pj, open(H11W / "probe.json", "w"), ensure_ascii=False, indent=1)
M_INIT, M_PROBE = md5(st_a), md5(H11W / "probe.json")
print(f"A 끝 점 BA {A_BA:.4f}(실제) -> 시작 가중치 md5 {M_INIT}, probe md5 {M_PROBE}", flush=True)
INIT_CFG = dict(v17_init_md5=M_INIT, v17_probe_md5=M_PROBE, v17_init_expect={"ba": A_BA, "tol": 1e-6})

# E. 시작 점검 어긋남 -> 멈춤
rc, E, _, _ = run("E_init_mismatch", dict(INIT_CFG, v17_init_expect={"ba": 0.999, "tol": 1e-6}, h11_smoke_fake_val_loss=DOWN))
check("E 종료 코드 != 0, 시작 가중치 줄 -> False, AssertionError v17-H1 시작 점검 실패, Stage 1 스텝 줄 없음",
      rc != 0 and re.search(r"^v17-H1 시작 가중치 .* -> False", E, re.M) is not None and "v17-H1 시작 점검 실패" in E and re.search(r"^\[stage1\] \d+/", E, re.M) is None, f"rc {rc}")

# C. R17: 점 3의 두 점 연속 오름은 기록만, 점 4에서 멈춤
rc, C, _, _ = run("C_r17", dict(INIT_CFG, h11_smoke_fake_val_loss={"1": 2.5, "2": 2.6, "3": 2.7, "4": 2.8},
                                h11_smoke_fake_train_ema={"1": 1.0, "2": 2.0, "3": 3.0, "4": 4.0}))
check("C 점 3: 두 점 연속 오름 -> '50% 전은 기록만' 줄, 점 3 계속", re.search(r"^H11 발산 점검 점 3: .*50% 전은 기록만", C, re.M) is not None
      and re.search(r"^H11 발산 점검 점 3/8 .* -> 계속", C, re.M) is not None)
check("C 점 4에서 CURVE STOP(두 점 연속 오름), 종료 코드 6", rc == 6 and re.search(r"^== H8 CURVE STOP == H11 발산 점 4: .*두 점 연속 오름", C, re.M) is not None, f"rc {rc}")

# B1. 본 경로 4스텝에서 끊음
wb = WORK / "B_work"
rc, B1, _, ob = run("B1_init_cut4", dict(INIT_CFG, lora_dropout=0.0, h3_smoke_stop_step=4, v17_stage1_end_max_loss=10.0, h11_smoke_fake_val_loss=DOWN), wd=wb)
check("B1 시작 줄 v18-H9·시작 가중치 V17H1·seed 44·lr 5e-05·warmup 5%", re.search(r"^== H8 시작 \(v18-H9 셋째 epoch\) \(v17-H1: 시작 가중치 out/v17/H1/run_main/ntl_lora_v17h1_stage1\.pt, Stage 1 배치 seed 44, .*Stage 1 lr 5e-05, warmup 5%", B1, re.M) is not None)
check("B1 탐침 안 함: probe 복사 줄·탐침 결과 줄 있음, [probe] P 줄 없음", "v17-H1: 탐침 안 함" in B1 and re.search(r"^탐침 결과를 씁니다", B1, re.M) is not None
      and re.search(r"^\[probe\] P\d", B1, re.M) is None)
check("B1 시작 가중치 md5 확인·시작 점검 BA = A 끝 BA -> True", re.search(rf"^v17-H1 시작 가중치 .*md5 {M_INIT}.*-> True", B1, re.M) is not None)
h = re.findall(r"H6c 배치 순서 해시: seed (\d+) .* -> (\w+)", B1)
check("B1 Stage 1 배치 순서 seed 44, H11 smoke(seed 42) 5bfee905cb21·v17-H1 smoke(seed 43) 337df7d3b8dd 해시와 다름", len(h) == 1 and h[0][0] == "44" and h[0][1] not in ("5bfee905cb21", "337df7d3b8dd"), h)
check("B1 A100 길: probe.json P3 마이크로 배치 8 x 누적 1", re.search(r"^탐침 결과를 씁니다\(.*probe\.json\): P3 마이크로 배치 8 x 누적 1", B1, re.M) is not None)
H_B = h[0][1] if h else None
check("B1 종료 코드 1, 체크포인트 4/8", rc == 1 and re.search(r"^\[stage1\] 체크포인트 저장: 4/8", B1, re.M) is not None, f"rc {rc}")
# B2. 이어 하기 -> 끝까지
rc, B2, _, ob = run("B2_resume_done", dict(INIT_CFG, lora_dropout=0.0, v17_stage1_end_max_loss=10.0, h11_smoke_fake_val_loss=DOWN), wd=wb, od=ob)
check("B2 체크포인트 4/8에서 이어 함, 시작 가중치를 다시 읽지 않음", re.search(r"^\[stage1\] 체크포인트에서 이어 하기: 4/8", B2, re.M) is not None and "v17-H1 시작 가중치" not in B2)
check("B2 Stage 1 끝 점검(앞 epoch 끝과 비교) -> Stage 2로 계속", re.search(r"^v17-H1 Stage 1 끝 점검: .* vs 앞 epoch 끝 10\.0 -> Stage 2로 계속", B2, re.M) is not None)
check("B2 종료 코드 0, MAIN GPU DONE, CURVE·BUDGET STOP 없음", rc == 0 and re.search(r"^== H8 MAIN GPU DONE ==", B2, re.M) is not None
      and "CURVE STOP" not in B2 and "BUDGET STOP" not in B2, f"rc {rc}")
g = json.load(open(ob / "v18h9_gpu_main.json"))
s1 = g["run"]["stage1"]
check("B2 gpu json: lr 5e-5·warmup frac 0.05·Stage 1 warmup 1스텝(int(8 x 0.05) -> 1)·batch_seed 44·tag v18h9·h8_curve_stop None·div_min_j 4·Stage 2 시드 [42]",
      g["cfg"]["stage1_lr"] == 5e-5 and g["cfg"]["h8b_stage1_warmup_frac"] == 0.05 and s1["warmup"] == 1 and s1["lr"] == 5e-5 and s1["batch_seed"] == 44
      and g["cfg"]["lora_file_tag"] == "v18h9" and g["cfg"]["h8_curve_stop"] is None and g["cfg"]["v17_div_min_j"] == 4 and g["cfg"]["lora_stage2_seeds"] == [42],
      {k: s1.get(k) for k in ("lr", "warmup", "batch_seed", "step", "n_steps", "resumed_from")})
check("B2 gpu json V17_init(B1) ok True·V17_end ok True", g["checks"].get("V17_init", {}).get("ok") is True and g["checks"].get("V17_end", {}).get("ok") is True,
      (g["checks"].get("V17_init"), g["checks"].get("V17_end")))
fw = sorted(p.name for p in wb.glob("ntl_lora_v18h9_fold*_s*.pt"))
check("B2 fold 가중치 5개 _s42", fw == [f"ntl_lora_v18h9_fold{k}_s42.pt" for k in range(5)], fw)
oo = np.load(ob / "oof.npz", allow_pickle=True) if (ob / "oof.npz").exists() else None
check("B2 OOF fold = oof_v4 fold True 줄, oof.npz 있음", "OOF fold = oof_v4 fold True" in B2 and oo is not None)
check("B2 fp16 점검 줄", re.search(r"^H8 fp16 추론 점검 .*", B2, re.M) is not None, re.findall(r"^H8 fp16 추론 점검 .{0,120}", B2, re.M)[:1])


# ---- L4 판 사슬 (design.md 12장) ----
import torch as _t
wl, ol = WORK / "L_work", WORK / "L_out"
LC = dict(INIT_CFG, lora_dropout=0.0, v17_stage1_end_max_loss=10.0, h11_smoke_fake_val_loss=DOWN)
rc, L1, _, _ = run("L1_l4_cut2", dict(LC, v18_force_gpu="L4", h3_smoke_stop_step=2), wd=wl, od=ol)
check("L1 L4 탐침: 후보 ['P2'] 21.0GiB, [probe] P2 줄만", "v18-H9 L4 탐침: 후보 ['P2'], 최대 메모리 21.0GiB 이하 -> probe_l4.json" in L1
      and re.search(r"^\[probe\] P2 마이크로 배치 4 x 누적 2", L1, re.M) is not None and re.search(r"^\[probe\] P[13-7] ", L1, re.M) is None)
check("L1 probe_l4.json·probe.json(V17H1 자리 복사, md5) 둘 다 있음", (wl / "probe_l4.json").exists() and (wl / "probe.json").exists() and md5(wl / "probe.json") == M_PROBE)
check("L1 'v18-H9 L4: P2 4 x 2' 줄·Stage 1 예산 줄", re.search(r"^v18-H9 L4: P2 4 x 2 \| .*Stage 1 예산 10\.0 -> 10\.0h \(x 1\.2\)", L1, re.M) is not None,
      re.findall(r"^v18-H9 L4: .{0,200}", L1, re.M)[:1])
check("L1 L4 추론 배치 16 -> 4 줄(design 12.6), 시작 점검 전", "v18-H9 L4: 추론 배치 16 -> 4 (design 12.6)" in L1
      and 0 <= L1.find("v18-H9 L4: 추론 배치 16 -> 4") < L1.find("v17-H1 시작 가중치"))
check("L1 시작 가중치 읽음 -> True", re.search(rf"^v17-H1 시작 가중치 .*md5 {M_INIT}.*-> True", L1, re.M) is not None)
HP = r"H6c 배치 순서 해시: seed (\d+) epoch 0, 마이크로 배치 (\d+) x 누적 (\d+), .* -> (\w+)"
hl1 = re.findall(HP, L1)
check("L1 배치 순서 해시 = B1(A100 8 x 1) 해시, 마이크로 4 x 누적 2", len(hl1) == 1 and hl1[0] == ("44", "4", "2", H_B), (hl1, H_B))
check("L1 T6 마이크로 배치 4 x 누적 2, 종료 코드 1, 체크포인트 2/8", re.search(r"T6 .*마이크로 배치 4 x 누적 2", L1) is not None and rc == 1
      and re.search(r"^\[stage1\] 체크포인트 저장: 2/8", L1, re.M) is not None, f"rc {rc}")
ck1 = _t.load(wl / "ntl_lora_v18h9_stage1_ckpt.pt", map_location="cpu", weights_only=False)
check("L1 체크포인트 order_bs 8·order_bi 2·마이크로 bi 4", (ck1.get("order_bs"), ck1.get("order_bi"), ck1.get("bi"), ck1.get("batch_size")) == (8, 2, 4, 4),
      (ck1.get("order_bs"), ck1.get("order_bi"), ck1.get("bi"), ck1.get("batch_size")))
rc, L2, _, _ = run("L2_a100_resume_cut4", dict(LC, h3_smoke_stop_step=4), wd=wl, od=ol)
check("L2 A100 길: probe.json P3 8 x 1, L4 줄 없음", re.search(r"^탐침 결과를 씁니다\(.*probe\.json\): P3 마이크로 배치 8 x 누적 1", L2, re.M) is not None and "v18-H9 L4" not in L2)
check("L2 체크포인트 2/8에서 이어 함, 순서 배치 2 -> 마이크로 배치 2 (8 x 1), 시작 가중치 다시 안 읽음",
      re.search(r"^\[stage1\] 체크포인트에서 이어 하기: 2/8", L2, re.M) is not None and "v18-H9 순서 배치 8: 체크포인트 순서 배치 2 -> 마이크로 배치 2부터 (마이크로 8 x 누적 1)" in L2
      and "v17-H1 시작 가중치" not in L2)
hl2 = re.findall(HP, L2)
check("L2 배치 순서 해시 = B1 해시, 종료 코드 1, 체크포인트 4/8", len(hl2) == 1 and hl2[0] == ("44", "8", "1", H_B) and rc == 1
      and re.search(r"^\[stage1\] 체크포인트 저장: 4/8", L2, re.M) is not None, (hl2, rc))
rc, L3, _, _ = run("L3_l4_resume_done", dict(LC, v18_force_gpu="L4"), wd=wl, od=ol)
check("L3 L4 추론 배치 16 -> 4 줄(이어 하는 L4 VM도)", "v18-H9 L4: 추론 배치 16 -> 4 (design 12.6)" in L3)
check("L3 저장된 probe_l4.json 씀(탐침 다시 안 함)", "v18-H9 L4: 저장된 probe_l4.json를 씀" in L3 and re.search(r"^\[probe\] P\d", L3, re.M) is None)
check("L3 체크포인트 4/8에서 이어 함, 순서 배치 4 -> 마이크로 배치 8 (4 x 2)", re.search(r"^\[stage1\] 체크포인트에서 이어 하기: 4/8", L3, re.M) is not None
      and "v18-H9 순서 배치 8: 체크포인트 순서 배치 4 -> 마이크로 배치 8부터 (마이크로 4 x 누적 2)" in L3)
check("L3 Stage 1 끝 점검 계속, 종료 코드 0, MAIN GPU DONE", rc == 0 and re.search(r"^v17-H1 Stage 1 끝 점검: .* -> Stage 2로 계속", L3, re.M) is not None
      and re.search(r"^== H8 MAIN GPU DONE ==", L3, re.M) is not None, f"rc {rc}")
check("L3 Stage 2 T4 통과(4 x 2 순서 배치, 스텝 수 = 식)", re.search(r"^T4 stage2-fold0-s42: .* -> True", L3, re.M) is not None, re.findall(r"^T4 stage2-fold0.{0,160}", L3, re.M)[:1])
try:
    sa, sb, sl = (_t.load(p_, map_location="cpu", weights_only=False) for p_ in (st_a, wb / "ntl_lora_v18h9_stage1.pt", wl / "ntl_lora_v18h9_stage1.pt"))
    sa, sb, sl = ((x_.get("state", x_) if isinstance(x_, dict) else x_) for x_ in (sa, sb, sl))
    ks = [k_ for k_ in sb if _t.is_tensor(sb[k_]) and sb[k_].is_floating_point()]
    dmax = max(float((sb[k_] - sl[k_]).abs().max()) for k_ in ks)
    umax = max(float((sb[k_] - sa[k_]).abs().max()) for k_ in ks if k_ in sa)
    check("Stage 1 가중치 L 사슬(4x2 -> 8x1 -> 4x2) = B 사슬(8x1): 최대 |차| <= 1% x 최대 갱신", len(ks) > 0 and umax > 0 and dmax <= 0.01 * umax, f"키 {len(ks)}, 최대 |차| {dmax:.3e}, 최대 갱신 {umax:.3e}")
except Exception as e_:
    check("Stage 1 가중치 L = B 비교", False, repr(e_)[:200])
try:
    gb, gl = (json.load(open(o_ / "v18h9_gpu_main.json")) for o_ in (ob, ol))
    eb, el = gb["run"]["stage1"]["final_loss"], gl["run"]["stage1"]["final_loss"]
    check("Stage 1 학습 EMA(순서 배치마다) L = B", abs(eb - el) <= 1e-4 * max(1.0, abs(eb)), (eb, el))
except Exception as e_:
    check("Stage 1 학습 EMA L = B", False, repr(e_)[:200])
try:
    ob_, ol_ = np.load(ob / "oof.npz", allow_pickle=True), np.load(ol / "oof.npz", allow_pickle=True)
    kk = [k_ for k_ in ob_.files if ob_[k_].dtype.kind == "f" and ob_[k_].ndim == 2][0]
    ag = float((ob_[kk].argmax(1) == ol_[kk].argmax(1)).mean()); dd = float(np.abs(ob_[kk] - ol_[kk]).max())
    check("Stage 2 OOF L(4x2) = B(8x1): argmax 일치 >= 0.98, 최대 |차| < 1e-3", ag >= 0.98 and dd < 1e-3, f"키 {kk}, 일치 {ag:.4f}, 최대 |차| {dd:.3e}")
except Exception as e_:
    check("Stage 2 OOF L = B", False, repr(e_)[:200])

print(f"### v18-H9 SMOKE {'통과' if ok else '실패'} | {time.time() - T0:.0f}초", flush=True)
sys.exit(0 if ok else 1)
