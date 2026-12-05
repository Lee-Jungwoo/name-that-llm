"""v15-R10 CPU smoke (design 5.1): Colab 실행 사본(S1, S2)을 작은 가짜 Qwen3로 돌려 봅니다.
틀: analysis_v15/R3_8b_seed/smoke_cpu.py (실행 사본의 코드 셀을 차례로 exec).

- 모델: out/v12/H4/cpu_check/tiny_qwen3(무작위 작은 Qwen3, 18층, hidden 32)을 작업 폴더로 복사해 씁니다(원본은 그대로).
  토크나이저만 실제 Qwen3-Embedding-8B 것(공식 revision 1d8ad4ca, out/v15/R10/tok/emb, md5 확인)으로 바꿉니다.
  실제 8B는 이 서버에서 돌릴 수 없습니다. 배치 순서 해시도 이 서버(aarch64)에서는 x86 원 로그와 같을 수 없어(v15-R3 design 5.1),
  이 서버에서 계산한 값(r10_expect.json의 fold0_hash_this_server)과 비교합니다. 원 로그와의 비교는 VM의 T6이 합니다.
실행 순서:
  0. S1 실행 사본을 실제 설정(표본 44,984행)으로 시작 셀까지: T3(표본 md5)·T5(토큰 id 해시 = Base 토크나이저 기대값) 통과, 5,623스텝.
     T2b: 작은 모델에서 통과하고, 가중치 하나를 바꾸면 멈추는지.
  A. S1 작은 표본(라벨당 20) 첫 실행: NTL_STOP_AT으로 시간 예산이 몇 초가 되게 해 체크포인트 저장 + "== R10 STAGE1 STOP =="
  B. S1 다시 실행: 체크포인트에서 이어 해 끝까지, Stage 1 가중치, 검증 점 10개, "== R10 STAGE1 DONE =="
  C. S2: Stage 1 가중치를 읽고 fold 0만, 조각 파일, "== R10 STAGE2 DONE ==". C2: NTL_STOP_AT이 가까우면 "== R10 STOP =="
  D. 잘못된 입력: 작은 표본인데 기대값이 실제 값이면 T3에서 멈춤. Stage 1 가중치 없이 S2를 돌리면 시작 셀에서 멈춤
  E. 평가 경로: run_eval.sh(r10_verdict.py + ntl_eval.py 네 번)가 작은 모델 산출물로 끝까지 돎
사용: <python> -I smoke_cpu.py <실행 사본 폴더(v15r10_S1.ipynb, v15r10_S2.ipynb)> <작업 폴더(새 폴더)>
"""
import contextlib, hashlib, io, json, os, re, shutil, subprocess, sys, time
from pathlib import Path

import numpy as np

T0 = time.time()
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
import r10lib as L

RUN, WORK = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve()
assert not WORK.exists() or not any(WORK.iterdir()), f"{WORK}는 빈 새 폴더여야 합니다."
WORK.mkdir(parents=True, exist_ok=True)
MODEL = WORK / "tiny_qwen3"
shutil.copytree(ROOT / "out/v12/H4/cpu_check/tiny_qwen3", MODEL)
TOK = ROOT / "out/v15/R10/tok/emb"
for _n, _m in L.EMB_TOK_MD5.items():
    assert hashlib.md5(open(TOK / _n, "rb").read()).hexdigest() == _m, f"{TOK / _n} md5가 기록과 다릅니다."
    shutil.copy(TOK / _n, MODEL / _n)
(MODEL / "chat_template.jinja").unlink(missing_ok=True)
TAG = L.TAG
EXPECT_ALL = json.load(open(HERE / "r10_expect.json"))
SMALL = 20  # 작은 표본: 라벨당 20행 -> 약 360행, 45스텝 (이 서버 1코어에서 스텝당 약 1.5초)
ok = True


def check(name, cond, detail=""):
    global ok
    ok &= bool(cond)
    print(f"{'PASS' if cond else 'FAIL'} {name} {detail}", flush=True)


class Tee(io.TextIOBase):
    def __init__(self, buf):
        self.buf = buf

    def write(self, s):
        sys.__stdout__.write(s)
        self.buf.write(s)
        return len(s)

    def flush(self):
        sys.__stdout__.flush()


INP = WORK / "input"
(INP / "name-that-llm").mkdir(parents=True)
for f in ["train.csv", "test.csv", "sample_submission.parquet"]:
    os.symlink(ROOT / "data/name-that-llm" / f, INP / "name-that-llm" / f)
(INP / "open-pool").mkdir()
os.symlink(ROOT / "data/open-pool/ntl_open_pool.parquet", INP / "open-pool/ntl_open_pool.parquet")
(INP / "r10").mkdir()
shutil.copy(ROOT / "out/v12/H6/stage1/probe.json", INP / "r10/probe.json")
NO_CV = lambda s: s.replace("def quick_cv(folds):\n", "def quick_cv(folds):\n    return float('nan')  # smoke: 둘째 실행부터 빠른 CV를 건너뜀\n")
START_S1, START_S2, RUN_CELL = "# 실행 사본 전용(v15-R10 S1): 입력 확인", "# 실행 사본 전용(v15-R10 S2): 입력 확인", "# 실행 사본 전용(v15-R10): 실패·멈춤"


def run_nb(label, nb_name, work, over, env=None, patch=NO_CV, stop_before=None, before=None):
    """실행 사본의 코드 셀을 차례로 exec. 환경 변수는 첫 셀 앞에서 넣습니다(Colab 자리의 경로·설정). 예외는 잡아서 돌려줍니다.
    before: {셀 첫머리: 함수} - 그 셀을 돌리기 바로 전에 부릅니다."""
    print(f"\n######## {label}: {nb_name} | 실행 폴더 {work.name} | {(time.time() - T0) / 60:.1f}분", flush=True)
    work.mkdir(parents=True, exist_ok=True)
    nb = json.load(open(RUN / nb_name, encoding="utf-8"))
    codes = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    assert codes[0].startswith("# Colab 실행 사본 전용(v15-R10"), nb_name
    for k in [k for k in os.environ if k.startswith("NTL_")]:
        del os.environ[k]
    os.environ.update(NTL_R10_CPU_CHECK="1", NTL_INPUT=str(INP), NTL_BASE_MODEL=str(MODEL), NTL_WORK=str(work),
                      NTL_R10_CFG_OVER=json.dumps(dict(force_lora=True, **over)), **(env or {}))
    os.chdir(work)
    G, buf, err = {"__name__": "__main__"}, io.StringIO(), None
    with contextlib.redirect_stdout(Tee(buf)):
        try:
            for i, s in enumerate(codes):
                if stop_before and s.startswith(stop_before):
                    break
                for head, fn in (before or {}).items():
                    if s.startswith(head):
                        fn(G)
                if patch:
                    s = patch(s)
                exec(compile(s, f"<{label} cell {i}>", "exec"), G)
                print(f"[smoke] {label} 셀 {i} 끝 | {(time.time() - T0) / 60:.1f}분", flush=True)
        except BaseException as e:  # noqa: BLE001 (실행 사본이 다시 던진 예외를 점검함)
            err = f"{type(e).__name__}: {e}"
            print(f"[smoke] {label} 예외: {err}", flush=True)
    return G, buf.getvalue(), err


# ================================================================ 0. 실제 설정으로 시작 셀까지 (T3·T5), T2b
G0, txt0, err0 = run_nb("0 실제 설정 시작 셀", "v15r10_S1.ipynb", WORK / "full", dict(), env=dict(NTL_R10_FOLD0_HASH=EXPECT_ALL["fold0_hash_this_server"]),
                       patch=None, stop_before=RUN_CELL)
print("\n== 0. 실제 설정(표본 44,984행)으로 S1 시작 셀까지 ==")
check("0 예외 없음", err0 is None, err0)
check("T1 fold별 검증 행 [540, 540, 540, 539, 540]", "T1 fold별 검증 행: [540, 540, 540, 539, 540]" in txt0)
check("쓰는 fold = oof_v4.npz의 fold", all((np.where(np.load(ROOT / "analysis_v4/oof_v4.npz", allow_pickle=True)["fold"] == k)[0] == b).all()
      for k, (_, b) in enumerate(G0["cv_folds"])))
check("Stage 1 데이터 44,984행, 라벨별 2,496 ~ 2,500", "Stage 1 데이터 (sample): 44,984행 | 라벨별 최소 2,496 / 최대 2,500" in txt0)
check("T3 Stage 1 표본 md5 = v12-H6 K1 기록", f"T3 Stage 1 표본 44,984행, 지문 md5 목록의 md5 {EXPECT_ALL['rows_md5']} (기대 44,984행 {EXPECT_ALL['rows_md5']}" in txt0)
check("T5 train 토큰 id 해시 = Base 토크나이저 기대값 (Embedding 토크나이저로 계산)", f"T5 train 2,699행 토큰 id 해시 {EXPECT_ALL['tok_hash_train']} (기대 {EXPECT_ALL['tok_hash_train']}" in txt0)
check("T5 Stage 1 표본 토큰 id 해시 = Base 토크나이저 기대값, echo 뒤 최대 769토큰",
      f"T5 Stage 1 표본 토큰 id 해시 {EXPECT_ALL['tok_hash_stage1']} (기대 {EXPECT_ALL['tok_hash_stage1']}) | echo 뒤 최대 769토큰 (기대 769)" in txt0)
check("토크나이저: pad 151643, 오른쪽 패딩, 특수 토큰 없음, echo 구분자 [271]",
      "| pad <|endoftext|> 151643 | eos <|im_end|> 151645 | padding_side right | 특수 토큰 없이 'hello world': [14990, 1879] | echo 구분자: [271]" in txt0)
check("T6 S1 시작 셀에서도 배치 순서 해시를 봄 (이 서버의 기대값)", f"T6 Stage 2 fold 0 첫 epoch 배치 순서 해시(seed 42, 마이크로 배치 1) {EXPECT_ALL['fold0_hash_this_server']} (기대 {EXPECT_ALL['fold0_hash_this_server']}" in txt0)
check("시작 표시: 5,623스텝, 태그, 체크포인트 30분", f"== R10 STAGE1 START == {TAG} | Stage 1 5623 스텝" in txt0 and "| stage1_ckpt_min 30 |" in txt0)
C0 = G0["CFG"]
check("NTL_CFG: 배치 1 x 8, 탐침 끔, fold 없음(Stage 1만), seed 42, 표본 2,500",
      (C0["batch_size"], C0["grad_accum"], C0["lora_grad_ckpt"], C0["lora_mem_probe"], C0["lora_fold_subset"], C0["seed"], C0["lora_pool_per_label"],
       C0["lora_pool_mode"]) == (1, 8, False, False, [], 42, 2500, "sample"))
check("파일 이름에 태그", (G0["STAGE1_FILE"], G0["STAGE1_CKPT"], G0["OOF_PIECE_FILES"][0], G0["STAGE1_VAL_FILE"]) == (
    f"ntl_lora_{TAG}_stage1.pt", f"ntl_lora_{TAG}_stage1_ckpt.pt", f"ntl_lora_{TAG}_oof_fold0.npz", f"ntl_lora_{TAG}_stage1_val.jsonl"))
check("prep 로그: Base·Embedding 토큰 id가 44,984 + 2,699행 모두 같음",
      (lambda t: "토큰 id가 같은 행 44,984 " in t and "토큰 id가 같은 행 2,699 " in t and "### R10 PREP 끝" in t)((HERE / "logs/prep_r10.log").read_text()))
import torch
buf = io.StringIO()
with contextlib.redirect_stdout(Tee(buf)):
    m0, tok0 = G0["build_classifier"](str(MODEL), torch.device("cpu"))
check("T2b 작은 모델: 이름이 모두 파일에 있고 표본 8개가 같음", re.search(r"T2b 읽은 가중치: trunk 파라미터 \d+개 이름이 모두 파일에 있음 .* 표본 8개 값 비교: 다름 0개", buf.getvalue()) is not None)
with torch.no_grad():
    m0.trunk.layers[0].mlp.gate_proj.weight.add_(1.0)
try:
    G0["r10_check_weights"](m0, str(MODEL))
    check("T2b 가중치 하나를 바꾸면 멈춤", False)
except AssertionError as e:
    check("T2b 가중치 하나를 바꾸면 멈춤", "layers.0.mlp.gate_proj.weight" in str(e), str(e)[:120])
# 작은 표본의 기대값 (같은 함수로 계산)
G0["CFG"]["lora_pool_per_label"] = SMALL
with contextlib.redirect_stdout(io.StringIO()):
    _lp, _ = G0["lora_stage1_pool"]()
_ids, _st = G0["tokenize_all"](tok0, _lp.text.tolist())
EXP_SMALL = dict(n_rows=len(_lp), rows_md5=G0["r10_rows_md5"](_lp.text.tolist()), tok_hash_stage1=G0["r10_tok_hash"](_ids, _st),
                 tok_hash_train=EXPECT_ALL["tok_hash_train"], max_len_echo_stage1=int(max(map(len, _ids))))
N_SMALL = G0["stage1_n_steps"](len(_lp), 1, 8)
print(f"작은 표본: {len(_lp):,}행, {N_SMALL}스텝 | 기대값 {EXP_SMALL}")
del G0, m0, _lp, _ids
ENV = dict(NTL_R10_EXPECT=json.dumps(EXP_SMALL), NTL_R10_FOLD0_HASH=EXPECT_ALL["fold0_hash_this_server"])
OVER = dict(lora_pool_per_label=SMALL)

# ================================================================ A. S1 첫 실행: 시간 예산으로 멈춤
wA = WORK / "run"
BUDGET_S = 12


def near_stop(G):  # 시작 셀 바로 앞: 남은 시간 = 여유 10분 + 12초 -> Stage 1 시간 예산은 12초에서 시작 셀이 쓴 시간을 뺀 값
    os.environ["NTL_STOP_AT"] = str(time.time() + 600 + BUDGET_S)


G_A, txt_A, err_A = run_nb("A S1 첫 실행", "v15r10_S1.ipynb", wA, OVER, env=ENV, before={START_S1: near_stop})
print("\n== A. S1 첫 실행 (시간 예산으로 멈춤) ==")
mA = re.search(r"\[stage1\] 시간 예산 도달, (\d+)/(\d+) 스텝에서 중단", txt_A)
check("A 예외 없음", err_A is None, err_A)
check("A T2 줄(가짜 모델 값)·T2b 줄", "T2 백본 config: hidden_size 32 / num_hidden_layers 18 / 남긴 층 18 / LoRA 층 72" in txt_A and "T2b 읽은 가중치:" in txt_A)
check("A 탐침을 돌리지 않음, 마이크로 배치 1 x 누적 8", "[probe]" not in txt_A and "마이크로 배치 1 x 누적 8" in txt_A)
check("A 시간 예산이 NTL_STOP_AT에서 옴 (0초 ~ 12초)", 0 < G_A["CFG"]["stage1_budget_h"] * 3600 <= BUDGET_S, f"{G_A['CFG']['stage1_budget_h'] * 3600:.1f}초")
check("A 시간 예산 도달, 0 < 스텝 < 전체", mA is not None and 0 < int(mA.group(1)) < int(mA.group(2)) == N_SMALL, mA.group(0) if mA else txt_A[-300:])
check("A 체크포인트 저장 + 멈춤 표시", "[stage1] 체크포인트 저장:" in txt_A and re.search(r"^== R10 STAGE1 STOP == 체크포인트 \d+/\d+ 스텝에서 멈춤", txt_A, re.M) is not None
      and "== R10 FAIL ==" not in txt_A and "== R10 STAGE1 DONE ==" not in txt_A)
check("A 파일: 체크포인트 있음, Stage 1 가중치 없음", (wA / f"ntl_lora_{TAG}_stage1_ckpt.pt").exists() and not (wA / f"ntl_lora_{TAG}_stage1.pt").exists(),
      sorted(p.name for p in wA.iterdir()))
ckA = torch.load(wA / f"ntl_lora_{TAG}_stage1_ckpt.pt", map_location="cpu", weights_only=False)
check("A 체크포인트 스텝 = 멈춘 스텝, 배치 1 x 8", mA is not None and ckA["step"] == int(mA.group(1)) and (ckA["batch_size"], ckA["grad_accum"]) == (1, 8), ckA["step"])
del G_A

# ================================================================ B. S1 다시 실행: 이어 하기 → 끝
G_B, txt_B, err_B = run_nb("B S1 이어 하기", "v15r10_S1.ipynb", wA, OVER, env=ENV)
print("\n== B. S1 이어 하기 ==")
check("B 예외 없음", err_B is None, err_B)
check("B 시작 셀이 체크포인트를 알림", f"이어 할 체크포인트: {ckA['step']}/{N_SMALL} 스텝, 마이크로 배치 1 x 누적 8" in txt_B)
check("B 그 스텝에서 이어 함 + 탐침 결과(P2) 사용", f"[stage1] 체크포인트에서 이어 하기: {ckA['step']}/{N_SMALL} 스텝" in txt_B
      and "탐침 결과를 씁니다" in txt_B and "P2 마이크로 배치 1 x 누적 8, checkpointing False" in txt_B)
check("B 끝까지: 완료 줄, 건너뜀 0회", f"[stage1] 완료: {N_SMALL}스텝, 비정상 손실로 건너뜀 0회" in txt_B)
check("B 첫 갱신 LoRA B grad norm > 0", re.search(r"\[stage1\] 첫 갱신 LoRA B grad norm [1-9]", txt_A + txt_B) is not None)
check("B Stage 1만 fold 0 BA 줄", re.search(r"stage1 fold 0 BA: 0\.\d{4}", txt_B) is not None)
check("B 끝 표시", re.search(r"^== R10 STAGE1 DONE == ntl_lora_" + TAG + r"_stage1\.pt md5 \w{32}", txt_B, re.M) is not None and "== R10 FAIL ==" not in txt_B
      and "== R10 STAGE1 STOP ==" not in txt_B)
check("B 파일: Stage 1 가중치 있음, 체크포인트 지워짐", (wA / f"ntl_lora_{TAG}_stage1.pt").exists() and not (wA / f"ntl_lora_{TAG}_stage1_ckpt.pt").exists())
val = [json.loads(l) for l in open(wA / f"ntl_lora_{TAG}_stage1_val.jsonl")]
every = N_SMALL // 10
check("B 검증 점: 10%마다 10개가 모두 있음 (540행)", {v["step"] for v in val} >= {every * i for i in range(1, 11)} and all(v["n_rows"] == 540 for v in val),
      [v["step"] for v in val])
s1 = torch.load(wA / f"ntl_lora_{TAG}_stage1.pt", map_location="cpu", weights_only=True)
check("B Stage 1 가중치 cfg: 태그, 1 x 8, sample", (s1["cfg"]["lora_file_tag"], s1["cfg"]["batch_size"], s1["cfg"]["grad_accum"], s1["cfg"]["lora_pool_mode"]) == (TAG, 1, 8, "sample"))
del G_B

# ================================================================ C. S2: fold 0
G_C, txt_C, err_C = run_nb("C S2 fold 0", "v15r10_S2.ipynb", wA, dict(stage2_budget_h=0.002), env=ENV)
print("\n== C. S2 fold 0 ==")
check("C 예외 없음", err_C is None, err_C)
check("C T6 배치 순서 해시 줄 (이 서버의 기대값)", f"T6 Stage 2 fold 0 첫 epoch 배치 순서 해시(seed 42, 마이크로 배치 1) {EXPECT_ALL['fold0_hash_this_server']} (기대 {EXPECT_ALL['fold0_hash_this_server']}" in txt_C
      and "| 학습 행 2,159" in txt_C)
check("C 시작 표시 (seed 42, fold [0])", f"== R10 STAGE2 START == {TAG} | stage2 seed 42 | fold [0] |" in txt_C)
check("C Stage 1 가중치를 실행 폴더에서 읽고 탐침 P2를 씀", "저장된 Stage 1 가중치를 사용합니다" in txt_C and "탐침 결과를 씁니다" in txt_C
      and "P2 마이크로 배치 1 x 누적 8, checkpointing False" in txt_C and "[stage1]" not in txt_C)
check("C train_stage의 해시 줄 = T6 값, 540스텝 스케줄",
      f"[stage2-fold0] 첫 epoch 배치 순서 해시: seed 42 {EXPECT_ALL['fold0_hash_this_server']} / 실행 seed 42 {EXPECT_ALL['fold0_hash_this_server']}" in txt_C
      and re.search(r"\[stage2-fold0\] 시간 예산 도달, \d+/540 스텝에서 중단", txt_C) is not None)
check("C fold 0 BA 줄과 끝 표시", re.search(r"fold 0: LoRA BA 0\.\d{4}", txt_C) is not None and re.search(r"R10 fold 0 Stage 2 단독 BA 0\.\d{4}", txt_C) is not None
      and f"== R10 STAGE2 DONE == {TAG}" in txt_C and "== R10 FAIL ==" not in txt_C and "== R10 STOP ==" not in txt_C)
haveC = sorted(p.name for p in wA.iterdir() if p.name.startswith("ntl_lora_"))
check("C 파일: Stage 1, 검증 점, fold 0 가중치, fold 0 조각만", haveC == sorted([f"ntl_lora_{TAG}_stage1.pt", f"ntl_lora_{TAG}_stage1_val.jsonl",
      f"ntl_lora_{TAG}_fold0.pt", f"ntl_lora_{TAG}_oof_fold0.npz"]), haveC)
z = np.load(wA / f"ntl_lora_{TAG}_oof_fold0.npz")
z10 = np.load(ROOT / "analysis_v10/oof_v10.npz", allow_pickle=True)
f0 = np.where(np.load(ROOT / "analysis_v4/oof_v4.npz", allow_pickle=True)["fold"].astype(int) == 0)[0]
check("C 조각: 540 x 18 float32 유한, ids·y = oof_v10의 fold 0 행", z["oof"].shape == (540, 18) and z["oof"].dtype == np.float32 and np.isfinite(z["oof"]).all()
      and (z["ids"] == z10["ids"].astype(str)[f0]).all() and (z["y"] == z10["y"][f0]).all() and int(z["fold"]) == 0)
del G_C

wC2 = WORK / "run_stop"
wC2.mkdir()
shutil.copy(wA / f"ntl_lora_{TAG}_stage1.pt", wC2 / f"ntl_lora_{TAG}_stage1.pt")
G_C2, txt_C2, err_C2 = run_nb("C2 S2 멈춤", "v15r10_S2.ipynb", wC2, dict(stage2_budget_h=0.002), env=dict(ENV, NTL_STOP_AT=str(time.time() + 20 * 60)))
check("C2 NTL_STOP_AT까지 36분보다 적으면 fold 0을 시작하지 않고 멈춤 표시", err_C2 is not None and "이어 합니다" in err_C2
      and re.search(r"^== R10 STOP == " + TAG + r" \| RuntimeError: fold 0: NTL_STOP_AT까지", txt_C2, re.M) is not None and "== R10 FAIL ==" not in txt_C2
      and not (wC2 / f"ntl_lora_{TAG}_fold0.pt").exists(), err_C2)
del G_C2

# ================================================================ D. 잘못된 입력
G_D, txt_D, err_D = run_nb("D 잘못된 표본", "v15r10_S1.ipynb", WORK / "bad1", OVER, env=dict(NTL_R10_FOLD0_HASH=ENV["NTL_R10_FOLD0_HASH"]))
print("\n== D. 잘못된 입력 ==")
check("D 표본이 기대값(44,984행)과 다르면 T3에서 멈춤", err_D is not None and "T3: Stage 1 표본이 v12-H6 K1과 다릅니다" in err_D
      and "== R10 STAGE1 START ==" not in txt_D and not any((WORK / "bad1").iterdir()), err_D)
del G_D
G_D2, txt_D2, err_D2 = run_nb("D2 Stage 1 없이 S2", "v15r10_S2.ipynb", WORK / "bad2", dict(stage2_budget_h=0.002), env=ENV)
check("D2 Stage 1 가중치가 없으면 S2 시작 셀에서 멈춤", err_D2 is not None and "Stage 1이 끝나지 않음" in err_D2 and "== R10 STAGE2 START ==" not in txt_D2, err_D2)
del G_D2
G_D3, txt_D3, err_D3 = run_nb("D3 원 로그 해시(x86)", "v15r10_S2.ipynb", wC2, dict(stage2_budget_h=0.002), env=dict(NTL_R10_EXPECT=ENV["NTL_R10_EXPECT"]))
m3 = re.search(r"T6 Stage 2 fold 0 첫 epoch 배치 순서 해시\(seed 42, 마이크로 배치 1\) (\w+) \(기대 (\w+):", txt_D3)
check("D3 T6 기대값 기본은 원 로그 57470f0cb9dc, 다르면 멈춤 (이 서버는 aarch64라 다름)", m3 is not None and m3.group(2) == L.REF_FOLD0_HASH
      and ((m3.group(1) == m3.group(2) and err_D3 is not None and "이어 합니다" in err_D3) or (err_D3 is not None and "T6:" in err_D3)), err_D3)
del G_D3
G_D4, txt_D4, err_D4 = run_nb("D4 S1 원 로그 해시(x86)", "v15r10_S1.ipynb", WORK / "bad4", OVER, env=dict(NTL_R10_EXPECT=ENV["NTL_R10_EXPECT"]))
check("D4 S1도 T6이 어긋나면 Stage 1을 시작하기 전에 멈춤", err_D4 is not None and "T6:" in err_D4 and "== R10 STAGE1 START ==" not in txt_D4
      and not any((WORK / "bad4").iterdir()), err_D4)
del G_D4

# ================================================================ E. 평가 경로
print("\n== E. 평가 경로 (작은 모델 산출물) ==")
os.chdir(ROOT)
p = subprocess.run(["bash", str(HERE / "run_eval.sh"), str(wA.relative_to(ROOT)), "_smoke"], capture_output=True, text=True, env=dict(os.environ, SMOKE="1"))
print(p.stdout[-6000:], p.stderr[-1500:])
check("E run_eval.sh 종료 코드 0, 끝 표시", p.returncode == 0 and "### R10 평가 끝" in p.stdout)
check("E R10 판정 입력 줄 (띠·오름폭·Base 비교)", re.search(r"^R10 판정 입력 \| fold 0 Stage 2 단독 BA 0\.\d{4} \(같은 예산 8B-Base 0\.5630, 차이 [+-]0\.\d{4}.*띠\(통과 >= 0\.5830 / 기각 <= 0\.5430\): "
      r".*마지막 1/4 오름폭 [+-]0\.\d{4} \(Base \+0\.0324, 문턱 0\.02\): 미결\(예산 부족\) 표시 (켜짐|꺼짐)", p.stdout, re.M) is not None)
check("E 같은 540행 8B-Base 단독 BA 0.5630 재계산", "8B-Base(v12-H6 seed 42) 단독 BA 0.5630 (다시 계산)" in p.stdout)
check("E ntl_eval 네 번 (후보·Base x 교체·더하기) 끝", all((HERE / f"logs/eval_{n}_{m}_smoke.log").read_text().count("### NTL_EVAL 끝") == 1
      for n in ("qemb8b", "base8b") for m in ("replace", "add")))

print(f"\n{'CPU smoke 통과' if ok else 'CPU smoke 실패'} | {(time.time() - T0) / 60:.1f}분")
print("### R10 SMOKE 끝" if ok else "### R10 SMOKE 실패")
if not ok:
    sys.exit(1)
