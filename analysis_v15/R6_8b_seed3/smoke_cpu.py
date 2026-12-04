"""v15-R6 CPU smoke (design 5.1): Colab 실행 사본(S2042, REF42)을 작은 가짜 Qwen3로 돌려 봅니다.
틀: analysis_v12/H6_qwen8b_lora/cpu_check.py (실행 사본의 코드 셀을 차례로 exec).

- 모델: out/v12/H4/cpu_check/tiny_qwen3(무작위 작은 Qwen3, 18층, hidden 32)을 작업 폴더로 복사해 씁니다(원본은 그대로).
  실제 8B는 이 서버에서 돌릴 수 없습니다. 배치 순서 해시도 이 서버(aarch64)에서는 원 로그(Kaggle, x86)와 같을 수 없어(정렬 동점 순서),
  토큰 수가 x86 기록과 같은지와 해시가 다시 계산해도 같은지를 봅니다. 원 로그와의 해시·손실 비교는 VM의 REF42가 합니다.
- Stage 1 가중치: 작은 모델의 처음 상태를 v12-H6 Stage 1 파일 이름으로 저장해 씁니다(md5 기대값은 NTL_R6_S1_MD5로 넘김).
  탐침 결과는 실제 out/v12/H6/stage1/probe.json(P2: 1 x 8)을 그대로 씁니다.
- Stage 2는 시간 예산을 작게 줘 fold마다 몇 스텝만 돕니다(REF42는 108스텝 모두).
실행 순서:
  0. 작은 Stage 1 가중치 만들기
  A. S2042 첫 실행: fold 2개를 학습한 뒤 NTL_STOP_AT을 지금으로 바꿔 fold 2 앞에서 멈추는지("== R6 STOP ==")
  B. S2042 다시 실행: 저장된 fold 0·1을 쓰고 fold 2~4만 학습, 합친 OOF와 끝 표시
  C. 잘못된 Stage 1(md5 기대값 = 실제 8B Stage 1의 값): 시작 셀에서 멈추는지
  D. REF42: 108스텝에서 멈추고 원 로그 기대값과 비교(해시는 같고 손실은 다름 → FAIL로 멈춤). 비교 규칙(OK·NEAR·FAIL)은 같은 로그에 기대값만 바꿔 점검
  E. avg_seeds.py: 같은 OOF 둘의 평균 = 그 OOF, 줄 순서를 섞어도 같음
사용: <python> -I smoke_cpu.py <실행 사본 폴더(v15r6_S2042.ipynb, v15r6_REF42.ipynb)> <작업 폴더(새 폴더)>
"""
import contextlib, hashlib, io, json, os, re, shutil, subprocess, sys, time
from pathlib import Path

import numpy as np

T0 = time.time()
ROOT = Path(__file__).resolve().parents[2]
RUN, WORK = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve()
assert not WORK.exists() or not any(WORK.iterdir()), f"{WORK}는 빈 새 폴더여야 합니다."
WORK.mkdir(parents=True, exist_ok=True)
MODEL = WORK / "tiny_qwen3"
shutil.copytree(ROOT / "out/v12/H4/cpu_check/tiny_qwen3", MODEL)
# 토크나이저만 실제 Qwen3-8B-Base 것(공식 revision 49e3418f의 tokenizer.json·tokenizer_config.json, run_smoke.sh가 받아 md5 확인)으로 바꿉니다.
# 작은 모델에 딸린 토크나이저는 다른 판이라 토큰 길이가 달라, 배치 순서 해시가 원 로그와 맞지 않습니다.
TOK = ROOT / "out/v15/R6/tok8b"
TOK_MD5 = {"tokenizer.json": "3f99a313c3754208a7f3acfccadc53cd", "tokenizer_config.json": "5a655ca7878bcd7dd398020de8f7df9b"}
for _n, _m in TOK_MD5.items():
    assert hashlib.md5(open(TOK / _n, "rb").read()).hexdigest() == _m, f"{TOK / _n} md5가 v15-H3 기록과 다릅니다."
    shutil.copy(TOK / _n, MODEL / _n)
(MODEL / "chat_template.jinja").unlink(missing_ok=True)
TAG, S1_NAME = "v15r6_s2042", "ntl_lora_v12h6_8b_stage1.pt"
REAL_S1_MD5 = "07c0e300e5f1c48de18001b83bbb1ebe"
REF_HASH = {0: "57470f0cb9dc", 1: "1a382f18d371", 2: "a92fc7f5ff94", 3: "724b5e4d4e8f", 4: "fd058ca6321d"}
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
(INP / "r6").mkdir()
shutil.copy(ROOT / "out/v12/H6/stage1/probe.json", INP / "r6/probe.json")
NO_CV = lambda s: s.replace("def quick_cv(folds):\n", "def quick_cv(folds):\n    return float('nan')  # smoke: 둘째 실행부터 빠른 CV를 건너뜀\n")


def run_nb(label, nb_name, work, over, env=None, patch=None, hooks=None, stop_before=None):
    """실행 사본의 코드 셀을 차례로 exec. 환경 변수는 첫 셀 앞에서 넣습니다(Colab 자리의 경로·설정). 예외는 잡아서 돌려줍니다."""
    print(f"\n######## {label}: {nb_name} | 실행 폴더 {work.name} | {(time.time() - T0) / 60:.1f}분", flush=True)
    work.mkdir(parents=True, exist_ok=True)
    nb = json.load(open(RUN / nb_name, encoding="utf-8"))
    codes = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    assert codes[0].startswith("# Colab 실행 사본 전용(v15-R6"), nb_name
    for k in [k for k in os.environ if k.startswith("NTL_")]:
        del os.environ[k]
    os.environ.update(NTL_R6_CPU_CHECK="1", NTL_INPUT=str(INP), NTL_BASE_MODEL=str(MODEL), NTL_WORK=str(work),
                      NTL_R6_CFG_OVER=json.dumps(dict(force_lora=True, **over)), **(env or {}))
    os.chdir(work)
    G, buf, err = {"__name__": "__main__"}, io.StringIO(), None
    with contextlib.redirect_stdout(Tee(buf)):
        try:
            for i, s in enumerate(codes):
                if stop_before and s.startswith(stop_before):
                    break
                if patch:
                    s = patch(s)
                exec(compile(s, f"<{label} cell {i}>", "exec"), G)
                if s.startswith("import torch") and hooks:
                    hooks(G)
                print(f"[smoke] {label} 셀 {i} 끝 | {(time.time() - T0) / 60:.1f}분", flush=True)
        except BaseException as e:  # noqa: BLE001 (실행 사본이 다시 던진 예외를 점검함)
            err = f"{type(e).__name__}: {e}"
            print(f"[smoke] {label} 예외: {err}", flush=True)
    return G, buf.getvalue(), err


# ================================================================ 0. 작은 Stage 1 가중치
G0, txt0, err0 = run_nb("0 준비", "v15r6_S2042.ipynb", WORK / "prep", dict(), stop_before="# 실행 사본 전용(v15-R6 S2042): 입력 확인")
assert err0 is None, err0
import torch
torch.manual_seed(0)
m0, tok0 = G0["build_classifier"](str(MODEL), torch.device("cpu"))
torch.save({"state": G0["trainable_state"](m0), "cfg": G0["CFG"], "labels": G0["LABELS"]}, INP / "r6" / S1_NAME)
TINY_MD5 = hashlib.md5(open(INP / "r6" / S1_NAME, "rb").read()).hexdigest()
PROBE_MD5 = hashlib.md5(open(INP / "r6/probe.json", "rb").read()).hexdigest()
print("\n== 0. 준비 ==")
mT1 = re.search(r"T1 StratifiedGroupKFold가 Kaggle 커널 분할과 같은가: (\w+) \| scikit-learn ([\d.]+)", txt0)
check("T1 fold 줄이 나옴 (값은 scikit-learn 판에 따라 다름. fold는 넣어 둔 커널 분할을 씀)", mT1 is not None, mT1.group(0) if mT1 else "")
check("쓰는 fold = oof_v4.npz의 fold", all((np.where(np.load(ROOT / "analysis_v4/oof_v4.npz", allow_pickle=True)["fold"] == k)[0] == b).all()
      for k, (_, b) in enumerate(G0["cv_folds"])))
check("T1 fold별 검증 행 [540, 540, 540, 539, 540]", "T1 fold별 검증 행: [540, 540, 540, 539, 540]" in txt0,
      re.search(r"T1 fold별 검증 행: .*", txt0).group(0) if "T1 fold별" in txt0 else "")
check("Stage 1 파일 이름이 태그와 무관", G0["STAGE1_FILE"] == S1_NAME and G0["FOLD_FILES"][0] == f"ntl_lora_{TAG}_fold0.pt", G0["STAGE1_FILE"])
check("NTL_CFG: seed 2042, fold 5개, folds, 예산 2.0h", (G0["CFG"]["lora_stage2_seed"], G0["CFG"]["lora_fold_subset"], G0["CFG"]["lora_test"],
      G0["CFG"]["stage2_budget_h"], G0["CFG"]["seed"]) == (2042, [0, 1, 2, 3, 4], "folds", 2.0, 42))
print(f"작은 Stage 1 가중치 md5 {TINY_MD5} | probe.json md5 {PROBE_MD5}")
# 토크나이즈가 x86(PC, 실제 8B 토크나이저)의 기록과 같은지: out/v15/H3/s2_feas.json의 len_train(특수 토큰 없이 센 train 지문의 토큰 수)
_L = np.array([len(x) for x in tok0(list(G0["train"].text), add_special_tokens=False)["input_ids"]])
_mine = dict(n=len(_L), mean=float(_L.mean()), median=float(np.median(_L)), max=int(_L.max()), over_255=float((_L > 255).mean()))
_feas = ROOT / "out/v15/H3/s2_feas.json"
if _feas.exists():
    _rec = json.load(open(_feas))["len_train"]
    check("train 지문 토큰 수가 v15-H3 기록(PC, 실제 8B 토크나이저)과 같음", all(_mine[k] == _rec[k] for k in _mine), _mine)
else:
    print("(건너뜀) out/v15/H3/s2_feas.json 없음 | 이 서버의 값", _mine)
# 배치 순서 해시를 실행 사본의 함수로 따로 다시 계산 (탐침 설정 = 마이크로 배치 1)
REHASH = {}
for _k, (_a, _) in enumerate(G0["cv_folds"]):
    _ids, _ = G0["tokenize_all"](tok0, G0["train"].text.values[_a].tolist())
    REHASH[_k] = G0["batch_order_hash"](G0["make_batches"](np.array([len(x) for x in _ids]), 1, True, seed=42))
print("다시 계산한 seed 42 해시(마이크로 배치 1):", REHASH, "| numpy", np.__version__, "|", __import__("platform").machine())
del G0, m0
ENV = dict(NTL_R6_S1_MD5=TINY_MD5)

# ================================================================ A. S2042 첫 실행: fold 2 앞에서 멈춤
calls = []


def stop_after_two(G):
    orig = G["train_stage"]

    def wrapped(*a, **k):
        r = orig(*a, **k)
        calls.append(a[8] if len(a) > 8 else k.get("name"))
        if len(calls) == 2:
            os.environ["NTL_STOP_AT"] = str(time.time())  # fold 2 시작 전: 남은 0분 < 33분
        return r
    G["train_stage"] = wrapped


wA = WORK / "s2042"
G_A, txt_A, err_A = run_nb("A S2042 첫 실행", "v15r6_S2042.ipynb", wA, dict(stage2_budget_h=0.002),
                           env=dict(ENV, NTL_STOP_AT=str(time.time() + 6 * 3600)), hooks=stop_after_two)
print("\n== A. S2042 첫 실행 (fold 2 앞에서 멈춤) ==")
check("A 시작 표시", "== R6 START == v15r6_s2042 | stage2 seed 2042 | CFG seed 42 | fold [0, 1, 2, 3, 4] | lora_test folds" in txt_A)
check("A T3 줄: Stage 1 md5·탐침 P2", f"md5 {TINY_MD5} (기대 {TINY_MD5})" in txt_A and f"md5 {PROBE_MD5}" in txt_A and "고른 설정 P2" in txt_A)
check("A 탐침 결과 1 x 8이 CFG에 들어감", "탐침 결과를 씁니다" in txt_A and "P2 마이크로 배치 1 x 누적 8, checkpointing False" in txt_A
      and (G_A["CFG"]["batch_size"], G_A["CFG"]["grad_accum"]) == (1, 8))
check("A T2 줄 (가짜 모델 값)", "T2 백본 config: hidden_size 32 / num_hidden_layers 18 / 남긴 층 18 / LoRA 층 72" in txt_A)
check("A fold 0·1만 학습", calls == ["stage2-fold0", "stage2-fold1"], calls)
check("A 멈춤 표시", err_A is not None and "이어 합니다" in err_A and "== R6 STOP == v15r6_s2042 | RuntimeError: fold 2: NTL_STOP_AT까지" in txt_A
      and "== R6 FAIL ==" not in txt_A and "== R6 TRAIN DONE" not in txt_A, err_A)
haveA = sorted(p.name for p in wA.iterdir())
check("A 파일: fold 0·1 가중치와 조각만", haveA == sorted([f"ntl_lora_{TAG}_fold{k}.pt" for k in (0, 1)] + [f"ntl_lora_{TAG}_oof_fold{k}.npz" for k in (0, 1)]), haveA)
pieceA = {k: np.load(wA / f"ntl_lora_{TAG}_oof_fold{k}.npz")["oof"].copy() for k in (0, 1)}
del G_A

# ================================================================ B. S2042 다시 실행: 이어 하기 → 끝
calls.clear()


def count_only(G):
    orig = G["train_stage"]

    def wrapped(*a, **k):
        calls.append(a[8] if len(a) > 8 else k.get("name"))
        return orig(*a, **k)
    G["train_stage"] = wrapped


G_B, txt_B, err_B = run_nb("B S2042 이어 하기", "v15r6_S2042.ipynb", wA, dict(stage2_budget_h=0.002), env=ENV, patch=NO_CV, hooks=count_only)
print("\n== B. S2042 이어 하기 ==")
check("B 예외 없음", err_B is None, err_B)
check("B 시작 줄에 이미 있는 fold 가중치 2개", f"이미 있는 fold 가중치 ['ntl_lora_{TAG}_fold0.pt', 'ntl_lora_{TAG}_fold1.pt']" in txt_B)
check("B fold 0·1은 저장된 가중치 사용, fold 2~4만 학습", all(f"fold {k}: 저장된 가중치" in txt_B for k in (0, 1))
      and calls == ["stage2-fold2", "stage2-fold3", "stage2-fold4"], calls)
txt_all = txt_A + txt_B
hs = {int(k): (a, b) for k, a, b in re.findall(r"\[stage2-fold(\d)\] 첫 epoch 배치 순서 해시: seed 42 (\w+) / 실행 seed 2042 (\w+)", txt_all)}
# 이 서버(aarch64)는 np.argsort의 같은 길이 지문 순서가 Kaggle·Colab(x86)과 달라 해시가 원 로그와 같을 수 없습니다(design 5.1 개정).
# 그래서 원 로그와의 비교는 보고만 하고(VM의 REF42와 S2042 로그가 확인), 여기서는 fold마다 다르고 다시 계산해도 같은지만 봅니다.
print("(보고만) seed 42 해시:", {k: v[0] for k, v in sorted(hs.items())}, "| 원 로그(Kaggle K2):", REF_HASH,
      "| 같음" if {k: v[0] for k, v in hs.items()} == REF_HASH else "| 다름(aarch64의 정렬 동점 순서, 추정)")
check("배치 순서 해시 (seed 42) 5개가 서로 다르고 다시 계산한 값과 같음", len({v[0] for v in hs.values()}) == 5 and {k: v[0] for k, v in hs.items()} == REHASH,
      {k: v[0] for k, v in sorted(hs.items())})
check("실행 seed 2042 해시가 seed 42 해시와 다름 (5 fold)", len(hs) == 5 and all(a != b for a, b in hs.values()), {k: v[1] for k, v in sorted(hs.items())})
check("fold마다 540스텝 (스케줄 길이)", all(re.search(rf"\[stage2-fold{k}\] 시간 예산 도달, \d+/540 스텝에서 중단", txt_all) for k in range(5)))
check("첫 갱신 LoRA B grad norm > 0 (5 fold)", len(re.findall(r"\[stage2-fold\d\] 첫 갱신 LoRA B grad norm [1-9]", txt_all)) == 5)
want = sorted([f"ntl_lora_{TAG}_fold{k}.pt" for k in range(5)] + [f"ntl_lora_{TAG}_oof_fold{k}.npz" for k in range(5)] + [f"ntl_lora_{TAG}_oof.npz"])
haveB = sorted(p.name for p in wA.iterdir())
check("B 파일: fold 가중치 5, 조각 5, 합친 OOF (full·test_full·Stage 1 없음)", haveB == want, haveB)
check("B 끝 표시", "== R6 TRAIN DONE v15r6_s2042 ==" in txt_B and "== R6 FAIL ==" not in txt_B and "== R6 STOP ==" not in txt_B)
check("B 부분 실행 줄과 합친 줄", "fold 부분 실행 [0, 1, 2, 3, 4] 끝" in txt_B and "합친 LoRA OOF BA:" in txt_B)
z = np.load(wA / f"ntl_lora_{TAG}_oof.npz")
z4 = np.load(ROOT / "analysis_v4/oof_v4.npz", allow_pickle=True)
z10 = np.load(ROOT / "analysis_v10/oof_v10.npz", allow_pickle=True)
z42 = np.load(ROOT / "out/v12/H6/stage2/ntl_lora_v12h6_8b_oof.npz")
check("합친 OOF 키 = seed 42 OOF 키", sorted(z.files) == sorted(z42.files) == sorted(["oof", "test", "y", "fold", "ids", "test_ids"]), z.files)
check("합친 OOF 모양 [2,699 x 18] float32, 유한", z["oof"].shape == (2699, 18) and z["oof"].dtype == np.float32 and np.isfinite(z["oof"]).all())
check("ids·fold·y = oof_v4·oof_v10·seed 42 OOF", (z["fold"] == z4["fold"]).all() and (z["y"] == z4["y"]).all() and (z["y"] == z10["y"]).all()
      and (z["ids"] == z10["ids"].astype(str)).all() and (z["ids"] == z42["ids"]).all() and (z["fold"] == z42["fold"]).all() and (z["y"] == z42["y"]).all())
dmax = max(float(np.abs(np.load(wA / f"ntl_lora_{TAG}_oof_fold{k}.npz")["oof"] - pieceA[k]).max()) for k in (0, 1))
check("이어 하기의 fold 0·1 OOF = 첫 실행의 OOF (저장된 가중치로 다시 추론)", dmax == 0.0, f"최대 차 {dmax:.3g}")
ck = torch.load(wA / f"ntl_lora_{TAG}_fold4.pt", map_location="cpu", weights_only=True)
check("fold 가중치 cfg: 태그·seed 2042·1 x 8", (ck["cfg"]["lora_file_tag"], ck["cfg"]["lora_stage2_seed"], ck["cfg"]["batch_size"], ck["cfg"]["grad_accum"])
      == (TAG, 2042, 1, 8), {k: ck["cfg"][k] for k in ("lora_file_tag", "lora_stage2_seed", "batch_size", "grad_accum", "lora_fold_subset")})
del G_B

# ================================================================ C. 잘못된 Stage 1
G_C, txt_C, err_C = run_nb("C 잘못된 Stage 1", "v15r6_S2042.ipynb", WORK / "s2042_bad", dict(stage2_budget_h=0.002), patch=NO_CV)
print("\n== C. 잘못된 Stage 1 ==")
check("C Stage 1 md5가 기대값(실제 8B Stage 1)과 다르면 시작 셀에서 멈춤", err_C is not None and "Stage 1 가중치 md5가 다릅니다" in err_C
      and REAL_S1_MD5 in err_C and "== R6 START ==" not in txt_C and not any((WORK / "s2042_bad").iterdir()), err_C)
del G_C

# ================================================================ D. REF42
wD = WORK / "ref42"
G_D, txt_D, err_D = run_nb("D REF42 (원 로그 기대값)", "v15r6_REF42.ipynb", wD, dict(stage2_budget_h=0.5), env=ENV, patch=NO_CV)
print("\n== D. REF42 ==")
mD = re.search(r"R6 REF42 비교 \| 배치 순서 해시 (\w+) \(원 로그 57470f0cb9dc\) (\S+) \| 첫 갱신 grad norm ([\d.e+-]+) .*? 54/540 손실 ([\d.]+) .*? 108/540 손실 ([\d.]+) ", txt_D)
check("D 시작 표시 (seed 42, fold [0])", "== R6 START == v15r6_ref42 | stage2 seed 42 | CFG seed 42 | fold [0] |" in txt_D)
check("D 108스텝에서 멈춤", "[stage2-fold0] R6 REF42: 108/540 스텝에서 멈춤(재현 점검)" in txt_D and "[stage2-fold0] 162/540" not in txt_D)
check("D 비교 줄이 나옴, 해시 = A의 fold 0 seed 42 해시", mD is not None and mD.group(1) == hs[0][0] and mD.group(2) in ("같음", "다름"),
      mD.group(0)[:200] if mD else "")
check("D 작은 모델은 손실이 달라 FAIL로 멈춤 (다름 → 체인 중단 경로)", err_D is not None and "원 로그와 다름" in err_D and "== R6 REF42 FAIL ==" in txt_D
      and "== R6 REF42 OK ==" not in txt_D and "== R6 REF42 NEAR ==" not in txt_D, err_D)
check("D 가중치·OOF를 저장하지 않음", not any(wD.iterdir()), sorted(p.name for p in wD.iterdir()))
cmp = G_D["r6_ref_compare"]
del G_D
if mD:  # 비교 규칙: 같은 로그를 기대값만 바꿔 다시 비교 (학습을 다시 돌리지 않음)
    real = {"hash": mD.group(1), "grad": float(mD.group(3)), "loss": {"54": float(mD.group(4)), "108": float(mD.group(5))}}
    txt_tr = txt_D[:txt_D.index("R6 REF42 비교")]
    cases = [("기대값 = 이 실행의 값 → OK", real, "OK"),
             ("손실 +0.004 → OK", dict(real, loss={"54": real["loss"]["54"] + 0.004, "108": real["loss"]["108"]}), "OK"),
             ("손실 +0.03 → NEAR", dict(real, loss={"54": real["loss"]["54"], "108": real["loss"]["108"] + 0.03}), "NEAR"),
             ("손실 +0.06 → FAIL", dict(real, loss={"54": real["loss"]["54"] + 0.06, "108": real["loss"]["108"]}), "FAIL"),
             ("grad norm 5% → NEAR", dict(real, grad=real["grad"] * 1.05), "NEAR"),
             ("grad norm 15% → FAIL", dict(real, grad=real["grad"] * 1.15), "FAIL"),
             ("해시 다름 → FAIL", dict(real, hash="000000000000"), "FAIL"),
             ("원 로그 기대값(8B) → FAIL (작은 모델)", {"hash": REF_HASH[0], "grad": 2.710, "loss": {"54": 1.687, "108": 1.476}}, "FAIL")]
    for name, exp, want in cases:
        got, line = cmp(txt_tr, exp)
        check(f"D 비교 규칙: {name}", got == want, f"| {got}")
    check("D 비교 규칙: 로그 줄이 없으면 FAIL", cmp("", real)[0] == "FAIL")

# ================================================================ E. avg_seeds.py
print("\n== E. avg_seeds.py ==")
os.chdir(WORK)
a = WORK / "s2042" / f"ntl_lora_{TAG}_oof.npz"
perm = np.random.default_rng(0).permutation(2699)
np.savez(WORK / "shuffled.npz", **{k: (z[k][perm] if k in ("oof", "y", "fold", "ids") else z[k]) for k in z.files})
p = subprocess.run([sys.executable, "-I", str(ROOT / "analysis_v15/R6_8b_seed3/avg_seeds.py"), str(a), str(WORK / "shuffled.npz"), str(WORK / "avg.npz")],
                   capture_output=True, text=True)
print(p.stdout[-1200:], p.stderr[-600:])
check("E 종료 코드 0, 끝 표시", p.returncode == 0 and "### R6 AVG 끝" in p.stdout)
if p.returncode == 0:
    za = np.load(WORK / "avg.npz")
    check("E 같은 OOF 둘(하나는 줄을 섞음)의 평균 = 그 OOF, ids·y·fold 같음", np.array_equal(za["oof"], z["oof"]) and (za["ids"] == z["ids"]).all()
          and (za["y"] == z["y"]).all() and (za["fold"] == z["fold"]).all() and "줄 순서 같음 False" in p.stdout
          and "1순위 불일치 비율 0.0000" in p.stdout)

print(f"\n{'CPU smoke 통과' if ok else 'CPU smoke 실패'} | {(time.time() - T0) / 60:.1f}분")
print("### R6 SMOKE 끝" if ok else "### R6 SMOKE 실패")
if not ok:
    sys.exit(1)
