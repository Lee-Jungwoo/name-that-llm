"""v15-R6b CPU smoke (design 5.1): Colab 실행 사본(S45, REF43)을 작은 가짜 Qwen3로 돌려 봅니다.
틀: analysis_v15/R6_8b_seed3/smoke_cpu.py (실행 사본의 코드 셀을 차례로 exec), analysis_v12/H4_lora_seed_avg/cpu_check.py.

- 모델: out/v12/H4/cpu_check/tiny_qwen3(무작위 작은 Qwen3, 18층, hidden 32, v12-H4 CPU 점검이 만든 것)을 작업 폴더로 복사해 씁니다(원본은 그대로).
  실제 4B는 이 서버에서 돌리지 않습니다. 배치 순서 해시도 이 서버(aarch64)에서는 원 로그(Kaggle, x86)와 같을 수 없어(정렬 동점 순서, 토크나이저도 다름)
  해시가 다시 계산해도 같은지와 시드끼리 다른지만 봅니다. 원 로그와의 해시·손실 비교는 VM의 REF43이 합니다.
- Stage 1 가중치: 작은 모델의 처음 상태를 ntl_lora_v9_stage1.pt 이름으로 저장해 씁니다(md5 기대값은 NTL_R6B_S1_MD5로 넘김).
- Stage 2는 시간 예산을 작게 줘 fold마다 몇 스텝만 돕니다(REF43은 108스텝 모두).
실행 순서:
  0. 작은 Stage 1 가중치 만들기
  A. S45 첫 실행: fold 2개를 학습한 뒤 NTL_STOP_AT을 지금으로 바꿔 fold 2 앞에서 멈추는지("== R6b STOP ==")
  B. S45 다시 실행: 저장된 fold 0·1을 쓰고 fold 2~4만 학습, OOF와 끝 표시
  C. 잘못된 Stage 1(md5 기대값 = 실제 v9 Stage 1의 값): 시작 셀에서 멈추는지
  D. REF43: 108스텝에서 멈추고 원 로그 기대값과 비교(작은 모델이라 다름 → FAIL로 멈춤). 비교 규칙(OK·NEAR·FAIL)은 같은 로그에 기대값만 바꿔 점검
사용: <python> -I smoke_cpu.py <실행 사본 폴더(v15r6b_S45.ipynb, v15r6b_REF43.ipynb)> <작업 폴더(새 폴더)>
"""
import contextlib, hashlib, io, json, os, re, shutil, sys, time
from pathlib import Path

import numpy as np

T0 = time.time()
ROOT = Path(__file__).resolve().parents[2]
RUN, WORK = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve()
assert not WORK.exists() or not any(WORK.iterdir()), f"{WORK}는 빈 새 폴더여야 합니다."
WORK.mkdir(parents=True, exist_ok=True)
MODEL = WORK / "tiny_qwen3"
shutil.copytree(ROOT / "out/v12/H4/cpu_check/tiny_qwen3", MODEL)
TAG, S1_NAME = "v15r6b_s45", "ntl_lora_v9_stage1.pt"
REAL_S1_MD5 = "8dc7e64718c355674cf5af37126e1fa7"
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
(INP / "r6b").mkdir()
NO_CV = lambda s: s.replace("def quick_cv(folds):\n", "def quick_cv(folds):\n    return float('nan')  # smoke: 둘째 실행부터 빠른 CV를 건너뜀\n")


def run_nb(label, nb_name, work, over, env=None, patch=None, hooks=None, stop_before=None):
    """실행 사본의 코드 셀을 차례로 exec. 환경 변수는 첫 셀 앞에서 넣습니다(Colab 자리의 경로·설정). 예외는 잡아서 돌려줍니다."""
    print(f"\n######## {label}: {nb_name} | 실행 폴더 {work.name} | {(time.time() - T0) / 60:.1f}분", flush=True)
    work.mkdir(parents=True, exist_ok=True)
    nb = json.load(open(RUN / nb_name, encoding="utf-8"))
    codes = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    assert codes[0].startswith("# Colab 실행 사본 전용(v15-R6b"), nb_name
    for k in [k for k in os.environ if k.startswith("NTL_")]:
        del os.environ[k]
    os.environ.update(NTL_R6B_CPU_CHECK="1", NTL_INPUT=str(INP), NTL_BASE_MODEL=str(MODEL), NTL_WORK=str(work),
                      NTL_R6B_CFG_OVER=json.dumps(dict(force_lora=True, **over)), **(env or {}))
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
G0, txt0, err0 = run_nb("0 준비", "v15r6b_S45.ipynb", WORK / "prep", dict(), stop_before="# 실행 사본 전용(v15-R6b S45): 입력 확인")
assert err0 is None, err0
import torch
torch.manual_seed(0)
m0, tok0 = G0["build_classifier"](str(MODEL), torch.device("cpu"))
torch.save({"state": G0["trainable_state"](m0), "cfg": G0["CFG"], "labels": G0["LABELS"]}, INP / "r6b" / S1_NAME)
TINY_MD5 = hashlib.md5(open(INP / "r6b" / S1_NAME, "rb").read()).hexdigest()
print("\n== 0. 준비 ==")
mT1 = re.search(r"StratifiedGroupKFold가 Kaggle 커널 분할과 같은가: (\w+) \| scikit-learn ([\d.]+)", txt0)
check("T1 fold 줄이 나옴 (값은 scikit-learn 판에 따라 다름. fold는 넣어 둔 커널 분할을 씀)", mT1 is not None, mT1.group(0) if mT1 else "")
check("쓰는 fold = oof_v4.npz의 fold, fold별 검증 행 [540, 540, 540, 539, 540]",
      all((np.where(np.load(ROOT / "analysis_v4/oof_v4.npz", allow_pickle=True)["fold"] == k)[0] == b).all() for k, (_, b) in enumerate(G0["cv_folds"]))
      and [len(b) for _, b in G0["cv_folds"]] == [540, 540, 540, 539, 540])
check("파일 이름: Stage 1은 v9 이름, fold·OOF는 태그", G0["STAGE1_FILE"] == S1_NAME and G0["FOLD_FILES"][0] == f"ntl_lora_{TAG}_fold0.pt"
      and G0["LORA_OOF_FILE"] == f"ntl_lora_{TAG}_oof.npz" and G0["FULL_FILE"] == f"ntl_lora_{TAG}_full.pt", G0["FOLD_FILES"][0])
check("NTL_CFG: seed 45, 태그, folds, 4 x 2, 예산 1.0h, CFG seed 42", (G0["CFG"]["lora_stage2_seed"], G0["CFG"]["lora_file_tag"], G0["CFG"]["lora_test"],
      G0["CFG"]["batch_size"], G0["CFG"]["grad_accum"], G0["CFG"]["stage2_budget_h"], G0["CFG"]["seed"], G0["CFG"]["use_deberta"]) == (45, TAG, "folds", 4, 2, 1.0, 42, False))
check("Open Pool 없음(Stage 1을 하지 않음)", G0["pool"] is None and "Open Pool: 없음" in txt0)
print(f"작은 Stage 1 가중치 md5 {TINY_MD5}")
# 배치 순서 해시를 실행 사본의 함수로 따로 다시 계산 (마이크로 배치 4): seed 42, 43, 44, 45
REHASH = {}
for _k, (_a, _) in enumerate(G0["cv_folds"]):
    _ids, _ = G0["tokenize_all"](tok0, G0["train"].text.values[_a].tolist())
    _len = np.array([len(x) for x in _ids])
    REHASH[_k] = {sd: G0["batch_order_hash"](G0["make_batches"](_len, 4, True, seed=sd)) for sd in (42, 43, 44, 45)}
print("다시 계산한 해시(마이크로 배치 4):", REHASH, "| numpy", np.__version__, "|", __import__("platform").machine())
check("다시 계산한 해시: fold마다 seed 42·43·44·45가 모두 다름", all(len(set(v.values())) == 4 for v in REHASH.values()))
del G0, m0
ENV = dict(NTL_R6B_S1_MD5=TINY_MD5)

# ================================================================ A. S45 첫 실행: fold 2 앞에서 멈춤
calls = []


def stop_after_two(G):
    orig = G["train_stage"]

    def wrapped(*a, **k):
        r = orig(*a, **k)
        calls.append(a[8] if len(a) > 8 else k.get("name"))
        if len(calls) == 2:
            os.environ["NTL_STOP_AT"] = str(time.time())  # fold 2 시작 전: 남은 0분 < 20분
        return r
    G["train_stage"] = wrapped


wA = WORK / "s45"
G_A, txt_A, err_A = run_nb("A S45 첫 실행", "v15r6b_S45.ipynb", wA, dict(stage2_budget_h=0.002),
                           env=dict(ENV, NTL_STOP_AT=str(time.time() + 6 * 3600)), hooks=stop_after_two)
print("\n== A. S45 첫 실행 (fold 2 앞에서 멈춤) ==")
check("A 시작 표시", "== R6b START == v15r6b_s45 | stage2 seed 45 | CFG seed 42 | 배치 4 x 2 | lora_test folds" in txt_A)
check("A T3 줄: Stage 1 md5", f"md5 {TINY_MD5} (기대 {TINY_MD5})" in txt_A)
check("A 저장된 Stage 1을 읽음(입력 폴더), Stage 1 학습 없음", f"저장된 Stage 1 가중치를 사용합니다: {INP / 'r6b' / S1_NAME}" in txt_A and "[stage1]" not in txt_A)
check("A LoRA 층 72개, 깊이 7개", "LoRA 층 72개" in txt_A and "깊이 [2, 4, 6, 9, 12, 15, 18]" in txt_A)
check("A stage1 fold 0 BA 줄", "stage1 fold 0 BA:" in txt_A)
check("A fold 0·1만 학습", calls == ["stage2-fold0", "stage2-fold1"], calls)
check("A 멈춤 표시", err_A is not None and "이어 합니다" in err_A and "== R6b STOP == v15r6b_s45 | RuntimeError: fold 2: NTL_STOP_AT까지" in txt_A
      and "== R6b FAIL ==" not in txt_A and "== R6b TRAIN DONE" not in txt_A, err_A)
haveA = sorted(p.name for p in wA.iterdir())
check("A 파일: fold 0·1 가중치와 Stage 1 사본만", haveA == sorted([f"ntl_lora_{TAG}_fold{k}.pt" for k in (0, 1)] + [S1_NAME]), haveA)
del G_A

# ================================================================ B. S45 다시 실행: 이어 하기 → 끝
calls.clear()


def count_only(G):
    orig = G["train_stage"]

    def wrapped(*a, **k):
        calls.append(a[8] if len(a) > 8 else k.get("name"))
        return orig(*a, **k)
    G["train_stage"] = wrapped


G_B, txt_B, err_B = run_nb("B S45 이어 하기", "v15r6b_S45.ipynb", wA, dict(stage2_budget_h=0.002), env=ENV, patch=NO_CV, hooks=count_only)
print("\n== B. S45 이어 하기 ==")
check("B 예외 없음", err_B is None, err_B)
check("B 시작 줄에 이미 있는 fold 가중치 2개", f"이미 있는 fold 가중치 ['ntl_lora_{TAG}_fold0.pt', 'ntl_lora_{TAG}_fold1.pt']" in txt_B)
check("B fold 0·1은 저장된 가중치 사용, fold 2~4만 학습", all(f"fold {k}: 저장된 가중치" in txt_B for k in (0, 1))
      and calls == ["stage2-fold2", "stage2-fold3", "stage2-fold4"], calls)
txt_all = txt_A + txt_B
hs = {int(k): (a, b) for k, a, b in re.findall(r"\[stage2-fold(\d)\] 첫 epoch 배치 순서 해시: seed 42 (\w+) / 실행 seed 45 (\w+)", txt_all)}
check("배치 순서 해시 줄 5개(full 없음), seed 42·실행 seed 45 값이 다시 계산한 값과 같음",
      len(hs) == 5 and all(hs[k] == (REHASH[k][42], REHASH[k][45]) for k in hs) and "[stage2-full]" not in txt_all, {k: v for k, v in sorted(hs.items())})
check("실행 seed 45 해시가 seed 42·43·44 해시와 다름 (5 fold)", len(hs) == 5 and all(hs[k][1] not in (REHASH[k][42], REHASH[k][43], REHASH[k][44]) for k in hs))
check("fold마다 540스텝 (스케줄 길이)", all(re.search(rf"\[stage2-fold{k}\] 시간 예산 도달, \d+/540 스텝에서 중단", txt_all) for k in range(5)))
check("테스트 로짓은 fold 평균(full 학습 없음)", "테스트 로짓: fold 모델 5개 평균" in txt_B and "테스트 로짓: train 전체로 학습한 모델" not in txt_B)
want = sorted([f"ntl_lora_{TAG}_fold{k}.pt" for k in range(5)] + [f"ntl_lora_{TAG}_oof.npz", S1_NAME])
haveB = sorted(p.name for p in wA.iterdir())
check("B 파일: fold 가중치 5, OOF, Stage 1 사본 (full 없음)", haveB == want, haveB)
check("B 끝 표시", "== R6b TRAIN DONE v15r6b_s45 ==" in txt_B and "== R6b FAIL ==" not in txt_B and "== R6b STOP ==" not in txt_B)
check("B LoRA OOF BA 줄과 저장 줄", "LoRA OOF BA:" in txt_B and f"저장: {wA / ('ntl_lora_' + TAG + '_oof.npz')}" in txt_B)
z = np.load(wA / f"ntl_lora_{TAG}_oof.npz")
z4 = np.load(ROOT / "analysis_v4/oof_v4.npz", allow_pickle=True)
z10 = np.load(ROOT / "analysis_v10/oof_v10.npz", allow_pickle=True)
z43 = np.load(ROOT / "out/v12/H4/s43/ntl_lora_v12h4_s43_oof.npz")
check("OOF 키 = s43 OOF 키", sorted(z.files) == sorted(z43.files) == sorted(["oof", "test", "y", "fold", "ids", "test_ids"]), z.files)
check("OOF 모양 [2,699 x 18] float32, 유한", z["oof"].shape == (2699, 18) and z["oof"].dtype == np.float32 and np.isfinite(z["oof"]).all())
check("ids·fold·y = oof_v4·oof_v10·s43 OOF", (z["fold"] == z4["fold"]).all() and (z["y"] == z4["y"]).all() and (z["y"] == z10["y"]).all()
      and (z["ids"] == z10["ids"].astype(str)).all() and (z["ids"] == z43["ids"]).all() and (z["fold"] == z43["fold"]).all() and (z["y"] == z43["y"]).all())
ck = torch.load(wA / f"ntl_lora_{TAG}_fold4.pt", map_location="cpu", weights_only=True)
ck43 = torch.load(ROOT / "out/v12/H4/s43/ntl_lora_v12h4_s43_fold4.pt", map_location="cpu", weights_only=True)
check("fold 가중치 cfg: 태그·seed 45·4 x 2·folds", (ck["cfg"]["lora_file_tag"], ck["cfg"]["lora_stage2_seed"], ck["cfg"]["batch_size"], ck["cfg"]["grad_accum"], ck["cfg"]["lora_test"])
      == (TAG, 45, 4, 2, "folds"), {k: ck["cfg"][k] for k in ("lora_file_tag", "lora_stage2_seed", "batch_size", "grad_accum", "lora_test")})
dcfg = {k: (ck43["cfg"].get(k), ck["cfg"].get(k)) for k in sorted(set(ck["cfg"]) | set(ck43["cfg"])) if ck["cfg"].get(k) != ck43["cfg"].get(k)}
check("fold 가중치 cfg와 s43 fold 가중치 cfg의 차이 = seed, 태그, lora_test + smoke 전용 둘(force_lora, stage2_budget_h)",
      sorted(dcfg) == ["force_lora", "lora_file_tag", "lora_stage2_seed", "lora_test", "stage2_budget_h"], dcfg)
check("fold 가중치의 텐서 이름 = s43 fold 가중치의 텐서 이름 (160개)", set(ck["state"]) == set(ck43["state"]) and len(ck["state"]) == 160, len(ck["state"]))
del G_B

# ================================================================ C. 잘못된 Stage 1
G_C, txt_C, err_C = run_nb("C 잘못된 Stage 1", "v15r6b_S45.ipynb", WORK / "s45_bad", dict(stage2_budget_h=0.002), patch=NO_CV)
print("\n== C. 잘못된 Stage 1 ==")
check("C Stage 1 md5가 기대값(실제 v9 Stage 1)과 다르면 시작 셀에서 멈춤", err_C is not None and "Stage 1 가중치 md5가 다릅니다" in err_C
      and REAL_S1_MD5 in err_C and "== R6b START ==" not in txt_C and not any((WORK / "s45_bad").iterdir()), err_C)
del G_C

# ================================================================ D. REF43
wD = WORK / "ref43"
G_D, txt_D, err_D = run_nb("D REF43 (원 로그 기대값)", "v15r6b_REF43.ipynb", wD, dict(stage2_budget_h=0.5), env=ENV, patch=NO_CV)
print("\n== D. REF43 ==")
mD = re.search(r"R6b REF43 비교 \| 배치 순서 해시 seed 42 (\w+) / seed 43 (\w+) \(원 로그 036883cbd234 / e9879d16e55b\) (\S+) \| 54/540 손실 ([\d.]+) .*? 108/540 손실 ([\d.]+) ", txt_D)
check("D 시작 표시 (seed 43)", "== R6b START == v15r6b_ref43 | stage2 seed 43 | CFG seed 42 | 배치 4 x 2 | lora_test folds" in txt_D)
check("D stage1 fold 0 BA 줄", "stage1 fold 0 BA:" in txt_D and "(원 로그 0.5611)" in txt_D)
check("D 108스텝에서 멈춤", "[stage2-fold0] R6b REF43: 108/540 스텝에서 멈춤(재현 점검)" in txt_D and "[stage2-fold0] 162/540" not in txt_D)
check("D 비교 줄이 나옴, 해시 = 다시 계산한 fold 0의 seed 42·43 해시", mD is not None and (mD.group(1), mD.group(2)) == (REHASH[0][42], REHASH[0][43]),
      mD.group(0)[:220] if mD else "")
check("D 작은 모델은 원 로그와 달라 FAIL로 멈춤 (다름 → 체인 중단 경로)", err_D is not None and "원 로그와 다름" in err_D and "== R6b REF43 FAIL ==" in txt_D
      and "== R6b REF43 OK ==" not in txt_D and "== R6b REF43 NEAR ==" not in txt_D, err_D)
check("D 가중치·OOF를 저장하지 않음", not any(wD.iterdir()), sorted(p.name for p in wD.iterdir()))
cmp = G_D["r6b_ref_compare"]
del G_D
if mD:  # 비교 규칙: 같은 로그를 기대값만 바꿔 다시 비교 (학습을 다시 돌리지 않음)
    real = {"hash42": mD.group(1), "hash": mD.group(2), "loss": {"54": float(mD.group(4)), "108": float(mD.group(5))}}
    txt_tr = txt_D[:txt_D.index("R6b REF43 비교")]
    cases = [("기대값 = 이 실행의 값 → OK", real, "OK"),
             ("손실 +0.004 → OK", dict(real, loss={"54": real["loss"]["54"] + 0.004, "108": real["loss"]["108"]}), "OK"),
             ("손실 +0.03 → NEAR", dict(real, loss={"54": real["loss"]["54"], "108": real["loss"]["108"] + 0.03}), "NEAR"),
             ("손실 +0.06 → FAIL", dict(real, loss={"54": real["loss"]["54"] + 0.06, "108": real["loss"]["108"]}), "FAIL"),
             ("seed 43 해시 다름 → FAIL", dict(real, hash="000000000000"), "FAIL"),
             ("seed 42 해시 다름 → FAIL", dict(real, hash42="000000000000"), "FAIL"),
             ("원 로그 기대값(4B) → FAIL (작은 모델)", {"hash42": "036883cbd234", "hash": "e9879d16e55b", "loss": {"54": 1.405, "108": 1.258}}, "FAIL")]
    for name, exp, want_state in cases:
        got, line = cmp(txt_tr, exp)
        check(f"D 비교 규칙: {name}", got == want_state, f"| {got}")
    check("D 비교 규칙: 로그 줄이 없으면 FAIL", cmp("", real)[0] == "FAIL")

# ================================================================ E. vm_chain.py가 읽는 표시 줄
print("\n== E. 체인 표시 줄 ==")
chain = (ROOT / "analysis_v15/R6b_4b_seed3/colab/vm_chain.py").read_text()
has = lambda txt, marker: re.search(r"^" + re.escape(marker), txt, re.M) is not None
check("E vm_chain.py의 표시 문자열이 실행 사본의 출력 줄 맨 앞에 나옴", all(m in chain for m in ("== R6b TRAIN DONE v15r6b_s45 ==", "== R6b STOP ==", "== R6b REF43 OK ==", "== R6b REF43 NEAR =="))
      and has(txt_B, "== R6b TRAIN DONE v15r6b_s45 ==") and has(txt_A, "== R6b STOP ==") and has(txt_D, "== R6b REF43 FAIL ==") and has(txt_D, "R6b REF43 비교 ")
      and len(re.findall(r"^fold \d: LoRA BA .*", txt_all, re.M)) == 7)

print(f"\n{'CPU smoke 통과' if ok else 'CPU smoke 실패'} | {(time.time() - T0) / 60:.1f}분")
print("### R6b SMOKE 끝" if ok else "### R6b SMOKE 실패")
if not ok:
    sys.exit(1)
