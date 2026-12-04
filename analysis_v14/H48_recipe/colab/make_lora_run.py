"""v14-H48: 학습 노트북(name_that_llm_v14_H48.ipynb) -> 군 하나의 Colab 'LoRA만' 실행 사본.
analysis_v14/H12_lora_s1b_clean/colab/make_lora_run.py를 복사해 고쳤습니다(원본은 그대로). Kaggle 모드는 뺐습니다(S1 승인 = Colab T4).

H12 도구와 같은 것: n-gram 학습과 LoRA 셀 뒤의 모든 셀은 뺍니다(블렌드·게이트는 서버에서 저장된 OOF로 계산).
  fold는 analysis_v4/oof_v4.npz의 fold(= Kaggle 커널 분할)를 씁니다(T1 줄 출력). Colab 준비 셀에서 Open Pool을 내려받지 않습니다
  (bootstrap.sh가 서버의 11/18 판 사본 data/open-pool/ntl_open_pool.parquet, md5 10d1c13b…를 /content/data/open-pool/에 올림).
v14-H48에서 바뀐 것:
- 군 (design 3.2절). 모든 군의 실행 폴더(NTL_WORK)는 /content/out/H48 하나(Stage 1b 가중치를 H48_42·H48_43이 같이 씀).
    H48_42 : 태그 v14h48_42,   Stage 1b "v9pool"(태그 v14h48), Stage 2 seed 42
    H48_43 : 태그 v14h48_43,   Stage 1b "v9pool"(태그 v14h48), Stage 2 seed 43  (Stage 1b 가중치가 있어야 함. 없으면 멈춤)
    C0_42  : 태그 v14h48c0_42, Stage 1b 없음(v12-H4와 같은 경로), Stage 2 seed 42
    C0_43  : 태그 v14h48c0_43, Stage 1b 없음, Stage 2 seed 43
  단계 p0: lora_run_folds [0], lora_test "folds".
  단계 p1: lora_run_folds [1, 2, 3, 4], lora_test "folds". H48 군은 P0의 Stage 1b 가중치를 입력
           (/content/data/h48/ntl_lora_v14h48_stage1b.pt)에서 씀(없으면 멈춤).
           v15 개정(design 11장 3, 2026-12-04): H48_42 full 모델은 만들지 않습니다(이전 판은 H48_42만 "full").
           대신 fold마다 test 로짓을 /content/out/H48/ntl_lora_<태그>_test_fold<k>.npy로 저장합니다(p1의 모든 군; fold 0 test는
           P0 npz의 test = fold 0 모델 test). LB 후보 = H48_42 fold 0~4 test 로짓 평균.
  공통: lora_stage1b_lr 1e-4, lora_stage1b_budget_h 14(멈춤은 NTL_STOP_AT이 정함), lora_stage1b_val_points 2(0%: T2 / 100%: Stage 1b 끝).
- 실행 셀을 try로 감싸 실패하면 "== H48 FAIL == <tag>", 이어 할 수 있는 멈춤(NTL_STOP_AT·시간 예산)이면 "== H48 STOP == <tag>".
  끝 표시는 학습 노트북의 "== H48 TRAIN DONE <tag> ==".
- full(p1 H48_42)은 NTL_STOP_AT까지 남은 시간이 NTL_FULL_MIN_LEFT_MIN(기본 45)분 이상일 때만(H12 도구와 같음).
- 점검용 군 V12H4REF(smoke_cpu.py만 씀): name_that_llm_v12_H4.ipynb를 같은 방식으로 자른 사본(태그 v12h4ref, seed 42, fold 5개).
- 노트북 메타데이터 ntl_h48에 군·단계·NTL_CFG를 적습니다(smoke_cpu.py가 읽음).

사용: make_lora_run.py <학습 nb> <실행 사본 nb> <H48_42|H48_43|C0_42|C0_43|V12H4REF> [p0|p1] ['<NTL_CFG 추가 JSON>']
예:   make_lora_run.py name_that_llm_v14_H48.ipynb out/v14/H48/work/run/v14h48_H48_42.ipynb H48_42 p0
"""
import ast, json, sys
from pathlib import Path

src, dst, GROUP = sys.argv[1], sys.argv[2], sys.argv[3]
STAGE = sys.argv[4] if len(sys.argv) > 4 else "p0"
extra = json.loads(sys.argv[5]) if len(sys.argv) > 5 else {}
assert STAGE in ("p0", "p1"), STAGE
S1B = dict(lora_stage1b_mode="v9pool", lora_stage1b_tag="v14h48")
GROUPS = {
    "H48_42": dict(lora_file_tag="v14h48_42", lora_stage2_seed=42, **S1B),
    "H48_43": dict(lora_file_tag="v14h48_43", lora_stage2_seed=43, **S1B),
    "C0_42": dict(lora_file_tag="v14h48c0_42", lora_stage2_seed=42),
    "C0_43": dict(lora_file_tag="v14h48c0_43", lora_stage2_seed=43),
    "V12H4REF": dict(lora_file_tag="v12h4ref", lora_stage2_seed=42, lora_test="folds"),
}
assert GROUP in GROUPS, GROUP
REF = GROUP == "V12H4REF"
BASE = {"batch_size": 4, "grad_accum": 2, "ngram_train_weights": [12.0], "use_deberta": False}
if not REF:
    BASE.update(lora_stage1b_lr=1e-4, lora_stage1b_budget_h=14.0, lora_stage1b_val_points=2,
                lora_run_folds=[0] if STAGE == "p0" else [1, 2, 3, 4],
                lora_test="folds")  # v15 개정(design 11장 3): p1 H48_42도 full 없음
CFGX = {**BASE, **GROUPS[GROUP], **extra}
TAG = CFGX["lora_file_tag"]
nb = json.load(open(src, encoding="utf-8"))


def rep(s, old, new, count=1):
    assert s.count(old) == count, (s.count(old), old[:60])
    return s.replace(old, new)


def code_cell(text):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": text.splitlines(keepends=True)}


cells, run_cell = [], None
for c in nb["cells"]:
    s = "".join(c["source"])
    if c["cell_type"] != "code":
        continue
    if "drive.mount" in s or s.startswith("plt.rcParams.update"):
        continue
    if s.startswith("# Colab 전용 준비"):
        s = rep(s, """NTL_CFG='{"batch_size": 4, "grad_accum": 2, "ngram_train_weights": [12.0], "use_deberta": false}'""",
                "NTL_CFG=" + repr(json.dumps(CFGX)))
        s = rep(s, 'NTL_WORK="/content/out",', 'NTL_WORK="/content/out/H48",  # v14-H48: 모든 군이 같은 실행 폴더')
        s = rep(s, '    os.makedirs("/content/out", exist_ok=True)\n', '    os.makedirs("/content/out/H48", exist_ok=True)\n')
        a = s.index("    # Open Pool: 공개 데이터셋이라")
        b = s.index('    print(f"Open Pool: {os.path.getsize(pool_file) / 1e6:.0f}MB")\n')
        b += len('    print(f"Open Pool: {os.path.getsize(pool_file) / 1e6:.0f}MB")\n')
        s = s[:a] + ('    pool_file = "/content/data/open-pool/ntl_open_pool.parquet"  # v14-H48: bootstrap.sh가 서버 사본(11/18 판)을 올림. 내려받지 않음\n'
                     '    print(f"Open Pool: {os.path.getsize(pool_file) / 1e6:.0f}MB" if os.path.exists(pool_file) else "Open Pool 없음")\n') + s[b:]
        a = s.index('    if os.path.exists("/content/out/ntl_lora_v9_stage1_ckpt.pt"):')
        s = s[:a] + ('    import glob as _glob\n'
                     f'    print("v14-H48 군 {GROUP} 단계 {STAGE} | 입력:", sorted(_glob.glob("/content/data/**/*.p*", recursive=True)))\n'
                     '    print("실행 폴더 /content/out/H48:", sorted(os.listdir("/content/out/H48")))\n')
    elif s.startswith("cv_folds = list("):
        s = rep(s, 'print(f"프롬프트 그룹 KFold BA: {quick_cv(cv_folds):.4f}")', '''# 실행 사본 전용: fold는 Kaggle 커널의 분할(oof_v4.npz의 fold)을 그대로 씁니다. scikit-learn 버전이 달라도 같은 분할이 됩니다.
_z = np.load(os.environ.get("NTL_FOLD_REF", "/content/run/oof_v4.npz"), allow_pickle=True)
assert (_z["y"] == y).all() and (_z["prompt_id"] == groups).all()
_f = np.zeros(len(train), dtype=int)
for _k, (_, _b) in enumerate(cv_folds):
    _f[_b] = _k
print("T1 StratifiedGroupKFold가 Kaggle 커널 분할과 같은가:", bool((_f == _z["fold"]).all()), "| scikit-learn", __import__("sklearn").__version__)
cv_folds = [(np.where(_z["fold"] != k)[0], np.where(_z["fold"] == k)[0]) for k in range(CFG["n_folds"])]
print("T1 fold별 검증 행:", [len(b) for _, b in cv_folds])
print(f"프롬프트 그룹 KFold BA: {quick_cv(cv_folds):.4f}")''')
    elif s.startswith("FUNCTION_WORDS = set("):
        s = s.split("class MultiViewVectorizer")[0]  # sample_pool까지만 (n-gram 학습은 뺌)
        assert "def sample_pool" in s
    elif s.startswith("holdout_idx = cv_folds[0][1]"):
        start_line = ("print(\"== H48 START ==\", CFG[\"lora_file_tag\"], \"| 단계\", " + repr(STAGE) + ", \"| stage1b\", CFG.get(\"lora_stage1b_mode\"), "
                      "CFG.get(\"lora_stage1b_tag\"), \"| stage2 seed\", CFG[\"lora_stage2_seed\"], \"| fold\", CFG.get(\"lora_run_folds\"),\n"
                      "      \"| lora_test\", CFG[\"lora_test\"], \"| CFG seed\", CFG[\"seed\"], \"| 실행 폴더\", WORK_DIR.resolve(), \"| NTL_STOP_AT\", "
                      "os.environ.get(\"NTL_STOP_AT\"), \"|\", elapsed(), flush=True)\n"
                      "assert CFG[\"seed\"] == 42, CFG\n")
        if GROUP.startswith("H48") and STAGE == "p0" and GROUP != "H48_42":
            start_line += ("assert find_optional(STAGE1B_FILE) is not None or (WORK_DIR / STAGE1B_FILE).exists(), "
                           "f\"{CFG['lora_file_tag']}: Stage 1b 가중치 {STAGE1B_FILE}가 없습니다(H48_42가 먼저 Stage 1b를 끝내야 함).\"\n")
        if GROUP.startswith("H48") and STAGE == "p1":
            start_line += ("assert find_optional(STAGE1B_FILE) is not None, "
                           "f\"{CFG['lora_file_tag']}: 입력에 P0 Stage 1b 가중치 {STAGE1B_FILE}가 없습니다(Stage 1b를 다시 학습하지 않음).\"\n")
        s = rep(s, "print(f\"device={device}, base={base_dir}, LoRA 실행={run_lora}\")",
                "print(f\"device={device}, base={base_dir}, LoRA 실행={run_lora}\")\n"
                "if device.type == \"cuda\":\n"
                "    print(\"GPU:\", torch.cuda.get_device_name(0), \"| capability\", torch.cuda.get_device_capability(0), \"| torch\", torch.__version__,\n"
                "          \"| transformers\", __import__(\"transformers\").__version__, \"| 정밀도\", \"bf16\" if torch.cuda.get_device_capability(0)[0] >= 8 else \"fp16 + GradScaler\")\n"
                + start_line)
        # full 전에 OOF를 저장(test = fold 평균), full은 NTL_STOP_AT까지 남은 시간이 충분할 때만 (H12 도구와 같음)
        save_block = '''    fold_of = np.zeros(len(train), dtype=int)
    for k, (_, b) in enumerate(cv_folds):
        fold_of[b] = k
    np.savez(WORK_DIR / LORA_OOF_FILE, oof=lora_oof, test=lora_test, y=y, fold=fold_of,
             ids=train.id.astype(str).values.astype("U"), test_ids=test.id.astype(str).values.astype("U"))
'''
        assert s.count(save_block) == 1
        s = rep(s, '''    if CFG["lora_test"] == "full":
        lora_test = full_test_logits(model, tok, device)
''', '''    # 실행 사본 전용(v14-H48): full 전에 OOF를 저장(test = fold 평균). full은 NTL_STOP_AT까지 남은 시간이 충분할 때만
''' + save_block + '''    print("저장(full 전, test = fold 평균):", WORK_DIR / LORA_OOF_FILE, "|", elapsed(), flush=True)
    _left_min = (float(os.environ.get("NTL_STOP_AT", "inf")) - time.time()) / 60
    _need_min = float(os.environ.get("NTL_FULL_MIN_LEFT_MIN", "45"))
    _full_saved = find_optional(FULL_FILE) is not None or (WORK_DIR / FULL_FILE).exists()
    if CFG["lora_test"] == "full" and _left_min < _need_min and not _full_saved:
        print(f"full 건너뜀: NTL_STOP_AT까지 {_left_min:.0f}분 < {_need_min:.0f}분. 다음 VM에서 같은 사본을 다시 돌리면 full만 합니다.", flush=True)
        CFG["lora_test"] = "folds"
    if CFG["lora_test"] == "full":
        lora_test = full_test_logits(model, tok, device)
''')
        s = rep(s, 'print("LoRA를 건너뜁니다. GPU와 Qwen3 입력을 확인하세요. n-gram만으로 제출 파일을 만듭니다.")',
                'raise RuntimeError("LoRA를 돌리지 못했습니다(GPU 또는 Qwen3 입력 없음).")  # 실행 사본 전용(v14-H48)')
        if REF:  # 점검용 v12-H4 사본에도 같은 끝 표시
            s = rep(s, '    print("저장:", WORK_DIR / LORA_OOF_FILE)\n',
                    '    print("저장:", WORK_DIR / LORA_OOF_FILE)\n    print(f"== H48 TRAIN DONE {CFG[\'lora_file_tag\']} ==", elapsed(), flush=True)\n')
        body = "".join("    " + l if l.strip() else l for l in s.splitlines(keepends=True))
        run_cell = (f"# 실행 사본 전용(v14-H48): 실패·멈춤 표시를 찍기 위해 실행 셀을 try로 감쌌습니다(내용은 학습 노트북 셀과 같음).\n"
                    f"try:\n{body}"
                    "except BaseException as _e:\n"
                    "    _m = f\"{type(_e).__name__}: {_e}\"\n"
                    "    print(\"== H48 STOP ==\" if \"이어 합니다\" in _m else \"== H48 FAIL ==\", CFG[\"lora_file_tag\"], \"|\", _m, flush=True)\n"
                    "    raise\n")
        cells.append(code_cell(run_cell))
        break
    if STAGE == "p1" and not REF and "def cv_after_stage1" in s:  # v15 개정(design 11장 3): fold별 test 로짓 저장
        s = rep(s, '''        tests.append(predict_logits(model, tok, device, test.text.values))
        print(f"fold {k}: LoRA BA''', '''        tests.append(predict_logits(model, tok, device, test.text.values))
        np.save(WORK_DIR / f"ntl_lora_{CFG['lora_file_tag']}_test_fold{k}.npy", tests[-1])  # 실행 사본 전용(v14-H48 p1, design 11장 3)
        print(f"fold {k}: test 로짓 저장 ntl_lora_{CFG['lora_file_tag']}_test_fold{k}.npy {tests[-1].shape}", flush=True)
        print(f"fold {k}: LoRA BA''')
    c["source"] = s.splitlines(keepends=True)
    cells.append(c)
assert run_cell is not None
nb["cells"] = cells
for c in cells:
    ast.parse("".join(c["source"]))
    c["outputs"], c["execution_count"] = [], None
nb.setdefault("metadata", {})["ntl_h48"] = {"group": GROUP, "stage": STAGE, "ntl_cfg": CFGX, "work": "/content/out/H48"}
Path(dst).parent.mkdir(parents=True, exist_ok=True)
json.dump(nb, open(dst, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print(dst, len(cells), "cells | 군", GROUP, "| 단계", STAGE, "| NTL_CFG", CFGX)
