"""name_that_llm_v14_H12.ipynb -> name_that_llm_v14_H48.ipynb (v14-H48: LoRA v9 Stage 1을 같은 v9 풀에서 1 epoch 더 = Stage 1b "v9pool").

설계: analysis_v14/H48_recipe/design.md 3.3절. H12 노트북(v12-H4 + Stage 1b)에 더하는 것:
1. CFG 새 키
   - lora_stage1b_mode: None(= H12 동작, lora_stage1b_file 사용) | "v9pool"(이번). "v9pool"이면 Stage 1b 데이터를 v9 Stage 1과 같은 함수
     lora_stage1_pool()로 만들고(풀 전체 + train prompt id 행 빼기 + 라벨 균형 가중치), make_batches의 epoch 번호를 1로 씀(seed 42 + 1 = 43).
   - lora_stage1b_tag: Stage 1b 가중치·체크포인트 파일 이름 태그(None이면 lora_file_tag). H48_42·H48_43이 같은 Stage 1b 가중치를 씀.
   - lora_run_folds: Stage 2에서 돌릴 fold 목록(P0 = [0], P1 = [1, 2, 3, 4]). None이면 5개 모두(v12-H4와 같음).
   lora_stage1b_lr = 1e-4(H12 기본값 그대로), lora_stage1b_budget_h, 체크포인트(v9 코드), NTL_STOP_AT(H12 코드)은 이미 있음.
2. train_stage: seed_offset 인자(Stage 1 계열 배치 순서 seed = CFG["seed"] + seed_offset + epoch). stage1b는 첫 배치 순서 해시를
   seed 42와 실행 seed로 함께 출력(T3). stage1b는 200스텝마다 손실 이동 평균(v9와 같은 0.98 EMA)·스텝 시간을 WORK/loss_stage1b.csv에
   기록하고, 멈춤·이어 하기·끝도 같은 파일에 한 줄씩 남김(T4). 완료 줄에 끝 손실을 붙임.
3. run_stage1b: "v9pool"이면 풀 md5를 출력하고 lora_stage1_pool()의 행·가중치로 학습(T3). torch 난수 1042는 H12와 같음.
4. cv_after_stage1: lora_run_folds에 없는 fold는 건너뜀(OOF 그 행은 0으로 남음).
5. 실행 셀: Stage 1b 사용 여부 = lora_stage1b_file 또는 lora_stage1b_mode. 끝 표시 "== H48 TRAIN DONE <tag> =="
   (lora_stage1b_mode 또는 lora_run_folds가 있을 때).
lora_stage1b_mode = None, lora_stage1b_file = None, lora_run_folds = None이면 v12-H4와 같은 학습 경로입니다(C0).
머리말(셀 0)과 4장 설명(셀 17)에 v14-H48 문단을 넣습니다. 끝에 H12 노트북과의 코드 셀 줄 단위 diff를 출력합니다.

사용: .venv/bin/python analysis_v14/H48_recipe/make_v14_H48.py
"""
import ast, difflib, hashlib, json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "name_that_llm_v14_H12.ipynb"
DST = ROOT / "name_that_llm_v14_H48.ipynb"
SRC_MD5_EXPECT = "d63990ccd1417f76e545780fd606f26d"
SRC_MD5 = hashlib.md5(SRC.read_bytes()).hexdigest()
print("원본:", SRC.name, "md5", SRC_MD5, "(기대", SRC_MD5_EXPECT, ")", SRC_MD5 == SRC_MD5_EXPECT)
assert SRC_MD5 == SRC_MD5_EXPECT, "시작 노트북 md5가 다릅니다."
nb = json.load(open(SRC, encoding="utf-8"))
cells = nb["cells"]


def get(i):
    return "".join(cells[i]["source"])


def put(i, text):
    cells[i]["source"] = text.splitlines(keepends=True)


def sub(i, old, new, count=1):
    s = get(i)
    assert s.count(old) == count, (i, old[:70], s.count(old))
    put(i, s.replace(old, new))


assert get(0).startswith("> **v14-H12 학습 노트북")
assert get(8).startswith("import gc, glob, json")
assert get(17).startswith("## 4. LoRA 분류기")
assert get(18).startswith("import torch")
assert get(19).startswith("holdout_idx = cv_folds[0][1]")
old_code = {i: get(i) for i, c in enumerate(cells) if c["cell_type"] == "code"}

# 0. 머리말
put(0, """> **v14-H48 학습 노트북 · v14-H12 + LoRA Stage 1b "v9pool" (v9 Stage 1을 같은 풀에서 1 epoch 더)** · 학습 전
>
> v14-H12 노트북에 `lora_stage1b_mode = "v9pool"`을 더한 학습용 노트북입니다. v9 Stage 1 가중치(`ntl_lora_v9_stage1.pt`, 읽기만)에서 **v9 Stage 1과 같은 풀 230,950행**(Open Pool 11/18 판, 같은 함수, 라벨 균형 가중치)으로 1 epoch(lr 1e-4, 섞기 seed 43) 더 학습하고, 그 가중치에서 Stage 2(v9 그대로)를 합니다(`analysis_v14/H48_recipe/design.md`).
>
> - `lora_stage1b_mode`가 None이고 `lora_stage1b_file`도 None이면 v12-H4와 같게 돕니다(대조 C0).
> - 군: H48_s(Stage 1b → Stage 2 seed s, Stage 1b 태그 `v14h48`), C0_s(v9 Stage 1 → Stage 2 seed s). s = 42, 43.
> - `lora_run_folds`로 Stage 2 fold를 고릅니다(P0 = fold 0).
> - 노트북을 만든 스크립트는 `analysis_v14/H48_recipe/make_v14_H48.py`입니다.

아래는 v14-H12 노트북의 머리말입니다.

""" + get(0))

# 17. 4장 설명
sub(17, "### v14-H12: Stage 1b\n", """### v14-H48: Stage 1b를 v9 풀 전체로 ("v9pool")

| 설정 | 뜻 | 기본값 |
|---|---|---|
| `lora_stage1b_mode` | None = H12 동작(`lora_stage1b_file`), `"v9pool"` = v9 Stage 1과 같은 풀·같은 함수(`lora_stage1_pool`)·라벨 균형 가중치 | None |
| `lora_stage1b_tag` | Stage 1b 가중치·체크포인트 파일 이름의 태그 (None이면 `lora_file_tag`) | None |
| `lora_run_folds` | Stage 2에서 돌릴 fold 목록 (None이면 5개 모두) | None |

- `"v9pool"`이면 배치 순서는 v9 코드의 "epoch 1"과 같은 규칙(`CFG["seed"] + 1` = 43)입니다. v9 Stage 1 epoch 0은 42였습니다.
- 손실 이동 평균(v9와 같은 식)과 스텝 시간을 200스텝마다 `loss_stage1b.csv`에 적습니다. 멈춤·이어 하기·끝도 한 줄씩 남깁니다.

### v14-H12: Stage 1b
""")

# 8. CFG 새 키 (설계 3.3절)
sub(8, """    lora_stage1b_val_points=5,   # v14-H12: 전이 곡선 지점 수 (0/25/50/75/100%: train 2,699행 손실·BA)
""", """    lora_stage1b_val_points=5,   # v14-H12: 전이 곡선 지점 수 (0/25/50/75/100%: train 2,699행 손실·BA)
    lora_stage1b_mode=None,      # v14-H48: None = H12 동작 | "v9pool" = v9 Stage 1과 같은 풀·같은 함수·라벨 균형 가중치, 배치 순서 epoch 번호 1(seed 43)
    lora_stage1b_tag=None,       # v14-H48: Stage 1b 가중치·체크포인트 파일 이름 태그. None이면 lora_file_tag
    lora_run_folds=None,         # v14-H48: Stage 2에서 돌릴 fold 목록(예 [0]). None이면 5개 모두
""")

# 18. train_stage: seed_offset, 배치 순서 해시, 손실 기록
sub(18, """def train_stage(model, tok, device, texts, labels, epochs, lr, budget_h, name, weights=None, ckpt_path=None, curve_fn=None, curve_points=0):""",
    """def train_stage(model, tok, device, texts, labels, epochs, lr, budget_h, name, weights=None, ckpt_path=None, curve_fn=None, curve_points=0,
                seed_offset=0):""")
sub(18, """    "done"(끝까지) / "budget"(시간 예산) / "stop"(NTL_STOP_AT)입니다.\"\"\"
""", """    "done"(끝까지) / "budget"(시간 예산) / "stop"(NTL_STOP_AT)입니다.
    v14-H48: seed_offset = Stage 1 계열 배치 순서 seed에 더할 값(Stage 1b "v9pool"은 1 -> seed 43). stage1b는 200스텝마다 손실 이동 평균과
    스텝 시간을 WORK_DIR/loss_stage1b.csv에 적습니다.\"\"\"
""")
sub(18, """    last_ck = time.time()
    log_every = max(1, n_steps // (50 if use_ckpt else 10))
    step0 = step
""", """    last_ck = time.time()
    log_every = max(1, n_steps // (50 if use_ckpt else 10))
    step0 = step
    loss_log = WORK_DIR / "loss_stage1b.csv" if name == "stage1b" else None  # v14-H48
    t_log, s_log, c_log = time.time(), step, 0.0

    def log_loss(event):
        nonlocal t_log, s_log, c_log
        if loss_log is None:
            return
        sps = (time.time() - t_log - (curve_sec - c_log)) / (step - s_log) if step > s_log else float("nan")
        new = not loss_log.exists()
        with open(loss_log, "a") as f:
            if new:
                f.write("tag,event,step,n_steps,loss_ema,sec_per_step,run_min,lr\\n")
            f.write(f"{CFG['lora_file_tag']},{event},{step},{n_steps},{running:.6f},{sps:.4f},{(time.time() - start) / 60:.2f},"
                    f"{optim.param_groups[0]['lr']:.3e}\\n")
        t_log, s_log, c_log = time.time(), step, curve_sec
""")
sub(18, """    curve_done, curve_sec = set(), 0.0
    if use_ckpt and Path(ckpt_path).exists():""", """    curve_done, curve_sec = set(), 0.0
    resumed = bool(use_ckpt and Path(ckpt_path).exists())  # v14-H48: 손실 기록의 사건 이름(start / resume)
    if use_ckpt and Path(ckpt_path).exists():""")
sub(18, """    batch_seed = CFG["seed"]
    if name.startswith("stage2"):""", """    batch_seed = CFG["seed"] + seed_offset  # v14-H48: Stage 1b "v9pool"은 epoch 번호 1 = seed 43 (v9 Stage 1 epoch 0은 42)
    if name == "stage1b":  # v14-H48: T3 첫 배치 순서 해시 (seed 42 순서와 달라야 함)
        print(f"[{name}] 첫 epoch 배치 순서 해시: seed {CFG['seed']} "
              f"{batch_order_hash(make_batches(lengths, CFG['batch_size'], True, seed=CFG['seed']))} / 실행 seed {batch_seed} "
              f"{batch_order_hash(make_batches(lengths, CFG['batch_size'], True, seed=batch_seed))}", flush=True)
        log_loss("resume" if resumed else "start")
    if name.startswith("stage2"):""")
sub(18, """            if (over_budget or time.time() > stop_at) and bi % accum == 0:  # v14-H12: 가중치 갱신 경계에서만 멈춤
                if use_ckpt:
                    save_ckpt(epoch, bi)
""", """            if (over_budget or time.time() > stop_at) and bi % accum == 0:  # v14-H12: 가중치 갱신 경계에서만 멈춤
                if use_ckpt:
                    save_ckpt(epoch, bi)
                log_loss("stop")  # v14-H48
""")
sub(18, """            if name == "stage1b" and step - step0 == 200:  # v14-H12: T8 (이 실행의 처음 200스텝, 전이 곡선 시간 제외)
""", """            if loss_log is not None and step % 200 == 0:  # v14-H48: 200스텝마다 손실 이동 평균·스텝 시간
                log_loss("log")
            if name == "stage1b" and step - step0 == 200:  # v14-H12: T8 (이 실행의 처음 200스텝, 전이 곡선 시간 제외)
""")
sub(18, """    print(f"[{name}] 완료: {step}스텝, 비정상 손실로 건너뜀 {skipped}회, {(time.time() - start) / 60:.1f}분", flush=True)
    model.eval()
    return "done"
""", """    print(f"[{name}] 완료: {step}스텝, 비정상 손실로 건너뜀 {skipped}회, {(time.time() - start) / 60:.1f}분 | 끝 손실(이동 평균) {running:.4f}", flush=True)
    log_loss("done")  # v14-H48
    model.eval()
    return "done"
""")

# 18. 파일 이름 (Stage 1b 태그), Stage 1b 사용 여부
sub(18, """STAGE1B_FILE = f"ntl_lora_{CFG['lora_file_tag']}_stage1b.pt"
STAGE1B_CKPT = f"ntl_lora_{CFG['lora_file_tag']}_stage1b_ckpt.pt"
START_FILE = STAGE1B_FILE if CFG["lora_stage1b_file"] else STAGE1_FILE
""", """# v14-H48: Stage 1b 파일 이름 태그(lora_stage1b_tag, 없으면 lora_file_tag), Stage 1b 사용 = lora_stage1b_file 또는 lora_stage1b_mode
STAGE1B_FILE = f"ntl_lora_{CFG['lora_stage1b_tag'] or CFG['lora_file_tag']}_stage1b.pt"
STAGE1B_CKPT = f"ntl_lora_{CFG['lora_stage1b_tag'] or CFG['lora_file_tag']}_stage1b_ckpt.pt"
USE_STAGE1B = bool(CFG["lora_stage1b_file"] or CFG["lora_stage1b_mode"])
START_FILE = STAGE1B_FILE if USE_STAGE1B else STAGE1_FILE
""")

# 18. cv_after_stage1: lora_run_folds
sub(18, """    oof, tests = np.zeros((len(train), K), dtype=np.float32), []
    for k, (a, b) in enumerate(cv_folds):
        if (WORK_DIR / FOLD_FILES[k]).exists():""", """    oof, tests = np.zeros((len(train), K), dtype=np.float32), []
    for k, (a, b) in enumerate(cv_folds):
        if CFG["lora_run_folds"] is not None and k not in CFG["lora_run_folds"]:  # v14-H48: 고른 fold만 (OOF 그 행은 0)
            continue
        if (WORK_DIR / FOLD_FILES[k]).exists():""")

# 18. run_stage1b: "v9pool"
sub(18, """    src = CFG["lora_stage1b_file"]
    path = Path(src) if os.path.isabs(src) else find_optional(src)
    assert path is not None and Path(path).exists(), f"Stage 1b 표본 {src}를 찾지 못했습니다."
    s1b = pd.read_parquet(path, columns=["text", "model"])
    assert set(s1b.model) <= set(LABELS), sorted(set(s1b.model) - set(LABELS))
    counts = s1b.model.value_counts().reindex(LABELS).fillna(0).astype(int)
    print(f"Stage 1b 표본 {path} md5 {hashlib.md5(Path(path).read_bytes()).hexdigest()} | {len(s1b):,}행 | 라벨별 최소 {counts.min():,} / "
          f"최대 {counts.max():,} (T3)", flush=True)
""", """    s1b_w, seed_off = None, 0
    if CFG["lora_stage1b_mode"] == "v9pool":  # v14-H48: v9 Stage 1과 같은 풀·같은 함수·라벨 균형 가중치, 배치 순서 epoch 번호 1
        assert CFG["lora_stage1b_file"] is None, "lora_stage1b_mode와 lora_stage1b_file은 함께 쓰지 않습니다."
        assert CFG["lora_pool_mode"] == "full" and CFG["lora_pool_balance"] and CFG["lora_drop_train_prompt_ids"], "v9 Stage 1 풀 설정과 다릅니다."
        assert pool is not None, "Stage 1b \\"v9pool\\"에는 입력에 ntl_open_pool.parquet이 있어야 합니다."
        print(f"Stage 1b 풀 {pool_path} md5 {hashlib.md5(Path(pool_path).read_bytes()).hexdigest()} "
              f"(기대 10d1c13b5a9f9a8c3c2cf64a1d4508b8) | 필터 뒤 {len(pool):,}행 (T3)", flush=True)
        s1b, s1b_w = lora_stage1_pool()
        seed_off = 1
    else:
        assert CFG["lora_stage1b_mode"] is None, CFG["lora_stage1b_mode"]
        src = CFG["lora_stage1b_file"]
        path = Path(src) if os.path.isabs(src) else find_optional(src)
        assert path is not None and Path(path).exists(), f"Stage 1b 표본 {src}를 찾지 못했습니다."
        s1b = pd.read_parquet(path, columns=["text", "model"])
        assert set(s1b.model) <= set(LABELS), sorted(set(s1b.model) - set(LABELS))
        counts = s1b.model.value_counts().reindex(LABELS).fillna(0).astype(int)
        print(f"Stage 1b 표본 {path} md5 {hashlib.md5(Path(path).read_bytes()).hexdigest()} | {len(s1b):,}행 | 라벨별 최소 {counts.min():,} / "
              f"최대 {counts.max():,} (T3)", flush=True)
""")
sub(18, """    st = train_stage(model, tok, device, s1b.text.tolist(), s1b.model.map(L2I).values, CFG["lora_stage1b_epochs"], CFG["lora_stage1b_lr"],
                     CFG["lora_stage1b_budget_h"], "stage1b", weights=None, ckpt_path=WORK_DIR / STAGE1B_CKPT,
                     curve_fn=curve, curve_points=CFG["lora_stage1b_val_points"])
""", """    st = train_stage(model, tok, device, s1b.text.tolist(), s1b.model.map(L2I).values, CFG["lora_stage1b_epochs"], CFG["lora_stage1b_lr"],
                     CFG["lora_stage1b_budget_h"], "stage1b", weights=s1b_w, ckpt_path=WORK_DIR / STAGE1B_CKPT,
                     curve_fn=curve, curve_points=CFG["lora_stage1b_val_points"], seed_offset=seed_off)  # v14-H48: weights·seed_offset ("v9pool")
    del s1b, s1b_w
    gc.collect()
""")

# 19. 실행 셀
sub(19, """        assert stage1_saved is not None or not CFG["lora_stage1b_file"], "Stage 1b는 v9 Stage 1 가중치에서 시작합니다(Stage 1을 다시 학습하지 않음)."
""", """        assert stage1_saved is not None or not USE_STAGE1B, "Stage 1b는 v9 Stage 1 가중치에서 시작합니다(Stage 1을 다시 학습하지 않음)."
""")
sub(19, """        if CFG["lora_stage1b_file"]:  # v14-H12: v9 Stage 1 -> Stage 1b -> Stage 2(Stage 1b 가중치에서)
""", """        if USE_STAGE1B:  # v14-H12·H48: v9 Stage 1 -> Stage 1b -> Stage 2(Stage 1b 가중치에서)
""")
sub(19, """          f"(fold 0: {balanced_accuracy_score(y[holdout_idx], lora_oof[holdout_idx].argmax(1)):.4f}) | {elapsed()}")
""", """          f"(fold 0: {balanced_accuracy_score(y[holdout_idx], lora_oof[holdout_idx].argmax(1)):.4f}) | {elapsed()}")
    if CFG["lora_run_folds"] is not None:  # v14-H48
        _rows = np.concatenate([cv_folds[k][1] for k in CFG["lora_run_folds"]])
        print(f"lora_run_folds {CFG['lora_run_folds']}: 위 OOF BA는 돌리지 않은 fold(로짓 0)를 포함합니다. 돌린 fold {len(_rows)}행 BA "
              f"{balanced_accuracy_score(y[_rows], lora_oof[_rows].argmax(1)):.4f}", flush=True)
""")
sub(19, """    if CFG["lora_stage1b_file"]:  # v14-H12 끝 표시
        print(f"== H12 TRAIN DONE {CFG['lora_file_tag']} ==", elapsed(), flush=True)
""", """    if CFG["lora_stage1b_file"]:  # v14-H12 끝 표시
        print(f"== H12 TRAIN DONE {CFG['lora_file_tag']} ==", elapsed(), flush=True)
    if CFG["lora_stage1b_mode"] or CFG["lora_run_folds"] is not None:  # v14-H48 끝 표시
        print(f"== H48 TRAIN DONE {CFG['lora_file_tag']} ==", elapsed(), flush=True)
""")

for c in cells:
    if c["cell_type"] == "code":
        ast.parse("".join(c["source"]))
        c["outputs"] = []
        c["execution_count"] = None
with open(DST, "w", encoding="utf-8") as f:
    f.write(json.dumps(nb, indent=1, ensure_ascii=False) + "\n")
assert hashlib.md5(SRC.read_bytes()).hexdigest() == SRC_MD5, "원본 노트북이 바뀌었습니다."
print("저장:", DST.name, "md5", hashlib.md5(DST.read_bytes()).hexdigest())

print("\n== v14-H12 대비 코드 셀 diff (설계 3.3절 키와 점검 기록만 있어야 함) ==")
n_changed, n_add, n_del = 0, 0, 0
for i, old in old_code.items():
    new = get(i)
    if new == old:
        continue
    n_changed += 1
    print(f"--- 셀 {i}")
    for line in difflib.unified_diff(old.splitlines(), new.splitlines(), "v14_H12", "v14_H48", n=0, lineterm=""):
        print(line)
        if line.startswith("+") and not line.startswith("+++"):
            n_add += 1
        elif line.startswith("-") and not line.startswith("---"):
            n_del += 1
print(f"바뀐 코드 셀: {n_changed}개 (셀 {[i for i in old_code if get(i) != old_code[i]]}) | 더한 줄 {n_add}, 뺀 줄 {n_del}")
