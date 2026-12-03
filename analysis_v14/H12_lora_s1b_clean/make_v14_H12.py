"""name_that_llm_v12_H4.ipynb -> name_that_llm_v14_H12.ipynb (v14-H12: LoRA Stage 1b를 S5 v14 정제 풀 + 추가 행으로).

설계: analysis_v14/H12_lora_s1b_clean/design.md 4.2절. 바꾸는 것:
1. CFG 새 키: lora_stage1b_file(기본 None = v12-H4 동작), lora_stage1b_lr=1e-4, lora_stage1b_epochs=1, lora_stage1b_budget_h=6.5,
   lora_stage1b_val_points=5.
2. v9 Stage 1 가중치를 불러온 뒤 lora_stage1b_file이 있으면 run_stage1b(): ntl_lora_{tag}_stage1b.pt가 있으면 불러오고, 없으면
   torch.manual_seed(1042)·cuda.manual_seed_all(1042) 뒤 train_stage(name="stage1b", 1 epoch, lr 1e-4, weights=None,
   ckpt_path=WORK/ntl_lora_{tag}_stage1b_ckpt.pt)로 학습해 저장. 배치 순서는 train_stage의 Stage 1 규칙(CFG["seed"] + epoch = 42) 그대로.
   lora_stage1b_file이 있는데 v9 Stage 1 가중치가 없으면 멈춤(Stage 1을 다시 학습하지 않음).
3. Stage 2 fold·full은 Stage 1b 가중치(START_FILE)에서 시작. 시작 상태 해시를 fold·full마다 출력(T7).
   cv_after_stage1이 저장하는 시작 상태 파일 이름도 START_FILE(v9 Stage 1 이름을 덮지 않음).
4. Stage 1b 전이 곡선: 0/25/50/75/100% 지점에서 train 2,699행 손실(온도 1 CE)·BA, fold 0 BA → WORK/curve_stage1b.csv.
그리고 4.3·4.4절 점검·운영에 필요한 것(학습 경로는 그대로):
- train_stage가 시작할 때 행·스텝·warmup을 출력(T3·T5), stage1b는 처음 200스텝 s/스텝 출력(T8, 곡선 시간 제외).
- NTL_STOP_AT(유닉스 시각, VM 시작 + 7.3h): 넘으면 가중치 갱신 경계에서 멈춤. 체크포인트가 있는 단계(stage1b)는 저장하고 멈춤.
  train_stage가 "done" / "budget" / "stop"을 돌려줌. Stage 2에서 "stop"이면 그 fold·full을 저장하지 않고 멈춤(다시 실행하면 이어 함),
  "budget"은 v9와 같이 그 자리까지 학습한 가중치를 씀. stage1b는 끝까지 못 하면 체크포인트를 남기고 멈춤.
- 끝 표시 "== H12 TRAIN DONE <tag> ==" (lora_stage1b_file이 있을 때).
머리말(셀 0)과 4장 설명(셀 17)에 v14-H12 문단을 넣습니다. 끝에 v12-H4 노트북과의 코드 셀 줄 단위 diff를 출력합니다.

사용: .venv/bin/python analysis_v14/H12_lora_s1b_clean/make_v14_H12.py
"""
import ast, difflib, hashlib, json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "name_that_llm_v12_H4.ipynb"
DST = ROOT / "name_that_llm_v14_H12.ipynb"
SRC_MD5_EXPECT = "b4db05ac08cdf62568cfab54968bb8d0"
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


assert get(0).startswith("> **v12-H4 학습 노트북")
assert get(8).startswith("import gc, glob, json")
assert get(17).startswith("## 4. LoRA 분류기")
assert get(18).startswith("import torch")
assert get(19).startswith("holdout_idx = cv_folds[0][1]")
old_code = {i: get(i) for i, c in enumerate(cells) if c["cell_type"] == "code"}

# 0. 머리말
put(0, """> **v14-H12 학습 노트북 · v12-H4 + LoRA Stage 1b (S5 v14 정제 풀 + 추가 행)** · 학습 전
>
> v12-H4 노트북에 LoRA **Stage 1b**를 더한 학습용 노트북입니다. v9 Stage 1 가중치(`ntl_lora_v9_stage1.pt`, 읽기만)에서 Stage 1b 표본(라벨당 3,500행, 63,000행)으로 1 epoch(lr 1e-4) 이어 학습하고, 그 가중치에서 Stage 2(v9 그대로)를 합니다(`analysis_v14/H12_lora_s1b_clean/design.md`).
>
> - `lora_stage1b_file`이 None이면 v12-H4와 같게 돕니다.
> - 군은 셋입니다. H12(정제 풀 replay + 추가 행, 태그 `v14h12`), C0(v9 풀 행만, `v14h12c0`), H12r(H12 Stage 1b 가중치 + Stage 2 seed 43, `v14h12r`).
> - Stage 2의 fold·full은 Stage 1b 가중치에서 시작합니다. 시작 상태 해시를 fold마다 출력합니다.
> - 노트북을 만든 스크립트는 `analysis_v14/H12_lora_s1b_clean/make_v14_H12.py`입니다.

아래는 v12-H4 노트북의 머리말입니다.

""" + get(0))

# 17. 4장 설명
sub(17, "### v12-H4: Stage 2 시드\n", """### v14-H12: Stage 1b

v9 Stage 1 가중치에서 Stage 1b를 이어 학습할 수 있게 했습니다.

| 설정 | 뜻 | 기본값 |
|---|---|---|
| `lora_stage1b_file` | Stage 1b 표본 parquet(열 `text`, `model`). 이름만 주면 입력 폴더에서 찾습니다 | None (Stage 1b 없음) |
| `lora_stage1b_lr`, `lora_stage1b_epochs`, `lora_stage1b_budget_h` | 학습률, epoch 수, 시간 예산 | 1e-4, 1, 6.5 |
| `lora_stage1b_val_points` | 전이 곡선 지점 수(0 ~ 100%를 고르게) | 5 |

- Stage 1b는 새 AdamW와 GradScaler로 시작하고, 손실 가중치는 없습니다. 시작 전 torch 난수를 1042로 고정합니다. 배치 순서는 Stage 1과 같은 규칙(`CFG["seed"] + epoch`)입니다.
- 파일은 `ntl_lora_{tag}_stage1b.pt`, 체크포인트 `ntl_lora_{tag}_stage1b_ckpt.pt`(10분마다), 전이 곡선 `curve_stage1b.csv`입니다.
- 전이 곡선은 Stage 1b 0 / 25 / 50 / 75 / 100% 지점의 train 2,699행 손실(온도 1)과 BA입니다. Stage 1b는 train을 보지 않으므로 전이를 잽니다.
- 환경 변수 `NTL_STOP_AT`(유닉스 시각)을 넘으면 가중치 갱신 경계에서 멈춥니다. Stage 1b는 체크포인트를 남기고, Stage 2는 그 fold를 저장하지 않습니다. 다시 실행하면 이어 합니다.

### v12-H4: Stage 2 시드
""")

# 8. CFG 새 키 (설계 4.2절 1)
sub(8, """    lora_file_tag="v9",          # v12-H4: fold·full·OOF 파일 이름 ntl_lora_{tag}_*. Stage 1 파일 이름은 v9 그대로
""", """    lora_file_tag="v9",          # v12-H4: fold·full·OOF 파일 이름 ntl_lora_{tag}_*. Stage 1 파일 이름은 v9 그대로
    lora_stage1b_file=None,      # v14-H12: Stage 1b 표본 parquet(열 text, model). None이면 v12-H4와 같음. 이름만 주면 입력 폴더에서 찾음
    lora_stage1b_lr=1e-4, lora_stage1b_epochs=1, lora_stage1b_budget_h=6.5,  # v14-H12: v9 Stage 1 가중치에서 이어 학습. 새 AdamW, 손실 가중치 없음
    lora_stage1b_val_points=5,   # v14-H12: 전이 곡선 지점 수 (0/25/50/75/100%: train 2,699행 손실·BA)
""")

# 18. 상태 해시 (T7)
sub(18, """def make_batches(lengths, batch_size, shuffle, seed=0):""", """def state_hash(state):
    \"\"\"v14-H12: 학습 파라미터 상태(이름 순서)의 md5 앞 12자리. Stage 2 시작 상태가 Stage 1b 가중치와 같은지 확인할 때 씁니다(T7).\"\"\"
    import hashlib
    h = hashlib.md5()
    for k in sorted(state):
        h.update(k.encode() + b"|" + state[k].detach().to("cpu", torch.float32).contiguous().numpy().tobytes())
    return h.hexdigest()[:12]


def make_batches(lengths, batch_size, shuffle, seed=0):""")

# 18. train_stage: 곡선·멈춤·점검 출력
sub(18, """def train_stage(model, tok, device, texts, labels, epochs, lr, budget_h, name, weights=None, ckpt_path=None):
    \"\"\"weights: 행마다 손실 가중치(None이면 모두 1). ckpt_path: 주면 CFG["stage1_ckpt_min"]분마다 저장하고, 파일이 있으면 이어 합니다(v9).\"\"\"
""", """def train_stage(model, tok, device, texts, labels, epochs, lr, budget_h, name, weights=None, ckpt_path=None, curve_fn=None, curve_points=0):
    \"\"\"weights: 행마다 손실 가중치(None이면 모두 1). ckpt_path: 주면 CFG["stage1_ckpt_min"]분마다 저장하고, 파일이 있으면 이어 합니다(v9).
    v14-H12: curve_fn(step, n_steps)를 0 ~ n_steps를 고르게 나눈 curve_points개 지점에서 부릅니다(전이 곡선).
    환경 변수 NTL_STOP_AT(유닉스 시각)이나 시간 예산을 넘으면 가중치 갱신 경계에서 멈추고(체크포인트가 있으면 저장), 반환값은
    "done"(끝까지) / "budget"(시간 예산) / "stop"(NTL_STOP_AT)입니다.\"\"\"
""")
sub(18, """    use_scaler = device.type == "cuda" and model.amp_dtype == torch.float16
""", """    print(f"[{name}] 행 {len(texts):,}개 | 스텝 {n_steps} | warmup {warmup} | lr {lr} | 배치 {CFG['batch_size']} x 누적 {accum}", flush=True)  # v14-H12: T3·T5
    use_scaler = device.type == "cuda" and model.amp_dtype == torch.float16
""")
sub(18, """    use_ckpt = ckpt_path is not None and CFG["stage1_ckpt_min"] > 0
    if use_ckpt and Path(ckpt_path).exists():""", """    use_ckpt = ckpt_path is not None and CFG["stage1_ckpt_min"] > 0
    stop_at = float(os.environ.get("NTL_STOP_AT", "inf"))  # v14-H12
    curve_at = sorted({round(n_steps * i / (curve_points - 1)) for i in range(curve_points)}) if curve_fn and curve_points > 1 else []
    curve_done, curve_sec = set(), 0.0
    if use_ckpt and Path(ckpt_path).exists():""")
sub(18, """        step, skipped, running = ck["step"], ck["skipped"], ck["running"]
""", """        step, skipped, running = ck["step"], ck["skipped"], ck["running"]
        curve_done = set(ck.get("curve_done", []))
""")
sub(18, """    last_ck = time.time()
    log_every = max(1, n_steps // (50 if use_ckpt else 10))
""", """    last_ck = time.time()
    log_every = max(1, n_steps // (50 if use_ckpt else 10))
    step0 = step

    def save_ckpt(epoch_, bi_next):
        torch.save({"state": trainable_state(model), "optim": optim.state_dict(), "sched": sched.state_dict(),
                    "scaler": scaler.state_dict(), "epoch": epoch_, "bi": bi_next, "step": step, "skipped": skipped,
                    "running": float(running), "n_rows": len(texts), "n_steps": n_steps, "curve_done": sorted(curve_done)},
                   str(ckpt_path) + ".tmp")
        os.replace(str(ckpt_path) + ".tmp", ckpt_path)

    def maybe_curve():
        nonlocal curve_sec
        if step in curve_at and step not in curve_done:
            t_c = time.time()
            curve_fn(step, n_steps)
            curve_done.add(step)
            curve_sec += time.time() - t_c
            model.train()
""")
sub(18, """    model.train()
    optim.zero_grad(set_to_none=True)
    for epoch in range(resume_epoch, epochs):""", """    model.train()
    optim.zero_grad(set_to_none=True)
    maybe_curve()
    for epoch in range(resume_epoch, epochs):""")
sub(18, """            if time.time() - start > budget_h * 3600:
                print(f"[{name}] 시간 예산 도달, {step}/{n_steps} 스텝에서 중단")
                model.eval()
                return
""", """            over_budget = time.time() - start > budget_h * 3600
            if (over_budget or time.time() > stop_at) and bi % accum == 0:  # v14-H12: 가중치 갱신 경계에서만 멈춤
                if use_ckpt:
                    save_ckpt(epoch, bi)
                print(f"[{name}] {'시간 예산' if over_budget else 'NTL_STOP_AT'} 도달, {step}/{n_steps} 스텝에서 중단"
                      + (" (체크포인트 저장)" if use_ckpt else ""), flush=True)
                model.eval()
                return "budget" if over_budget else "stop"
""")
sub(18, """            step += 1
            if step % log_every == 0:
                print(f"[{name}] {step}/{n_steps} loss {running:.3f} | {(time.time() - start) / 60:.1f}분", flush=True)
            if use_ckpt and time.time() - last_ck > CFG["stage1_ckpt_min"] * 60 and bi + 1 < len(batches):
                # 가중치 갱신 직후에만 저장하므로 누적 중간에서 끊기지 않습니다. 다음 실행은 마이크로 배치 bi + 1부터 시작합니다.
                torch.save({"state": trainable_state(model), "optim": optim.state_dict(), "sched": sched.state_dict(),
                            "scaler": scaler.state_dict(), "epoch": epoch, "bi": bi + 1, "step": step, "skipped": skipped,
                            "running": float(running), "n_rows": len(texts), "n_steps": n_steps}, str(ckpt_path) + ".tmp")
                os.replace(str(ckpt_path) + ".tmp", ckpt_path)
                last_ck = time.time()""", """            step += 1
            if step % log_every == 0:
                print(f"[{name}] {step}/{n_steps} loss {running:.3f} | {(time.time() - start) / 60:.1f}분", flush=True)
            if name == "stage1b" and step - step0 == 200:  # v14-H12: T8 (이 실행의 처음 200스텝, 전이 곡선 시간 제외)
                print(f"[{name}] T8 처음 200스텝 평균 {(time.time() - start - curve_sec) / 200:.3f}초/스텝 (기준 ≤ 2.0)", flush=True)
            maybe_curve()
            if use_ckpt and time.time() - last_ck > CFG["stage1_ckpt_min"] * 60 and bi + 1 < len(batches):
                # 가중치 갱신 직후에만 저장하므로 누적 중간에서 끊기지 않습니다. 다음 실행은 마이크로 배치 bi + 1부터 시작합니다.
                save_ckpt(epoch, bi + 1)
                last_ck = time.time()""")
sub(18, """    print(f"[{name}] 완료: {step}스텝, 비정상 손실로 건너뜀 {skipped}회, {(time.time() - start) / 60:.1f}분")
    model.eval()
""", """    print(f"[{name}] 완료: {step}스텝, 비정상 손실로 건너뜀 {skipped}회, {(time.time() - start) / 60:.1f}분", flush=True)
    model.eval()
    return "done"
""")

# 18. Stage 1b 파일 이름 (설계 4.2절 2·3)
sub(18, """LORA_OOF_FILE = f"ntl_lora_{CFG['lora_file_tag']}_oof.npz"
""", """LORA_OOF_FILE = f"ntl_lora_{CFG['lora_file_tag']}_oof.npz"
# v14-H12: Stage 1b 가중치·체크포인트. Stage 2 fold·full의 시작 상태 파일(START_FILE)은 Stage 1b가 있으면 Stage 1b 가중치
STAGE1B_FILE = f"ntl_lora_{CFG['lora_file_tag']}_stage1b.pt"
STAGE1B_CKPT = f"ntl_lora_{CFG['lora_file_tag']}_stage1b_ckpt.pt"
START_FILE = STAGE1B_FILE if CFG["lora_stage1b_file"] else STAGE1_FILE
""")

# 18. cv_after_stage1: 시작 상태 = Stage 1b, 해시 (설계 4.2절 3)
sub(18, """    stage1_state = {k: v.clone() for k, v in trainable_state(model).items()}
    torch.save({"state": stage1_state, "cfg": CFG, "labels": LABELS}, WORK_DIR / STAGE1_FILE)
""", """    stage1_state = {k: v.clone() for k, v in trainable_state(model).items()}
    torch.save({"state": stage1_state, "cfg": CFG, "labels": LABELS}, WORK_DIR / START_FILE)  # v14-H12: Stage 1b가 있으면 Stage 1b 이름
    print(f"Stage 2 시작 상태 {START_FILE} 해시 {state_hash(stage1_state)} (T7)", flush=True)
""")
sub(18, """            model.load_state_dict(stage1_state, strict=False)
            train_stage(model, tok, device, train.text.values[a].tolist(), y[a],
                        CFG["stage2_epochs"], CFG["stage2_lr"], CFG["stage2_budget_h"], f"stage2-fold{k}")
""", """            model.load_state_dict(stage1_state, strict=False)
            print(f"fold {k}: 시작 상태 해시 {state_hash(trainable_state(model))} (T7)", flush=True)
            st = train_stage(model, tok, device, train.text.values[a].tolist(), y[a],
                             CFG["stage2_epochs"], CFG["stage2_lr"], CFG["stage2_budget_h"], f"stage2-fold{k}")
            if st == "stop":  # v14-H12: 끝나지 않은 fold는 저장하지 않음
                raise SystemExit(f"Stage 2 fold {k}가 NTL_STOP_AT에 걸려 끝나지 않았습니다. 다시 실행하면 이어 합니다(끝난 fold는 건너뜀).")
""")
sub(18, """        stage1_path = WORK_DIR / STAGE1_FILE if (WORK_DIR / STAGE1_FILE).exists() else find_optional(STAGE1_FILE)
        assert stage1_path is not None, f"{STAGE1_FILE}가 없어 전체 학습 모델을 만들 수 없습니다."
        load_lora(model, stage1_path)
        train_stage(model, tok, device, train.text.tolist(), y,
                    CFG["stage2_epochs"], CFG["stage2_lr"], CFG["stage2_budget_h"], "stage2-full")
""", """        stage1_path = WORK_DIR / START_FILE if (WORK_DIR / START_FILE).exists() else find_optional(START_FILE)  # v14-H12: Stage 1b 가중치에서
        assert stage1_path is not None, f"{START_FILE}가 없어 전체 학습 모델을 만들 수 없습니다."
        load_lora(model, stage1_path)
        print(f"full: 시작 상태 {stage1_path} 해시 {state_hash(trainable_state(model))} (T7)", flush=True)
        st = train_stage(model, tok, device, train.text.tolist(), y,
                         CFG["stage2_epochs"], CFG["stage2_lr"], CFG["stage2_budget_h"], "stage2-full")
        if st == "stop":  # v14-H12
            raise SystemExit("전체 학습이 NTL_STOP_AT에 걸려 끝나지 않았습니다. 다시 실행하면 이어 합니다.")
""")

# 18. run_stage1b (설계 4.2절 2·4)
sub(18, """    print(f"Stage 1 데이터 ({CFG['lora_pool_mode']}): {len(lp):,}행 | 라벨별 최소 {counts.min():,} / 최대 {counts.max():,} | "
          + ", ".join(f"{LABELS[k]} {c:,}" for k, c in enumerate(counts)))
    return lp, w
""", """    print(f"Stage 1 데이터 ({CFG['lora_pool_mode']}): {len(lp):,}행 | 라벨별 최소 {counts.min():,} / 최대 {counts.max():,} | "
          + ", ".join(f"{LABELS[k]} {c:,}" for k, c in enumerate(counts)))
    return lp, w


def run_stage1b(model, tok, device, stage1_path):
    \"\"\"v14-H12: v9 Stage 1 가중치(이미 불러온 상태)에서 Stage 1b를 이어 학습합니다. 저장된 Stage 1b 가중치가 있으면 불러오기만 합니다.
    끝까지 학습하지 못하면(시간 예산·NTL_STOP_AT) 체크포인트를 남기고 멈춥니다. 다시 실행하면 이어 합니다.\"\"\"
    import hashlib
    assert stage1_path is not None, "Stage 1b는 v9 Stage 1 가중치에서 시작합니다. 입력에 ntl_lora_v9_stage1.pt가 없습니다."
    print(f"T2 v9 Stage 1 가중치 {stage1_path} md5 {hashlib.md5(Path(stage1_path).read_bytes()).hexdigest()} "
          f"(기대 8dc7e64718c355674cf5af37126e1fa7)", flush=True)
    saved = find_optional(STAGE1B_FILE)
    if saved is None and (WORK_DIR / STAGE1B_FILE).exists():
        saved = WORK_DIR / STAGE1B_FILE
    if saved is not None:
        load_lora(model, saved)
        print(f"저장된 Stage 1b 가중치를 사용합니다(Stage 1b 건너뜀): {saved} | 해시 {state_hash(trainable_state(model))} (T7)", flush=True)
        return
    src = CFG["lora_stage1b_file"]
    path = Path(src) if os.path.isabs(src) else find_optional(src)
    assert path is not None and Path(path).exists(), f"Stage 1b 표본 {src}를 찾지 못했습니다."
    s1b = pd.read_parquet(path, columns=["text", "model"])
    assert set(s1b.model) <= set(LABELS), sorted(set(s1b.model) - set(LABELS))
    counts = s1b.model.value_counts().reindex(LABELS).fillna(0).astype(int)
    print(f"Stage 1b 표본 {path} md5 {hashlib.md5(Path(path).read_bytes()).hexdigest()} | {len(s1b):,}행 | 라벨별 최소 {counts.min():,} / "
          f"최대 {counts.max():,} (T3)", flush=True)
    hold = cv_folds[0][1]
    curve_path = WORK_DIR / "curve_stage1b.csv"

    def curve(step, n_steps):
        t = time.time()
        lg = predict_logits(model, tok, device, train.text.values)
        lp = lg.astype(np.float64) - lg.astype(np.float64).max(1, keepdims=True)
        lp = lp - np.log(np.exp(lp).sum(1, keepdims=True))
        loss = float(-lp[np.arange(len(y)), y].mean())
        ba, ba0 = balanced_accuracy_score(y, lg.argmax(1)), balanced_accuracy_score(y[hold], lg[hold].argmax(1))
        new = not curve_path.exists()
        with open(curve_path, "a") as f:
            if new:
                f.write("tag,step,n_steps,frac,train_loss,train_ba,fold0_ba,sec\\n")
            f.write(f"{CFG['lora_file_tag']},{step},{n_steps},{step / n_steps:.4f},{loss:.6f},{ba:.6f},{ba0:.6f},{time.time() - t:.1f}\\n")
        print(f"[stage1b] 전이 곡선 {step}/{n_steps} ({step / n_steps:.0%}): train {len(y):,}행 손실(온도 1 CE) {loss:.4f}, BA {ba:.4f} | "
              f"fold 0 BA {ba0:.4f}" + (" (T2: v9 Stage-1만 fold 0 BA 기대 0.5611 ± 0.003 / T4: 0% 손실은 두 군에서 같아야 함)" if step == 0 else "")
              + f" | {time.time() - t:.0f}초", flush=True)

    torch.manual_seed(1042)
    torch.cuda.manual_seed_all(1042)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    st = train_stage(model, tok, device, s1b.text.tolist(), s1b.model.map(L2I).values, CFG["lora_stage1b_epochs"], CFG["lora_stage1b_lr"],
                     CFG["lora_stage1b_budget_h"], "stage1b", weights=None, ckpt_path=WORK_DIR / STAGE1B_CKPT,
                     curve_fn=curve, curve_points=CFG["lora_stage1b_val_points"])
    if st != "done":
        raise SystemExit(f"Stage 1b가 {'NTL_STOP_AT' if st == 'stop' else '시간 예산'}에 걸려 끝나지 않았습니다. "
                         f"체크포인트 {STAGE1B_CKPT}로 다시 실행하면 이어 합니다.")
    torch.save({"state": trainable_state(model), "cfg": CFG, "labels": LABELS}, WORK_DIR / STAGE1B_FILE)
    (WORK_DIR / STAGE1B_CKPT).unlink(missing_ok=True)  # Stage 1b 가중치를 저장했으므로 체크포인트는 지움
    print(f"Stage 1b 가중치 저장: {WORK_DIR / STAGE1B_FILE} | 해시 {state_hash(trainable_state(model))} (T7) | {elapsed()}", flush=True)
    if device.type == "cuda":
        print(f"Stage 1b GPU 메모리 최대 사용량: {torch.cuda.max_memory_allocated() / 2**30:.1f}GB")
""")

# 19. 실행 셀: Stage 1b 넣기 (설계 4.2절 2), 끝 표시
sub(19, """        stage1_saved = find_optional(STAGE1_FILE)
        if stage1_saved is None and (WORK_DIR / STAGE1_FILE).exists():
            stage1_saved = WORK_DIR / STAGE1_FILE
""", """        stage1_saved = find_optional(STAGE1_FILE)
        if stage1_saved is None and (WORK_DIR / STAGE1_FILE).exists():
            stage1_saved = WORK_DIR / STAGE1_FILE
        assert stage1_saved is not None or not CFG["lora_stage1b_file"], "Stage 1b는 v9 Stage 1 가중치에서 시작합니다(Stage 1을 다시 학습하지 않음)."
""")
sub(19, """        lora_oof, lora_test = cv_after_stage1(model, tok, device)
""", """        if CFG["lora_stage1b_file"]:  # v14-H12: v9 Stage 1 -> Stage 1b -> Stage 2(Stage 1b 가중치에서)
            run_stage1b(model, tok, device, stage1_saved)
        lora_oof, lora_test = cv_after_stage1(model, tok, device)
""")
sub(19, """    print("저장:", WORK_DIR / LORA_OOF_FILE)
""", """    print("저장:", WORK_DIR / LORA_OOF_FILE)
    if CFG["lora_stage1b_file"]:  # v14-H12 끝 표시
        print(f"== H12 TRAIN DONE {CFG['lora_file_tag']} ==", elapsed(), flush=True)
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

print("\n== v12-H4 대비 코드 셀 diff (설계 4.2절 1~4와 4.3·4.4절 점검·NTL_STOP_AT만 있어야 함) ==")
n_changed, n_add, n_del = 0, 0, 0
for i, old in old_code.items():
    new = get(i)
    if new == old:
        continue
    n_changed += 1
    print(f"--- 셀 {i}")
    for line in difflib.unified_diff(old.splitlines(), new.splitlines(), "v12_H4", "v14_H12", n=0, lineterm=""):
        print(line)
        if line.startswith("+") and not line.startswith("+++"):
            n_add += 1
        elif line.startswith("-") and not line.startswith("---"):
            n_del += 1
print(f"바뀐 코드 셀: {n_changed}개 (셀 {[i for i in old_code if get(i) != old_code[i]]}) | 더한 줄 {n_add}, 뺀 줄 {n_del}")
