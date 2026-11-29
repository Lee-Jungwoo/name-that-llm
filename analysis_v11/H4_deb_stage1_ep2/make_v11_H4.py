"""name_that_llm_v10.ipynb -> name_that_llm_v11_H4.ipynb (실험 11-H4: DeBERTa Stage 1을 v10 Stage 1 가중치에서 1 epoch 더).

설계: analysis_v11/H4_deb_stage1_ep2/design.md 3.1·3.3절. v10에서 바뀌는 것은 DeBERTa 분기(4-2장), CFG의 deb_* 키, Colab 준비 셀의 안내 문구뿐입니다.
- 파일 이름: ntl_deb_v10_* -> ntl_deb_<deb_file_tag>_* (기본 "v11h4"), 곡선 deb_curve_<tag>.csv. 대조군 C0는 tag "v11c0".
- Stage 1b: deb_stage1_init(시작 가중치 파일 이름, 입력 폴더(find_optional) 또는 WORK_DIR에서 찾아 load_deb)에서 시작해
  Open Pool 전체(deb_stage1_pool() 그대로)를 1 epoch 더 학습. 최대 lr deb_stage1_lr = 1e-5(헤드 x 20), warmup deb_stage1_warmup = 0.05
  (Stage 1 전용. Stage 2는 deb_warmup = 0.1 그대로), 배치 순서 seed = seed + deb_stage1_seed_offset(1) + epoch, 새 AdamW·GradScaler.
  저장 가중치의 cfg에는 deb_* 키가 모두 남으므로 deb_stage1_init, deb_stage1_epochs_total(2)이 들어갑니다.
- C0: deb_stage1b = False면 시작 가중치를 그대로 Stage 1 결과로 쓰고(Stage 1b 없음), deb_skip_full = True면 fold OOF만 만듦.
- 그대로: 저장된 Stage 1 가중치가 있으면 Stage 1(b)를 건너뜀, 체크포인트 이어 하기와 n_rows/n_steps 확인(+ warmup, seed 확인 추가),
  Stage 2 설정, n-gram, LoRA, 블렌드, 게이트, 중심화, Sinkhorn.
- 안전장치(값은 그대로): Stage 2 fold나 전체 학습이 시간 예산/NTL_STOP_AT에 걸려 덜 끝나면 그 모델로 OOF를 만들지 않고 멈춤
  (v10은 덜 학습된 fold로 계속했음. 끝난 fold는 부분 파일에 남아 다시 실행하면 이어 함).
- 학습 시작 때 행 수, 스텝, warmup, lr, 배치 seed를 한 줄로 출력(필수 점검용).

사용: .venv/bin/python analysis_v11/H4_deb_stage1_ep2/make_v11_H4.py            # name_that_llm_v11_H4.ipynb를 새로 만듦
      .venv/bin/python analysis_v11/H4_deb_stage1_ep2/make_v11_H4.py "<결과 줄>"  # 첫 셀 첫 줄에 결과를 붙여서 만듦
"""
import ast, json, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RESULT = sys.argv[1] if len(sys.argv) > 1 else "학습 전"
nb = json.load(open(ROOT / "name_that_llm_v10.ipynb", encoding="utf-8"))
cells = nb["cells"]


def get(i):
    return "".join(cells[i]["source"])


def put(i, text):
    cells[i]["source"] = text.splitlines(keepends=True)


def sub(i, old, new, count=1):
    s = get(i)
    assert s.count(old) == count, (i, old[:70], s.count(old))
    put(i, s.replace(old, new))


assert get(6).startswith("# Colab 전용 준비")
assert get(8).startswith("import gc, glob, json")
assert get(20).startswith("## 4-2. DeBERTa 분류기")
assert get(21).startswith("# v10: v7 가중치(ntl_deb_*.pt)와 섞이지 않도록 이름을 바꿈")
assert get(22).startswith("deb_oof, deb_test = None, None")
assert get(24).startswith("import itertools")

# 0. 머리말
put(0, f"""> **v11-H4 · v10 + DeBERTa Stage 1을 v10 Stage 1 가중치에서 1 epoch 더(Stage 1b)** · {RESULT}
>
> v10에서 바뀐 것은 DeBERTa 분기(4-2장)뿐입니다. v10 Stage 1 가중치(`ntl_deb_v10_stage1.pt`, Open Pool 230,950행 1 epoch)에서 시작해 같은 행을 **1 epoch 더** 학습합니다(Stage 1b). 최대 학습률은 v10의 절반(본체 1e-5, 헤드 2e-4)이고 warmup 5% + cosine을 새로 시작하며, 옵티마이저와 GradScaler는 새로 만듭니다. 배치 순서는 seed 43(v10은 42)입니다. Stage 2(fold 5개 + 전체 학습), n-gram(v8), LoRA(v9 가중치), 블렌드 가중치, 회사 게이트·중심화·Sinkhorn은 v10과 같습니다. 파일 이름은 `ntl_deb_v11h4_*`입니다. 설계는 `analysis_v11/H4_deb_stage1_ep2/design.md`, 노트북을 만든 스크립트는 `analysis_v11/H4_deb_stage1_ep2/make_v11_H4.py`입니다.
""")

# 1. 제목
sub(1, "# Name That LLM: 짧은 지문으로 작성 모델 식별하기 (v10: v9 + DeBERTa Stage 1을 Open Pool 전체로)\n\n",
    "# Name That LLM: 짧은 지문으로 작성 모델 식별하기 (v11-H4: v10 + DeBERTa Stage 1을 1 epoch 더)\n\n"
    "> v11-H4 변경점: DeBERTa 분기의 Stage 1을 v10 Stage 1 가중치에서 **1 epoch 더** 학습합니다(아래 \"4-2. DeBERTa 분류기\"의 \"v11-H4\" 참고). "
    "나머지는 v10과 같습니다.\n>\n")

# 6. Colab 준비 셀: 안내 문구만 (NTL_CFG·NTL_WORK 줄은 make_deb_run.py가 바꾸므로 그대로 둠)
sub(6, '''    if os.path.exists("/content/out/ntl_deb_v10_stage1_ckpt.pt"):
        print("DeBERTa Stage 1 체크포인트가 있습니다. 그 자리에서 이어 합니다.")
    elif os.path.exists("/content/out/ntl_deb_v10_stage1.pt"):
        print("DeBERTa Stage 1 가중치가 있습니다. Stage 1을 건너뛰고 Stage 2부터 합니다.")
    else:
        print("v10: DeBERTa Stage 1을 Open Pool 전체로 처음부터 학습합니다(Colab 세션은 8시간에서 끊기므로 이어 하기가 필요할 수 있음).")
''', '''    # v11-H4: 이어 할 파일(ntl_deb_v11*)이 있으면 알려 줍니다. 시작 가중치(ntl_deb_v10_stage1.pt)는 /content/data 아래에 올려 둡니다.
    import glob as _glob
    _have = sorted(os.path.basename(p) for p in _glob.glob("/content/out/ntl_deb_v11*") + _glob.glob("/content/out/deb_curve_v11*"))
    print("v11-H4: /content/out에 있는 DeBERTa 파일(있으면 그 자리에서 이어 함):", _have or "없음")
    print("v11-H4: 시작 가중치:", _glob.glob("/content/data/**/ntl_deb_v10_stage1.pt", recursive=True) or "없음")
''')

# 8. CFG
sub(8, '''    deb_stage1_epochs=1, deb_stage1_lr=2e-5, deb_stage1_budget_h=14.0,  # v10: 풀 전체라 예산을 크게 잡음(v9까지 2.5). 실행 한 번 기준
''', '''    deb_stage1_epochs=1, deb_stage1_lr=1e-5, deb_stage1_budget_h=14.0,  # v11-H4: Stage 1b는 v10(2e-5)의 절반. 예산은 실행 한 번 기준
    deb_file_tag="v11h4",        # v11-H4: 파일 이름 ntl_deb_<tag>_*, 곡선 deb_curve_<tag>.csv (v10은 ntl_deb_v10_*). 대조군 C0는 "v11c0"
    deb_stage1_init="ntl_deb_v10_stage1.pt",  # v11-H4: Stage 1(b) 시작 가중치. 입력 폴더 또는 WORK_DIR에서 찾음. None이면 v10처럼 사전학습 모델에서 시작
    deb_stage1b=True,            # v11-H4: True = 시작 가중치에서 Stage 1을 1 epoch 더(Stage 1b). False = 시작 가중치를 그대로 Stage 1 결과로 씀(C0)
    deb_stage1_warmup=0.05,      # v11-H4: Stage 1 전용 warmup 비율 (Stage 2는 deb_warmup 그대로)
    deb_stage1_seed_offset=1,    # v11-H4: Stage 1 배치 순서 seed = seed + 이 값 + epoch (v10 Stage 1은 0 = seed 42)
    deb_stage1_epochs_total=2,   # v11-H4: 기록용. 저장 가중치 cfg에 남아 v10 가중치(1 epoch)와 구별됨
    deb_skip_full=False,         # v11-H4: True면 fold OOF만 만들고 전체 학습 모델을 건너뜀(C0)
''')

# 20. DeBERTa 설명: v11-H4 절
sub(20, "### v10: Stage 1을 Open Pool 전체로\n", """### v11-H4: Stage 1을 1 epoch 더 (Stage 1b)

v10 Stage 1의 검증 손실(train 2,699개)은 끝까지 내려갔지만 12,025스텝(1.168, BA 0.557)부터는 평평했습니다. cosine 일정이라 끝에서 학습률이 0에 가까웠던 몫이 있다고 보고(추정), v10 Stage 1 가중치에서 학습률을 다시 올려 같은 풀을 1 epoch 더 학습합니다.

| | v10 Stage 1 | v11-H4 Stage 1b |
|---|---|---|
| 시작 가중치 | 사전학습 DeBERTa-v3-large | `ntl_deb_v10_stage1.pt` (`deb_stage1_init`, 헤드 포함) |
| 데이터·손실 | 풀 전체 230,950행, 라벨 균형 가중치 | 같음 |
| 스텝 | 14,435 | 14,435 (합쳐서 2 epoch) |
| 최대 lr (본체 / 헤드) | 2e-5 / 4e-4 | **1e-5 / 2e-4** (`deb_stage1_lr`) |
| 일정 | warmup 10% + cosine | **warmup 5%(721스텝)** + cosine (`deb_stage1_warmup`) |
| 옵티마이저·GradScaler | 새로 | 새로 (v10 최종 옵티마이저 상태는 저장돼 있지 않음) |
| 배치 순서 seed | 42 | **43** (`deb_stage1_seed_offset=1`) |

- 0스텝 검증 손실·BA는 v10 Stage 1의 끝 값(1.168 / 0.557)과 같아야 합니다(fp16 반올림 몫만 다름). 시작 가중치를 제대로 불러왔는지 보는 점검입니다.
- Stage 2(fold 5개 + 전체 학습)는 v10과 같은 설정으로, fp16으로 저장한 Stage 1b 가중치에서 시작합니다.
- 파일 이름은 `ntl_deb_v11h4_*`(`deb_file_tag`)입니다. 대조군 C0(`deb_file_tag="v11c0"`, `deb_stage1b=False`, `deb_skip_full=True`)는 v10 Stage 1 가중치에서 Stage 2 fold만 다시 학습해 Stage 2 재실행의 흔들림을 잽니다.

### v10: Stage 1을 Open Pool 전체로
""")

# 21. DeBERTa 함수
sub(21, '''# v10: v7 가중치(ntl_deb_*.pt)와 섞이지 않도록 이름을 바꿈
DEB_STAGE1_FILE, DEB_FULL_FILE, DEB_OOF_FILE = "ntl_deb_v10_stage1.pt", "ntl_deb_v10_full.pt", "ntl_deb_v10_oof.npz"
DEB_STAGE1_CKPT, DEB_OOF_PARTIAL, DEB_CURVE_FILE = "ntl_deb_v10_stage1_ckpt.pt", "ntl_deb_v10_oof_partial.npz", "deb_curve.csv"
DEB_FOLD_FILES = [f"ntl_deb_v10_fold{k}.pt" for k in range(CFG["n_folds"])]''',
    '''# v11-H4: 파일 이름을 deb_file_tag로 정합니다(v10 ntl_deb_v10_*, v7 ntl_deb_*와 섞이지 않게). 대조군 C0는 "v11c0"
_T = CFG["deb_file_tag"]
DEB_STAGE1_FILE, DEB_FULL_FILE, DEB_OOF_FILE = f"ntl_deb_{_T}_stage1.pt", f"ntl_deb_{_T}_full.pt", f"ntl_deb_{_T}_oof.npz"
DEB_STAGE1_CKPT, DEB_OOF_PARTIAL, DEB_CURVE_FILE = f"ntl_deb_{_T}_stage1_ckpt.pt", f"ntl_deb_{_T}_oof_partial.npz", f"deb_curve_{_T}.csv"
DEB_FOLD_FILES = [f"ntl_deb_{_T}_fold{k}.pt" for k in range(CFG["n_folds"])]''')
sub(21, '''def deb_train_stage(model, tok, device, texts, labels, epochs, lr, budget_h, name, weights=None, ckpt_path=None, val=None,
                    val_points=10):''', '''def deb_train_stage(model, tok, device, texts, labels, epochs, lr, budget_h, name, weights=None, ckpt_path=None, val=None,
                    val_points=10, warmup_frac=None, seed_offset=0):''')
sub(21, '''    파일이 있으면 이어 합니다. val = (지문, 라벨)이면 val_points번 검증 손실을 재서 WORK_DIR/deb_curve.csv에 씁니다."""''',
    '''    파일이 있으면 이어 합니다. val = (지문, 라벨)이면 val_points번 검증 손실을 재서 WORK_DIR/DEB_CURVE_FILE에 씁니다.
    v11-H4: warmup_frac(None이면 CFG["deb_warmup"]), 배치 순서 seed = CFG["seed"] + seed_offset + epoch."""''')
sub(21, '''    warmup = max(1, int(n_steps * CFG["deb_warmup"]))''',
    '''    warmup = max(1, int(n_steps * (CFG["deb_warmup"] if warmup_frac is None else warmup_frac)))''')
sub(21, '''    val_every = max(1, n_steps // max(1, val_points))
''', '''    val_every = max(1, n_steps // max(1, val_points))
    print(f"[{name}] 행 {len(texts):,}개 | 스텝 {n_steps} (epoch {epochs}, 실효 배치 {bs * accum}) | warmup {warmup} | "
          f"최대 lr 본체 {lr:g} / 헤드 {lr * CFG['deb_head_lr_mult']:g} | 배치 seed {CFG['seed'] + seed_offset}(+epoch)", flush=True)
''')
sub(21, '''                    "n_rows": len(texts), "n_steps": n_steps}, str(ckpt_path) + ".tmp")''',
    '''                    "n_rows": len(texts), "n_steps": n_steps, "warmup": warmup, "seed_offset": seed_offset, "lr": lr},
                   str(ckpt_path) + ".tmp")''')
sub(21, '''            f"{ckpt_path}는 행 {ck['n_rows']:,}개 / {ck['n_steps']}스텝 학습의 체크포인트인데 지금은 {len(texts):,}개 / {n_steps}스텝입니다.")
''', '''            f"{ckpt_path}는 행 {ck['n_rows']:,}개 / {ck['n_steps']}스텝 학습의 체크포인트인데 지금은 {len(texts):,}개 / {n_steps}스텝입니다.")
        assert (ck.get("warmup", warmup), ck.get("seed_offset", seed_offset), ck.get("lr", lr)) == (warmup, seed_offset, lr), (
            f"{ckpt_path}의 warmup/seed_offset/lr {ck.get('warmup')}/{ck.get('seed_offset')}/{ck.get('lr')}가 지금 설정 {warmup}/{seed_offset}/{lr}과 다릅니다.")
''')
sub(21, '''        batches = make_batches(lengths, bs, True, seed=CFG["seed"] + epoch)''',
    '''        batches = make_batches(lengths, bs, True, seed=CFG["seed"] + seed_offset + epoch)''')
# deb_cv: 덜 끝난 Stage 2로 OOF를 만들지 않음, C0는 전체 학습 모델을 건너뜀
sub(21, '''        model.load_state_dict(stage1)
        deb_train_stage(model, tok, device, train.text.values[a].tolist(), y[a], CFG["deb_stage2_epochs"],
                        CFG["deb_stage2_lr"], CFG["deb_stage2_budget_h"], f"deb-stage2-fold{k}",
                        val=(train.text.values[b].tolist(), y[b]), val_points=CFG["deb_val_points"][1])
''', '''        model.load_state_dict(stage1)
        fin = deb_train_stage(model, tok, device, train.text.values[a].tolist(), y[a], CFG["deb_stage2_epochs"],
                              CFG["deb_stage2_lr"], CFG["deb_stage2_budget_h"], f"deb-stage2-fold{k}",
                              val=(train.text.values[b].tolist(), y[b]), val_points=CFG["deb_val_points"][1])
        if not fin:  # v11-H4: 덜 학습된 fold로 OOF를 만들지 않음. 끝난 fold는 부분 파일에 있으므로 다시 실행하면 이어 함
            raise SystemExit(f"DeBERTa Stage 2 fold {k}가 시간 예산이나 NTL_STOP_AT에 걸려 끝나지 않았습니다. 다시 실행하면 이어 합니다.")
''')
sub(21, '''    np.savez(WORK_DIR / DEB_OOF_FILE, oof=oof, ids=train.id.astype(str).values.astype("U"), y=y, fold=fold_of)
    if CFG["deb_test"] == "folds":
        return oof, np.mean(tests, axis=0)
''', '''    np.savez(WORK_DIR / DEB_OOF_FILE, oof=oof, ids=train.id.astype(str).values.astype("U"), y=y, fold=fold_of)
    if CFG["deb_test"] == "folds":
        return oof, np.mean(tests, axis=0)
    if CFG["deb_skip_full"]:  # v11-H4 대조군 C0: fold OOF만
        print("deb_skip_full: 전체 학습 모델을 건너뜁니다(테스트 로짓 없음).")
        return oof, None
''')
sub(21, '''        model.load_state_dict(stage1)
        deb_train_stage(model, tok, device, train.text.tolist(), y, CFG["deb_stage2_epochs"],
                        CFG["deb_stage2_lr"], CFG["deb_stage2_budget_h"], "deb-stage2-full", val_points=CFG["deb_val_points"][1])
        save_deb(model, DEB_FULL_FILE)''', '''        model.load_state_dict(stage1)
        fin = deb_train_stage(model, tok, device, train.text.tolist(), y, CFG["deb_stage2_epochs"],
                              CFG["deb_stage2_lr"], CFG["deb_stage2_budget_h"], "deb-stage2-full", val_points=CFG["deb_val_points"][1])
        if not fin:  # v11-H4: 덜 학습된 전체 모델을 저장하지 않음
            raise SystemExit("DeBERTa 전체 학습이 시간 예산이나 NTL_STOP_AT에 걸려 끝나지 않았습니다. 다시 실행하면 이어 합니다.")
        save_deb(model, DEB_FULL_FILE)''')

# 22. DeBERTa 실행 셀: 시작 가중치 + Stage 1b / C0
sub(22, '''        else:
            deb_pool, deb_w = deb_stage1_pool()
            if deb_pool is not None:
                ck_in = find_optional(DEB_STAGE1_CKPT)  # Kaggle에서 이어 할 때: 입력 데이터셋의 체크포인트를 실행 폴더로 복사
                if ck_in is not None and not (WORK_DIR / DEB_STAGE1_CKPT).exists():
                    import shutil
                    shutil.copy(ck_in, WORK_DIR / DEB_STAGE1_CKPT)
                finished = deb_train_stage(model, dtok, device, deb_pool.text.tolist(), deb_pool.model.map(L2I).values,
                                           CFG["deb_stage1_epochs"], CFG["deb_stage1_lr"], CFG["deb_stage1_budget_h"], "deb-stage1",
                                           weights=deb_w, ckpt_path=WORK_DIR / DEB_STAGE1_CKPT,
                                           val=(train.text.tolist(), y), val_points=CFG["deb_val_points"][0])
                if not finished and CFG["deb_stage1_ckpt_min"] > 0:
                    raise SystemExit("DeBERTa Stage 1이 끝나지 않았습니다. 체크포인트(" + DEB_STAGE1_CKPT + ")에서 이어 하세요.")
                save_deb(model, DEB_STAGE1_FILE)
                load_deb(model, WORK_DIR / DEB_STAGE1_FILE)  # 이어 하기와 같게: 모든 fold가 저장된(fp16) Stage 1 가중치에서 시작
                (WORK_DIR / DEB_STAGE1_CKPT).unlink(missing_ok=True)
                if device.type == "cuda":
                    print(f"DeBERTa Stage 1 GPU 메모리 최대 사용량: {torch.cuda.max_memory_allocated() / 2**30:.1f}GB")
                del deb_pool, deb_w
                gc.collect()''', '''        else:
            init_path = None
            if CFG["deb_stage1_init"]:  # v11-H4: Stage 1(b)의 시작 가중치 (v10 Stage 1)
                init_path = find_optional(CFG["deb_stage1_init"])
                if init_path is None and (WORK_DIR / CFG["deb_stage1_init"]).exists():
                    init_path = WORK_DIR / CFG["deb_stage1_init"]
                assert init_path is not None, f"시작 가중치 {CFG['deb_stage1_init']}를 {INPUT_ROOT} 아래나 {WORK_DIR}에서 찾지 못했습니다."
                import hashlib
                with open(init_path, "rb") as f:
                    _md5 = hashlib.md5()
                    for _blk in iter(lambda: f.read(1 << 24), b""):
                        _md5.update(_blk)
                load_deb(model, init_path)
                print(f"DeBERTa Stage 1 시작 가중치: {init_path} (md5 {_md5.hexdigest()}) | Stage 1b {'함' if CFG['deb_stage1b'] else '안 함(C0)'}")
            if init_path is not None and not CFG["deb_stage1b"]:
                print("v11-H4 C0: 시작 가중치를 그대로 Stage 1 결과로 씁니다(Stage 1b 없음).")
            else:
                deb_pool, deb_w = deb_stage1_pool()
                if deb_pool is not None:
                    ck_in = find_optional(DEB_STAGE1_CKPT)  # Kaggle에서 이어 할 때: 입력 데이터셋의 체크포인트를 실행 폴더로 복사
                    if ck_in is not None and not (WORK_DIR / DEB_STAGE1_CKPT).exists():
                        import shutil
                        shutil.copy(ck_in, WORK_DIR / DEB_STAGE1_CKPT)
                    finished = deb_train_stage(model, dtok, device, deb_pool.text.tolist(), deb_pool.model.map(L2I).values,
                                               CFG["deb_stage1_epochs"], CFG["deb_stage1_lr"], CFG["deb_stage1_budget_h"], "deb-stage1",
                                               weights=deb_w, ckpt_path=WORK_DIR / DEB_STAGE1_CKPT,
                                               val=(train.text.tolist(), y), val_points=CFG["deb_val_points"][0],
                                               warmup_frac=CFG["deb_stage1_warmup"], seed_offset=CFG["deb_stage1_seed_offset"])
                    if not finished and CFG["deb_stage1_ckpt_min"] > 0:
                        raise SystemExit("DeBERTa Stage 1이 끝나지 않았습니다. 체크포인트(" + DEB_STAGE1_CKPT + ")에서 이어 하세요.")
                    save_deb(model, DEB_STAGE1_FILE)
                    load_deb(model, WORK_DIR / DEB_STAGE1_FILE)  # 이어 하기와 같게: 모든 fold가 저장된(fp16) Stage 1 가중치에서 시작
                    (WORK_DIR / DEB_STAGE1_CKPT).unlink(missing_ok=True)
                    if device.type == "cuda":
                        print(f"DeBERTa Stage 1 GPU 메모리 최대 사용량: {torch.cuda.max_memory_allocated() / 2**30:.1f}GB")
                    del deb_pool, deb_w
                    gc.collect()''')
sub(22, '''    print(f"테스트 로짓: {'train 전체로 학습한 모델 1개' if CFG['deb_test'] == 'full' else 'fold 모델 평균'}")''',
    '''    print(f"테스트 로짓: {'없음 (deb_skip_full)' if deb_test is None else 'train 전체로 학습한 모델 1개' if CFG['deb_test'] == 'full' else 'fold 모델 평균'}")''')

for c in cells:
    if c["cell_type"] == "code":
        ast.parse("".join(c["source"]))
        c["outputs"] = []
        c["execution_count"] = None
dst = ROOT / "name_that_llm_v11_H4.ipynb"
with open(dst, "w", encoding="utf-8") as f:
    f.write(json.dumps(nb, indent=1, ensure_ascii=False) + "\n")
print("저장:", dst)
