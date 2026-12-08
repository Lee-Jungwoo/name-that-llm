"""실험 v18-H4 Colab 이어 하기: PC 학습 스크립트 train_h4v18.py(md5 20360d93…) -> Colab 실행 사본 train_h4v18c_run.py.
(v15-H6c make_h6c_run.py 틀: 원본은 고치지 않고 문자열 치환으로 사본을 만듭니다. 치환은 모두 정확히 맞는 횟수여야 합니다. 바꾼 줄에는 "H4c:" 주석.)

바꾸는 것 (design.md "덧붙임 12-09 Colab 이어 하기"). 학습 식·구조·풀링·echo·nf4·예측·멈춤 규칙·곡선 점은 그대로입니다.
- ROOT: H4C_ROOT 환경 변수가 있으면 그것(VM /content/repo, CPU smoke 폴더). 산출 out/v18/H4/, 작업 폴더 run_main/ 그대로(tag v18h4).
- 백본 기본 경로: /content/models/Qwen3-14B-Base (VM이 받은 공식 원본, revision 0b0bd373).
- 정밀도: PC 그대로(nf4 + bf16 autocast, GradScaler 없음, sm >= 8 assert). T4(sm 7.5)는 assert에서 멈춥니다(L4·A100만).
- VM 멈춤: NTL_STOP_AT - h4c_stop_margin_min(10분)이 되면 Stage 1은 갱신 경계에서 체크포인트를 저장하고 "== H4v18 VM STOP ==" (종료 코드 3).
  Stage 2는 fold 시작 전에 남은 분 < 필요 분이면 VM STOP (끝난 fold는 다음 VM에서 읽기만).
- 이어 하기 점검(S1 12-09): 체크포인트 스텝이 h4c_resume_check["step"](10,802)일 때, 학습을 잇기 전에 그 가중치로 fold 0 540행 검증 손실·BA를 한 번 재고
  62.5% 점(1.2032 / 0.5426)과 비교. |차이| > 0.02(손실 또는 BA)이면 "== H4v18 RESUME MISMATCH ==" (종료 코드 4, 체크포인트는 그대로).
- Stage 1 배치 순서 해시 줄(seed 42 epoch 0)과 정밀도 줄.

사용: make_h4v18c_run.py [<train_h4v18.py> <실행 사본 .py>]   (기본: train_h4v18.py -> train_h4v18c_run.py, 같은 폴더)
"""
import ast
import hashlib
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
src = sys.argv[1] if len(sys.argv) > 1 else str(HERE / "train_h4v18.py")
dst = sys.argv[2] if len(sys.argv) > 2 else str(HERE / "train_h4v18c_run.py")
s = open(src, encoding="utf-8").read()
SRC_MD5 = hashlib.md5(s.encode()).hexdigest()
assert SRC_MD5 == "20360d933b999af5542fb006aba8b838", f"train_h4v18.py가 PC 실행 판(md5 20360d93…)과 다릅니다: {SRC_MD5}"

# S1 12-09 (결과 전 고정): PC 62.5% 점(스텝 10,741) fold 0 검증 손실 1.2032 / BA 0.5426, 허용 |차이| 0.02 (추정)
RESUME_CHECK = dict(step=10802, ref_step=10741, ref_loss=1.2032, ref_ba=0.5426, tol=0.02)


def rep(old, new, count=1):
    global s
    assert s.count(old) == count, (s.count(old), old[:90])
    s = s.replace(old, new)


# 0. 머리말
s = ("# H4c: 실험 v18-H4 Colab 이어 하기 실행 사본. analysis_v18/H4_14b_data/make_h4v18c_run.py가 train_h4v18.py(md5 " + SRC_MD5 + ")에서 만듦. 직접 고치지 마세요.\n" + s)

# 1. ROOT
rep('ROOT = Path(__file__).resolve().parents[2]\nHERE',
    'ROOT = Path(os.environ.get("H4C_ROOT") or Path(__file__).resolve().parents[2])  # H4c: VM은 /content/repo\nHERE')

# 2. 표시·종료 코드
rep('LAYER_RC = 8  # H4v18\n',
    'LAYER_RC = 8  # H4v18\nVMSTOP_MARK, VMSTOP_RC = "== H4v18 VM STOP ==", 3  # H4c\nMISMATCH_MARK, MISMATCH_RC = "== H4v18 RESUME MISMATCH ==", 4  # H4c\n')

# 3. 백본 기본 경로
rep('os.environ.setdefault("NTL_BASE_MODEL", "/home/linux/jw/models/Qwen3-14B-Base")  # H4v18',
    'os.environ.setdefault("NTL_BASE_MODEL", "/content/models/Qwen3-14B-Base")  # H4c: VM에서 받은 공식 원본 (revision 0b0bd373)')

# 4. CFG 키
rep('    # CPU 점검(smoke_cpu.py) 전용. 실제 실행에서는 모두 None\n',
    f'''    h4c_stop_margin_min=10,      # H4c: NTL_STOP_AT보다 이만큼 먼저 Stage 1을 체크포인트로 멈춤
    h4c_resume_check={RESUME_CHECK!r},  # H4c: S1 12-09 이어 하기 점검 (체크포인트 스텝이 step일 때만)
    # CPU 점검(smoke_cpu.py) 전용. 실제 실행에서는 모두 None
''')

# 5. 정밀도 줄 (계산은 그대로)
rep('''        amp = torch.bfloat16  # bf16 autocast, GradScaler 없음
''', '''        amp = torch.bfloat16  # bf16 autocast, GradScaler 없음
        print(f"H4c 정밀도: GPU {torch.cuda.get_device_name(0)} capability {torch.cuda.get_device_capability(0)} -> autocast {amp}, GradScaler 없음, "
              f"nf4 {CFG['quant_4bit']} (compute bf16, PC와 같음)", flush=True)  # H4c
''')

# 6. Stage 1 배치 순서 해시
rep('''    if name.startswith("stage2"):  # Stage 2의 배치 순서와 dropout 난수는 lora_stage2_seed로 정함''',
    '''    if name == "stage1":  # H4c: Stage 1 epoch 0 배치 순서 해시 (VM마다 같아야 함)
        hashes = dict(stage1_epoch0=batch_order_hash(make_batches(lengths, CFG["batch_size"], True, seed=batch_seed)))
        print(f"[{name}] H4c 배치 순서 해시: seed {batch_seed} epoch 0, 마이크로 배치 {CFG['batch_size']} x 누적 {accum}, 행 {len(texts):,} -> "
              f"{hashes['stage1_epoch0']} | 길이 md5 {hashlib.md5(lengths.astype(np.int64).tobytes()).hexdigest()[:12]}", flush=True)
    if name.startswith("stage2"):  # Stage 2의 배치 순서와 dropout 난수는 lora_stage2_seed로 정함''')

# 7. VM 멈춤 조건 (Stage 1, 체크포인트를 쓸 때만)
rep('''            if (time.time() - start > budget_h * 3600 or smoke_cut) and (not use_ckpt or bi % accum == 0):''',
    '''            vm_cut = name == "stage1" and use_ckpt and h4c_left_min() < CFG["h4c_stop_margin_min"] and bi % accum == 0  # H4c: VM 끝나기 전에 멈춤
            if vm_cut:
                H4C["vm_stop"] = True  # H4c
                print(f"[{name}] H4c VM 멈춤: NTL_STOP_AT까지 {h4c_left_min():.1f}분 < {CFG['h4c_stop_margin_min']}분", flush=True)
            if (time.time() - start > budget_h * 3600 or smoke_cut or vm_cut) and (not use_ckpt or bi % accum == 0):''')

# 8. 이어 하기 점검: Stage 1 학습 전에 (run_stage1 안, train_stage 부르기 바로 앞)
rep('''    done = train_stage(model, tok, device, texts, labels, CFG["stage1_epochs"], CFG["stage1_lr"], CFG["stage1_budget_h"], "stage1",''',
    '''    h4c_resume_check(model, tok, device, val_idx)  # H4c: S1 12-09 (체크포인트 스텝 10,802일 때만)
    done = train_stage(model, tok, device, texts, labels, CFG["stage1_epochs"], CFG["stage1_lr"], CFG["stage1_budget_h"], "stage1",''')

# 9. 함수들 (셀 19 앞): 남은 분, 이어 하기 점검, fold 시작 조건
H4C_FUNCS = '''
# ==== H4c: VM 멈춤, 이어 하기 점검, fold 시작 조건 (design.md 덧붙임 12-09) ====
H4C = dict(vm_stop=False)


def h4c_left_min():
    return (float(os.environ.get("NTL_STOP_AT", "inf")) - time.time()) / 60


def h4c_resume_check(model, tok, device, val_idx):
    """체크포인트 스텝이 h4c_resume_check["step"]이면, 그 가중치로 fold 0 검증 손실·BA를 재서 PC 62.5% 점과 비교합니다.
    |차이| > tol이면 RESUME MISMATCH(종료 코드 4). 학습 상태(옵티마이저·난수)는 train_stage가 체크포인트에서 다시 읽습니다."""
    rc_ = CFG.get("h4c_resume_check")
    ckp = WORK_DIR / STAGE1_CKPT
    if not rc_ or not ckp.exists():
        return
    ck = torch.load(ckp, map_location="cpu", weights_only=False)
    if ck["step"] != rc_["step"]:
        print(f"H4c 이어 하기 점검 안 함: 체크포인트 스텝 {ck['step']} != {rc_['step']} (첫 Colab VM이 아님)", flush=True)
        return
    missing = model.load_state_dict(ck["state"], strict=False)
    assert not missing.unexpected_keys, missing.unexpected_keys
    del ck
    t = time.time()
    lg = predict_logits(model, tok, device, train.text.values[val_idx], tag="h4c_resume")
    bad = BAD_LOGITS.get("h4c_resume", 0)
    loss = F.cross_entropy(torch.from_numpy(lg).float(), torch.from_numpy(y[val_idx]).long()).item()
    ba = balanced_accuracy_score(y[val_idx], lg.argmax(1))
    dl, db = loss - rc_["ref_loss"], ba - rc_["ref_ba"]
    ok = bool(math.isfinite(loss) and bad == 0 and abs(dl) <= rc_["tol"] and abs(db) <= rc_["tol"])
    gpu = torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu"
    line = (f"H4c 이어 하기 점검: 체크포인트 스텝 {rc_['step']} 가중치, fold 0 {len(val_idx)}행 검증 손실 {loss:.4f} | BA {ba:.4f} | "
            f"PC 62.5% 점(스텝 {rc_['ref_step']}) {rc_['ref_loss']} / {rc_['ref_ba']} | 차이 손실 {dl:+.4f} / BA {db:+.4f} (허용 ±{rc_['tol']}) | "
            f"로짓 NaN·inf 행 {bad} | {gpu} | {VERSIONS} | {(time.time() - t) / 60:.1f}분 -> {'맞음' if ok else '어긋남'}")
    print(line, flush=True)
    CHECKS["H4c_resume"] = dict(step=rc_["step"], val_loss=loss, val_ba=ba, d_loss=dl, d_ba=db, tol=rc_["tol"], bad_rows=bad, gpu=gpu,
                                versions=VERSIONS, ok=ok, time=time.strftime("%F %T"))
    (WORK_DIR / "H4c_resume_check.json").write_text(json.dumps(CHECKS["H4c_resume"], ensure_ascii=False, indent=1, default=str))
    if not ok:
        save_gpu_json()
        print(f"{MISMATCH_MARK} {line} | 체크포인트를 새로 저장하지 않고 멈춥니다(S1 12-09: 멈추고 알림) | {elapsed()}", flush=True)
        sys.exit(MISMATCH_RC)


def h4c_fold_need_min():
    """fold 하나(540스텝 + 예측)에 필요한 분: 이번 실행에서 잰 초/스텝(Stage 2가 있으면 그것, 없으면 Stage 1) x 540 / 60 x 1.15 + 8. 없으면 60분."""
    sps = [v["s_per_step"] for k, v in RUN_STATS.items() if isinstance(v, dict) and k.startswith("stage2") and v.get("s_per_step")
           and v.get("step", 0) > v.get("resumed_from", 0)]
    if not sps and isinstance(RUN_STATS.get("stage1"), dict) and RUN_STATS["stage1"].get("s_per_step") and RUN_STATS["stage1"].get("step", 0) > RUN_STATS["stage1"].get("resumed_from", 0):
        sps = [RUN_STATS["stage1"]["s_per_step"]]
    if CFG["h5_smoke_limit"] is not None:  # CPU 점검: 필요 분을 환경 변수로
        return float(os.environ.get("H4C_FOLD_MIN_CPU", "0"))
    return round(sps[-1] * 540 / 60 * 1.15 + 8, 1) if sps else 60.0


def h4c_fold_gate(k, seed):
    """fold k를 시작하기 전에: 이미 끝난 fold면 통과. NTL_STOP_AT까지 남은 분 < 필요 분이면 멈춤(종료 코드 3, 다음 VM에서 이어 함)."""
    wf, pf = WORK_DIR / fold_file(k, seed), WORK_DIR / piece_file(k, seed)
    if wf.exists() and pf.exists():
        return
    need = 8.0 if wf.exists() else h4c_fold_need_min()
    left = h4c_left_min()
    if left < need:
        done_ = [j for j in range(CFG["n_folds"]) if (WORK_DIR / piece_file(j, seed)).exists()]
        save_gpu_json()
        print(f"{VMSTOP_MARK} seed {seed} fold {k} 시작 전: NTL_STOP_AT까지 {left:.0f}분 < 필요 {need}분. 끝난 fold {done_}. "
              f"다음 VM에서 같은 MODE로 이어 합니다. | {elapsed()}", flush=True)
        sys.exit(VMSTOP_RC)
    print(f"H4c seed {seed} fold {k} 시작: 남은 {left:.0f}분 >= 필요 {need}분 | {elapsed()}", flush=True)

'''
rep('\n# ==== 셀 19 ====\n', H4C_FUNCS + '\n# ==== 셀 19 ====\n')

# 10. Stage 1이 VM 멈춤으로 끝났으면 실패가 아니라 VM 멈춤
rep('if not lora_stage_ok:\n',
    '''if not lora_stage_ok and H4C["vm_stop"]:  # H4c: VM 끝 -> 체크포인트로 다음 VM에서 이어 함
    print(f"{VMSTOP_MARK} Stage 1 체크포인트 {WORK_DIR / STAGE1_CKPT} (있음 {(WORK_DIR / STAGE1_CKPT).exists()}). 다음 VM에서 같은 MODE로 이어 합니다. | {elapsed()}", flush=True)
    sys.exit(VMSTOP_RC)
if not lora_stage_ok:
''')

# 11. fold 시작 조건
rep('        stage2_fold(model, tok, device, k, seed, stage1_state, want_test=CFG["lora_test"] == "folds")',
    '        h4c_fold_gate(k, seed)  # H4c\n        stage2_fold(model, tok, device, k, seed, stage1_state, want_test=CFG["lora_test"] == "folds")')

# 12. 시작 줄
rep('print(f"== H4v18 시작: stage {ARGS.stage}', 'print(f"== H4v18 시작 (H4c Colab 실행 사본, NTL_STOP_AT {os.environ.get(\'NTL_STOP_AT\')}): stage {ARGS.stage}')

ast.parse(s)
Path(dst).write_text(s, encoding="utf-8")
print(f"{dst} | md5 {hashlib.md5(s.encode()).hexdigest()} | 원본 md5 {SRC_MD5} | 'H4c' 줄 {sum('H4c' in l for l in s.splitlines())}개")
