"""실험 v15-H6c: PC H6 학습 스크립트(pc_h6/train_h6.py = analysis_v15/H6_qwen14b/train_h6.py 커밋 567c9d7 복사본) -> Colab 실행 사본 train_h6c_run.py.
(R9b의 make_r9b_run.py 틀: 원본은 고치지 않고 문자열 치환으로 사본을 만듭니다. 치환은 모두 정확히 1번 맞아야 합니다. 바꾼 줄에는 "H6c:" 주석.)

바꾸는 것 (design.md 3장 표). 학습 식·구조·풀링·echo·예측은 그대로입니다.
- ROOT: H6C_ROOT 환경 변수가 있으면 그것(VM /content/repo, CPU smoke 폴더). 산출 out/v15/H6c/, 작업 폴더 run_p0/·run_main/ (파일 tag v15h6 그대로).
- 끝 표시 "== H6c P0 GPU DONE ==" / "== H6c MAIN GPU DONE ==", 실패 "== H6c FAIL ==", VM 멈춤 "== H6c VM STOP ==" (종료 코드 3),
  이어 하기 어긋남 "== H6c RESUME MISMATCH ==" (종료 코드 4).
- 정밀도: sm >= 8이면 bf16(PC 그대로), T4(sm 7.5)만 fp16 autocast + GradScaler (R9b와 같은 치환).
- VM 멈춤: NTL_STOP_AT - h6c_stop_margin_min(10분)이 되면 Stage 1은 갱신 경계에서 체크포인트를 저장하고 멈춤.
  Stage 2는 fold 시작 전에 남은 분 < 필요 분이면 멈춤(끝난 fold는 다음 VM에서 읽기만).
- 이어 하기 점검(design.md 4장): 체크포인트 스텝이 h6c_resume_check["step"](2374)일 때 이어 한 첫 50스텝의 마이크로 배치 손실 평균이 띠 안인지.
- Stage 1 배치 순서 해시(seed 42 + epoch 0) 로그 줄.
- 예측 행/초 덮어쓰기 h6c_infer_rows_per_s, 본 학습 시간 점검 main_budget_h 28·r 1.166 (design.md 6.2절).

사용: make_h6c_run.py [<train_h6.py> <실행 사본 .py>]   (기본: pc_h6/train_h6.py -> train_h6c_run.py)
"""
import ast
import hashlib
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
src = sys.argv[1] if len(sys.argv) > 1 else str(HERE / "pc_h6/train_h6.py")
dst = sys.argv[2] if len(sys.argv) > 2 else str(HERE / "train_h6c_run.py")
s = open(src, encoding="utf-8").read()
SRC_MD5 = hashlib.md5(s.encode()).hexdigest()
assert SRC_MD5 == "7c8af11147252cca169f40826e4bffd7", f"train_h6.py가 PC H6 판(커밋 567c9d7)과 다릅니다: {SRC_MD5}"

# design.md 4장 (실행 전 고정): PC 로그 손실 1680~2352 일곱 점 2.154 2.044 2.184 1.888 2.033 2.012 1.923 -> 띠 [min - 0.15, max + 0.15]
PC_LOSS = [2.154, 2.044, 2.184, 1.888, 2.033, 2.012, 1.923]
RESUME_CHECK = dict(step=2374, n=50, lo=round(min(PC_LOSS) - 0.15, 3), hi=round(max(PC_LOSS) + 0.15, 3), pc_loss=PC_LOSS)
assert (RESUME_CHECK["lo"], RESUME_CHECK["hi"]) == (1.738, 2.334), RESUME_CHECK


def rep(old, new, count=1):
    global s
    assert s.count(old) == count, (s.count(old), old[:90])
    s = s.replace(old, new)


# 0. 머리말
s = ("# H6c: 실험 v15-H6c Colab 실행 사본. analysis_v15/H6c_colab/make_h6c_run.py가 pc_h6/train_h6.py(md5 " + SRC_MD5 + ")에서 만듦. 직접 고치지 마세요.\n" + s)

# 1. ROOT
rep('ROOT = Path(__file__).resolve().parents[2]\nHERE',
    'ROOT = Path(os.environ.get("H6C_ROOT") or Path(__file__).resolve().parents[2])  # H6c: VM은 /content/repo\nHERE')

# 2. 끝 표시
rep('DONE_MARK = {"p0": "== H6 P0 GPU DONE ==", "main": "== H6 MAIN GPU DONE =="}[ARGS.stage]\nFAIL_MARK = "== H6 FAIL =="',
    'DONE_MARK = {"p0": "== H6c P0 GPU DONE ==", "main": "== H6c MAIN GPU DONE =="}[ARGS.stage]  # H6c\nFAIL_MARK = "== H6c FAIL =="  # H6c')

# 3. 경로 (산출 out/v15/H6c/, 백본 기본 경로 VM)
rep('os.environ.setdefault("NTL_WORK", str(ROOT / ("out/v15/H6/run_p0" if ARGS.stage == "p0" else "out/v15/H6/run_main")))  # H6',
    'os.environ.setdefault("NTL_WORK", str(ROOT / ("out/v15/H6c/run_p0" if ARGS.stage == "p0" else "out/v15/H6c/run_main")))  # H6c')
rep('os.environ.setdefault("NTL_BASE_MODEL", "/home/linux/jw/models/Qwen3-14B-Base")  # H6',
    'os.environ.setdefault("NTL_BASE_MODEL", "/content/models/Qwen3-14B-Base")  # H6c: VM에서 받은 공식 원본 (revision 0b0bd373)')
rep('os.environ.setdefault("NTL_OUT", str(ROOT / "out/v15/H6"))  # H6: h6_p0_*.npz, h6_gpu_*.json, oof.npz',
    'os.environ.setdefault("NTL_OUT", str(ROOT / "out/v15/H6c"))  # H6c: h6_p0_*.npz, h6_gpu_*.json, oof.npz')

# 4. 본 학습 시간 점검 (design.md 6.2절)
rep('    main_budget_h=45.0,          # H6: 본 학습 GPU 승인 범위 45시간 (Stage 1 + Stage 2 5 fold + 예측)',
    '    main_budget_h=28.0,          # H6c: 본 학습 승인 30시간 - VM 준비 몫 2시간 (design.md 6.2절)')
rep('    h3_speed_ratio=1.0,          # H3m(설계 10.1)',
    '    h3_speed_ratio=1.166,        # H6c: r 1.166 고정 (design.md 6.2절). 원래 주석: H3m(설계 10.1)')
rep('    # CPU 점검(smoke_cpu.py) 전용. 실제 실행에서는 모두 None\n',
    f'''    h6c_infer_rows_per_s=None,   # H6c: 시간 추정의 예측 행/초 (None이면 PC 코드 그대로)
    h6c_stop_margin_min=10,      # H6c: NTL_STOP_AT보다 이만큼 먼저 Stage 1을 체크포인트로 멈춤
    h6c_resume_check={RESUME_CHECK!r},  # H6c: design.md 4장 (이어 하기 점검, 체크포인트 스텝이 step일 때만)
    # CPU 점검(smoke_cpu.py) 전용. 실제 실행에서는 모두 None
''')

# 5. 정밀도 (R9b와 같은 치환)
rep('from torch.nn import functional as F\n',
    'from torch.nn import functional as F\n'
    '# H6c: sm >= 8(A100·L4)이면 bf16(PC 그대로), T4(sm 7.5)는 bf16 연산 장치가 없어 fp16 autocast + GradScaler(train_stage의 use_scaler 경로)\n'
    'H6C_AMP = (torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16) if torch.cuda.is_available() else None\n')
rep('''                                                         bnb_4bit_compute_dtype=torch.bfloat16),
                  dtype=torch.bfloat16, device_map={"": 0})''',
    '''                                                         bnb_4bit_compute_dtype=H6C_AMP),  # H6c
                  dtype=H6C_AMP, device_map={"": 0})  # H6c''')
rep('''        assert torch.cuda.get_device_capability(0)[0] >= 8, "H6은 bf16 GPU(3060)를 전제로 합니다."
        amp = torch.bfloat16  # bf16 autocast, GradScaler 없음''',
    '''        amp = H6C_AMP  # H6c: bf16(sm >= 8) 또는 fp16 + GradScaler(T4)
        print(f"H6c 정밀도: GPU {torch.cuda.get_device_name(0)} capability {torch.cuda.get_device_capability(0)} -> autocast {amp}, "
              f"GradScaler {amp == torch.float16}, nf4 compute {amp}", flush=True)''')
rep('''t6 = dict(bf16_autocast=model.amp_dtype == torch.bfloat16 if device.type == "cuda" else True,  # CPU 점검은 autocast 없음
                          no_scaler=not scaler.is_enabled(),''',
    '''t6 = dict(amp_ok=model.amp_dtype == H6C_AMP if device.type == "cuda" else True,  # H6c: CPU 점검은 autocast 없음
                          scaler_ok=scaler.is_enabled() == (device.type == "cuda" and model.amp_dtype == torch.float16),  # H6c: fp16이면 켬''')

# 6. 예측 행/초
rep('    p = ROOT / "out/v15/H6/s2_feas.json"  # H6\n',
    '    if CFG.get("h6c_infer_rows_per_s"):  # H6c: A100 실측 (design.md 6.2절)\n'
    '        return float(CFG["h6c_infer_rows_per_s"]), "h6c_infer_rows_per_s (Colab 실측)"\n'
    '    p = ROOT / "out/v15/H6/s2_feas.json"  # H6\n')

# 7. train_stage: 이어 하기 점검 준비 (체크포인트를 읽은 뒤)
rep('''        print(f"[{name}] 체크포인트에서 이어 하기: {step}/{n_steps} 스텝 (epoch {resume_epoch}, 마이크로 배치 {resume_bi}부터), "''',
    '''        H6C["rc"] = None  # H6c: 이어 하기 점검 (design.md 4장)
        _rc = CFG.get("h6c_resume_check")
        if name == "stage1" and _rc and step == _rc["step"]:
            H6C["rc"] = dict(_rc, step0=step, skipped0=skipped, losses=[], ema0=float(running))
            print(f"[{name}] H6c 이어 하기 점검 켬: 스텝 {step}부터 {_rc['n']}스텝(마이크로 배치 {_rc['n'] * accum}개)의 손실 평균을 띠 [{_rc['lo']}, {_rc['hi']}]와 비교 "
                  f"(PC 로그 1680~2352 {_rc['pc_loss']}) | 되돌린 지수 이동 평균 {running:.3f} | GPU {torch.cuda.get_device_name(0) if device.type == 'cuda' else 'cpu'}", flush=True)
        print(f"[{name}] 체크포인트에서 이어 하기: {step}/{n_steps} 스텝 (epoch {resume_epoch}, 마이크로 배치 {resume_bi}부터), "''')

# 8. Stage 1 배치 순서 해시
rep('''    if name.startswith("stage2"):  # Stage 2의 배치 순서와 dropout 난수는 lora_stage2_seed로 정함''',
    '''    if name == "stage1":  # H6c: Stage 1 epoch 0 배치 순서 해시 (VM마다·PC와 같은 seed·배치 설정이면 같아야 함)
        hashes = dict(stage1_epoch0=batch_order_hash(make_batches(lengths, CFG["batch_size"], True, seed=batch_seed)))
        print(f"[{name}] H6c 배치 순서 해시: seed {batch_seed} epoch 0, 마이크로 배치 {CFG['batch_size']} x 누적 {accum}, 행 {len(texts):,} -> "
              f"{hashes['stage1_epoch0']} | 길이 md5 {hashlib.md5(lengths.astype(np.int64).tobytes()).hexdigest()[:12]}", flush=True)
    if name.startswith("stage2"):  # Stage 2의 배치 순서와 dropout 난수는 lora_stage2_seed로 정함''')

# 9. VM 멈춤 조건 (Stage 1, 체크포인트를 쓸 때만)
rep('''            if (time.time() - start > budget_h * 3600 or smoke_cut) and (not use_ckpt or bi % accum == 0):''',
    '''            vm_cut = name == "stage1" and use_ckpt and h6c_left_min() < CFG["h6c_stop_margin_min"]  # H6c: VM 끝나기 전에 멈춤
            if vm_cut and bi % accum == 0:
                H6C["vm_stop"] = True  # H6c
                print(f"[{name}] H6c VM 멈춤: NTL_STOP_AT까지 {h6c_left_min():.1f}분 < {CFG['h6c_stop_margin_min']}분", flush=True)
            if (time.time() - start > budget_h * 3600 or smoke_cut or (vm_cut and bi % accum == 0)) and (not use_ckpt or bi % accum == 0):''')

# 10. 이어 하기 점검: 손실 모으기
rep('''                running = 0.98 * running + 0.02 * loss.item() if running else loss.item()''',
    '''                running = 0.98 * running + 0.02 * loss.item() if running else loss.item()
                if H6C.get("rc") is not None and name == "stage1":  # H6c: 이어 하기 점검 (design.md 4장)
                    H6C["rc"]["losses"].append(loss.item())''')

# 11. 이어 하기 점검: 판정 (갱신 뒤)
rep('''            step += 1
''', '''            step += 1
            _rc = H6C.get("rc") if name == "stage1" else None
            if _rc is not None:  # H6c: 이어 하기 점검 (design.md 4장)
                k_ = step - _rc["step0"]
                if k_ % 10 == 0:
                    print(f"[{name}] H6c 이어 하기 {k_}스텝째 ({step}/{n_steps}): 마이크로 배치 손실 평균 {np.mean(_rc['losses']):.4f} "
                          f"({len(_rc['losses'])}개) | 지수 이동 평균 {running:.3f} | 건너뜀 {skipped - _rc['skipped0']} | {(time.time() - start) / 60:.1f}분", flush=True)
                if k_ >= _rc["n"]:
                    m_ = float(np.mean(_rc["losses"])) if _rc["losses"] else float("nan")
                    sk_ = skipped - _rc["skipped0"]
                    ok_ = bool(math.isfinite(m_) and _rc["lo"] <= m_ <= _rc["hi"] and sk_ == 0)
                    line_ = (f"H6c 이어 하기 점검: 스텝 {_rc['step0'] + 1}~{step} 마이크로 배치 {len(_rc['losses'])}개 손실 평균 {m_:.4f} | 띠 [{_rc['lo']}, {_rc['hi']}] "
                             f"(PC 로그 1680~2352 최소 {min(_rc['pc_loss'])} / 최대 {max(_rc['pc_loss'])} / 평균 {np.mean(_rc['pc_loss']):.3f}) | 지수 이동 평균 {_rc['ema0']:.3f} -> {running:.3f} | "
                             f"건너뜀 {sk_} -> {'맞음' if ok_ else '어긋남'}")
                    print(line_, flush=True)
                    CHECKS["H6c_resume"] = dict(mean=m_, n_micro=len(_rc["losses"]), lo=_rc["lo"], hi=_rc["hi"], skipped=sk_, ema=float(running), ok=ok_)
                    H6C["rc"] = None
                    if not ok_:
                        record(False)
                        save_gpu_json()
                        print(f"== H6c RESUME MISMATCH == {line_} | 체크포인트를 새로 저장하지 않고 멈춥니다(design.md 4장: 처음부터) | {elapsed()}", flush=True)
                        sys.exit(4)
''')

# 12. 함수들 (셀 19 앞): 남은 분, fold 시작 조건
H6C_FUNCS = '''
# ==== H6c: VM 멈춤과 fold 시작 조건 (design.md 3장) ====
H6C = dict(vm_stop=False, rc=None)


def h6c_left_min():
    return (float(os.environ.get("NTL_STOP_AT", "inf")) - time.time()) / 60


def h6c_fold_need_min():
    """fold 하나(540스텝 + 예측)에 필요한 분: 이번 실행에서 잰 초/스텝(Stage 2가 있으면 그것, 없으면 Stage 1) x 540 / 60 x 1.15 + 8. 없으면 45분."""
    sps = [v["s_per_step"] for k, v in RUN_STATS.items() if isinstance(v, dict) and k.startswith("stage2") and v.get("s_per_step")]
    if not sps and isinstance(RUN_STATS.get("stage1"), dict) and RUN_STATS["stage1"].get("s_per_step") and RUN_STATS["stage1"].get("step", 0) > RUN_STATS["stage1"].get("resumed_from", 0):
        sps = [RUN_STATS["stage1"]["s_per_step"]]
    if CFG["h3_smoke_limit"] is not None:  # CPU 점검: 필요 분을 환경 변수로
        return float(os.environ.get("H6C_FOLD_MIN_CPU", "0"))
    return round(sps[-1] * 540 / 60 * 1.15 + 8, 1) if sps else 45.0


def h6c_fold_gate(k, seed):
    """fold k를 시작하기 전에: 이미 끝난 fold면 통과. NTL_STOP_AT까지 남은 분 < 필요 분이면 멈춤(종료 코드 3, 다음 VM에서 이어 함)."""
    wf, pf = WORK_DIR / fold_file(k, seed), WORK_DIR / piece_file(k, seed)
    if wf.exists() and pf.exists():
        return
    need = 8.0 if wf.exists() else h6c_fold_need_min()
    left = h6c_left_min()
    if left < need:
        done_ = [j for j in range(CFG["n_folds"]) if (WORK_DIR / piece_file(j, seed)).exists()]
        print(f"== H6c VM STOP == seed {seed} fold {k} 시작 전: NTL_STOP_AT까지 {left:.0f}분 < 필요 {need}분. 끝난 fold {done_}. "
              f"다음 VM에서 같은 MODE로 이어 합니다. | {elapsed()}", flush=True)
        save_gpu_json()
        sys.exit(3)
    print(f"H6c seed {seed} fold {k} 시작: 남은 {left:.0f}분 >= 필요 {need}분 | {elapsed()}", flush=True)

'''
rep('\n# ==== 셀 19 ====\n', H6C_FUNCS + '\n# ==== 셀 19 ====\n')

# 13. Stage 1이 VM 멈춤으로 끝나지 않았으면 실패가 아니라 VM 멈춤
rep('if not lora_stage_ok:\n',
    '''if not lora_stage_ok and H6C["vm_stop"]:  # H6c: VM 끝 -> 체크포인트로 다음 VM에서 이어 함
    print(f"== H6c VM STOP == Stage 1 체크포인트 {WORK_DIR / STAGE1_CKPT} (있음 {(WORK_DIR / STAGE1_CKPT).exists()}). 다음 VM에서 같은 MODE로 이어 합니다. | {elapsed()}", flush=True)
    sys.exit(3)
if not lora_stage_ok:
''')

# 14. fold 시작 조건 (p0·main)
rep('        Ls[s], _ = stage2_fold(model, tok, device, 0, s, stage1_state, want_test=False)',
    '        h6c_fold_gate(0, s)  # H6c\n        Ls[s], _ = stage2_fold(model, tok, device, 0, s, stage1_state, want_test=False)')
rep('        stage2_fold(model, tok, device, k, seed, stage1_state, want_test=CFG["lora_test"] == "folds")',
    '        h6c_fold_gate(k, seed)  # H6c\n        stage2_fold(model, tok, device, k, seed, stage1_state, want_test=CFG["lora_test"] == "folds")')

# 15. 시작 줄에 H6c 표시
rep('print(f"== H6 시작: stage {ARGS.stage}', 'print(f"== H6c 시작 (Colab 실행 사본, NTL_STOP_AT {os.environ.get(\'NTL_STOP_AT\')}): stage {ARGS.stage}')

ast.parse(s)
Path(dst).write_text(s, encoding="utf-8")
print(f"{dst} | md5 {hashlib.md5(s.encode()).hexdigest()} | 원본 md5 {SRC_MD5} | 'H6c' 줄 {sum('H6c' in l for l in s.splitlines())}개")
