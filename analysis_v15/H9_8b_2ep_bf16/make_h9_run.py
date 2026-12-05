"""v15-H9: H3m 학습 스크립트(analysis_v15/H3_qwen8b_l24/train_h3.py) -> Colab 실행 사본 train_h9_run.py.
(R9b make_r9b_run.py 틀: 원본은 고치지 않고 문자열 치환으로 사본을 만듭니다. 치환은 모두 정확히 1번 맞아야 합니다. 바꾼 줄에는 "H9:" 주석.)

바꾸는 것 (design.md 1·2·3장):
- bf16 몸통(양자화 없음), 메모리 상한 없음, 탐침 상한 = GPU 전체 x 0.85, 탐침 후보 P5·P6(checkpointing 끔) 더함.
- Stage 1 2 epoch(cosine 한 번은 train_stage 그대로), 곡선 16점, 안정 정렬 배치 + 체크포인트 배치 해시 확인.
- R1(epoch 1 끝 BA < H3m 50% 점 − 0.02 = 0.45407) · R2(epoch 2 중간 검증 손실 > epoch 1 끝): 결정 요청 줄만, 학습 계속. epoch 1 끝 가중치는 늘 저장.
- VM 시간: Stage 1은 NTL_STOP_AT 5분 전 체크포인트 뒤 "== H9 STOP ==" (종료 코드 3), Stage 2는 fold 시작 조건. GPU가 바뀌면 checkpointing만 켬.
- "H9 시간 예상" 줄과 "== H9 BUDGET WARN ==" (GPU 합 20시간), H9_STOP_AFTER_EP1=1.
- T9: 끝에 몸통 고정 가중치만 fp16으로 바꿔 fold k 행을 다시 예측(Kaggle T4 fp16 추론 일치, 기록만).
- 끝 표시 "== H9 TRAIN DONE ==" / "== H9 FAIL ==", 산출 이름 tag v15h9, ntl_lora_v15h9_oof.npz, h9_gpu.json. ROOT는 H9_ROOT 환경 변수.
사용: make_h9_run.py <train_h3.py> <실행 사본 .py>
"""
import ast
import hashlib
import sys
from pathlib import Path

src, dst = sys.argv[1], sys.argv[2]
s = open(src, encoding="utf-8").read()
SRC_MD5 = hashlib.md5(s.encode()).hexdigest()
assert SRC_MD5 == "a5b905e57baf7d6596deee2fa08a9265", f"train_h3.py가 H3m·H3m2 판(커밋 087401f)과 다릅니다: {SRC_MD5}"


def rep(old, new, count=1):
    global s
    assert s.count(old) == count, (s.count(old), old[:90])
    s = s.replace(old, new)


# 0. 머리말
s = ("# H9: v15-H9 Colab 실행 사본. analysis_v15/H9_8b_2ep_bf16/make_h9_run.py가 train_h3.py(md5 " + SRC_MD5 + ")에서 만듦. 직접 고치지 마세요.\n" + s)

# 1. ROOT, 끝 표시
rep('ROOT = Path(__file__).resolve().parents[2]\nHERE',
    'ROOT = Path(os.environ.get("H9_ROOT") or Path(__file__).resolve().parents[2])  # H9: VM은 /content/h9\nHERE')
rep('DONE_MARK = {"p0": "== H3 P0 GPU DONE ==", "main": "== H3 MAIN GPU DONE =="}[ARGS.stage]\nFAIL_MARK = "== H3 FAIL =="',
    'DONE_MARK = "== H9 TRAIN DONE =="  # H9\nFAIL_MARK = "== H9 FAIL =="  # H9\nassert ARGS.stage == "main" and ARGS.struct == "L18A", "H9는 main L18A만"  # H9')

# 2. 설정 (NTL_CFG 앞에)
rep('CFG.update(STAGE_CFG)\n',
    'CFG.update(STAGE_CFG)\n'
    '# H9: 설계 1장. 2 epoch(cosine 한 번), 곡선 16점(epoch마다 8점), bf16(양자화 없음), 메모리 상한 없음, 본 학습 예산 점검은 H9 시간 예상 줄이 함\n'
    'CFG.update(stage1_epochs=2, lora_stage1_eval_points=16, quant_4bit=False, gpu_mem_cap_gib=None, main_budget_h=1e9, lora_file_tag="v15h9",\n'
    '           h3_expect=dict(CFG["h3_expect"], n_linear4bit=0))  # H9\n')

# 3. bf16 몸통
rep('''    else:
        kw.update(dtype=torch.float32)''',
    '''    elif device.type == "cuda":  # H9: bf16 몸통, 양자화 없음
        kw.update(dtype=torch.bfloat16, device_map={"": 0})
    else:
        kw.update(dtype=torch.float32)''')

# 4. 안정 정렬 (VM 사이 이어 하기에서 배치 순서가 같게)
rep('        order = order[np.argsort(lengths)]\n', '        order = order[np.argsort(lengths, kind="stable")]  # H9\n')
rep('        chunk = chunk[np.argsort(lengths[chunk])]\n', '        chunk = chunk[np.argsort(lengths[chunk], kind="stable")]  # H9\n')

# 5. train_stage: 배치 해시를 체크포인트에, VM 시간 멈춤, 멈춤 규칙, 시간 예상
rep('    resume_epoch, resume_bi, step0 = 0, 0, 0\n',
    '    resume_epoch, resume_bi, step0 = 0, 0, 0\n    h9_resume_hash = None  # H9\n')
rep('        resume_epoch, resume_bi = ck["epoch"], ck["bi"]\n',
    '        resume_epoch, resume_bi = ck["epoch"], ck["bi"]\n        h9_resume_hash = ck.get("h9_batch_hash")  # H9\n')
rep('"batch_size": CFG["batch_size"], "grad_accum": accum, "rng_cpu": torch.get_rng_state(),',
    '"batch_size": CFG["batch_size"], "grad_accum": accum, "rng_cpu": torch.get_rng_state(), "h9_batch_hash": batch_order_hash(batches),  # H9\n                    ')
rep('        batches = make_batches(lengths, CFG["batch_size"], True, seed=batch_seed + epoch)\n',
    '''        batches = make_batches(lengths, CFG["batch_size"], True, seed=batch_seed + epoch)
        if name == "stage1":  # H9: epoch마다 배치 순서 해시, 이어 하기면 체크포인트의 해시와 같아야 함
            _h9h = batch_order_hash(batches)
            print(f"[{name}] H9 epoch {epoch + 1} 배치 순서 해시 {_h9h}" + (f" (체크포인트 {h9_resume_hash})" if epoch == resume_epoch and h9_resume_hash else ""), flush=True)
            assert not (epoch == resume_epoch and h9_resume_hash and _h9h != h9_resume_hash), "H9: 이어 하기 배치 순서가 체크포인트와 다릅니다."
''')
rep('            if (time.time() - start > budget_h * 3600 or smoke_cut) and (not use_ckpt or bi % accum == 0):',
    '            if (time.time() - start > budget_h * 3600 or smoke_cut or h9_vm_stop(name)) and (not use_ckpt or bi % accum == 0):  # H9')
rep('                print(f"[{name}] 시간 예산 도달, {step}/{n_steps} 스텝에서 중단")\n',
    '                print(f"[{name}] 시간 예산 도달, {step}/{n_steps} 스텝에서 중단")\n                H9["stop"] = True  # H9: VM 시간(또는 CPU 점검의 끊기) -> 이어 하기\n')
rep('''                      + (f" | GPU 최대 {torch.cuda.max_memory_allocated() / 2**30:.2f}GiB" if device.type == "cuda" else ""), flush=True)
''', '''                      + (f" | GPU 최대 {torch.cuda.max_memory_allocated() / 2**30:.2f}GiB" if device.type == "cuda" else ""), flush=True)
                if name == "stage1":  # H9
                    h9_speed(step, step0, n_steps, time.time() - start - t_prev - eval_sec)
''')
rep('''            if step in eval_steps:
                te = time.time()
                eval_fn(step, n_steps)
                eval_sec += time.time() - te
                model.train()
''', '''            if step in eval_steps:
                te = time.time()
                _h9r = eval_fn(step, n_steps)  # H9: H9_STOP_AFTER_EP1이면 epoch 1 끝에서 "STOP"
                eval_sec += time.time() - te
                model.train()
                if _h9r == "STOP":  # H9
                    print(f"[{name}] H9_STOP_AFTER_EP1: {step}/{n_steps} 스텝에서 끝 -> epoch 1 끝 가중치로 Stage 2", flush=True)
                    record(False)
                    model.eval()
                    return "STOP"
''')

# 6. 메모리 상한 없음, 탐침
rep('''    torch.cuda.set_per_process_memory_fraction(CFG["gpu_mem_cap_gib"] * 2**30 / total, 0)
    free0, _ = torch.cuda.mem_get_info()
    print(f"T7 GPU {torch.cuda.get_device_name(0)} 전체 {total / 2**30:.2f}GiB, 빈 {free0 / 2**30:.2f}GiB, 메모리 상한 {CFG['gpu_mem_cap_gib']}GiB 설정 "
          f"(fraction {CFG['gpu_mem_cap_gib'] * 2**30 / total:.4f})", flush=True)''',
    '''    free0, _ = torch.cuda.mem_get_info()  # H9: 메모리 상한 없음(설계 1장), 탐침 상한 = 전체 x 0.85
    print(f"T7 GPU {torch.cuda.get_device_name(0)} 전체 {total / 2**30:.2f}GiB, 빈 {free0 / 2**30:.2f}GiB, H9 메모리 상한 없음 | 탐침 상한 {PROBE_MAX_GIB}GiB", flush=True)''')
rep('PROBE_CANDIDATES = [("P1", 2, 4, True), ("P2", 4, 2, True), ("P3", 8, 1, True), ("P4", 1, 8, True)]',
    'PROBE_CANDIDATES = [("P1", 2, 4, True), ("P2", 4, 2, True), ("P3", 8, 1, True), ("P4", 1, 8, True), ("P5", 8, 1, False), ("P6", 4, 2, False)]  # H9')
rep('PROBE_TIE_ORDER = ["P2", "P3", "P1", "P4"]', 'PROBE_TIE_ORDER = ["P5", "P3", "P6", "P2", "P1", "P4"]  # H9')
rep('PROBE_MAX_GIB, PROBE_TIE = 10.0, 0.05',
    'PROBE_MAX_GIB, PROBE_TIE = (round(0.85 * torch.cuda.get_device_properties(0).total_memory / 2**30, 2) if torch.cuda.is_available() else 10.0), 0.05  # H9')
rep('main=8 * 540 + 5 * (540 + 540 + 3))', 'main=16 * 540 + 5 * (540 + 540 + 3) + 2699)  # H9: 곡선 16점 + T9')
rep('''    print(f"탐침 결과를 씁니다({path}): {d['chosen']} 마이크로 배치 {d['batch_size']} x 누적 {d['grad_accum']}, "
          f"checkpointing {d['lora_grad_ckpt']}")
''', '''    print(f"탐침 결과를 씁니다({path}): {d['chosen']} 마이크로 배치 {d['batch_size']} x 누적 {d['grad_accum']}, "
          f"checkpointing {d['lora_grad_ckpt']}")
    _h9_force = os.environ.get("H9_FORCE_CKPT") == "1" and not torch.cuda.is_available()  # CPU 점검 전용
    if not d["lora_grad_ckpt"] and ((torch.cuda.is_available() and d.get("peak_gib", 0) > PROBE_MAX_GIB) or _h9_force):
        set_grad_ckpt(model, True)  # H9: GPU가 작아졌으면 checkpointing만 켬(같은 배치·누적, 계산 같음)
        print(f"H9 GPU 바뀜: 탐침 GPU {d.get('gpu')}의 고른 설정 최대 {d.get('peak_gib')}GiB > 이 GPU 상한 {PROBE_MAX_GIB}GiB -> checkpointing 켬"
              f" (마이크로 배치 {d['batch_size']} x 누적 {d['grad_accum']} 그대로)", flush=True)
''')

rep('no_scaler=not scaler.is_enabled(), grad_ckpt=gc_on, grad_norm_pos=',
    'no_scaler=not scaler.is_enabled(), grad_ckpt=gc_on == CFG["lora_grad_ckpt"], grad_norm_pos=')  # H9: 탐침이 고른 대로(P5·P6은 끔)
rep('중 P2 → P3 → P1 → P4 순서상 처음)"', '중 {" → ".join(PROBE_TIE_ORDER)} 순서상 처음)"')  # H9

# 7. run_stage1: 멈춤 규칙, T4 스텝 식, 고른 것 기록
rep('''            torch.cuda.reset_peak_memory_stats()

    done = train_stage(''', '''            torch.cuda.reset_peak_memory_stats()
        return h9_rule(model, step, n_steps, loss, ba)  # H9: R1·R2

    done = train_stage(''')
rep('    if not done:\n        print(f"STAGE1 미완료',
    '    if done == "STOP":  # H9: H9_STOP_AFTER_EP1 -> epoch 1 끝 가중치\n        return h9_finish_ep1(model, len(texts))\n    if not done:\n        print(f"STAGE1 미완료')
rep('t4["steps_near_ceil_n_8"] = abs(exp - math.ceil(len(texts) / 8)) <= 1',
    't4["steps_near_ceil_n_8"] = abs(exp - CFG["stage1_epochs"] * math.ceil(len(texts) / 8)) <= 1  # H9: 2 epoch')
rep('    torch.save({"state": trainable_state(model), "cfg": CFG, "labels": LABELS}, WORK_DIR / STAGE1_FILE)\n',
    '    torch.save({"state": trainable_state(model), "cfg": CFG, "labels": LABELS}, WORK_DIR / STAGE1_FILE)\n'
    '    h9_write_choice("ep2", "끝까지 학습(R1·R2는 결정 요청 줄만, 학습 계속)", st["step"])  # H9\n')

# 8. 산출 이름
rep('MAIN_OOF = OUT_DIR / "oof.npz"  # H3: 설계 6.1-3 (이름 고정)', 'MAIN_OOF = OUT_DIR / "ntl_lora_v15h9_oof.npz"  # H9')
rep('GPU_JSON = OUT_DIR / {"p0": "h3_gpu_p0.json", "main": "h3_gpu_main.json"}[ARGS.stage]', 'GPU_JSON = OUT_DIR / "h9_gpu.json"  # H9')

# 9. H9 함수 (셀 19 앞에)
H9_FUNCS = r'''
# ==== H9: 멈춤 규칙·VM 시간·시간 예상·T9 (design.md 2·3·4장) ====
H9 = dict(stop=False, speed_done=False)
H9_EP1_FILE = f"ntl_lora_{TAG}_stage1_ep1.pt"
H9_CHOICE_FILE = "h9_stage1_choice.json"
H9_H3M_MID_BA, H9_H3M_MID_LOSS = 0.47407, 1.3625  # H3m 곡선 50% 점(보간, design.md 3장)
H9_R1_BA, H9_BUDGET_H = round(H9_H3M_MID_BA - 0.02, 5), 20.0
H9_STOP_MARGIN_MIN = float(os.environ.get("H9_STOP_MARGIN_MIN", "5"))
H9_VM_START = float(os.environ.get("H9_VM_START", "nan"))


def h9_left_min():
    return (float(os.environ.get("NTL_STOP_AT", "inf")) - time.time()) / 60


def h9_vm_stop(name):
    """Stage 1만: NTL_STOP_AT까지 H9_STOP_MARGIN_MIN분이 안 남았으면 True(갱신 경계에서 체크포인트 저장 후 멈춤)."""
    return name == "stage1" and h9_left_min() < H9_STOP_MARGIN_MIN


def h9_points(n_steps):
    """(epoch 1 끝 스텝, epoch 2 중간 스텝) = 곡선 점 8·12 (16점일 때)."""
    P, E = CFG["lora_stage1_eval_points"], CFG["stage1_epochs"]
    per = P // E
    return math.ceil(n_steps * per / P), math.ceil(n_steps * (per + per // 2) / P)


def h9_write_choice(use, why, step=None, loss=None, ba=None):
    d = dict(use=use, why=why, step=step, val_loss=loss, val_ba=ba, time=time.strftime("%F %T"))
    tmp = WORK_DIR / (H9_CHOICE_FILE + ".tmp")
    tmp.write_text(json.dumps(d, ensure_ascii=False))
    os.replace(tmp, WORK_DIR / H9_CHOICE_FILE)
    RUN_STATS["h9_choice"] = d
    print(f"H9 Stage 2가 쓸 Stage 1 가중치: {use} ({why}) | {H9_CHOICE_FILE}", flush=True)


def h9_rule(model, step, n_steps, loss, ba):
    """곡선 점마다 부름. epoch 1 끝: 가중치 저장 + R1. epoch 2 중간: R2. R1·R2는 결정 요청 줄만(학습 계속, S1 msg_af1aa8526980).
    "STOP"은 H9_STOP_AFTER_EP1=1일 때만(epoch 1 끝 가중치로 Stage 2)."""
    p_ep1, p_mid = h9_points(n_steps)
    if step == p_ep1:
        tmp = WORK_DIR / (H9_EP1_FILE + ".tmp")
        torch.save({"state": trainable_state(model), "cfg": CFG, "labels": LABELS, "step": step, "n_steps": n_steps, "val_loss": loss, "val_ba": ba}, tmp)
        os.replace(tmp, WORK_DIR / H9_EP1_FILE)
        (WORK_DIR / "h9_ep1_val.json").write_text(json.dumps(dict(step=step, n_steps=n_steps, val_loss=loss, val_ba=ba)))
        r1 = ba < H9_R1_BA
        env = os.environ.get("H9_STOP_AFTER_EP1") == "1"
        print(f"H9 epoch 1 끝 | 스텝 {step}/{n_steps} | fold 0 검증 손실 {loss:.4f} (H3m 50% 점 {H9_H3M_MID_LOSS}) | BA {ba:.4f} (H3m 50% 점 {H9_H3M_MID_BA}, "
              f"R1 문턱 {H9_R1_BA}; H3m 끝 0.5630) | R1 {'걸림' if r1 else '안 걸림'} | H9_STOP_AFTER_EP1 {env} | 저장 {H9_EP1_FILE} md5 {md5_file(WORK_DIR / H9_EP1_FILE)} | {elapsed()}", flush=True)
        RUN_STATS["h9_ep1"] = dict(step=step, val_loss=loss, val_ba=ba, r1=r1, env=env)
        if r1:
            print(f"== H9 DECISION R1 == epoch 1 끝 BA {ba:.4f} < {H9_R1_BA} (H3m 50% 점 {H9_H3M_MID_BA} − 0.02). 학습은 계속(기본값: epoch 2 계속) | {elapsed()}", flush=True)
        if env:
            h9_write_choice("ep1", "H9_STOP_AFTER_EP1=1", step, loss, ba)
            return "STOP"
    elif step == p_mid:
        e1 = json.loads((WORK_DIR / "h9_ep1_val.json").read_text())
        r2 = loss > e1["val_loss"]
        print(f"H9 epoch 2 중간 | 스텝 {step}/{n_steps} | fold 0 검증 손실 {loss:.4f} (epoch 1 끝 {e1['val_loss']:.4f}) | BA {ba:.4f} (epoch 1 끝 {e1['val_ba']:.4f}) | "
              f"R2 {'걸림' if r2 else '안 걸림'} | {elapsed()}", flush=True)
        RUN_STATS["h9_mid"] = dict(step=step, val_loss=loss, val_ba=ba, r2=r2)
        if r2:
            print(f"== H9 DECISION R2 == epoch 2 중간 검증 손실 {loss:.4f} > epoch 1 끝 {e1['val_loss']:.4f}. 학습은 계속(기본값: 계속) | {elapsed()}", flush=True)
    return None


def h9_finish_ep1(model, n_rows):
    """H9_STOP_AFTER_EP1: epoch 1 끝 가중치를 Stage 1 가중치 파일로(Stage 2가 씀)."""
    load_lora(model, WORK_DIR / H9_EP1_FILE)
    shutil.copy(WORK_DIR / H9_EP1_FILE, WORK_DIR / STAGE1_FILE)
    st = RUN_STATS["stage1"]
    CHECKS.setdefault("T4", {})["stage1"] = dict(stopped_rule=True, step=st["step"], n_steps=st["n_steps"], skipped=st["skipped"],
                                                 ok=st["skipped"] < CFG["stage1_skip_max"] * st["n_micro"])
    print(f"T4 Stage 1 (H9_STOP_AFTER_EP1): {st['step']}/{st['n_steps']} 스텝에서 멈춤, 건너뜀 {st['skipped']} | Stage 1 가중치 = epoch 1 끝 "
          f"({STAGE1_FILE} md5 {md5_file(WORK_DIR / STAGE1_FILE)})", flush=True)
    return True


def h9_resume_choice():
    """이어 하기: 고른 것이 ep1인데 Stage 1 가중치 파일이 아직 없으면 epoch 1 끝 가중치를 복사. H9_STOP_AFTER_EP1=1이고 epoch 1을 이미 지났으면 지금 ep1로 정함."""
    cf, e1, s1 = WORK_DIR / H9_CHOICE_FILE, WORK_DIR / H9_EP1_FILE, WORK_DIR / STAGE1_FILE
    if s1.exists():
        return
    if not cf.exists() and os.environ.get("H9_STOP_AFTER_EP1") == "1" and e1.exists():
        v = json.loads((WORK_DIR / "h9_ep1_val.json").read_text())
        h9_write_choice("ep1", "H9_STOP_AFTER_EP1=1 (epoch 1을 지난 뒤 정함)", v["step"], v["val_loss"], v["val_ba"])
    if cf.exists() and json.loads(cf.read_text())["use"] == "ep1":
        assert e1.exists(), f"H9: {H9_CHOICE_FILE}는 ep1인데 {H9_EP1_FILE}가 없습니다."
        shutil.copy(e1, s1)
        print(f"H9 이어 하기: Stage 1 가중치 = epoch 1 끝 ({json.loads(cf.read_text())['why']})", flush=True)


def h9_stage2_steps():
    return CFG["stage2_epochs"] * math.ceil(math.ceil(STAGE2_ROWS_EST / CFG["batch_size"]) / CFG["grad_accum"])


def h9_speed(step, step0, n_steps, sec):
    """각 실행의 첫 Stage 1 로그 줄(200스텝 넘게 돈 뒤)에서 한 번: GPU 합 예상과 20시간 비교."""
    if H9["speed_done"] or step - step0 < min(200, max(1, n_steps // 8)):  # 실제 200스텝(CPU 점검은 작게)
        return
    H9["speed_done"] = True
    sps = sec / max(1, step - step0)
    rem1 = (n_steps - step) * sps / 3600
    s2 = len(CFG["lora_fold_subset"]) * (h9_stage2_steps() * sps / 3600 + 0.05)
    need = rem1 + s2 + 0.25  # 곡선·T9 예측 여유
    left = h9_left_min() / 60
    more = max(0, math.ceil((need - left) / 3.3)) if math.isfinite(left) else 0
    prev = float(os.environ.get("H9_GPU_USED_H", "0"))
    used = (time.time() - H9_VM_START) / 3600 if math.isfinite(H9_VM_START) else 0.0
    total = prev + used + need + 0.3 * more
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    line = (f"H9 시간 예상 | {gpu} | Stage 1 {sps:.3f}초/스텝 (이 실행 {step0}->{step}) | 남은 Stage 1 {n_steps - step:,}스텝 {rem1:.2f}h + Stage 2 {s2:.2f}h "
            f"+ 곡선·T9 0.25h = {need:.2f}h | 이 VM 남은 {left:.2f}h | 새 VM {more}개(VM마다 준비 0.3h) | 앞 VM 합 {prev:.2f}h + 이 VM {used:.2f}h | "
            f"GPU 합 예상 {total:.2f}h (예산 {H9_BUDGET_H}h {'안' if total <= H9_BUDGET_H else '넘음'})")
    print(line, flush=True)
    RUN_STATS.setdefault("h9_speed", []).append(dict(gpu=gpu, s_per_step=sps, step=step, total_h=total, line=line))
    if total > H9_BUDGET_H:
        print(f"== H9 BUDGET WARN == GPU 합 예상 {total:.2f}h > {H9_BUDGET_H}h (기본값: epoch 1 체크포인트로 Stage 2, H9_STOP_AFTER_EP1=1) | {elapsed()}", flush=True)


def h9_fold_gate(k, seed):
    """fold k 시작 전: 남은 분 < 필요 분이면 "== H9 STOP ==" 종료 코드 3 (다음 VM에서 이어 함)."""
    wf, pf = WORK_DIR / fold_file(k, seed), WORK_DIR / piece_file(k, seed)
    if wf.exists() and pf.exists():
        return
    sps = RUN_STATS.get("stage1", {}).get("s_per_step") if RUN_STATS.get("stage1", {}).get("resumed_from") is not None else None
    base = float(os.environ.get("H9_FOLD_MIN", "30"))
    need = 6.0 if wf.exists() else (round(h9_stage2_steps() * sps / 60 * 1.3 + 5, 1) if sps and torch.cuda.is_available() and not RUN_STATS.get("h9_stage1_loaded") else base)
    left = h9_left_min()
    cpu_stop = os.environ.get("H9_CPU_STOP_FOLD") if not torch.cuda.is_available() else None
    if left < need or (cpu_stop is not None and k >= int(cpu_stop)):
        print(f"== H9 STOP == seed {seed} fold {k} 시작 전: NTL_STOP_AT까지 {left:.0f}분 < 필요 {need}분. 끝난 fold "
              f"{[j for j in range(CFG['n_folds']) if (WORK_DIR / piece_file(j, seed)).exists()]}. 다음 VM에서 이어 합니다. | {elapsed()}", flush=True)
        save_gpu_json()
        sys.exit(3)
    print(f"H9 seed {seed} fold {k} 시작: 남은 {left:.0f}분 >= 필요 {need}분 | {elapsed()}", flush=True)


def h9_fp16_check(model, tok, device, seed):
    """T9 (기록만): 몸통의 고정 가중치만 fp16으로 바꾸고(LoRA·머리 fp32 그대로) fp16 autocast로 fold k 행을 다시 예측해 bf16 OOF와 비교."""
    if device.type != "cuda" and os.environ.get("H9_CPU_FP16") != "1":
        print("T9 fp16 일치: CPU라 하지 않음", flush=True)
        return
    t = time.time()
    n = 0
    for _, p in model.trunk.named_parameters():
        if not p.requires_grad:
            p.data = p.data.to(torch.float16)
            n += 1
    model.amp_dtype = torch.float16 if device.type == "cuda" else None
    oof16 = np.full((len(train), K), np.nan, dtype=np.float32)
    per = {}
    for k in CFG["lora_fold_subset"]:
        _, b = cv_folds[k]
        nb = len(b) if device.type == "cuda" else int(os.environ.get("H9_CPU_FP16_ROWS", len(b)))  # CPU 점검 전용: fp16 CPU가 느려 앞 행만
        b = b[:nb]
        load_lora(model, WORK_DIR / fold_file(k, seed))
        lg = predict_logits(model, tok, device, train.text.values[b], tag=f"fp16_fold{k}")
        ref = np.load(WORK_DIR / piece_file(k, seed))["oof"][:nb]
        oof16[b] = lg
        per[k] = dict(agree=float((lg.argmax(1) == ref.argmax(1)).mean()), max_abs=float(np.abs(lg - ref).max()),
                      ba_bf16=balanced_accuracy_score(y[b], ref.argmax(1)), ba_fp16=balanced_accuracy_score(y[b], lg.argmax(1)),
                      nonfinite=int(BAD_LOGITS.get(f"fp16_fold{k}", 0)))
        print(f"T9 fold {k}: 1순위 일치 {per[k]['agree']:.4f} | 로짓 최대 차 {per[k]['max_abs']:.4f} | BA bf16 {per[k]['ba_bf16']:.4f} / fp16 {per[k]['ba_fp16']:.4f} | "
              f"NaN/inf 행 {per[k]['nonfinite']}", flush=True)
    m = ~np.isnan(oof16).any(1)
    ref_all = np.load(MAIN_OOF)["oof"]
    agree = float((oof16[m].argmax(1) == ref_all[m].argmax(1)).mean())
    np.savez(OUT_DIR / "h9_fp16_check.npz", oof16=oof16, ids=train.id.astype(str).values.astype("U"), y=y, fold=FOLD_OF, agree=agree)
    CHECKS["T9"] = dict(agree=agree, per_fold=per, n_fp16_params=n, ok=True, note="기록만 (98% 미만이면 보고)")
    print(f"T9 fp16 일치 (Kaggle T4 fp16 추론 대리, 기록만) | 몸통 고정 가중치 {n}개 fp16 | 전체 1순위 일치 {agree:.4f} ({int(m.sum())}행) | "
          f"BA bf16 {balanced_accuracy_score(y[m], ref_all[m].argmax(1)):.4f} / fp16 {balanced_accuracy_score(y[m], oof16[m].argmax(1)):.4f} | "
          f"{'98% 이상' if agree >= 0.98 else '98% 미만 - 보고'} | {(time.time() - t) / 60:.1f}분", flush=True)

'''
rep('\n# ==== 셀 19 ====\n', H9_FUNCS + '\n# ==== 셀 19 ====\n')

# 10. 본 블록: 설정 확인, 이어 하기 선택, Stage 1 멈춤 = 이어 하기, Stage 2 fold 시작 조건, T9
rep('stage1_saved = stage1_source()\n',
    '''_h9_cfg = dict(stage1_epochs=CFG["stage1_epochs"], points=CFG["lora_stage1_eval_points"], quant=CFG["quant_4bit"], cap=CFG["gpu_mem_cap_gib"],
               lr1=CFG["stage1_lr"], lr2=CFG["stage2_lr"], head=CFG["head_lr_mult"], seeds=CFG["lora_stage2_seeds"], folds=CFG["lora_fold_subset"],
               pool=CFG["lora_pool_mode"], tag=TAG, keep=CFG["keep_layers"], echo=CFG["echo_input"], frac=CFG["stage1_frac"], test=CFG["lora_test"],
               ep2=CFG["stage2_epochs"])
_h9_want = dict(stage1_epochs=2, points=16, quant=False, cap=None, lr1=2e-4, lr2=5e-5, head=5, seeds=[42], folds=[0, 1, 2, 3, 4], pool="full", tag="v15h9",
                keep=18, echo=True, frac=1.0, test="folds", ep2=2)
print(f"H9 설정 {_h9_cfg} -> {_h9_cfg == _h9_want} | VM_START {os.environ.get('H9_VM_START')} | NTL_STOP_AT {os.environ.get('NTL_STOP_AT')} | "
      f"앞 VM GPU 합 {os.environ.get('H9_GPU_USED_H', '0')}h | H9_STOP_AFTER_EP1 {os.environ.get('H9_STOP_AFTER_EP1', '0')}", flush=True)
assert _h9_cfg == _h9_want, "H9 설정이 설계 1장과 다릅니다."
CHECKS["H9cfg"] = dict(_h9_cfg, ok=True)
h9_resume_choice()  # H9
stage1_saved = stage1_source()
''')
rep('''if not lora_stage_ok:
    print(f"{FAIL_MARK} LoRA 학습을 마치지 못했습니다''',
    '''if not lora_stage_ok and H9["stop"]:  # H9: VM 시간 -> 체크포인트 저장됨, 다음 VM에서 이어 함
    print(f"== H9 STOP == Stage 1 체크포인트 저장 뒤 멈춤 ({RUN_STATS['stage1']['step']}/{RUN_STATS['stage1']['n_steps']}스텝). 다음 VM에서 이어 합니다. | {elapsed()}", flush=True)
    sys.exit(3)
if not lora_stage_ok:
    print(f"{FAIL_MARK} LoRA 학습을 마치지 못했습니다''')
rep('''    for k in CFG["lora_fold_subset"]:
        stage2_fold(model, tok, device, k, seed, stage1_state, want_test=CFG["lora_test"] == "folds")''',
    '''    for k in CFG["lora_fold_subset"]:
        h9_fold_gate(k, seed)  # H9
        stage2_fold(model, tok, device, k, seed, stage1_state, want_test=CFG["lora_test"] == "folds")''')
rep('\nRUN_STATS["total_min"] = round(', '\nh9_fp16_check(model, tok, device, seed)  # H9: T9\nRUN_STATS["total_min"] = round(')
rep('    print("저장된 Stage 1 가중치를 사용합니다:", stage1_saved)\n',
    '    print("저장된 Stage 1 가중치를 사용합니다:", stage1_saved)\n    RUN_STATS["h9_stage1_loaded"] = True  # H9\n')

ast.parse(s)
Path(dst).parent.mkdir(parents=True, exist_ok=True)
Path(dst).write_text(s, encoding="utf-8")
print(f"{dst} | md5 {hashlib.md5(s.encode()).hexdigest()} | 원본 md5 {SRC_MD5} | 'H9:' 줄 {s.count('H9:')}개")
