"""실험 v15-H8: H6c Colab 실행 사본(train_h6c_run.py, make_h6c_run.py가 pc_h6/train_h6.py에서 만든 것) -> H8 실행 사본 train_h8_run.py.
원본은 고치지 않고 문자열 치환으로 사본을 만듭니다. 치환은 모두 정해진 횟수만큼 정확히 맞아야 합니다. 바꾼 줄에는 "H8:" 주석.

바꾸는 것 (design.md 3.2절 표). 학습 식·구조·풀링·echo·예측·VM 멈춤은 그대로입니다.
- MODE는 main만. 산출 out/v15/H8/, 작업 폴더 run_main/, 파일 tag v15h8, h8_gpu_main.json, 표시 줄 "== H8 ... ==".
- 백본 bf16 그대로(양자화 없음), T2 Linear4bit 기대 0, LoRA 붙인 층의 백본 가중치 dtype bf16 확인. sm < 8이면 시작 안 함.
- GPU 메모리 상한 없음. 탐침 한도 = GPU 전체 x 0.90, 후보 P5~P7(checkpointing 끔) 추가.
- 본 학습 시간 점검 18.5시간, r 1.10. 넘으면 stage1_frac 0.7 자동(== H8 BUDGET FRAC 0.7 ==), 그래도 넘으면 == H8 BUDGET STOP == (종료 코드 5).
- 곡선 멈춤: 점 2(25%)·4(50%) Stage-1만 fold 0 BA < H3m − 0.03이면 == H8 CURVE STOP == (종료 코드 6).
- T3: Stage 1 행 md5가 H3m(58d29eed…)과 같은지.
- 끝에 fp16 추론 점검(fold 0, 기록만, design.md 6장).
- H6c 사본의 T6 치환 실수 고침: grad_ckpt·grad_norm_pos·attn_pos가 주석 안에 들어가 점검에서 빠져 있던 것을 되살림(H8은 checkpointing 끈 후보도 있어 grad_ckpt는 "고른 설정과 같음"으로).

사용: make_h8_run.py [<train_h6c_run.py> <실행 사본 .py>]   (기본: ../H6c_colab/train_h6c_run.py -> train_h8_run.py)
"""
import ast
import hashlib
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
src = sys.argv[1] if len(sys.argv) > 1 else str(HERE.parent / "H6c_colab/train_h6c_run.py")
dst = sys.argv[2] if len(sys.argv) > 2 else str(HERE / "train_h8_run.py")
s = open(src, encoding="utf-8").read()
SRC_MD5 = hashlib.md5(s.encode()).hexdigest()
assert SRC_MD5 == "faf7c2fcccf6a8b21b4e0f50eaf618f6", f"train_h6c_run.py가 H6c 판(커밋 7f0157e)과 다릅니다: {SRC_MD5}"

# design.md 5장 (실행 전 고정): H3m 곡선(out/v15/H3/h3_gpu_main.log) 25% 0.4537, 50% 0.4741, 여유 0.03
CURVE_STOP = {"2": 0.4537, "4": 0.4741, "margin": 0.03}
H3M_ROWS_MD5 = "58d29eeda2a767fca6fe003c90a3df50"  # H3m 로그 T3 줄의 행 md5 (230,950행)


def rep(old, new, count=1):
    global s
    assert s.count(old) == count, (s.count(old), old[:90])
    s = s.replace(old, new)


# 0. 머리말
s = ("# H8: 실험 v15-H8 Colab 실행 사본(Qwen3-14B-Base 앞 18층 bf16, 풀 전체). analysis_v15/H8_14b_bf16/make_h8_run.py가 "
     "H6c 실행 사본(md5 " + SRC_MD5 + ")에서 만듦. 직접 고치지 마세요.\n" + s)

# 1. MODE와 표시 줄
rep('DONE_MARK = {"p0": "== H6c P0 GPU DONE ==", "main": "== H6c MAIN GPU DONE =="}[ARGS.stage]  # H6c\nFAIL_MARK = "== H6c FAIL =="  # H6c',
    'assert ARGS.stage == "main", "H8은 --stage main만 씁니다(P0 없음, design.md 0장)."  # H8\n'
    'DONE_MARK = "== H8 MAIN GPU DONE =="  # H8\nFAIL_MARK = "== H8 FAIL =="  # H8')
rep('== H6c VM STOP ==', '== H8 VM STOP ==', count=2)
rep('print(f"== H6c 시작 (Colab 실행 사본, NTL_STOP_AT', 'print(f"== H8 시작 (Colab 실행 사본, 백본 bf16, NTL_STOP_AT')

# 2. 경로
rep('os.environ.setdefault("NTL_WORK", str(ROOT / ("out/v15/H6c/run_p0" if ARGS.stage == "p0" else "out/v15/H6c/run_main")))  # H6c',
    'os.environ.setdefault("NTL_WORK", str(ROOT / "out/v15/H8/run_main"))  # H8')
rep('os.environ.setdefault("NTL_OUT", str(ROOT / "out/v15/H6c"))  # H6c: h6_p0_*.npz, h6_gpu_*.json, oof.npz',
    'os.environ.setdefault("NTL_OUT", str(ROOT / "out/v15/H8"))  # H8: h8_gpu_main.json, oof.npz, h8_fp16_check.npz')
rep('GPU_JSON = OUT_DIR / {"p0": "h6_gpu_p0.json", "main": "h6_gpu_main.json"}[ARGS.stage]',
    'GPU_JSON = OUT_DIR / "h8_gpu_main.json"  # H8')

# 3. CFG
rep('    lora_file_tag="v15h6",       # H6: 모든 LoRA 파일 이름 ntl_lora_{tag}_*',
    '    lora_file_tag="v15h8",       # H8: 모든 LoRA 파일 이름 ntl_lora_{tag}_*')
rep('    main_budget_h=28.0,          # H6c: 본 학습 승인 30시간 - VM 준비 몫 2시간 (design.md 6.2절)',
    '    main_budget_h=18.5,          # H8: GPU 합 20시간 - VM 준비 몫 1.5시간 (design.md 4장)')
rep('    h3_speed_ratio=1.166,        # H6c: r 1.166 고정 (design.md 6.2절).',
    '    h3_speed_ratio=1.10,         # H8: r 1.10 (H3m 1.0946, H6 PC 1.088에서 큰 쪽 올림, design.md 4장).')
rep('    gpu_mem_cap_gib=10.5,        # set_per_process_memory_fraction 상한',
    '    gpu_mem_cap_gib=None,        # H8: 상한 없음 (design.md 3.2절). 원래: set_per_process_memory_fraction 상한')
rep('    quant_4bit=True,             # nf4 (GPU에서만. CPU 점검은 양자화 없이 nn.Linear fp32)',
    '    quant_4bit=False,            # H8: bf16 가중치 그대로 (CPU 점검은 nn.Linear fp32)')
rep("    h6c_resume_check={'step': 2374, 'n': 50, 'lo': 1.738, 'hi': 2.334, 'pc_loss': [2.154, 2.044, 2.184, 1.888, 2.033, 2.012, 1.923]},",
    "    h6c_resume_check=None,       # H8: 처음부터 학습 (PC 체크포인트 안 씀)\n"
    "    h8_frac_fallback=0.7,        # H8: 예상이 main_budget_h를 넘으면 stage1_frac을 이 값으로 (design.md 4장, S1 기본값)\n"
    f"    h8_curve_stop={CURVE_STOP!r},  # H8: 곡선 점 j의 H3m BA, 그보다 margin 넘게 낮으면 멈춤 (design.md 5장)\n"
    f"    h8_rows_md5={H3M_ROWS_MD5!r},  # H8: T3 Stage 1 행 md5 = H3m\n"
    "    h8_probe_mem_frac=0.90,      # H8: 탐침 한도 = GPU 전체 메모리 x 이 값\n"
    "    h8_fp16_check=True,          # H8: 끝에 fold 0 fp16 추론 점검 (design.md 6장)\n"
    "   #")
rep('h3_expect=dict(model_type="qwen3", hidden_size=5120, num_hidden_layers=40, keep=18, n_linear4bit=126, n_lora=72,',
    'h3_expect=dict(model_type="qwen3", hidden_size=5120, num_hidden_layers=40, keep=18, n_linear4bit=0, n_lora=72,  # H8: 양자화 없음')
rep('CFG.update(json.loads(os.environ.get("NTL_CFG", "{}")))  # 로컬 점검용 덮어쓰기\n',
    'CFG.update(json.loads(os.environ.get("NTL_CFG", "{}")))  # 로컬 점검용 덮어쓰기\n'
    'H8 = dict(frac_auto=None, budget_stop=False)  # H8: 예산 자동 frac·멈춤 기록\n')

# 4. 백본 bf16
rep('''                  dtype=H6C_AMP, device_map={"": 0})  # H6c
    else:
        kw.update(dtype=torch.float32)''',
    '''                  dtype=H6C_AMP, device_map={"": 0})  # H6c
    elif device.type == "cuda":  # H8: 양자화 없이 bf16 가중치 그대로 GPU에 (design.md 3.2절)
        assert H6C_AMP == torch.bfloat16, f"H8은 bf16 GPU(sm >= 8, A100·L4)만 씁니다: {torch.cuda.get_device_name(0)}"
        kw.update(dtype=torch.bfloat16, device_map={"": 0})
    else:
        kw.update(dtype=torch.float32)''')
rep('f"GradScaler {amp == torch.float16}, nf4 compute {amp}", flush=True)',
    'f"GradScaler {amp == torch.float16}, 백본 가중치 {amp} (H8: 양자화 없음)", flush=True)')
rep('''    check_backbone_config(info)
''', '''    check_backbone_config(info)
    if device.type == "cuda":  # H8: LoRA 붙인 층의 백본 가중치가 bf16 그대로인지
        _wd = sorted({str(m.base.weight.dtype) for m in trunk.modules() if isinstance(m, LoRALinear)})
        print(f"H8 백본 가중치 dtype (LoRA 붙인 층 {n_lora}개) {_wd} | 임베딩 {info['emb_dtype']}", flush=True)
        CHECKS["T2"]["h8_w_dtype"] = _wd
        assert _wd == ["torch.bfloat16"], f"H8: 백본 가중치가 bf16이 아님 {_wd}"
''')
rep('(nf4 몸통 + 임베딩', '(bf16 몸통(H8) + 임베딩')

# 5. T6 (H6c 치환 실수 고침)
rep('''                          scaler_ok=scaler.is_enabled() == (device.type == "cuda" and model.amp_dtype == torch.float16),  # H6c: fp16이면 켬 grad_ckpt=gc_on, grad_norm_pos=first_gn > 0, attn_pos=gn_attn > 0,''',
    '''                          scaler_ok=scaler.is_enabled() == (device.type == "cuda" and model.amp_dtype == torch.float16),  # H6c: fp16이면 켬
                          grad_ckpt=gc_on == CFG["lora_grad_ckpt"], grad_norm_pos=first_gn > 0, attn_pos=gn_attn > 0,  # H8: H6c 치환에서 주석에 묻힌 점검을 되살림''')

# 6. 메모리 상한 없음, 탐침 한도 = 전체 x 0.90
rep('''    torch.cuda.set_per_process_memory_fraction(CFG["gpu_mem_cap_gib"] * 2**30 / total, 0)
    free0, _ = torch.cuda.mem_get_info()
    print(f"T7 GPU {torch.cuda.get_device_name(0)} 전체 {total / 2**30:.2f}GiB, 빈 {free0 / 2**30:.2f}GiB, 메모리 상한 {CFG['gpu_mem_cap_gib']}GiB 설정 "
          f"(fraction {CFG['gpu_mem_cap_gib'] * 2**30 / total:.4f})", flush=True)
    CHECKS["T7"] = dict(CHECKS.get("T7", {}), cap_set=True, cap_gib=CFG["gpu_mem_cap_gib"], total_gib=round(total / 2**30, 2), free_gib=round(free0 / 2**30, 2))''',
    '''    free0, _ = torch.cuda.mem_get_info()
    PROBE_MAX_GIB = round(total / 2**30 * CFG["h8_probe_mem_frac"], 2)  # H8: 상한 없음, 탐침 한도 = 전체 x 0.90
    print(f"T7 GPU {torch.cuda.get_device_name(0)} 전체 {total / 2**30:.2f}GiB, 빈 {free0 / 2**30:.2f}GiB, 메모리 상한 없음(H8), "
          f"탐침 한도 {PROBE_MAX_GIB}GiB (전체 x {CFG['h8_probe_mem_frac']})", flush=True)
    CHECKS["T7"] = dict(CHECKS.get("T7", {}), cap_set=False, no_cap=True, probe_max_gib=PROBE_MAX_GIB, total_gib=round(total / 2**30, 2), free_gib=round(free0 / 2**30, 2))''')
rep('''        t7 = dict(cap_set=CHECKS.get("T7", {}).get("cap_set", device.type != "cuda"), peak_le_10=pick["peak_gib"] <= PROBE_MAX_GIB)''',
    '''        t7 = dict(no_cap=True, peak_le_limit=pick["peak_gib"] <= PROBE_MAX_GIB)  # H8: 상한 없음, 한도 = 전체 x 0.90''')
rep("| T7 메모리 상한 설정 {t7['cap_set']}, 고른 후보 최대 메모리 {pick['peak_gib']:.2f}GiB \"",
    "| T7 메모리 상한 없음(H8), 고른 후보 최대 메모리 {pick['peak_gib']:.2f}GiB \"")

# 7. 탐침 후보 (checkpointing 끈 후보 추가)
rep('PROBE_CANDIDATES = [("P1", 2, 4, True), ("P2", 4, 2, True), ("P3", 8, 1, True), ("P4", 1, 8, True)]  # (이름, 마이크로 배치, 누적, checkpointing)\nPROBE_TIE_ORDER = ["P2", "P3", "P1", "P4"]',
    'PROBE_CANDIDATES = [("P1", 2, 4, True), ("P2", 4, 2, True), ("P3", 8, 1, True), ("P4", 1, 8, True),\n'
    '                    ("P5", 4, 2, False), ("P6", 8, 1, False), ("P7", 2, 4, False)]  # (이름, 마이크로 배치, 누적, checkpointing). H8: P5~P7 추가\n'
    'PROBE_TIE_ORDER = ["P2", "P3", "P1", "P4", "P5", "P6", "P7"]  # H8')

# 8. 예산: 넘으면 frac 0.7 자동, 그래도 넘으면 멈춤 (design.md 4장)
rep('''        r_ = CFG.get("h3_speed_ratio", 1.0)  # H3m 설계 10.1: 탐침 예상 합계 x 실측 비 r로 40시간 점검
        if e["total_h"] * r_ > CFG["main_budget_h"]:
            return None, (''',
    '''        r_ = CFG.get("h3_speed_ratio", 1.0)  # H3m 설계 10.1: 탐침 예상 합계 x 실측 비 r로 40시간 점검
        if e["total_h"] * r_ > CFG["main_budget_h"] and CFG["stage1_frac"] >= 1 and CFG.get("h8_frac_fallback"):  # H8: design.md 4장
            e_full = e
            CFG["stage1_frac"] = CFG["h8_frac_fallback"]
            e = time_estimate(pick, n_rows)
            H8["frac_auto"] = dict(full_total_h=round(e_full["total_h"], 3), full_x_r=round(e_full["total_h"] * r_, 3), frac=CFG["stage1_frac"],
                                   total_h=round(e["total_h"], 3), x_r=round(e["total_h"] * r_, 3), budget_h=CFG["main_budget_h"], fits=e["total_h"] * r_ <= CFG["main_budget_h"])
            print(f"== H8 BUDGET FRAC {CFG['stage1_frac']} == {pick['name']}: stage1_frac 1.0 예상 {e_full['total_h']:.2f}시간 x r {r_} = {e_full['total_h'] * r_:.2f}시간 > "
                  f"{CFG['main_budget_h']}시간 -> stage1_frac {CFG['stage1_frac']}: {e['total_h']:.2f}시간 x r = {e['total_h'] * r_:.2f}시간 "
                  f"({'맞음, 이 값으로 시작' if H8['frac_auto']['fits'] else '그래도 넘음'}) (design.md 4장)", flush=True)
        if e["total_h"] * r_ > CFG["main_budget_h"]:
            H8["budget_stop"] = True  # H8
            return None, (''')
rep('''               fake=bool(CFG["h3_fake_probe"] or CFG["h3_fake_oom"] or CFG["h3_fake_s_per_step"]))''',
    '''               fake=bool(CFG["h3_fake_probe"] or CFG["h3_fake_oom"] or CFG["h3_fake_s_per_step"]), h8_frac_auto=H8["frac_auto"])  # H8''')
rep('''    CFG.update(batch_size=d["batch_size"], grad_accum=d["grad_accum"])
    if d.get("stage1_budget_h") is not None and CFG["stage1_budget_h"] is None:''',
    '''    CFG.update(batch_size=d["batch_size"], grad_accum=d["grad_accum"])
    if d.get("stage1_frac") is not None and d["stage1_frac"] != CFG["stage1_frac"]:  # H8: 첫 VM 탐침이 정한 stage1_frac (design.md 3.2·4장)
        print(f"H8: probe.json의 stage1_frac {d['stage1_frac']}을 씁니다(CFG {CFG['stage1_frac']}).", flush=True)
        CFG["stage1_frac"] = d["stage1_frac"]
    if d.get("stage1_budget_h") is not None and CFG["stage1_budget_h"] is None:''')
rep('''if not lora_stage_ok:
    print(f"{FAIL_MARK} LoRA 학습을 마치지 못했습니다''',
    '''if not lora_stage_ok and H8["budget_stop"]:  # H8: design.md 4장 3)
    save_gpu_json()
    print(f"== H8 BUDGET STOP == stage1_frac {CFG['stage1_frac']}에서도 예상이 {CFG['main_budget_h']}시간을 넘어 시작하지 않습니다 ({H8['frac_auto']}). | {elapsed()}", flush=True)
    sys.exit(5)
if not lora_stage_ok:
    print(f"{FAIL_MARK} LoRA 학습을 마치지 못했습니다''')

# 9. T3 행 md5 = H3m
rep('''        t3 = dict(rows=len(lp) == CFG["h3_expect_stage1_rows"], all_labels=bool((counts > 0).all()))
        want = "18라벨 모두 있음"''',
    '''        t3 = dict(rows=len(lp) == CFG["h3_expect_stage1_rows"], all_labels=bool((counts > 0).all()),
                  rows_md5_h3m=hashlib.md5(''.join(md5s).encode()).hexdigest() == CFG["h8_rows_md5"])  # H8
        want = f"18라벨 모두 있음 | 행 md5 = H3m {CFG['h8_rows_md5'][:8]}… {t3['rows_md5_h3m']}"''')

# 10. 곡선 멈춤 (design.md 5장)
rep('''        if peak is not None:  # 예측 메모리는 학습 최대 메모리 기록에 넣지 않음
            torch.cuda.reset_peak_memory_stats()
''', '''        if peak is not None:  # 예측 메모리는 학습 최대 메모리 기록에 넣지 않음
            torch.cuda.reset_peak_memory_stats()
        _cs = CFG.get("h8_curve_stop")  # H8: design.md 5장
        _j = round(step / n_steps * CFG["lora_stage1_eval_points"])
        if _cs and str(_j) in _cs:
            _thr = round(_cs[str(_j)] - _cs["margin"], 4)
            _ok = bool(ba >= _thr)
            print(f"H8 곡선 점검 점 {_j}/{CFG['lora_stage1_eval_points']} ({step}/{n_steps}, {step / n_steps:.0%}): BA {ba:.4f} vs H3m {_cs[str(_j)]:.4f} - {_cs['margin']} = {_thr:.4f} "
                  f"-> {'계속' if _ok else '멈춤'}", flush=True)
            CHECKS.setdefault("H8_curve", {})[str(_j)] = dict(step=step, n_steps=n_steps, ba=float(ba), loss=float(loss), h3m=_cs[str(_j)], thr=_thr, ok=_ok)
            if not _ok:
                save_gpu_json()
                print(f"== H8 CURVE STOP == 점 {_j} BA {ba:.4f} < {_thr:.4f} (H3m {_cs[str(_j)]:.4f} - {_cs['margin']}). 이어 하지 않습니다(design.md 5장). | {elapsed()}", flush=True)
                sys.exit(6)
''')

# 11. fp16 추론 점검 (design.md 6장)
H8_FP16 = '''

def h8_fp16_check(seed):
    """H8 design.md 6장: 얼린 백본 가중치를 fp16으로 바꾸고 fold 0 어댑터로 fold 0 행을 autocast fp16으로 다시 예측해 bf16 조각과 비교합니다.
    기록만 합니다(실패해도 학습 결과는 그대로). 남은 시간이 12분 아래면 VM 멈춤(다음 VM에서 이 점검만 다시)."""
    if not CFG.get("h8_fp16_check"):
        return
    out_p = OUT_DIR / "h8_fp16_check.npz"
    if out_p.exists() and CHECKS.get("H8_fp16", {}).get("done"):
        print(f"H8 fp16 추론 점검: 이미 함 ({out_p})", flush=True)
        return
    left = h6c_left_min()
    if left < 12 and CFG["h3_smoke_limit"] is None:
        save_gpu_json()
        print(f"== H8 VM STOP == fp16 점검 전: NTL_STOP_AT까지 {left:.0f}분 < 12분. fold는 모두 끝남. 다음 VM에서 같은 MODE로 이어 합니다. | {elapsed()}", flush=True)
        sys.exit(3)
    tag = "h8_fp16_fold0"
    rec = dict(done=False)
    try:
        f0 = cv_folds[0][1]
        ref = np.load(WORK_DIR / piece_file(0, seed))["oof"]
        n_cast = 0
        for p_ in model.trunk.parameters():  # 얼린 백본(bf16, CPU 점검은 fp32)만 fp16으로. LoRA A·B는 학습 파라미터라 그대로
            if not p_.requires_grad and p_.dtype in (torch.bfloat16, torch.float32):
                p_.data = p_.data.to(torch.float16)
                n_cast += 1
        model.amp_dtype = torch.float16 if device.type == "cuda" else None
        load_lora(model, WORK_DIR / fold_file(0, seed))
        if device.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
        t = time.time()
        lg = predict_logits(model, tok, device, train.text.values[f0], tag=tag)
        sec = time.time() - t
        nb = int(BAD_LOGITS.get(tag, 0))
        fin = np.isfinite(lg).all(1) & np.isfinite(ref).all(1)
        agree = float((lg.argmax(1) == ref.argmax(1)).mean())
        ba16, babf = balanced_accuracy_score(y[f0], lg.argmax(1)), balanced_accuracy_score(y[f0], ref.argmax(1))
        md = float(np.abs(lg[fin] - ref[fin]).max()) if fin.any() else float("nan")
        peak = torch.cuda.max_memory_allocated() / 2**30 if device.type == "cuda" else None
        w16 = sum(p_.numel() * p_.element_size() for p_ in model.trunk.parameters() if not p_.requires_grad) / 2**30
        ok = agree >= 0.98 and nb == 0
        np.savez(out_p, fp16=lg.astype(np.float32), bf16=ref.astype(np.float32), rows=f0, ids=train.id.astype(str).values[f0].astype("U"), y=y[f0])
        rec = dict(done=True, rows=int(len(f0)), n_cast=n_cast, agree=agree, ba_fp16=float(ba16), ba_bf16=float(babf), max_abs_diff=md, nonfinite_rows=nb,
                   peak_gib=None if peak is None else round(peak, 3), frozen_fp16_gib=round(w16, 3), rows_per_s=round(len(f0) / max(sec, 1e-9), 2),
                   batch=CFG["predict_batch_size"], gpu=torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu", guide_ok=bool(ok))
        print(f"H8 fp16 추론 점검 (fold 0 {len(f0)}행, 얼린 백본 텐서 {n_cast}개 -> fp16 {w16:.2f}GiB, autocast fp16, 배치 {CFG['predict_batch_size']}): "
              f"argmax 일치 {agree:.4f} | BA fp16 {ba16:.4f} / bf16 {babf:.4f} | 로짓 최대 |차| {md:.4f} | NaN·inf 행 {nb} | "
              f"GPU 최대 {'-' if peak is None else f'{peak:.2f}GiB'} | {len(f0) / max(sec, 1e-9):.1f}행/초 -> 참고 기준(일치 >= 0.98, NaN·inf 0) {ok} | "
              f"저장 {out_p} | {elapsed()}", flush=True)
    except Exception as e_:  # 기록만
        rec = dict(done=True, error=repr(e_)[:300])
        print(f"H8 fp16 추론 점검 실패(기록만, 학습 결과는 그대로): {e_!r}", flush=True)
    CHECKS["H8_fp16"] = rec
    save_gpu_json()

'''
rep('\n# ==== 셀 19 ====\n', H8_FP16 + '\n# ==== 셀 19 ====\n')
rep('''          f"labels = oof_v4 labels {list(_v4['labels']) == LABELS}", flush=True)
''', '''          f"labels = oof_v4 labels {list(_v4['labels']) == LABELS}", flush=True)
    h8_fp16_check(seed)  # H8: design.md 6장 (기록만)
''')

ast.parse(s)
open(dst, "w", encoding="utf-8").write(s)
print(f"{dst} 저장: md5 {hashlib.md5(s.encode()).hexdigest()} | 'H8' 들어간 줄 {sum('H8' in l for l in s.splitlines())}개 | 원본 md5 {SRC_MD5}")
