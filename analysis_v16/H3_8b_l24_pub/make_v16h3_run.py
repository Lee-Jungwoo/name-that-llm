"""실험 v16-H3 (design.md 2장): H9 실행 사본(make_h9_run.py가 train_h3.py에서 만드는 것) -> v16-H3 실행 사본 train_v16h3_run.py.
원본·H9 사본은 고치지 않고 문자열 치환으로 만듭니다. 치환은 모두 정확히 1번(또는 적은 횟수) 맞아야 합니다. 바꾼 줄에는 "V16H3:" 주석.

H9 대비 바꾸는 것 = 공개 설정 묶음 하나(spec_v16 R2):
  1) 구조 L24A: Qwen3-8B-Base 앞 24층, 깊이 [2, 4, 6, 8, 12, 16, 20, 24], LoRA q·k·v·o 96개, echo 그대로
  2) Stage 1 lr 2e-4 -> 1e-4 (머리 x5 그대로), Stage 1 warmup 5% -> 10% (Stage 2 warmup 5%·lr 5e-5 그대로)
  3) Stage 1 1 epoch(28,869스텝), 곡선 8점
그 밖의 실행 규칙(설계 3·4장):
  - 곡선은 기록만(H9 R1·R2 없음). 발산일 때만 멈춤: 검증 손실 NaN·inf(비정상 로짓), 두 점 연속 오름, 50% 점 > 25% 점
    -> "== V16H3 DIVERGE STOP ==" 종료 코드 6 (이어 하지 않음). H3m 같은 지점 값은 참고로 찍음.
  - 탐침 후보는 마이크로 배치 8만(P5 8x1 checkpointing 끔, P3 8x1 켬): 배치 순서 해시가 H9 epoch 1(d876304789a7)과 같게.
  - GPU 합 예산 8시간("H9 시간 예상" 줄이 넘으면 "== V16H3 BUDGET WARN ==", 학습은 계속).
  - 이름: tag v16h3, out/v16/H3/, ntl_lora_v16h3_oof.npz, v16h3_gpu.json, v16h3_fp16_check.npz, 표시 줄 "== V16H3 ... ==".
    환경 변수 이름(H9_ROOT, H9_VM_START, H9_GPU_USED_H, H9_FOLD_MIN 등)과 정보 줄 이름("H9 시간 예상", "H9 epoch 1 배치 순서 해시")은 H9 그대로.
사용: make_v16h3_run.py <train_h3.py> <실행 사본 .py>
"""
import ast
import hashlib
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
src, dst = sys.argv[1], sys.argv[2]
tmp = Path(dst).with_suffix(".h9tmp.py")
Path(dst).parent.mkdir(parents=True, exist_ok=True)
subprocess.run([sys.executable, str(HERE.parents[1] / "analysis_v15/H9_8b_2ep_bf16/make_h9_run.py"), src, str(tmp)], check=True, stdout=subprocess.DEVNULL)
s = tmp.read_text(encoding="utf-8")
tmp.unlink()
H9_MD5 = hashlib.md5(s.encode()).hexdigest()
assert H9_MD5 == "1822e114db1ecfffc1281555787a752b", f"H9 실행 사본이 v15-H9 판(make_h9_run.py 커밋 68b158f 이후)과 다릅니다: {H9_MD5}"


def rep(old, new, count=1):
    global s
    assert s.count(old) == count, (s.count(old), old[:90])
    s = s.replace(old, new)


def rep_block(start, end, new):
    """start로 시작해 end 바로 앞까지를 new로 바꿈(start·end 모두 정확히 1번)."""
    global s
    assert s.count(start) == 1 and s.count(end) == 1, (s.count(start), s.count(end), start[:60])
    i, j = s.index(start), s.index(end)
    assert i < j
    s = s[:i] + new + s[j:]


s = ("# V16H3: 실험 v16-H3 Colab 실행 사본. analysis_v16/H3_8b_l24_pub/make_v16h3_run.py가 H9 실행 사본(md5 " + H9_MD5
     + ")에서 만듦. 8B 앞 24층 + lr 1e-4·warmup 10%·1 epoch. 직접 고치지 마세요.\n" + s)

# 1. 표시 줄 이름 (== H9 ... == -> == V16H3 ... ==)
n_mark = s.count("== H9 ")
assert n_mark == 8, n_mark
s = s.replace("== H9 ", "== V16H3 ")

# 2. 구조 L24A, 인자
rep('ap.add_argument("--struct", choices=["L24M", "L18A"], default=None)',
    'ap.add_argument("--struct", choices=["L24M", "L18A", "L24A"], default=None)  # V16H3: L24A 더함')
rep('''                                n_trainable=8241170, missing=0, unexpected=18 * 11 + 1)),
}''', '''                                n_trainable=8241170, missing=0, unexpected=18 * 11 + 1)),
    # V16H3 (design.md 2장): 층당 LoRA 425,984 x 24층 + LayerNorm 8,192 x 깊이 8 + 머리 4,096 x 8 x 18 + 18
    #     = 10,223,616 + 65,536 + 589,842 = 10,878,994, 남는 키 (36 - 24) x 11 + 1 = 133
    "L24A": dict(keep_layers=24, depths=[2, 4, 6, 8, 12, 16, 20, 24], echo_input=True,
                 lora_targets=["q_proj", "k_proj", "v_proj", "o_proj"],
                 h3_expect=dict(model_type="qwen3", hidden_size=4096, num_hidden_layers=36, keep=24, n_linear4bit=0, n_lora=96,
                                n_trainable=10878994, missing=0, unexpected=12 * 11 + 1)),
}''')
rep('assert ARGS.stage == "main" and ARGS.struct == "L18A", "H9는 main L18A만"',
    'assert ARGS.stage == "main" and ARGS.struct == "L24A", "V16H3는 main L24A만"  # V16H3')
rep('os.environ.setdefault("NTL_WORK", str(ROOT / ("out/v15/H3/run_p0" if ARGS.stage == "p0" else "out/v15/H3/run_main")))',
    'os.environ.setdefault("NTL_WORK", str(ROOT / "out/v16/H3/run_main"))  # V16H3')
rep('os.environ.setdefault("NTL_OUT", str(ROOT / "out/v15/H3"))', 'os.environ.setdefault("NTL_OUT", str(ROOT / "out/v16/H3"))  # V16H3')

# 3. 설정: 1 epoch, 곡선 8점, lr 1e-4, warmup 10%, tag v16h3
rep('CFG.update(stage1_epochs=2, lora_stage1_eval_points=16, quant_4bit=False, gpu_mem_cap_gib=None, main_budget_h=1e9, lora_file_tag="v15h9",',
    '# V16H3: 1 epoch, 곡선 8점(12.5%마다), Stage 1 lr 1e-4, Stage 1 warmup 10%, tag v16h3 (design.md 2장)\n'
    'CFG.update(stage1_epochs=1, lora_stage1_eval_points=8, quant_4bit=False, gpu_mem_cap_gib=None, main_budget_h=1e9, lora_file_tag="v16h3",\n'
    '           stage1_lr=1e-4, stage1_warmup_frac=0.10, v16h3_smoke_fake_val_loss=None,  # V16H3 (마지막은 CPU smoke 전용)')

# 4. warmup: Stage 1만 10%, lr 기록
rep('    warmup = max(1, n_steps // 20)\n',
    '    warmup = max(1, int(n_steps * CFG["stage1_warmup_frac"])) if name == "stage1" else max(1, n_steps // 20)  # V16H3: Stage 1 10%, Stage 2 5%\n')
rep('''            torch.nn.utils.clip_grad_norm_(params, 1.0)
            scaler.step(optim)''', '''            if name == "stage1" and step in (0, 1, warmup - 1, warmup, n_steps // 2, n_steps - 1):  # V16H3: 이 갱신에 쓰는 lr
                print(f"[{name}] V16H3 lr 갱신 {step + 1}/{n_steps}: 몸통 {optim.param_groups[0]['lr']:.4e} / 머리 {optim.param_groups[1]['lr']:.4e} "
                      f"(lr {lr:g}, warmup {warmup}스텝 = {warmup / n_steps:.1%})", flush=True)
                RUN_STATS.setdefault("v16h3_lr", {})[str(step)] = [optim.param_groups[0]["lr"], optim.param_groups[1]["lr"]]
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            scaler.step(optim)''')

# 5. 탐침: 마이크로 배치 8만 (배치 순서가 H9와 같게)
rep('PROBE_CANDIDATES = [("P1", 2, 4, True), ("P2", 4, 2, True), ("P3", 8, 1, True), ("P4", 1, 8, True), ("P5", 8, 1, False), ("P6", 4, 2, False)]  # H9',
    'PROBE_CANDIDATES = [("P3", 8, 1, True), ("P5", 8, 1, False)]  # V16H3: 마이크로 배치 8만(배치 순서 해시 = H9 epoch 1)')
rep('PROBE_TIE_ORDER = ["P5", "P3", "P6", "P2", "P1", "P4"]  # H9', 'PROBE_TIE_ORDER = ["P5", "P3"]  # V16H3')

# 6. 곡선: 기록만 + 발산 멈춤 (H9 R1·R2 대신)
rep('''        loss = F.cross_entropy(torch.from_numpy(logits).float(), torch.from_numpy(y[val_idx]).long()).item()
''', '''        loss = F.cross_entropy(torch.from_numpy(logits).float(), torch.from_numpy(y[val_idx]).long()).item()
        _fv = CFG.get("v16h3_smoke_fake_val_loss")  # V16H3: CPU smoke 전용(발산 규칙 경로 점검), 본 실행은 None
        if _fv and str(round(step / n_steps * CFG["lora_stage1_eval_points"])) in _fv:
            loss = float(_fv[str(round(step / n_steps * CFG["lora_stage1_eval_points"]))])
''')
rep_block('def h9_rule(model, step, n_steps, loss, ba):', 'def h9_finish_ep1(', r'''def h9_rule(model, step, n_steps, loss, ba):
    """V16H3 (design.md 3장, spec_v16 R1): 곡선 점마다 부름. 곡선은 기록만(H3m 같은 지점은 참고). 발산일 때만 멈춤:
    검증 손실 NaN·inf 또는 비정상 로짓, 검증 손실 두 점 연속 오름, 50% 점 검증 손실 > 25% 점. 멈추면 "== V16H3 DIVERGE STOP ==" 종료 코드 6."""
    P = CFG["lora_stage1_eval_points"]
    j = round(step / n_steps * P)
    pts = [d for d in stage1_val_points() if d["n_steps"] == n_steps]  # 이어 하는 VM은 bootstrap이 곡선 파일을 되돌려 놓음
    hist = [d["val_loss"] for d in pts]
    byj = {round(d["step"] / n_steps * P): d["val_loss"] for d in pts}
    why = []
    if not math.isfinite(loss) or BAD_LOGITS.get("stage1_val", 0) > 0:
        why.append(f"검증 손실 {loss} 또는 비정상 로짓 {BAD_LOGITS.get('stage1_val', 0)}행 (NaN·inf)")
    if len(hist) >= 3 and hist[-1] > hist[-2] > hist[-3]:
        why.append(f"검증 손실 두 점 연속 오름 {hist[-3]:.4f} -> {hist[-2]:.4f} -> {hist[-1]:.4f}")
    if j == P // 2 and (P // 4) in byj and loss > byj[P // 4]:
        why.append(f"50% 점 검증 손실 {loss:.4f} > 25% 점 {byj[P // 4]:.4f}")
    ref = V16H3_H3M_CURVE.get(j) if P == 8 else None
    CHECKS.setdefault("V16H3_div", {})[str(j)] = dict(step=step, loss=float(loss), ba=float(ba), hist=[float(x) for x in hist], why=why, ok=not why)
    print(f"V16H3 곡선 점 {j}/{P} ({step}/{n_steps}) | 검증 손실 {loss:.4f} BA {ba:.4f}"
          + (f" (참고 H3m 같은 지점 손실 {ref[0]:.4f} BA {ref[1]:.4f}, 기록만)" if ref else "")
          + f" | 손실 기록 {[round(x, 4) for x in hist]} -> {'계속' if not why else '발산: ' + '; '.join(why)} | {elapsed()}", flush=True)
    if why:
        save_gpu_json()
        print(f"== V16H3 DIVERGE STOP == 곡선 점 {j}: {'; '.join(why)}. 이어 하지 않습니다(design.md 3장). | {elapsed()}", flush=True)
        sys.exit(6)
    return None


''')
rep('H9_R1_BA, H9_BUDGET_H = round(H9_H3M_MID_BA - 0.02, 5), 20.0',
    'H9_R1_BA, H9_BUDGET_H = round(H9_H3M_MID_BA - 0.02, 5), 8.0  # V16H3: GPU 합 8시간\n'
    '# V16H3: H3m(8B L18A lr 2e-4 1 epoch) 곡선 out/v15/H3/run_main/ntl_lora_v15h3_stage1_val.jsonl, 점 j -> (검증 손실, BA). 기록·참고만\n'
    'V16H3_H3M_CURVE = {1: (2.0426, 0.2833), 2: (1.5186, 0.4537), 3: (1.5505, 0.4444), 4: (1.3625, 0.4741), 5: (1.3381, 0.4815), 6: (1.2325, 0.5333),\n'
    '                   7: (1.1847, 0.5426), 8: (1.1614, 0.5630)}')
rep('(기본값: epoch 1 체크포인트로 Stage 2, H9_STOP_AFTER_EP1=1)',
    '(V16H3 기본값: 학습은 이 VM에서 계속, 다음 VM은 A100만; GPU 합 8h에 닿으면 체크포인트를 남기고 멈춤 -> 미결·결정 요청)')
rep('h9_write_choice("ep2", "끝까지 학습(R1·R2는 결정 요청 줄만, 학습 계속)", st["step"])  # H9',
    'h9_write_choice("end", "1 epoch 끝까지 학습(곡선 기록만, 발산 멈춤 없음)", st["step"])  # V16H3')

# 7. 산출 이름
rep('MAIN_OOF = OUT_DIR / "ntl_lora_v15h9_oof.npz"  # H9', 'MAIN_OOF = OUT_DIR / "ntl_lora_v16h3_oof.npz"  # V16H3')
rep('GPU_JSON = OUT_DIR / "h9_gpu.json"  # H9', 'GPU_JSON = OUT_DIR / "v16h3_gpu.json"  # V16H3')
rep('H9_CHOICE_FILE = "h9_stage1_choice.json"', 'H9_CHOICE_FILE = "v16h3_stage1_choice.json"  # V16H3')
rep('np.savez(OUT_DIR / "h9_fp16_check.npz",', 'np.savez(OUT_DIR / "v16h3_fp16_check.npz",  # V16H3\n            ')

# 8. 설정 확인 줄
rep('''               ep2=CFG["stage2_epochs"])
_h9_want = dict(stage1_epochs=2, points=16, quant=False, cap=None, lr1=2e-4, lr2=5e-5, head=5, seeds=[42], folds=[0, 1, 2, 3, 4], pool="full", tag="v15h9",
                keep=18, echo=True, frac=1.0, test="folds", ep2=2)''',
    '''               ep2=CFG["stage2_epochs"], depths=CFG["depths"], targets=CFG["lora_targets"], warm1=CFG["stage1_warmup_frac"],
               probe=[c[0] for c in PROBE_CANDIDATES], budget=H9_BUDGET_H)  # V16H3
_h9_want = dict(stage1_epochs=1, points=8, quant=False, cap=None, lr1=1e-4, lr2=5e-5, head=5, seeds=[42], folds=[0, 1, 2, 3, 4], pool="full", tag="v16h3",
                keep=24, echo=True, frac=1.0, test="folds", ep2=2, depths=[2, 4, 6, 8, 12, 16, 20, 24], targets=["q_proj", "k_proj", "v_proj", "o_proj"],
                warm1=0.10, probe=["P3", "P5"], budget=8.0)  # V16H3''')
rep('print(f"H9 설정 {_h9_cfg} -> {_h9_cfg == _h9_want}', 'print(f"V16H3 설정 {_h9_cfg} -> {_h9_cfg == _h9_want}')
rep('assert _h9_cfg == _h9_want, "H9 설정이 설계 1장과 다릅니다."',
    'assert _h9_cfg == _h9_want, "V16H3 설정이 design.md 2장과 다릅니다."\n'
    'assert os.environ.get("H9_STOP_AFTER_EP1", "0") != "1", "V16H3는 1 epoch라 H9_STOP_AFTER_EP1을 쓰지 않습니다."  # V16H3')

ast.parse(s)
Path(dst).write_text(s, encoding="utf-8")
print(f"{dst} | md5 {hashlib.md5(s.encode()).hexdigest()} | H9 사본 md5 {H9_MD5} | 'V16H3' 줄 {s.count('V16H3')}개")
