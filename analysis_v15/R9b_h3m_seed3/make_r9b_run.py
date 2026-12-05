"""재는 일 v15-R9b: H3m 학습 스크립트(analysis_v15/H3_qwen8b_l24/train_h3.py) -> Colab T4 실행 사본 train_r9b_run.py.
(R3의 make_r3_run.py 틀: 원본은 고치지 않고 문자열 치환으로 사본을 만듭니다. 치환은 모두 정확히 1번 맞아야 합니다. 바꾼 줄에는 "R9b:" 주석.)

바꾸는 것 (design.md 3.1절 표):
- 정밀도: sm >= 8이면 bf16(H3m 그대로), T4(sm 7.5)면 fp16 autocast + GradScaler(train_stage의 use_scaler 경로), nf4 compute·임베딩도 같은 dtype.
  T6 점검의 bf16_autocast·no_scaler를 amp_ok·scaler_ok로.
- ROOT: R9B_ROOT 환경 변수가 있으면 그것(VM /content/r9b, CPU smoke 폴더).
- 끝 표시 "== R9b TRAIN DONE ==" / 실패 "== R9b FAIL ==", 산출 이름 ntl_lora_v15r9b_s<seed>_oof.npz, r9b_gpu.json.
- T3b: Stage 1 가중치·probe.json md5 확인(다르면 멈춤). Stage 1이 없으면 멈춤(R9b는 Stage 1을 돌리지 않음).
- Stage 2 시드 [2042, 3042, 4042]를 차례로(시드마다 fold 0~4를 끝내고 다음 시드, 사용자 지시 12-06). 시드마다 OOF 파일 하나.
- 재현 점검 REF(R9B_REF=1): seed 42 fold 0을 R9B_REF_STEPS(108)스텝만 돌려 PC 로그 값과 비교(같음·가까움·다름). 다름이면 멈춤(종료 코드 1).
  train_stage에 "정한 스텝에서 멈춤" 5줄(REF 이름일 때만). 잰 초/스텝으로 fold 필요 분과 시간 예상 줄.
- fold 시작 조건: NTL_STOP_AT까지 남은 분 < 필요 분이면 "== R9b STOP ==", 종료 코드 3(다음 VM에서 이어 함).
CPU 점검 전용(장치가 cpu일 때만 읽음): 시드 목록 줄이기(앞부분만), R9B_S1_MD5_CPU, R9B_PROBE_MD5_CPU, R9B_REF_EXPECT_CPU, R9B_REF_STEPS_CPU, R9B_CPU_STOP_FOLD.

사용: make_r9b_run.py <train_h3.py> <실행 사본 .py>
"""
import ast
import hashlib
import json
import re
import sys
from pathlib import Path

src, dst = sys.argv[1], sys.argv[2]
ROOT = Path(__file__).resolve().parents[2]
s = open(src, encoding="utf-8").read()
SRC_MD5 = hashlib.md5(s.encode()).hexdigest()
assert SRC_MD5 == "a5b905e57baf7d6596deee2fa08a9265", f"train_h3.py가 H3m2 판(커밋 087401f)과 다릅니다: {SRC_MD5}"

S1_MD5 = "9087ff0e8b1426e67f1b6b1ba90b0a82"     # out/v15/H3/run_main/ntl_lora_v15h3_stage1.pt (PC 기록 h3m2_gpu.log 1행과 같음)
PROBE_MD5 = "6f79b94b4a0335446f67f5d786d7ab51"  # out/v15/H3/run_main/probe.json (P3: 8 x 1, checkpointing 켬)
# PC 로그 out/v15/H3/h3_gpu_main.log (RTX 3060 bf16, seed 42 fold 0)
REF_EXPECT = {"hash": "0738e837231b", "grad": 4.423, "loss": {"54": 1.431, "108": 1.356}}
REF_STEPS = 108
_log = ROOT / "out/v15/H3/h3_gpu_main.log"
if _log.exists():  # 서버에 PC 로그가 있으면 위 기대값이 로그와 같은지 봄
    _t = _log.read_text(encoding="utf-8")
    assert "[stage2-fold0-s42] 첫 epoch 배치 순서 해시: seed 42 0738e837231b / 실행 seed 42 0738e837231b" in _t
    assert "첫 갱신 LoRA B grad norm 4.423e+00" in re.search(r"\[stage2-fold0-s42\] T6 .*", _t).group(0)
    assert "[stage2-fold0-s42] 54/540 loss 1.431 " in _t and "[stage2-fold0-s42] 108/540 loss 1.356 " in _t
for _p, _m in (("out/v15/H3/run_main/ntl_lora_v15h3_stage1.pt", S1_MD5), ("out/v15/H3/run_main/probe.json", PROBE_MD5)):
    if (ROOT / _p).exists():
        assert hashlib.md5((ROOT / _p).read_bytes()).hexdigest() == _m, _p


def rep(old, new, count=1):
    global s
    assert s.count(old) == count, (s.count(old), old[:80])
    s = s.replace(old, new)


# 0. 머리말
s = ("# R9b: 재는 일 v15-R9b Colab T4 실행 사본. analysis_v15/R9b_h3m_seed3/make_r9b_run.py가 train_h3.py(md5 " + SRC_MD5 + ")에서 만듦. 직접 고치지 마세요.\n" + s)

# 1. ROOT
rep('ROOT = Path(__file__).resolve().parents[2]\nHERE',
    'ROOT = Path(os.environ.get("R9B_ROOT") or Path(__file__).resolve().parents[2])  # R9b: VM은 /content/r9b\nHERE')

# 2. 끝 표시
rep('DONE_MARK = {"p0": "== H3 P0 GPU DONE ==", "main": "== H3 MAIN GPU DONE =="}[ARGS.stage]\nFAIL_MARK = "== H3 FAIL =="',
    'DONE_MARK = "== R9b TRAIN DONE =="  # R9b\nFAIL_MARK = "== R9b FAIL =="  # R9b\nassert ARGS.stage == "main" and ARGS.struct == "L18A", "R9b는 main L18A만"  # R9b')

# 3. 정밀도
rep('from torch.nn import functional as F\n',
    'from torch.nn import functional as F\n'
    '# R9b: sm >= 8이면 bf16(H3m 그대로), T4(sm 7.5)는 bf16 연산 장치가 없어 fp16 autocast + GradScaler(train_stage의 use_scaler 경로)\n'
    'R9B_AMP = (torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16) if torch.cuda.is_available() else None\n')
rep('''                                                         bnb_4bit_compute_dtype=torch.bfloat16),
                  dtype=torch.bfloat16, device_map={"": 0})''',
    '''                                                         bnb_4bit_compute_dtype=R9B_AMP),  # R9b
                  dtype=R9B_AMP, device_map={"": 0})  # R9b''')
rep('''        assert torch.cuda.get_device_capability(0)[0] >= 8, "H3은 bf16 GPU(3060)를 전제로 합니다."
        amp = torch.bfloat16  # bf16 autocast, GradScaler 없음''',
    '''        amp = R9B_AMP  # R9b: bf16(sm >= 8) 또는 fp16 + GradScaler(T4)
        print(f"R9b 정밀도: GPU {torch.cuda.get_device_name(0)} capability {torch.cuda.get_device_capability(0)} -> autocast {amp}, "
              f"GradScaler {amp == torch.float16}, nf4 compute {amp}", flush=True)''')
rep('''t6 = dict(bf16_autocast=model.amp_dtype == torch.bfloat16 if device.type == "cuda" else True,  # CPU 점검은 autocast 없음
                          no_scaler=not scaler.is_enabled(),''',
    '''t6 = dict(amp_ok=model.amp_dtype == R9B_AMP if device.type == "cuda" else True,  # R9b: CPU 점검은 autocast 없음
                          scaler_ok=scaler.is_enabled() == (device.type == "cuda" and model.amp_dtype == torch.float16),  # R9b: fp16이면 켬''')

# 4. 재현 점검: train_stage의 로그 줄 뒤에 "정한 스텝에서 멈춤" (REF 이름일 때만)
rep('''                      + (f" | GPU 최대 {torch.cuda.max_memory_allocated() / 2**30:.2f}GiB" if device.type == "cuda" else ""), flush=True)
''', '''                      + (f" | GPU 최대 {torch.cuda.max_memory_allocated() / 2**30:.2f}GiB" if device.type == "cuda" else ""), flush=True)
            if R9B["stop_step"] and name == R9B["ref_name"] and step >= R9B["stop_step"]:  # R9b: 재현 점검은 여기서 멈춤
                print(f"[{name}] R9b REF: {step}/{n_steps} 스텝에서 멈춤(재현 점검) | {(time.time() - start) / 60:.1f}분", flush=True)
                record(False)
                model.eval()
                return False
''')

# 5. 산출 이름
rep('MAIN_OOF = OUT_DIR / "oof.npz"  # H3: 설계 6.1-3 (이름 고정)',
    'MAIN_OOF = None  # R9b: 시드마다 r9b_main_oof(seed)')
rep('GPU_JSON = OUT_DIR / {"p0": "h3_gpu_p0.json", "main": "h3_gpu_main.json"}[ARGS.stage]',
    'GPU_JSON = OUT_DIR / "r9b_gpu.json"  # R9b')

# 6. 재현 점검·fold 시작 조건 함수 (셀 19 앞에)
R9B_FUNCS = f'''
# ==== R9b: 재현 점검(REF)과 fold 시작 조건 (design.md 4.2절, 3.1절) ====
R9B = dict(stop_step=0, ref_name="stage2-fold0-s42", fold_need_min=float(os.environ.get("R9B_FOLD_MIN", "50")), s_per_step=None)
R9B_REF_EXPECT = {REF_EXPECT!r}
R9B_SEEDS = [2042, 3042, 4042]  # 사용자 지시 12-06: 한 VM에서 셋을 차례로


def r9b_main_oof(seed):
    return OUT_DIR / f"ntl_lora_v15r9b_s{{seed}}_oof.npz"


def r9b_cpu_env(name):
    """CPU 점검에서만 읽는 환경 변수 (GPU 실행에서는 늘 None)."""
    return os.environ.get(name) if not torch.cuda.is_available() else None


def r9b_ref_compare(txt, expect):
    """train_stage 로그(txt)를 PC 로그 값(expect)과 비교해 ("OK" | "NEAR" | "FAIL", 비교 줄). 기준은 design.md 4.2절(R3 5.2절과 같은 숫자)."""
    n = R9B["ref_name"]
    h = re.search(r"\\[" + re.escape(n) + r"\\] 첫 epoch 배치 순서 해시: seed 42 (\\w+) / 실행 seed 42 (\\w+)", txt)
    g = re.search(r"\\[" + re.escape(n) + r"\\] T6 .*첫 갱신 LoRA B grad norm ([\\d.e+-]+|inf|nan)", txt)
    l = {{int(a): float(b) for a, b in re.findall(r"\\[" + re.escape(n) + r"\\] (\\d+)/\\d+ loss ([\\d.]+|inf|nan)", txt)}}
    if not (h and g and all(int(k) in l for k in expect["loss"])):
        return "FAIL", f"R9b REF 비교 | 로그 줄을 찾지 못함 (해시 {{bool(h)}}, grad norm {{bool(g)}}, 손실 스텝 {{sorted(l)}})"
    hash_ok = h.group(1) == h.group(2) == expect["hash"]
    gv = float(g.group(1))
    dg = abs(gv / expect["grad"] - 1) if math.isfinite(gv) else float("inf")
    dl = max(abs(l[int(k)] - v) for k, v in expect["loss"].items())
    line = (f"R9b REF 비교 | 배치 순서 해시 {{h.group(1)}} (PC 로그 {{expect['hash']}}) {{'같음' if hash_ok else '다름'}} | "
            f"첫 갱신 grad norm {{gv:.3e}} (PC 로그 {{expect['grad']:.3e}}, 차이 {{dg:.2%}}) | "
            + " | ".join(f"{{k}}스텝 손실 {{l[int(k)]:.3f}} (PC 로그 {{v:.3f}}, 차이 {{l[int(k)] - v:+.3f}})" for k, v in expect["loss"].items())
            + f" | 손실 차이 최대 {{dl:.3f}}")
    if hash_ok and dg <= 0.01 and dl <= 0.005 + 1e-9:
        return "OK", line
    if hash_ok and dg <= 0.10 and dl <= 0.05 + 1e-9:
        return "NEAR", line
    return "FAIL", line


class _R9bTee:
    def __init__(self, out):
        self.out, self.buf = out, []

    def write(self, x):
        self.out.write(x)
        self.buf.append(x)
        return len(x)

    def flush(self):
        self.out.flush()


def r9b_left_min():
    return (float(os.environ.get("NTL_STOP_AT", "inf")) - time.time()) / 60


def r9b_ref(model, tok, device, stage1_state):
    """R9B_REF=1일 때만: seed 42 fold 0을 R9B_REF_STEPS스텝만 돌려 비교. 다름이면 멈춤(종료 코드 1). 가중치·OOF는 저장하지 않음."""
    if os.environ.get("R9B_REF") != "1":
        print("R9b REF: 이 실행에서는 하지 않음(R9B_REF != 1, 이어 하기 VM)", flush=True)
        return
    expect = json.loads(r9b_cpu_env("R9B_REF_EXPECT_CPU") or "null") or R9B_REF_EXPECT
    steps = int(r9b_cpu_env("R9B_REF_STEPS_CPU") or {REF_STEPS})
    a, b = cv_folds[0]
    a = stage2_rows(a)
    print(f"== R9b REF 시작 == seed 42 fold 0, {{steps}}스텝 | 학습 행 {{len(a):,}} | 기대 {{expect}} | {{elapsed()}}", flush=True)
    model.load_state_dict(stage1_state, strict=False)
    CFG["lora_stage2_seed"] = 42
    R9B["stop_step"] = steps
    tee = _R9bTee(sys.stdout)
    old, sys.stdout = sys.stdout, tee
    try:
        done = train_stage(model, tok, device, train.text.values[a].tolist(), y[a],
                           CFG["stage2_epochs"], CFG["stage2_lr"], CFG["stage2_budget_h"], R9B["ref_name"])
    finally:
        sys.stdout = old
        R9B["stop_step"] = 0
    txt = "".join(tee.buf)
    assert not done and "R9b REF:" in txt, "재현 점검이 정한 스텝에서 멈추지 않았습니다."
    state, line = r9b_ref_compare(txt, expect)
    print(line, flush=True)
    sps = RUN_STATS[R9B["ref_name"]]["s_per_step"]
    R9B["s_per_step"] = sps
    if device.type == "cuda":
        R9B["fold_need_min"] = round(sps * 540 / 60 * 1.1 + 6, 1)
        torch.cuda.empty_cache()
    RUN_STATS["r9b_ref"] = dict(state=state, line=line, s_per_step=sps, fold_need_min=R9B["fold_need_min"], expect=expect, steps=steps)
    vm0 = float(os.environ.get("R9B_VM_START", "nan"))
    todo = [(s_, k) for s_ in CFG["lora_stage2_seeds"] for k in CFG["lora_fold_subset"] if not (WORK_DIR / fold_file(k, s_)).exists()]
    fold_min = sps * 540 / 60 + 3.0  # 학습 + epoch 1 BA·최종 예측 약 3분
    used_h = (time.time() - vm0) / 3600
    fit = max(0, int(r9b_left_min() // R9B["fold_need_min"])) if math.isfinite(r9b_left_min()) else len(todo)
    vm2 = len(todo) > fit
    total_h = used_h + len(todo) * fold_min / 60 + 0.33 * max(0, math.ceil((len(todo) - fit) / max(1, int(3.4 * 60 // R9B["fold_need_min"]))))
    print(f"R9b 시간 예상 | {{sps:.3f}}초/스텝 -> fold 하나 약 {{fold_min:.1f}}분(필요 분 {{R9B['fold_need_min']}}) | 남은 fold {{todo}} | "
          f"이 VM에서 약 {{min(fit, len(todo))}}개 | VM 2 필요 {{vm2}} | VM 1 경과 {{used_h:.2f}}시간 | 남은 것을 다 하면 GPU 합 약 {{total_h:.2f}}시간 "
          f"(승인 합 6.0시간{{' 넘음: 6시간 안에 끝나는 시드까지만' if total_h > 6.0 else ' 안'}})", flush=True)
    save_gpu_json()
    if state == "FAIL":
        print(f"== R9b REF FAIL == {{line}} | {{elapsed()}}", flush=True)
        sys.exit(1)
    print(f"== R9b REF {{state}} == " + ("같음(grad norm 차이 <= 1%, 손실 차이 <= 0.005)" if state == "OK"
          else "가까움(grad norm 차이 <= 10%, 손실 차이 <= 0.05)") + f" | {{elapsed()}}", flush=True)


def r9b_fold_gate(k, seed):
    """fold k를 시작하기 전에: 이미 끝난 fold면 통과. NTL_STOP_AT까지 남은 분이 필요 분보다 적으면 멈춤(종료 코드 3, 다음 VM에서 이어 함)."""
    wf, pf = WORK_DIR / fold_file(k, seed), WORK_DIR / piece_file(k, seed)
    if wf.exists() and pf.exists():
        return
    need = 6.0 if wf.exists() else R9B["fold_need_min"]  # 가중치만 있으면 예측만 다시 함
    left = r9b_left_min()
    cpu_stop = r9b_cpu_env("R9B_CPU_STOP_FOLD")
    if left < need or (cpu_stop is not None and k >= int(cpu_stop)):
        print(f"== R9b STOP == seed {{seed}} fold {{k}} 시작 전: NTL_STOP_AT까지 {{left:.0f}}분 < 필요 {{need}}분. 끝난 (시드, fold) "
              f"{{[(s_, j) for s_ in CFG['lora_stage2_seeds'] for j in range(CFG['n_folds']) if (WORK_DIR / piece_file(j, s_)).exists()]}}. "
              f"다음 VM에서 CHAIN=SEEDS로 이어 합니다. | {{elapsed()}}",
              flush=True)
        save_gpu_json()
        sys.exit(3)
    print(f"R9b seed {{seed}} fold {{k}} 시작: 남은 {{left:.0f}}분 >= 필요 {{need}}분 | {{elapsed()}}", flush=True)

'''
rep('\n# ==== 셀 19 ====\n', R9B_FUNCS + '\n# ==== 셀 19 ====\n')

# 7. T3b 입력 확인 (Stage 1 가중치·probe.json md5, Stage 2 시드)
rep('stage1_saved = stage1_source()\n',
    f'''stage1_saved = stage1_source()
# R9b T3b: H3m Stage 1 가중치와 탐침 결과(입력)가 기록과 같은지. R9b는 Stage 1을 돌리지 않습니다.
assert stage1_saved is not None and probe_source() is not None, f"R9b: {{WORK_DIR}}에 Stage 1 가중치·probe.json이 없습니다(Stage 1은 돌리지 않음)."
_r9b_s1, _r9b_pj = md5_file(stage1_saved), md5_file(probe_source())
_r9b_want = (r9b_cpu_env("R9B_S1_MD5_CPU") or {S1_MD5!r}, r9b_cpu_env("R9B_PROBE_MD5_CPU") or {PROBE_MD5!r})
print(f"T3b Stage 1 가중치(입력) {{stage1_saved}} md5 {{_r9b_s1}} (기대 {{_r9b_want[0]}}) | probe.json md5 {{_r9b_pj}} (기대 {{_r9b_want[1]}}) | "
      f"고른 설정 {{json.load(open(probe_source())).get('chosen')}} | Stage 2 시드 {{CFG['lora_stage2_seeds']}} | fold {{CFG['lora_fold_subset']}}", flush=True)
assert (_r9b_s1, _r9b_pj) == _r9b_want, "R9b T3b 실패: Stage 1 가중치 또는 probe.json md5가 기록과 다릅니다."
assert (CFG["lora_stage2_seeds"] == R9B_SEEDS or (device.type == "cpu" and CFG["lora_stage2_seeds"] == R9B_SEEDS[:len(CFG["lora_stage2_seeds"])])) and CFG["lora_fold_subset"] == [0, 1, 2, 3, 4] and CFG["lora_test"] == "folds", CFG
assert (CFG["stage2_epochs"], CFG["stage2_lr"], CFG["head_lr_mult"], CFG["keep_layers"], CFG["max_len"], CFG["echo_input"], CFG["lora_pool_mode"]) == (
    2, 5e-5, 5, 18, 384, True, "full"), CFG
CHECKS["T3b"] = dict(stage1_md5=_r9b_s1, probe_md5=_r9b_pj, ok=True)
''')

# 8. 본 학습 루프: REF 다음 시드마다(fold 0~4 -> 합치기), fold마다 시작 조건. 원래 블록을 그대로 시드 반복 안으로 들여 씀
_a = s.index('    seed = CFG["lora_stage2_seeds"][0]\n    for k in CFG["lora_fold_subset"]:')
_b = s.index("\nRUN_STATS[\"total_min\"]")
_blk = s[_a:_b]
assert _blk.count("MAIN_OOF") == 3 and _blk.count('RUN_STATS.setdefault("ba", {})["oof"]') == 1, _blk[:200]
_blk = _blk.replace('    seed = CFG["lora_stage2_seeds"][0]\n', "")
_blk = _blk.replace('    for k in CFG["lora_fold_subset"]:\n        stage2_fold(',
                    '    for k in CFG["lora_fold_subset"]:\n        r9b_fold_gate(k, seed)  # R9b: fold 시작 조건\n        stage2_fold(')
_blk = _blk.replace("MAIN_OOF", "r9b_main_oof(seed)")
_blk = _blk.replace('RUN_STATS.setdefault("ba", {})["oof"]', 'RUN_STATS.setdefault("ba", {})[f"oof_s{seed}"]')
_blk = _blk.replace('RUN_STATS["ba"]["oof_folds"]', 'RUN_STATS["ba"][f"oof_folds_s{seed}"]').replace("RUN_STATS['ba']['oof_folds']", "RUN_STATS['ba'][f'oof_folds_s{seed}']")
_blk = _blk.replace("RUN_STATS['ba']['oof']", "RUN_STATS['ba'][f'oof_s{seed}']")
_blk = _blk.replace('print(f"합친 OOF BA', 'print(f"R9b seed {seed} 합친 OOF BA')
_blk = "\n".join(("    " + l) if l.strip() else l for l in _blk.split("\n"))
s = (s[:_a] + "    r9b_ref(model, tok, device, stage1_state)  # R9b: 재현 점검 (VM 1만)\n"
     + "    for seed in CFG[\"lora_stage2_seeds\"]:  # R9b: 시드를 차례로, 시드마다 fold 0~4 뒤 합치기\n" + _blk + s[_b:])
assert "MAIN_OOF" not in s.split("# ==== 셀 19 ====")[1], "본 루프에 MAIN_OOF가 남음"

ast.parse(s)
Path(dst).parent.mkdir(parents=True, exist_ok=True)
Path(dst).write_text(s, encoding="utf-8")
print(f"{dst} | md5 {hashlib.md5(s.encode()).hexdigest()} | 원본 md5 {SRC_MD5} | 'R9b:' 줄 {s.count('R9b:')}개")
