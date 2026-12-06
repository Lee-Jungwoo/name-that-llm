"""실험 v15-H11 (design.md 10장, S1 msg_97f99375b325로 결과 전에 바꾼 판): H8b 실행 사본 train_h8b_run.py -> train_h11_run.py.
학습 설정(lr 1e-4, warmup 10%, 데이터·배치·탐침 규칙·Stage 2·fp16 점검)은 H8b와 같습니다. 바꾸는 것:
  1) 구조 L27A: Qwen3-14B-Base 앞 27층, 깊이 [2, 4, 6, 8, 12, 16, 20, 27], LoRA q·k·v·o 108개 (공개 설정 묶음 27층·lr 1e-4를 한 요소로)
  2) 곡선 멈춤: H3m 대비 BA 멈춤 없음(25%·50% 모두 기록만, h11_curve_record_only). 발산일 때만 멈춤(h11_div_stop):
     검증 손실 NaN·inf, 검증 손실 두 점 연속 오름, 50% 점 검증 손실 > 25% 점. 멈춤 표시는 vm_chain이 읽는 "== H8 CURVE STOP ==" (종료 코드 6)
  3) 예산: GPU 합 10시간 -> main_budget_h 9.0, 넘으면 stage1_frac 0.7로 바꾸지 않고 멈춤(h8_frac_fallback None, 종료 코드 5)
  4) 이름·경로: tag v15h11, out/v15/H11/, h11_gpu_main.json
표시 줄("== H8 ... ==")은 Colab 도구(vm_chain.py)가 읽으므로 그대로 둡니다.
사용: make_h11_run.py [<train_h8b_run.py> <실행 사본 .py>]
"""
import ast
import hashlib
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
src = sys.argv[1] if len(sys.argv) > 1 else str(HERE.parent / "H8_14b_bf16/train_h8b_run.py")
dst = sys.argv[2] if len(sys.argv) > 2 else str(HERE / "train_h11_run.py")
s = open(src, encoding="utf-8").read()
SRC_MD5 = hashlib.md5(s.encode()).hexdigest()
assert SRC_MD5 == "76c7cdf22010314fbd25359c717de80f", f"train_h8b_run.py가 H8b 판과 다릅니다: {SRC_MD5}"


def rep(old, new, count=1):
    global s
    assert s.count(old) == count, (s.count(old), old[:90])
    s = s.replace(old, new)


s = "# H11: make_h11_run.py가 H8b 실행 사본(md5 " + SRC_MD5 + ")에서 만듦. 14B 앞 27층(L27A), 곡선은 기록만·발산 멈춤, 예산 9.0시간. 직접 고치지 마세요.\n" + s
rep('os.environ.setdefault("NTL_WORK", str(ROOT / "out/v15/H8b/run_main"))  # H8b', 'os.environ.setdefault("NTL_WORK", str(ROOT / "out/v15/H11/run_main"))  # H11')
rep('os.environ.setdefault("NTL_OUT", str(ROOT / "out/v15/H8b"))  # H8b:', 'os.environ.setdefault("NTL_OUT", str(ROOT / "out/v15/H11"))  # H11:')
rep('GPU_JSON = OUT_DIR / "h8b_gpu_main.json"  # H8b', 'GPU_JSON = OUT_DIR / "h11_gpu_main.json"  # H11')
rep('    lora_file_tag="v15h8b",      # H8b:', '    lora_file_tag="v15h11",      # H11:')
rep('ap.add_argument("--struct", choices=["L18A"], default="L18A")', 'ap.add_argument("--struct", choices=["L18A", "L27A"], default="L27A")  # H11: 기본 L27A')
rep('''                                n_trainable=10154002, missing=0, unexpected=22 * 11 + 1)),
}''', '''                                n_trainable=10154002, missing=0, unexpected=22 * 11 + 1)),
    # H11 (design.md 10장): 층당 LoRA 524,288 x 27층 + LayerNorm 10,240 x 깊이 8 + 머리 5,120 x 8 x 18 + 18
    #     = 14,155,776 + 81,920 + 737,298 = 14,974,994, 남는 키 (40 - 27) x 11 + 1 = 144
    "L27A": dict(keep_layers=27, depths=[2, 4, 6, 8, 12, 16, 20, 27], echo_input=True,
                 lora_targets=["q_proj", "k_proj", "v_proj", "o_proj"],
                 h3_expect=dict(model_type="qwen3", hidden_size=5120, num_hidden_layers=40, keep=27, n_linear4bit=0, n_lora=108,
                                n_trainable=14974994, missing=0, unexpected=13 * 11 + 1)),
}''')
rep('    main_budget_h=18.5,          # H8:', '    main_budget_h=9.0,           # H11: GPU 합 10시간 - VM 준비 몫 1.0시간 (H11 design.md 10장). H8:')
rep('    h8_frac_fallback=0.7,        # H8:', '    h8_frac_fallback=None,       # H11: 0.7로 줄이지 않음(학습 설정을 H8b와 같게), 넘으면 BUDGET STOP. H8:')
rep("(design.md 5장)\n    h8_rows_md5=",
    "(design.md 5장)\n"
    "    h11_curve_record_only=['2', '4'],  # H11: H3m 대비 BA는 기록만 (멈추지 않음, design.md 10장 R1)\n"
    "    h11_div_stop=True,           # H11: 발산 멈춤(검증 손실 NaN·inf, 두 점 연속 오름, 50% 손실 > 25% 손실)\n"
    "    h11_smoke_fake_nan_j=None,   # CPU smoke 전용: 이 곡선 점을 NaN처럼 다룸\n"
    "    h11_smoke_fake_val_loss=None,  # CPU smoke 전용: {점 j: 검증 손실} 덮어쓰기(발산 규칙 경로 점검)\n    h8_rows_md5=")
rep('''            _ok = bool(ba >= _thr)
            print(f"H8 곡선 점검 점 {_j}''', '''            _ok = bool(ba >= _thr)
            _rec = str(_j) in (CFG.get("h11_curve_record_only") or [])  # H11
            print(f"H8 곡선 점검 점 {_j}''')
rep('''f"-> {'계속' if _ok else '멈춤'}", flush=True)''', '''f"-> {'계속' if _ok else ('기준 아래, 기록만 하고 계속 (H11: 이 점에서는 멈추지 않음)' if _rec else '멈춤')}", flush=True)''')
rep('h3m=_cs[str(_j)], thr=_thr, ok=_ok)', 'h3m=_cs[str(_j)], thr=_thr, ok=_ok, record_only=_rec)')
rep('            if not _ok:\n                save_gpu_json()\n                print(f"== H8 CURVE STOP ==',
    '            if not _ok and not _rec:  # H11: 기록만 하는 점에서는 멈추지 않음\n                save_gpu_json()\n                print(f"== H8 CURVE STOP ==')
rep('''이어 하지 않습니다(design.md 5장). | {elapsed()}", flush=True)
                sys.exit(6)
''', '''이어 하지 않습니다(design.md 5장). | {elapsed()}", flush=True)
                sys.exit(6)
        if CFG.get("h11_div_stop"):  # H11: 발산 멈춤 (design.md 10장). 곡선 파일(이어 하는 VM은 bootstrap이 되돌려 놓음)의 점을 스텝별 마지막 값으로
            _pts = {}
            for _l in open(WORK_DIR / STAGE1_VAL_FILE):
                _d = json.loads(_l)
                if _d.get("n_steps") == n_steps:
                    _pts[_d["step"]] = _d
            _hist = [_pts[k_]["val_loss"] for k_ in sorted(_pts)]
            _byj = {round(k_ / n_steps * CFG["lora_stage1_eval_points"]): _pts[k_]["val_loss"] for k_ in _pts}
            _why = []
            if not math.isfinite(loss) or BAD_LOGITS.get("stage1_val", 0) > 0 or CFG.get("h11_smoke_fake_nan_j") == _j:  # 비정상 로짓은 predict_logits가 0으로 바꾸므로 개수로 봄
                _why.append(f"검증 손실 {loss} 또는 비정상 로짓 {BAD_LOGITS.get('stage1_val', 0)}행 (NaN·inf)")
            if len(_hist) >= 3 and _hist[-1] > _hist[-2] > _hist[-3]:
                _why.append(f"검증 손실 두 점 연속 오름 {_hist[-3]:.4f} -> {_hist[-2]:.4f} -> {_hist[-1]:.4f}")
            if _j == 4 and 2 in _byj and loss > _byj[2]:
                _why.append(f"50% 점 검증 손실 {loss:.4f} > 25% 점 {_byj[2]:.4f}")
            CHECKS.setdefault("H11_div", {})[str(_j)] = dict(step=step, loss=float(loss), hist=[float(x) for x in _hist], why=_why, ok=not _why)
            print(f"H11 발산 점검 점 {_j}/{CFG['lora_stage1_eval_points']} ({step}/{n_steps}): 검증 손실 {[round(x, 4) for x in _hist]} -> "
                  f"{'계속' if not _why else '멈춤: ' + '; '.join(_why)}", flush=True)
            if _why:
                save_gpu_json()
                print(f"== H8 CURVE STOP == H11 발산 점 {_j}: {'; '.join(_why)}. 이어 하지 않습니다(H11 design.md 10장). | {elapsed()}", flush=True)
                sys.exit(6)
''')
rep('print(f"== H8 시작 (H8b: Stage 1 lr', 'print(f"== H8 시작 (H11: 14B 앞 {CFG[\'keep_layers\']}층 깊이 {CFG[\'depths\']}, 곡선은 기록만·발산 멈춤, 예산 {CFG[\'main_budget_h\']}시간) (H8b: Stage 1 lr')
rep("""        loss = F.cross_entropy(torch.from_numpy(logits).float(), torch.from_numpy(y[val_idx]).long()).item()
""", """        loss = F.cross_entropy(torch.from_numpy(logits).float(), torch.from_numpy(y[val_idx]).long()).item()
        _fv = CFG.get("h11_smoke_fake_val_loss")  # H11: CPU smoke 전용(발산 규칙 경로 점검), 본 실행은 None
        if _fv and str(round(step / n_steps * CFG["lora_stage1_eval_points"])) in _fv:
            loss = float(_fv[str(round(step / n_steps * CFG["lora_stage1_eval_points"]))])
""")
# ---- H11 2판 (design.md 12장, S1 msg_ce06d6682713, 37.5% 점 전·결과 전): 발산 멈춤은 학습 손실 EMA도 같이 올랐을 때만 ----
# 학습 손실 EMA 값 = 로그 줄([stage1] k/n loss <EMA>, log_every 스텝마다)의 EMA를 곡선 점 구간(앞 점 < 스텝 <= 이 점)에서 평균한 것.
s = s.replace("# H11: make_h11_run.py가 H8b 실행 사본", "# H11 2판(학습 EMA 조건): make_h11_run.py가 H8b 실행 사본", 1)
rep("    h11_smoke_fake_val_loss=None,  # CPU smoke 전용: {점 j: 검증 손실} 덮어쓰기(발산 규칙 경로 점검)\n",
    "    h11_smoke_fake_val_loss=None,  # CPU smoke 전용: {점 j: 검증 손실} 덮어쓰기(발산 규칙 경로 점검)\n"
    "    h11_div_need_train_rise=True,  # H11 2판: 발산 세 규칙 모두 같은 구간 학습 손실 EMA(구간 평균)도 올랐을 때만 멈춤, 아니면 기록만\n"
    "    h11_train_ema_given={'1': 2.3107, '2': 2.1423},  # H11 2판: VM 1(1판 코드)이 곡선 파일에 안 적은 점 1·2의 학습 EMA 구간 평균 = main.log [stage1] 줄 577~3462(6개)·4039~6924(6개) 평균\n"
    "    h11_smoke_fake_train_ema=None,  # CPU smoke 전용: {점 j: 학습 EMA 구간 평균} 덮어쓰기\n")
rep("H8 = dict(frac_auto=None, budget_stop=False)  # H8: 예산 자동 frac·멈춤 기록\n", "H8 = dict(frac_auto=None, budget_stop=False)  # H8: 예산 자동 frac·멈춤 기록\nH11_TRAIN_EMA = []  # H11 2판: Stage 1 (스텝, 학습 손실 EMA), log_every 스텝마다\n")
rep("            if step % log_every == 0:\n", "            if step % log_every == 0:\n                if name == \"stage1\":  # H11 2판\n                    H11_TRAIN_EMA.append((step, float(running)))\n")
rep("""        ba = balanced_accuracy_score(y[val_idx], logits.argmax(1))
        print(f"[stage1-val]""", """        ba = balanced_accuracy_score(y[val_idx], logits.argmax(1))
        _jv = round(step / n_steps * CFG["lora_stage1_eval_points"])  # H11 2판: 이 구간(앞 곡선 점 < 스텝 <= 이 점)의 학습 손실 EMA 평균
        _p0 = max([json.loads(l_)["step"] for l_ in open(WORK_DIR / STAGE1_VAL_FILE) if json.loads(l_).get("n_steps") == n_steps and json.loads(l_)["step"] < step]
                  if (WORK_DIR / STAGE1_VAL_FILE).exists() else [], default=0)
        _ev = [r_ for s_, r_ in H11_TRAIN_EMA if _p0 < s_ <= step]
        _tr = float(np.mean(_ev)) if _ev else None
        _fte = CFG.get("h11_smoke_fake_train_ema")
        if _fte and str(_jv) in _fte:
            _tr = float(_fte[str(_jv)])
        print(f"[stage1-val]""")
rep("val_ba=ba, n_rows=len(val_idx),", "val_ba=ba, n_rows=len(val_idx), train_ema_mean=_tr, train_ema_n=len(_ev), train_ema_from=_p0,")
rep("""            _why = []
            if not math.isfinite(loss) or BAD_LOGITS.get("stage1_val", 0) > 0 or CFG.get("h11_smoke_fake_nan_j") == _j:""",
"""            _why = []
            _trj = {round(k_ / n_steps * CFG["lora_stage1_eval_points"]): _pts[k_].get("train_ema_mean") for k_ in _pts}  # H11 2판
            for _k, _v in (CFG.get("h11_train_ema_given") or {}).items():
                if _trj.get(int(_k)) is None:
                    _trj[int(_k)] = float(_v)
            _js = sorted(_byj)

            def _trup(a_, b_):  # H11 2판: 학습 EMA가 점 b_ -> a_에서 올랐나(값이 없으면 1판처럼 올랐다고 봄, NaN·inf면 오름)
                if not CFG.get("h11_div_need_train_rise"):
                    return True
                ta_, tb_ = _trj.get(a_), _trj.get(b_)
                if ta_ is None or tb_ is None or not math.isfinite(ta_):
                    return True
                return ta_ > tb_
            _rec2 = []
            if not math.isfinite(loss) or BAD_LOGITS.get("stage1_val", 0) > 0 or CFG.get("h11_smoke_fake_nan_j") == _j:""")
rep("""                _why.append(f"검증 손실 {loss} 또는 비정상 로짓 {BAD_LOGITS.get('stage1_val', 0)}행 (NaN·inf)")
            if len(_hist) >= 3 and _hist[-1] > _hist[-2] > _hist[-3]:
                _why.append(f"검증 손실 두 점 연속 오름 {_hist[-3]:.4f} -> {_hist[-2]:.4f} -> {_hist[-1]:.4f}")
            if _j == 4 and 2 in _byj and loss > _byj[2]:
                _why.append(f"50% 점 검증 손실 {loss:.4f} > 25% 점 {_byj[2]:.4f}")
            CHECKS.setdefault("H11_div", {})[str(_j)] = dict(step=step, loss=float(loss), hist=[float(x) for x in _hist], why=_why, ok=not _why)""",
"""                _w = f"검증 손실 {loss} 또는 비정상 로짓 {BAD_LOGITS.get('stage1_val', 0)}행 (NaN·inf)"
                (_why if _trup(_j, _j - 1) else _rec2).append(_w + f" | 학습 EMA 점 {_j - 1} {_trj.get(_j - 1)} -> 점 {_j} {_trj.get(_j)}")
            if len(_hist) >= 3 and _hist[-1] > _hist[-2] > _hist[-3]:
                _w = f"검증 손실 두 점 연속 오름 {_hist[-3]:.4f} -> {_hist[-2]:.4f} -> {_hist[-1]:.4f}"
                (_why if _trup(_js[-1], _js[-3]) else _rec2).append(_w + f" | 학습 EMA 점 {_js[-3]} {_trj.get(_js[-3])} -> 점 {_js[-1]} {_trj.get(_js[-1])}")
            if _j == 4 and 2 in _byj and loss > _byj[2]:
                _w = f"50% 점 검증 손실 {loss:.4f} > 25% 점 {_byj[2]:.4f}"
                (_why if _trup(4, 2) else _rec2).append(_w + f" | 학습 EMA 점 2 {_trj.get(2)} -> 점 4 {_trj.get(4)}")
            if _rec2:
                print(f"H11 발산 점검 점 {_j}: 검증 손실 조건은 맞지만 학습 EMA가 내려가 기록만 하고 계속 (H11 2판): {'; '.join(_rec2)}", flush=True)
            CHECKS.setdefault("H11_div", {})[str(_j)] = dict(step=step, loss=float(loss), hist=[float(x) for x in _hist], why=_why, ok=not _why,
                                                           record_only=_rec2, train_ema={str(k_): v_ for k_, v_ in sorted(_trj.items())})""")
rep("""f"{'계속' if not _why else '멈춤: ' + '; '.join(_why)}", flush=True)""",
    """f"{'계속' if not _why else '멈춤: ' + '; '.join(_why)} | 학습 EMA 구간 평균 {[(k_, None if v_ is None else round(v_, 4)) for k_, v_ in sorted(_trj.items())]}", flush=True)""")
ast.parse(s)
open(dst, "w", encoding="utf-8").write(s)
print(f"{dst} 저장: md5 {hashlib.md5(s.encode()).hexdigest()} | 원본 md5 {SRC_MD5}")
