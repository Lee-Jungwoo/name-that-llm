"""실험 v18-H8 (design.md 2·3·5장): H11 실행 사본 train_h11_run.py(2판, md5 b50e700c…) -> train_h8x_run.py.
학습 수식·탐침 규칙·Stage 2·fp16 점검·이어 하기·표시 줄(== H8 … ==, vm_chain.py가 읽음)은 H11과 같습니다. 바꾸는 것:
  1) 구조 L32Q: Qwen3.8-27B(Qwen3.5 하이브리드) 앞 32층 / 64, 깊이 [2, 5, 7, 9, 14, 19, 24, 32](H11 비율 x 32/27),
     LoRA r16 q·k·v·o(전체 어텐션 8층) + in_proj_qkv·in_proj_z·out_proj(선형 어텐션 24층) = 104개, 학습 파라미터 20,611,090
  2) 몸통 폴더: prep_text_ckpt.py가 만든 텍스트 몸통(Qwen3_5TextModel), 접두·패딩 248044(<|endoftext|>)
  3) 곡선: R23 점 5 BA < 0.5407 − 0.01이면 멈춤(h8_curve_stop), R1′ 점 4 BA < 점 1 BA + 0.04면 멈춤(h8x_exit50_gain), 발산 2판 그대로(given 없음)
  4) 예산: GPU 상한 16시간 -> main_budget_h 14.0, 넘으면 BUDGET STOP(0.7로 줄이지 않음)
  5) 이름·경로: tag v18h8, out/v18/H8/, h8x_gpu_main.json. 선형 어텐션 빠른 길(fla·causal_conv1d) 유무를 T2에 기록
사용: make_h8x_run.py [<train_h11_run.py> <실행 사본 .py>]"""
import ast
import hashlib
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
src = sys.argv[1] if len(sys.argv) > 1 else str(HERE.parents[1] / "analysis_v15/H11_14b_lr1e4_50/train_h11_run.py")
dst = sys.argv[2] if len(sys.argv) > 2 else str(HERE / "train_h8x_run.py")
s = open(src, encoding="utf-8").read()
SRC_MD5 = hashlib.md5(s.encode()).hexdigest()
assert SRC_MD5 == "b50e700c87f06a29bde497f464ecc349", f"train_h11_run.py가 H11 2판과 다릅니다: {SRC_MD5}"


def rep(old, new, count=1):
    global s
    assert s.count(old) == count, (s.count(old), old[:90])
    s = s.replace(old, new)


s = ("# H8x(v18-H8): make_h8x_run.py가 H11 2판 실행 사본(md5 " + SRC_MD5 + ")에서 만듦. Qwen3.8-27B 앞 32층(L32Q), "
     "R23·R1′ 출구, 예산 14.0시간. 직접 고치지 마세요.\n" + s)
rep('ap.add_argument("--struct", choices=["L18A", "L27A"], default="L27A")',
    'ap.add_argument("--struct", choices=["L18A", "L27A", "L32Q"], default="L32Q")  # H8x: 기본 L32Q')
rep('''                                n_trainable=14974994, missing=0, unexpected=13 * 11 + 1)),
}''', '''                                n_trainable=14974994, missing=0, unexpected=13 * 11 + 1)),
    # H8x (v18-H8 design.md 2장): Qwen3.8-27B 텍스트 몸통(prep_text_ckpt.py, 앞 32층만 든 폴더) 앞 32층 = 선형 어텐션 24 + 전체 어텐션 8.
    #     LoRA: 선형층 in_proj_qkv 16 x (5120 + 10240) + in_proj_z 16 x (5120 + 6144) + out_proj 16 x (6144 + 5120) = 606,208 x 24
    #           전체층 q 16 x (5120 + 12288) + k·v 16 x (5120 + 1024) x 2 + o 16 x (6144 + 5120) = 655,360 x 8
    #     = 14,548,992 + 5,242,880 + LayerNorm 10,240 x 8 + 머리 5,120 x 8 x 18 + 18 = 20,611,090. 폴더에 앞 32층만 있어 남는 키 0
    "L32Q": dict(keep_layers=32, depths=[2, 5, 7, 9, 14, 19, 24, 32], echo_input=True,
                 lora_targets=["q_proj", "k_proj", "v_proj", "o_proj", "in_proj_qkv", "in_proj_z", "out_proj"],
                 h3_expect=dict(model_type="qwen3_5_text", hidden_size=5120, num_hidden_layers=64, keep=32, n_linear4bit=0, n_lora=104,
                                n_trainable=20611090, missing=0, unexpected=0)),
}''')
rep('os.environ.setdefault("NTL_WORK", str(ROOT / "out/v15/H11/run_main"))  # H11', 'os.environ.setdefault("NTL_WORK", str(ROOT / "out/v18/H8/run_main"))  # H8x')
rep('os.environ.setdefault("NTL_BASE_MODEL", "/content/models/Qwen3-14B-Base")  # H6c: VM에서 받은 공식 원본 (revision 0b0bd373)',
    'os.environ.setdefault("NTL_BASE_MODEL", "/content/models/Qwen3.8-27B-text32")  # H8x: 공식 Qwen/Qwen3.8-27B(rev 37561816) 조각에서 prep_text_ckpt.py로 뽑은 앞 32층')
rep('os.environ.setdefault("NTL_OUT", str(ROOT / "out/v15/H11"))  # H11:', 'os.environ.setdefault("NTL_OUT", str(ROOT / "out/v18/H8"))  # H8x:')
rep('    bos_id=151643,               # H3:', '    bos_id=248044,               # H8x: Qwen3.8 <|endoftext|> (BOS 안 붙음, config bos·eos 248044). H3:')
rep('    pad_id=151643,               # H3:', '    pad_id=248044,               # H8x: Qwen3.8 pad_token. H3:')
rep('    main_budget_h=9.0,           # H11:', '    main_budget_h=14.0,          # H8x: GPU 상한 16시간 - VM 준비 몫 2.0시간 (v18-H8 design.md 4.2). H11:')
rep('    lora_file_tag="v15h11",      # H11:', '    lora_file_tag="v18h8",       # H8x:')
rep("    h8_curve_stop={'2': 0.4537, '4': 0.4741, 'margin': 0.03},  # H8:",
    "    h8_curve_stop={'5': 0.5407, 'margin': 0.01},  # H8x R23: 점 5(62.5%) BA < H11 같은 점 0.5407 − 0.01 = 0.5307이면 멈춤. H8:")
rep("    h11_curve_record_only=['2', '4'],  # H11:", "    h11_curve_record_only=[],    # H8x: 기록만 하는 기준 점 없음(R23 점 5는 멈춤). H11:")
rep("    h11_train_ema_given={'1': 2.3107, '2': 2.1423},  # H11 2판:",
    "    h8x_exit50_gain=0.04,        # H8x R1′: 점 4(50%) BA < 점 1(12.5%) BA + 이 값이면 멈춤\n"
    "    h8x_smoke_fake_ba=None,      # CPU smoke 전용: {점 j: BA} 덮어쓰기(R23·R1′ 경로 점검)\n"
    "    h11_train_ema_given=None,    # H8x: 처음부터 학습(옛 VM 값 없음). H11 2판:")
rep('GPU_JSON = OUT_DIR / "h11_gpu_main.json"  # H11', 'GPU_JSON = OUT_DIR / "h8x_gpu_main.json"  # H8x')
rep('print(f"== H8 시작 (H11: 14B 앞 {CFG[\'keep_layers\']}층 깊이 {CFG[\'depths\']}, 곡선은 기록만·발산 멈춤,',
    'print(f"== H8 시작 (H8x: Qwen3.8-27B 앞 {CFG[\'keep_layers\']}층 깊이 {CFG[\'depths\']}, R23·R1′ 출구·발산 멈춤,')
rep('ATTN_T, MLP_T = ("q_proj", "k_proj", "v_proj", "o_proj"), ("gate_proj", "up_proj", "down_proj")',
    'ATTN_T, MLP_T = ("q_proj", "k_proj", "v_proj", "o_proj", "in_proj_qkv", "in_proj_z", "out_proj"), ("gate_proj", "up_proj", "down_proj")  # H8x: 선형 어텐션 자리도 attention 쪽')
# 선형 어텐션 빠른 길 기록 (T2)
rep('''    check_backbone_config(info)
''', '''    check_backbone_config(info)
    import importlib.util as _iu  # H8x: 선형 어텐션 빠른 길(없으면 transformers의 torch 대체 길, 느림 -> 예산 점검이 멈춤)
    _fp = {m_: _iu.find_spec(m_) is not None for m_ in ("fla", "causal_conv1d", "kernels")}
    CHECKS["T2"]["h8x_fast_path"] = _fp
    print(f"H8x 선형 어텐션 빠른 길: {_fp} (fla·causal_conv1d가 없으면 torch 대체 길)", flush=True)
''')
# smoke 전용 BA 덮어쓰기 + R1′ 50% 출구
rep('''        ba = balanced_accuracy_score(y[val_idx], logits.argmax(1))
''', '''        ba = balanced_accuracy_score(y[val_idx], logits.argmax(1))
        _fb = CFG.get("h8x_smoke_fake_ba")  # H8x: CPU smoke 전용, 본 실행은 None
        if _fb and str(round(step / n_steps * CFG["lora_stage1_eval_points"])) in _fb:
            ba = float(_fb[str(round(step / n_steps * CFG["lora_stage1_eval_points"]))])
''')
rep('''        _cs = CFG.get("h8_curve_stop")  # H8: design.md 5장
''', '''        _g50 = CFG.get("h8x_exit50_gain")  # H8x R1′ (v18-H8 design.md 5장): 점 4 BA < 점 1 BA + 0.04면 멈춤
        if _g50 is not None and round(step / n_steps * CFG["lora_stage1_eval_points"]) == 4:
            _b1 = [json.loads(l_) for l_ in open(WORK_DIR / STAGE1_VAL_FILE)]
            _b1 = [d_["val_ba"] for d_ in _b1 if d_.get("n_steps") == n_steps and round(d_["step"] / n_steps * CFG["lora_stage1_eval_points"]) == 1]
            if not _b1:
                print("H8x R1′ 50% 출구: 점 1 BA가 곡선 파일에 없음 -> 기록만 하고 계속", flush=True)
            else:
                _thr50 = round(_b1[-1] + _g50, 4)
                _ok50 = bool(ba >= _thr50)
                CHECKS["H8x_exit50"] = dict(step=step, ba=float(ba), ba1=float(_b1[-1]), thr=_thr50, ok=_ok50)
                print(f"H8x R1′ 50% 출구: 점 4 BA {ba:.4f} vs 점 1 BA {_b1[-1]:.4f} + {_g50} = {_thr50:.4f} -> {'계속' if _ok50 else '멈춤'}", flush=True)
                if not _ok50:
                    save_gpu_json()
                    print(f"== H8 CURVE STOP == H8x R1′ 점 4 BA {ba:.4f} < {_thr50:.4f} (점 1 {_b1[-1]:.4f} + {_g50}). 이어 하지 않습니다(v18-H8 design.md 5장). | {elapsed()}", flush=True)
                    sys.exit(6)
        _cs = CFG.get("h8_curve_stop")  # H8: design.md 5장
''')
ast.parse(s)
open(dst, "w", encoding="utf-8").write(s)
print(f"{dst} 씀: md5 {hashlib.md5(s.encode()).hexdigest()}, {s.count(chr(10))}줄 (원본 {SRC_MD5})")
