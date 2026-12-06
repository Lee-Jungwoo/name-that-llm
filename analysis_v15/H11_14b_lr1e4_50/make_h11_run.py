"""실험 v15-H11 (design.md): H8b 실행 사본 train_h8b_run.py -> train_h11_run.py.
학습 설정(lr 1e-4, warmup 10%, 데이터·배치·탐침·fp16 점검)은 H8b와 같습니다. 바꾸는 것:
  1) 곡선 멈춤: 25% 점(j = 2)은 기록만, 50% 점(j = 4)에서만 H3m 0.4741 - 0.03 = 0.4441 미만이면 멈춤 (h11_curve_record_only)
  2) 예산: GPU 합 8시간 -> main_budget_h 7.0, 넘으면 stage1_frac 0.7로 바꾸지 않고 멈춤(h8_frac_fallback None, 종료 코드 5)
  3) 이름·경로: tag v15h11, out/v15/H11/, h11_gpu_main.json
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


s = "# H11: make_h11_run.py가 H8b 실행 사본(md5 " + SRC_MD5 + ")에서 만듦. 25% 점 기록만·50% 점에서만 멈춤 판단, 예산 7.0시간. 직접 고치지 마세요.\n" + s
rep('os.environ.setdefault("NTL_WORK", str(ROOT / "out/v15/H8b/run_main"))  # H8b', 'os.environ.setdefault("NTL_WORK", str(ROOT / "out/v15/H11/run_main"))  # H11')
rep('os.environ.setdefault("NTL_OUT", str(ROOT / "out/v15/H8b"))  # H8b:', 'os.environ.setdefault("NTL_OUT", str(ROOT / "out/v15/H11"))  # H11:')
rep('GPU_JSON = OUT_DIR / "h8b_gpu_main.json"  # H8b', 'GPU_JSON = OUT_DIR / "h11_gpu_main.json"  # H11')
rep('    lora_file_tag="v15h8b",      # H8b:', '    lora_file_tag="v15h11",      # H11:')
rep('    main_budget_h=18.5,          # H8:', '    main_budget_h=7.0,           # H11: GPU 합 8시간 - VM 준비 몫 1.0시간 (H11 design.md 4장). H8:')
rep('    h8_frac_fallback=0.7,        # H8:', '    h8_frac_fallback=None,       # H11: 0.7로 줄이지 않음(학습 설정을 H8b와 같게), 넘으면 BUDGET STOP. H8:')
rep("(design.md 5장)\n    h8_rows_md5=",
    "(design.md 5장)\n"
    "    h11_curve_record_only=['2'],  # H11: 이 점(25%)은 기준 아래여도 기록만 하고 멈추지 않음. 50% 점(4)에서만 판단 (H11 design.md 5장)\n    h8_rows_md5=")
rep('''            _ok = bool(ba >= _thr)
            print(f"H8 곡선 점검 점 {_j}''', '''            _ok = bool(ba >= _thr)
            _rec = str(_j) in (CFG.get("h11_curve_record_only") or [])  # H11
            print(f"H8 곡선 점검 점 {_j}''')
rep('''f"-> {'계속' if _ok else '멈춤'}", flush=True)''', '''f"-> {'계속' if _ok else ('기준 아래, 기록만 하고 계속 (H11: 이 점에서는 멈추지 않음)' if _rec else '멈춤')}", flush=True)''')
rep('h3m=_cs[str(_j)], thr=_thr, ok=_ok)', 'h3m=_cs[str(_j)], thr=_thr, ok=_ok, record_only=_rec)')
rep('            if not _ok:\n                save_gpu_json()\n                print(f"== H8 CURVE STOP ==',
    '            if not _ok and not _rec:  # H11: 기록만 하는 점에서는 멈추지 않음\n                save_gpu_json()\n                print(f"== H8 CURVE STOP ==')
rep('print(f"== H8 시작 (H8b: Stage 1 lr', 'print(f"== H8 시작 (H11: 곡선 멈춤은 50% 점만, 예산 {CFG[\'main_budget_h\']}시간) (H8b: Stage 1 lr')
ast.parse(s)
open(dst, "w", encoding="utf-8").write(s)
print(f"{dst} 저장: md5 {hashlib.md5(s.encode()).hexdigest()} | 원본 md5 {SRC_MD5}")
