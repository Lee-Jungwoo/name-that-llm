"""실험 v15-H8b (S1 msg_6a47aa903c86, design.md 10장): H8 실행 사본 train_h8_run.py -> train_h8b_run.py.
바꾸는 것은 Stage 1 lr 2e-4 -> 1e-4, Stage 1 warmup 5% -> 10%(Stage 2 warmup은 5% 그대로)와 이름·경로(tag v15h8b, out/v15/H8b/, h8b_gpu_main.json)뿐입니다.
표시 줄("== H8 ... ==")과 그 밖 설정(탐침, 곡선 멈춤 기준, 예산, fp16 점검)은 H8 그대로입니다.
사용: make_h8b_run.py [<train_h8_run.py> <실행 사본 .py>]
"""
import ast
import hashlib
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
src = sys.argv[1] if len(sys.argv) > 1 else str(HERE / "train_h8_run.py")
dst = sys.argv[2] if len(sys.argv) > 2 else str(HERE / "train_h8b_run.py")
s = open(src, encoding="utf-8").read()
SRC_MD5 = hashlib.md5(s.encode()).hexdigest()
assert SRC_MD5 == "f2a4da4177f2e144846d6b16df537617", f"train_h8_run.py가 H8 판(커밋 c870afa)과 다릅니다: {SRC_MD5}"


def rep(old, new, count=1):
    global s
    assert s.count(old) == count, (s.count(old), old[:90])
    s = s.replace(old, new)


s = "# H8b: make_h8b_run.py가 H8 실행 사본(md5 " + SRC_MD5 + ")에서 만듦. Stage 1 lr 1e-4·warmup 10%. 직접 고치지 마세요.\n" + s
rep('os.environ.setdefault("NTL_WORK", str(ROOT / "out/v15/H8/run_main"))  # H8', 'os.environ.setdefault("NTL_WORK", str(ROOT / "out/v15/H8b/run_main"))  # H8b')
rep('os.environ.setdefault("NTL_OUT", str(ROOT / "out/v15/H8"))  # H8:', 'os.environ.setdefault("NTL_OUT", str(ROOT / "out/v15/H8b"))  # H8b:')
rep('GPU_JSON = OUT_DIR / "h8_gpu_main.json"  # H8', 'GPU_JSON = OUT_DIR / "h8b_gpu_main.json"  # H8b')
rep('    lora_file_tag="v15h8",       # H8:', '    lora_file_tag="v15h8b",      # H8b:')
rep('    stage1_epochs=1, stage1_lr=2e-4,', '    stage1_epochs=1, stage1_lr=1e-4,  # H8b: 2e-4 -> 1e-4 (design.md 10장)\n    h8b_stage1_warmup_frac=0.10,  # H8b: Stage 1 warmup 5% -> 10% (Stage 2는 5% 그대로)')
rep('    warmup = max(1, n_steps // 20)',
    '    warmup = max(1, int(n_steps * CFG["h8b_stage1_warmup_frac"])) if name == "stage1" and CFG.get("h8b_stage1_warmup_frac") else max(1, n_steps // 20)  # H8b')
rep('print(f"== H8 시작 (Colab 실행 사본, 백본 bf16,', 'print(f"== H8 시작 (H8b: Stage 1 lr {CFG[\'stage1_lr\']}, warmup {CFG[\'h8b_stage1_warmup_frac\']:.0%}) (Colab 실행 사본, 백본 bf16,')
ast.parse(s)
open(dst, "w", encoding="utf-8").write(s)
print(f"{dst} 저장: md5 {hashlib.md5(s.encode()).hexdigest()} | 원본 md5 {SRC_MD5}")
