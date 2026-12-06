"""실험 v16-H4 (design.md, S1 msg_d3884bed4a74): v15-H11 실행 사본 train_h11_run.py -> train_h4_run.py.
H11과 한 글자도 같은 설정에서 바꾸는 것은 seed 하나: 42 -> 1042 (CFG seed = Stage 1 배치 순서·LoRA 초기값·np 난수, Stage 2 시드 lora_stage2_seed(s)).
fold 분할은 analysis_v4/oof_v4.npz의 fold(seed와 무관)라 H11과 같습니다. 탐침 후보 측정 배치(seed + 1000)도 따라 바뀌지만 고르는 규칙은 같습니다.
그 밖은 이름·경로만: tag v16h4, out/v16/H4/, h4_gpu_main.json. 표시 줄("== H8 ... ==")과 H11 줄 문구는 Colab 도구(vm_chain.py)·기록이 읽으므로 그대로.
사용: make_h4_run.py [<train_h11_run.py> <실행 사본 .py>]
"""
import ast
import hashlib
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
src = sys.argv[1] if len(sys.argv) > 1 else str(HERE.parents[1] / "analysis_v15/H11_14b_lr1e4_50/train_h11_run.py")
dst = sys.argv[2] if len(sys.argv) > 2 else str(HERE / "train_h4_run.py")
s = open(src, encoding="utf-8").read()
SRC_MD5 = hashlib.md5(s.encode()).hexdigest()
assert SRC_MD5 == "2f914f626364e74131de4b05ae36c894", f"train_h11_run.py가 H11 판과 다릅니다: {SRC_MD5}"


def rep(old, new, count=1):
    global s
    assert s.count(old) == count, (s.count(old), old[:90])
    s = s.replace(old, new)


s = "# v16-H4: make_h4_run.py가 H11 실행 사본(md5 " + SRC_MD5 + ")에서 만듦. H11과 같고 seed만 1042. 직접 고치지 마세요.\n" + s
rep('    seed=42,\n', '    seed=1042,                   # v16-H4: 42 -> 1042 (Stage 1 배치 순서·LoRA 초기값)\n')
rep('    lora_stage2_seed=42,         #', '    lora_stage2_seed=1042,       # v16-H4: 42 -> 1042.')
rep('lora_stage2_seeds=[42]', 'lora_stage2_seeds=[1042]', count=3)  # CFG 기본값과 p0·main 단계 덮어쓰기 셋
rep('os.environ.setdefault("NTL_WORK", str(ROOT / "out/v15/H11/run_main"))  # H11', 'os.environ.setdefault("NTL_WORK", str(ROOT / "out/v16/H4/run_main"))  # v16-H4')
rep('os.environ.setdefault("NTL_OUT", str(ROOT / "out/v15/H11"))  # H11:', 'os.environ.setdefault("NTL_OUT", str(ROOT / "out/v16/H4"))  # v16-H4:')
rep('GPU_JSON = OUT_DIR / "h11_gpu_main.json"  # H11', 'GPU_JSON = OUT_DIR / "h4_gpu_main.json"  # v16-H4')
rep('    lora_file_tag="v15h11",      # H11:', '    lora_file_tag="v16h4",       # v16-H4:')
rep("print(f\"== H8 시작 (H11:", "print(f\"== H8 시작 (v16-H4: seed {CFG['seed']}, Stage 2 시드 {CFG['lora_stage2_seeds']}) (H11:")
ast.parse(s)
open(dst, "w", encoding="utf-8").write(s)
print("만듦", dst, hashlib.md5(s.encode()).hexdigest())
