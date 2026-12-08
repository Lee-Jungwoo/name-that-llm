"""실험 v18-H9 (design.md, S1 msg_2713d2f89c07): v17-H1 실행 사본 train_v17h1_run.py -> train_v18h9_run.py. 14B 앞 27층 셋째 epoch.
v17-H1과 같은 레시피(lr 5e-5·warmup 5%·탐침 안 함·Stage 1 예산 8.0h·R17 발산 규칙·Stage 2 fold 0~4 시드 42)에서 바꾸는 것은 시작점과 그에 딸린 것뿐입니다:
  - 시작 가중치: V17H1 Stage 1 끝 가중치 out/v17/H1/run_main/ntl_lora_v17h1_stage1.pt (md5 2870ce63…, H11 + 둘째 epoch).
  - 시작 점검 기대: V17H1 100% 점(fold 0 540행 검증 손실 1.0191, BA 0.6222) ±0.02.
  - Stage 1 배치 순서 seed 43 -> 44 (= H11 seed 42 + epoch 2, 셋째 epoch 순서).
  - 실패 기준: Stage 1 끝 fold 0 검증 손실 > V17H1 끝 1.0191이면 Stage 2를 하지 않음(종료 코드 6).
  - probe.json: V17H1 작업 폴더의 것(= H11 probe.json, md5 a6b4f076…, P3 8 x 1 checkpointing).
  - 이름·경로: tag v18h9, out/v18/H9/, v18h9_gpu_main.json. 기능 이름 v17_*·표시 줄 "v17-H1 …"·"== H8 … =="·"H11 발산 점검"은 Colab 도구와 smoke가 읽으므로 그대로
    (줄 문구의 비교 대상만 "H11 끝" -> "앞 epoch 끝").
사용: make_v18h9_run.py [<train_v17h1_run.py> <실행 사본 .py>]
"""
import ast
import hashlib
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
src = sys.argv[1] if len(sys.argv) > 1 else str(HERE.parents[1] / "analysis_v17/H1_14b_ep2/train_v17h1_run.py")
dst = sys.argv[2] if len(sys.argv) > 2 else str(HERE / "train_v18h9_run.py")
s = open(src, encoding="utf-8").read()
SRC_MD5 = hashlib.md5(s.encode()).hexdigest()
assert SRC_MD5 == "5139221fcc9449a5afb1a3c74b1f77f1", f"train_v17h1_run.py가 v17-H1 판과 다릅니다: {SRC_MD5}"


def rep(old, new, count=1):
    global s
    assert s.count(old) == count, (s.count(old), old[:90])
    s = s.replace(old, new)


s = ("# v18-H9: make_v18h9_run.py가 v17-H1 실행 사본(md5 " + SRC_MD5 + ")에서 만듦. V17H1 Stage 1 끝 가중치에서 이어 셋째 epoch, 같은 레시피. "
     "직접 고치지 마세요.\n" + s)
# ---- 시작점 ----
rep('    v17_init_path="out/v15/H11/run_main/ntl_lora_v15h11_stage1.pt",  # v17-H1:',
    '    v17_init_path="out/v17/H1/run_main/ntl_lora_v17h1_stage1.pt",  # v18-H9: V17H1 Stage 1 끝(셋째 epoch 시작점). v17-H1:')
rep('    v17_init_md5="6b21c110660e17339145856696640665",  # v17-H1:',
    '    v17_init_md5="2870ce631362d9044d1a2746fd5719e4",  # v18-H9: V17H1 stage1.pt md5. v17-H1:')
rep('    v17_init_expect={"loss": 1.0999, "ba": 0.5741, "tol": 0.02},  # v17-H1:',
    '    v17_init_expect={"loss": 1.0191, "ba": 0.6222, "tol": 0.02},  # v18-H9: V17H1 100% 점. v17-H1:')
rep('    v17_probe_path="out/v15/H11/run_main/probe.json",  # v17-H1:',
    '    v17_probe_path="out/v17/H1/run_main/probe.json",  # v18-H9: V17H1 작업 폴더의 probe.json(= H11 것, md5 같음). v17-H1:')
rep('    v17_stage1_batch_seed=43,    # v17-H1:', '    v17_stage1_batch_seed=44,    # v18-H9: H11 42 + epoch 2. v17-H1:')
rep('    v17_stage1_end_max_loss=1.0999,  # v17-H1 실패 기준:',
    '    v17_stage1_end_max_loss=1.0191,  # v18-H9 실패 기준: V17H1 끝 1.0191 (design.md 5장). v17-H1 실패 기준:')
# ---- 이름·경로 ----
rep('os.environ.setdefault("NTL_WORK", str(ROOT / "out/v17/H1/run_main"))  # v17-H1', 'os.environ.setdefault("NTL_WORK", str(ROOT / "out/v18/H9/run_main"))  # v18-H9')
rep('os.environ.setdefault("NTL_OUT", str(ROOT / "out/v17/H1"))  # v17-H1:', 'os.environ.setdefault("NTL_OUT", str(ROOT / "out/v18/H9"))  # v18-H9:')
rep('GPU_JSON = OUT_DIR / "v17h1_gpu_main.json"  # v17-H1', 'GPU_JSON = OUT_DIR / "v18h9_gpu_main.json"  # v18-H9')
rep('    lora_file_tag="v17h1",       # v17-H1:', '    lora_file_tag="v18h9",       # v18-H9:')
rep('print(f"== H8 시작 (v17-H1:', 'print(f"== H8 시작 (v18-H9 셋째 epoch) (v17-H1:')
# ---- 줄 문구: 비교 대상 ----
rep("vs H11 끝 {CFG['v17_stage1_end_max_loss']}", "vs 앞 epoch 끝 {CFG['v17_stage1_end_max_loss']}")
rep("> H11 끝 {CFG['v17_stage1_end_max_loss']}", "> 앞 epoch 끝 {CFG['v17_stage1_end_max_loss']}")
ast.parse(s)
open(dst, "w", encoding="utf-8").write(s)
print("만듦", dst, hashlib.md5(s.encode()).hexdigest())
