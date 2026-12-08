"""v18-H8: H11 Colab 도구(analysis_v15/H11_14b_lr1e4_50/colab/)를 이 폴더 colab/로 옮기며 경로·이름만 바꿉니다(원본은 고치지 않음).
바꾸는 것: out/v15/H11 -> out/v18/H8, v15h11 -> v18h8(세션 ntl-v18h8 포함), train_h11_run -> train_h8x_run, h11_gpu_main -> h8x_gpu_main,
몸통 /content/models/Qwen3-14B-Base -> /content/models/Qwen3.8-27B-text32, 폴더 analysis_v15/H11_14b_lr1e4_50 -> analysis_v18/H8_27b.
더해 바꾸는 것: bootstrap.sh의 실행 사본 만들기(make_h8x_run.py), prep_text_ckpt.py 올리기; vm_setup.py에 transformers(Qwen3.5)·fla·causal-conv1d 설치.
vm_get_base.py와 README.md는 이 폴더에 따로 씁니다(덮어쓰지 않음).
사용: python3 make_colab.py"""
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = HERE.parents[1] / "analysis_v15/H11_14b_lr1e4_50/colab"
DST = HERE / "colab"
SUB = [("analysis_v15/H11_14b_lr1e4_50", "analysis_v18/H8_27b"), ("out/v15/H11", "out/v18/H8"), ("v15h11", "v18h8"), ("train_h11_run", "train_h8x_run"),
       ("h11_gpu_main", "h8x_gpu_main"), ("h11_gpu_$MODE", "h8x_gpu_$MODE"), ("/content/models/Qwen3-14B-Base", "/content/models/Qwen3.8-27B-text32"),
       ("[t]rain_h11", "[t]rain_h8x")]


def rep(s, old, new, n=1):
    assert s.count(old) == n, (s.count(old), old[:80])
    return s.replace(old, new)


for f in ("bootstrap.sh", "fetcher.sh", "get_gpu.sh", "pinger.sh", "vm_chain.py", "vm_daemon.py", "vm_handover.py", "vm_launch.py", "vm_setup.py"):
    s = (SRC / f).read_text()
    for a, b in SUB:
        s = s.replace(a, b)
    if f == "bootstrap.sh":
        s = rep(s, '''H8D=$R/analysis_v15/H8_14b_bf16   # H8·H8b 도구(읽기만)
$R/.venv/bin/python $H8D/make_h6c_run.py $H8D/pc_h6/train_h6.py $S/run/train_h6c_run.py || exit 1
$R/.venv/bin/python $H8D/make_h8_run.py $S/run/train_h6c_run.py $S/run/train_h8_run.py || exit 1
$R/.venv/bin/python $H8D/make_h8b_run.py $S/run/train_h8_run.py $S/run/train_h8b_run.py || exit 1
$R/.venv/bin/python $T/../make_h11_run.py $S/run/train_h8b_run.py $S/run/train_h8x_run.py || exit 1
''', '''# v18-H8: 저장소 H11 2판 사본(md5 b50e700c…)에서 make_h8x_run.py로 다시 만들어 저장소 사본과 비교
$R/.venv/bin/python $T/../make_h8x_run.py $R/analysis_v15/H11_14b_lr1e4_50/train_h11_run.py $S/run/train_h8x_run.py || exit 1
''')
        s = rep(s, "for f in vm_daemon.py vm_chain.py vm_get_base.py; do up $T/$f /content/run/$f; done; echo",
                "for f in vm_daemon.py vm_chain.py vm_get_base.py; do up $T/$f /content/run/$f; done; up $T/../prep_text_ckpt.py /content/run/prep_text_ckpt.py; echo  # v18-H8")
        s = "#!/bin/bash\n# v18-H8: make_colab.py가 H11 colab/bootstrap.sh에서 만듦(경로·이름·실행 사본 만들기·prep 올리기만 바꿈).\n" + s.split("\n", 1)[1]
    elif f == "vm_setup.py":
        s = rep(s, '"python -c \'import bitsandbytes\' 2>/dev/null || pip install -q bitsandbytes 2>&1 | tail -2; "\n',
                '"python -c \'import bitsandbytes\' 2>/dev/null || pip install -q bitsandbytes 2>&1 | tail -2; "\n'
                '         # v18-H8: Qwen3.5 구조(transformers >= 5.24, 서버 smoke 판 5.24.1)와 선형 어텐션 빠른 길(fla, causal-conv1d)\n'
                '         "python -c \'import transformers.models.qwen3_5\' 2>/dev/null || pip install -q -U \'transformers>=5.24\' 2>&1 | tail -2; "\n'
                '         "python -c \'import fla\' 2>/dev/null || pip install -q flash-linear-attention 2>&1 | tail -2; "\n'
                '         "python -c \'import causal_conv1d\' 2>/dev/null || pip install -q --no-build-isolation causal-conv1d 2>&1 | tail -2; "\n'
                '         "python -c \'import fla, causal_conv1d, transformers.models.qwen3_5; print(\\"H8x 빠른 길 fla\\", fla.__version__, \\"causal_conv1d ok\\")\' 2>&1 | tail -1; "\n')
        s = "# v18-H8: make_colab.py가 H11 colab/vm_setup.py에서 만듦(경로 + transformers·fla·causal-conv1d 설치).\n" + s
    else:
        s = ("#!/bin/bash\n" if s.startswith("#!/bin/bash") else "") + ("# v18-H8: make_colab.py가 H11 colab/" + f + "에서 만듦(경로·이름만 바꿈).\n") \
            + (s.split("\n", 1)[1] if s.startswith("#!/bin/bash") else s)
    chk = s.replace("analysis_v15/H11_14b_lr1e4_50/train_h11_run.py", "")  # bootstrap이 읽는 H11 원본 사본(의도)
    left = [a for a, _ in SUB if a in chk] + re.findall(r"H11_14b|v15/H11|v15h11|train_h11", chk)
    assert not left, (f, left)
    (DST / f).write_text(s)
    if f.endswith(".sh"):
        (DST / f).chmod(0o755)
    print(f"colab/{f} 씀")
