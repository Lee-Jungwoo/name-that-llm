# v18-H8: make_colab.py가 H11 colab/vm_setup.py에서 만듦(경로 + transformers·fla·causal-conv1d 설치).
# colab exec로 보내는 스크립트: VM 사양과 패키지 버전을 찍고, bitsandbytes가 없으면 설치하고, 폴더를 만듭니다. (실험 v15-H8, H6c colab/vm_setup.py 복사. bitsandbytes는 H8에서 안 쓰지만 버전 기록용으로 둠)
import subprocess


def sh(c):
    r = subprocess.run(c, shell=True, capture_output=True, text=True)
    return (r.stdout + r.stderr)[-3000:]


print(sh("nvidia-smi --query-gpu=name,memory.total,compute_cap --format=csv,noheader; nproc; free -g | sed -n 2p; df -h /content | tail -1; "
         "mkdir -p /content/repo/data/name-that-llm /content/repo/data/open-pool /content/repo/analysis_v4 /content/repo/analysis_v10 "
         "/content/repo/analysis_v18/H8_27b /content/repo/out/v18/H8/run_main "
         "/content/out /content/run /content/up /content/dl /content/models; "
         "python -c 'import bitsandbytes' 2>/dev/null || pip install -q 'bitsandbytes==0.50.2' 2>&1 | tail -2 || pip install -q bitsandbytes 2>&1 | tail -2; "
         "python -c 'import bitsandbytes' 2>/dev/null || pip install -q bitsandbytes 2>&1 | tail -2; "
         # v18-H8: Qwen3.5 구조(transformers >= 5.24, 서버 smoke 판 5.24.1)와 선형 어텐션 빠른 길(fla, causal-conv1d)
         "python -c 'import transformers.models.qwen3_5' 2>/dev/null || pip install -q -U 'transformers>=5.24' 2>&1 | tail -2; "
         "python -c 'import fla' 2>/dev/null || pip install -q flash-linear-attention 2>&1 | tail -2; "
         "python -c 'import causal_conv1d' 2>/dev/null || pip install -q --no-build-isolation causal-conv1d 2>&1 | tail -2; "
         "python -c 'import fla, causal_conv1d, transformers.models.qwen3_5; print(\"H8x 빠른 길 fla\", fla.__version__, \"causal_conv1d ok\")' 2>&1 | tail -1; "
         "python -c 'import torch, transformers, sklearn, numpy, pandas, huggingface_hub, safetensors, accelerate, bitsandbytes; print(\"torch\", torch.__version__, \"cuda\", torch.version.cuda, "
         "\"transformers\", transformers.__version__, \"sklearn\", sklearn.__version__, \"numpy\", numpy.__version__, \"pandas\", pandas.__version__, \"huggingface_hub\", huggingface_hub.__version__, "
         "\"safetensors\", safetensors.__version__, \"accelerate\", accelerate.__version__, \"bitsandbytes\", bitsandbytes.__version__)'; ls /content"))
