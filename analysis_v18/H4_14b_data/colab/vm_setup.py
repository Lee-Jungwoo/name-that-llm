# colab exec로 보내는 스크립트 (v18-H4 Colab: v18-H9 colab/vm_setup.py 복사): VM 사양과 패키지 판을 찍고, bitsandbytes가 없으면 설치하고(PC 판 0.50.2를 먼저 시도), 폴더를 만듭니다.
# nf4 커널 차이 참고: PC는 torch 2.15.0+cu132, transformers 5.24.1, bitsandbytes 0.50.2, accelerate 1.16.0. VM 판이 다르면 로그에 그대로 남고, 학습의 첫 VM 이어 하기 점검(±0.02)이 봅니다.
import subprocess


def sh(c):
    r = subprocess.run(c, shell=True, capture_output=True, text=True)
    return (r.stdout + r.stderr)[-3000:]


print(sh("nvidia-smi --query-gpu=name,memory.total,compute_cap --format=csv,noheader; nproc; free -g | sed -n 2p; df -h /content | tail -1; "
         "mkdir -p /content/repo/data/name-that-llm /content/repo/analysis_v4 /content/repo/analysis_v10 "
         "/content/repo/analysis_v18/H4_14b_data /content/repo/out/v18/H4/run_main /content/repo/out/v14/H41/proxy /content/repo/out/v15/R7/proxy "
         "/content/out /content/run /content/up /content/dl /content/models; "
         "python -c 'import bitsandbytes' 2>/dev/null || pip install -q 'bitsandbytes==0.50.2' 2>&1 | tail -2; "
         "python -c 'import bitsandbytes' 2>/dev/null || pip install -q bitsandbytes 2>&1 | tail -2; "
         "python -c 'import torch, transformers, sklearn, numpy, pandas, huggingface_hub, safetensors, accelerate, bitsandbytes, pyarrow; print(\"torch\", torch.__version__, \"cuda\", torch.version.cuda, "
         "\"transformers\", transformers.__version__, \"bitsandbytes\", bitsandbytes.__version__, \"accelerate\", accelerate.__version__, \"sklearn\", sklearn.__version__, "
         "\"numpy\", numpy.__version__, \"pandas\", pandas.__version__, \"pyarrow\", pyarrow.__version__, \"huggingface_hub\", huggingface_hub.__version__, \"safetensors\", safetensors.__version__)'; "
         "echo 'PC 판: torch 2.15.0+cu132 transformers 5.24.1 bitsandbytes 0.50.2 accelerate 1.16.0 sklearn 1.9.1 numpy 2.5.5 pandas 3.1.1 pyarrow 26.0.1'; ls /content"))
