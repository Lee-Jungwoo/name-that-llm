# colab exec로 보내는 스크립트: VM 사양과 패키지 버전을 찍고 폴더를 만듭니다. (v15-R3 colab/vm_setup.py 복사, 폴더만 바꿈: v15-R10)
import subprocess


def sh(c):
    r = subprocess.run(c, shell=True, capture_output=True, text=True)
    return (r.stdout + r.stderr)[-3000:]


print(sh("nvidia-smi --query-gpu=name,memory.total --format=csv,noheader; nproc; lscpu | grep -E 'Model name|Flags' | cut -c1-160; free -g | sed -n 2p; df -h /content | tail -1; "
         "python -c 'import torch, transformers, sklearn, numpy, huggingface_hub, safetensors; print(\"torch\", torch.__version__, \"transformers\", transformers.__version__, "
         "\"sklearn\", sklearn.__version__, \"numpy\", numpy.__version__, \"huggingface_hub\", huggingface_hub.__version__, \"safetensors\", safetensors.__version__)'; "
         "mkdir -p /content/data/name-that-llm /content/data/open-pool /content/data/r10 /content/out/R10 /content/run /content/up /content/dl /content/models; ls /content"))
