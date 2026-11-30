# colab exec로 보내는 스크립트: VM 사양과 패키지 버전을 찍고 폴더를 만듭니다. (v12-H8: v12-H5 vm_setup.py에 huggingface_hub·pandas 버전 추가)
import subprocess


def sh(c):
    r = subprocess.run(c, shell=True, capture_output=True, text=True)
    return (r.stdout + r.stderr)[-3000:]


print(sh("nvidia-smi --query-gpu=name,memory.total --format=csv,noheader; nproc; free -g | sed -n 2p; df -h /content | tail -1; "
         "python -c 'import torch, transformers, sklearn, numpy; print(\"torch\", torch.__version__, \"transformers\", transformers.__version__, "
         "\"sklearn\", sklearn.__version__, \"numpy\", numpy.__version__)'; "
         "python -c 'import huggingface_hub, pandas; print(\"huggingface_hub\", huggingface_hub.__version__, \"pandas\", pandas.__version__)'; "
         "mkdir -p /content/data/name-that-llm /content/data/open-pool /content/out /content/run /content/up /content/dl; ls /content"))
