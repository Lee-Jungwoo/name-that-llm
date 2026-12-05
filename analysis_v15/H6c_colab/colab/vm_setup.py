# colab exec로 보내는 스크립트: VM 사양과 패키지 버전을 찍고, bitsandbytes가 없으면 설치하고, 폴더를 만듭니다. (실험 v15-H6c, v15-R10 colab/vm_setup.py 틀)
import subprocess


def sh(c):
    r = subprocess.run(c, shell=True, capture_output=True, text=True)
    return (r.stdout + r.stderr)[-3000:]


print(sh("nvidia-smi --query-gpu=name,memory.total,compute_cap --format=csv,noheader; nproc; free -g | sed -n 2p; df -h /content | tail -1; "
         "mkdir -p /content/repo/data/name-that-llm /content/repo/data/open-pool /content/repo/analysis_v4 /content/repo/analysis_v10 "
         "/content/repo/analysis_v15/H6c_colab /content/repo/out/v12/H6/stage1 /content/repo/out/v15/H6c/run_p0 /content/repo/out/v15/H6c/run_main "
         "/content/out /content/run /content/up /content/dl /content/models; "
         "python -c 'import bitsandbytes' 2>/dev/null || pip install -q 'bitsandbytes==0.50.2' 2>&1 | tail -2 || pip install -q bitsandbytes 2>&1 | tail -2; "
         "python -c 'import bitsandbytes' 2>/dev/null || pip install -q bitsandbytes 2>&1 | tail -2; "
         "python -c 'import torch, transformers, sklearn, numpy, pandas, huggingface_hub, safetensors, accelerate, bitsandbytes; print(\"torch\", torch.__version__, \"cuda\", torch.version.cuda, "
         "\"transformers\", transformers.__version__, \"sklearn\", sklearn.__version__, \"numpy\", numpy.__version__, \"pandas\", pandas.__version__, \"huggingface_hub\", huggingface_hub.__version__, "
         "\"safetensors\", safetensors.__version__, \"accelerate\", accelerate.__version__, \"bitsandbytes\", bitsandbytes.__version__)'; ls /content"))
