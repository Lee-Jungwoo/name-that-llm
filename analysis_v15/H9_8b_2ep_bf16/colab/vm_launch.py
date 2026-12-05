# colab exec로 보내는 스크립트: VM 안에서 vm_chain.py를 nohup으로 시작합니다. 환경 변수 VM_START(필수), STOP_H, H9_GPU_USED_H, H9_STOP_AFTER_EP1, H9_FOLD_MIN.
# (v15-R9b colab/vm_launch.py 복사: v15-H9)
import os, subprocess


def sh(c):
    r = subprocess.run(c, shell=True, capture_output=True, text=True)
    return (r.stdout + r.stderr)[-1500:]


# 앞 실행이 남아 있으면 체인과 학습 프로세스(GPU를 잡고 있음)를 함께 끝냅니다. 세션 자체의 커널은 건드리지 않습니다.
print(sh("pkill -f '[v]m_chain.py'; pkill -9 -f '[t]rain_h9_run.py'; sleep 3; "
         "ps -eo pid,ppid,cmd | grep -E '[t]rain_h9_run|[v]m_chain' | cut -c1-110; nvidia-smi --query-gpu=memory.used --format=csv,noheader"))
vm_start = os.environ["VM_START"]
extra = " ".join(f"{k}={os.environ[k]}" for k in ("STOP_H", "H9_GPU_USED_H", "H9_STOP_AFTER_EP1", "H9_FOLD_MIN") if k in os.environ)
cmd = f"cd /content/run && VM_START={vm_start} {extra} PYTHONUNBUFFERED=1 nohup python vm_chain.py >> /content/out/chain.log 2>&1 &"
subprocess.Popen(cmd, shell=True, start_new_session=True)
print("started chain VM_START", vm_start, extra)
