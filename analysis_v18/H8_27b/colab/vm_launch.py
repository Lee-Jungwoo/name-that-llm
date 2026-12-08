# v18-H8: make_colab.py가 H11 colab/vm_launch.py에서 만듦(경로·이름만 바꿈).
# colab exec로 보내는 스크립트: VM 안에서 vm_chain.py를 nohup으로 시작합니다. 환경 변수 VM_START(필수), MODE(p0|main), STOP_H.
# (실험 v15-H8, H6c colab/vm_launch.py 복사)
import os, subprocess


def sh(c):
    r = subprocess.run(c, shell=True, capture_output=True, text=True)
    return (r.stdout + r.stderr)[-1500:]


# 앞 실행이 남아 있으면 체인과 학습 프로세스를 끝냅니다. 세션 자체의 커널은 건드리지 않습니다.
print(sh("pkill -f '[v]m_chain.py'; pkill -f '[t]rain_h8x_run.py'; sleep 3; ps -eo pid,ppid,cmd | grep -E '[t]rain_h8x|[v]m_chain' | cut -c1-110; "
         "nvidia-smi --query-gpu=memory.used --format=csv,noheader"))
vm_start, mode = os.environ["VM_START"], os.environ.get("MODE", "main")
extra = " ".join(f"{k}={os.environ[k]}" for k in ("STOP_H", "MIN_LEFT_MIN") if k in os.environ)
cmd = (f"cd /content/run && VM_START={vm_start} MODE={mode} {extra} PYTHONUNBUFFERED=1 nohup python vm_chain.py "
       f">> /content/out/chain.log 2>&1 &")
subprocess.Popen(cmd, shell=True, start_new_session=True)
print("started chain MODE", mode, "VM_START", vm_start, "|", extra)
