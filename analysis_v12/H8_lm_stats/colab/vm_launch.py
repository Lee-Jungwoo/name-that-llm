# colab exec로 보내는 스크립트: VM 안에서 vm_run.py(lm_tokens.py 한 번)를 nohup으로 시작합니다. (v12-H8, v12-H5 vm_launch.py에서 고침)
# 환경 변수: VM_START(필수, VM을 잡은 유닉스 시각).
import os, subprocess
vm_start = os.environ["VM_START"]


def sh(c):
    r = subprocess.run(c, shell=True, capture_output=True, text=True)
    return (r.stdout + r.stderr)[-1500:]


# 앞 실행이 남아 있으면 끝냅니다(GPU를 잡고 있음). 세션 자체의 커널은 건드리지 않습니다.
print(sh("pkill -9 -f '[v]m_run.py'; pkill -9 -f '[l]m_tokens.py'; sleep 3; ps -eo pid,cmd | grep -E '[v]m_run|[l]m_tokens' | cut -c1-110; "
         "nvidia-smi --query-gpu=memory.used --format=csv,noheader"))
os.makedirs("/content/out", exist_ok=True)
if os.path.exists("/content/out/chain.log"):
    os.replace("/content/out/chain.log", f"/content/out/chain.log.{int(os.path.getmtime('/content/out/chain.log'))}")
subprocess.Popen(f"cd /content/run && VM_START={vm_start} nohup python vm_run.py > /content/out/chain.log 2>&1 &", shell=True, start_new_session=True)
print("started run VM_START=" + vm_start)
