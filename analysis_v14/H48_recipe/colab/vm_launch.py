# colab exec로 보내는 스크립트: VM 안에서 vm_chain.py를 nohup으로 시작합니다. 환경 변수 VM_START(필수), CHAIN(기본 H48_42,H48_43,C0_42,C0_43).
# (v14-H12 colab/vm_launch.py 복사: v14-H48)
import os, subprocess


def sh(c):
    r = subprocess.run(c, shell=True, capture_output=True, text=True)
    return (r.stdout + r.stderr)[-1500:]


# 앞 실행이 남아 있으면 체인·papermill과 그 자식(노트북 커널, GPU를 잡고 있음)을 함께 끝냅니다. 세션 자체의 커널은 건드리지 않습니다.
print(sh("pkill -f '[v]m_chain.py'; for p in $(pgrep -f '[p]apermill'); do pkill -9 -P $p; kill -9 $p; done; sleep 3; "
         "ps -eo pid,ppid,cmd | grep -E '[p]apermill|[k]ernel_launcher|[v]m_chain' | cut -c1-110; nvidia-smi --query-gpu=memory.used --format=csv,noheader"))
print(sh("python -c 'import papermill' 2>&1 || pip install -q papermill 2>&1 | tail -2; python -c 'import papermill; print(papermill.__version__)'"))
vm_start, chain = os.environ["VM_START"], os.environ.get("CHAIN", "H48_42,H48_43,C0_42,C0_43")
extra = " ".join(f"{k}={os.environ[k]}" for k in ("STOP_H", "MIN_LEFT_MIN", "FULL_MIN_LEFT_MIN", "STAGE") if k in os.environ)
cmd = (f"cd /content/run && VM_START={vm_start} CHAIN={chain} {extra} PYTHONUNBUFFERED=1 nohup python vm_chain.py "
       f">> /content/out/chain.log 2>&1 &")
subprocess.Popen(cmd, shell=True, start_new_session=True)
print("started chain", chain, "VM_START", vm_start)
