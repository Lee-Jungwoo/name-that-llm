# colab exec로 보내는 스크립트: VM 안에서 vm_chain.py를 nohup으로 시작합니다. (v14-H37: H22 것에서 앞 실행 정리 대상을 h37_gpu.py로, 넘기는 환경 변수에 ARGS 추가)
# 환경 변수: VM_START(필수), MODE(p0 | main), STOP_H(기본 2.75), ARGS(main일 때 군·--folds, 공백 대신 ",,").
import os, subprocess
env = " ".join(f"{k}={os.environ[k]}" for k in ("VM_START", "MODE", "STOP_H", "ARGS") if os.environ.get(k))


def sh(c):
    r = subprocess.run(c, shell=True, capture_output=True, text=True)
    return (r.stdout + r.stderr)[-1500:]


# 앞 실행이 남아 있으면 체인과 h37_gpu.py를 끝냅니다. 세션 자체의 커널은 건드리지 않습니다.
print(sh("pkill -9 -f '[v]m_chain.py'; pkill -9 -f '[h]37_gpu.py'; sleep 3; "
         "ps -eo pid,ppid,cmd | grep -E '[h]37_gpu|[v]m_chain' | cut -c1-110; nvidia-smi --query-gpu=memory.used --format=csv,noheader"))
os.makedirs("/content/out", exist_ok=True)
if os.path.exists("/content/out/chain.log"):
    os.replace("/content/out/chain.log", f"/content/out/chain.log.{int(os.path.getmtime('/content/out/chain.log'))}")
subprocess.Popen(f"cd /content/run && {env} nohup python vm_chain.py > /content/out/chain.log 2>&1 &", shell=True, start_new_session=True)
print("started chain", env)
