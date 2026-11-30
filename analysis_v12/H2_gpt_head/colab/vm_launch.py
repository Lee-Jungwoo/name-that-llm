# colab exec로 보내는 스크립트: VM 안에서 vm_chain.py(H2 실행 사본 -> S43 -> 시간이 남으면 C1)를 nohup으로 시작합니다. (v12-H2, H4 vm_launch.py에서 이름만 바꿈)
# 환경 변수: VM_START(필수, VM을 잡은 유닉스 시각), RUN_S43(기본 1), RUN_C1(기본 1), H2_NB, S43_NB, C1_NB(확장자 제외).
import os, subprocess
vm_start = os.environ["VM_START"]
env = " ".join(f"{k}={os.environ[k]}" for k in ("VM_START", "RUN_S43", "RUN_C1", "H2_NB", "S43_NB", "C1_NB") if os.environ.get(k))


def sh(c):
    r = subprocess.run(c, shell=True, capture_output=True, text=True)
    return (r.stdout + r.stderr)[-1500:]


# 앞 실행이 남아 있으면 체인, papermill과 그 자식(노트북 커널, GPU를 잡고 있음)을 함께 끝냅니다. 세션 자체의 커널은 건드리지 않습니다.
print(sh("pkill -9 -f '[v]m_chain.py'; for p in $(pgrep -f '[p]apermill'); do pkill -9 -P $p; kill -9 $p; done; sleep 3; "
         "ps -eo pid,ppid,cmd | grep -E '[p]apermill|[k]ernel_launcher|[v]m_chain' | cut -c1-110; nvidia-smi --query-gpu=memory.used --format=csv,noheader"))
print(sh("python -c 'import papermill' 2>&1 || pip install -q papermill 2>&1 | tail -2; python -c 'import papermill; print(papermill.__version__)'"))
os.makedirs("/content/out", exist_ok=True)
if os.path.exists("/content/out/chain.log"):
    os.replace("/content/out/chain.log", f"/content/out/chain.log.{int(os.path.getmtime('/content/out/chain.log'))}")
subprocess.Popen(f"cd /content/run && {env} nohup python vm_chain.py > /content/out/chain.log 2>&1 &", shell=True, start_new_session=True)
print("started chain", env)
