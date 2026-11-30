# VM 안에서 nohup으로 도는 보조 프로세스: 상태 기록(gpu.log)만 합니다. (v12-H8, v12-H5 vm_daemon.py에서 .pt 스냅샷을 뺌:
# H8 산출물 lm_tokens_train.npz는 약 10MB라 colab download로 바로 받습니다.)
import os, subprocess, time
OUT = "/content/out"
os.makedirs(OUT, exist_ok=True)


def sh(c):
    return subprocess.run(c, shell=True, capture_output=True, text=True).stdout.strip()


t0 = time.time()
while time.time() - t0 < 4 * 3600 and not os.path.exists("/content/run/STOP"):
    line = (time.strftime("%H:%M:%S ") + sh("nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader")
            + " | ram " + sh("free -m | awk 'NR==2{print $3\"/\"$2\"MB avail \"$7}'")
            + " | disk " + sh("df -h /content | awk 'NR==2{print $3\"/\"$2}'")
            + " | lm_tokens " + (sh("pgrep -f '[l]m_tokens.py' | head -1") or "none"))
    with open(f"{OUT}/gpu.log", "a") as f:
        f.write(line + "\n")
    time.sleep(20)
