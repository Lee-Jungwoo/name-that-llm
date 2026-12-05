# VM 안에서 nohup으로 도는 보조 프로세스: 20초마다 상태(gpu.log)를 적습니다. (재는 일 v15-R15: v15-R9b colab/vm_daemon.py에서 상태 기록만 남김.
# 산출 npz는 0.5MB 안팎이라 조각 스냅샷이 필요 없고, r15_infer.py가 다 쓴 뒤 이름을 바꿔 저장합니다.)
import os, subprocess, time
OUT = "/content/out"


def sh(c):
    return subprocess.run(c, shell=True, capture_output=True, text=True).stdout.strip()


t0 = time.time()
while time.time() - t0 < 10 * 3600 and not os.path.exists("/content/run/STOP"):
    line = (time.strftime("%H:%M:%S ") + sh("nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader")
            + " | ram " + sh("free -m | awk 'NR==2{print $3\"/\"$2\"MB avail \"$7}'")
            + " | disk " + sh("df -h /content | awk 'NR==2{print $4}'")
            + " | infer " + (sh("pgrep -f '[r]15_infer.py' | head -1") or "none")
            + " | done " + sh("ls /content/out/R15 | grep -c '^r15_s.*npz$'"))
    with open(f"{OUT}/gpu.log", "a") as f:
        f.write(line + "\n")
    time.sleep(20)
