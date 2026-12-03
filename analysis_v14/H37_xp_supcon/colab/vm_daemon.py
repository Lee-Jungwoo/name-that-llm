# VM 안에서 nohup으로 도는 보조 프로세스: 상태 기록(/content/out/gpu.log)만 합니다. (v14-H37: H22 것에서 큰 파일 스냅샷을 뺌 — P0 산출은 수십 MB)
import os, subprocess, time
OUT = "/content/out"


def sh(c):
    return subprocess.run(c, shell=True, capture_output=True, text=True).stdout.strip()


t0 = time.time()
while time.time() - t0 < 40 * 3600 and not os.path.exists("/content/run/STOP"):
    line = (time.strftime("%H:%M:%S ") + sh("nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader")
            + " | ram " + sh("free -m | awk 'NR==2{print $3\"/\"$2\"MB avail \"$7}'")
            + " | disk " + sh("df -h /content | awk 'NR==2{print $3\"/\"$2}'")
            + " | h37 " + (sh("pgrep -f '[h]37_gpu.py' | head -1") or "none"))
    with open(f"{OUT}/gpu.log", "a") as f:
        f.write(line + "\n")
    time.sleep(20)
