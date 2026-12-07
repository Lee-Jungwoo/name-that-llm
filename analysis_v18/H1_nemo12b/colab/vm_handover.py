# colab exec로 보내는 스크립트 (실험 v18-H1, R7): 앞 실험(기본 v17-H1 14B 둘째 epoch)이 끝난 A100 VM을 놓지 않고 v18-H1에 넘길 때,
# v18-H1 bootstrap.sh 전에 한 번 돌립니다. v16-H6 colab/vm_handover.py(H11 -> H6)를 복사해 고쳤습니다(옮길 이름 _prev, 디스크 기준 35GB).
# 앞 실험 결과를 받아 둔 것(그 README 받기 확인)과 앞 실험 fetcher·pinger를 끈 것을 확인한 뒤에만.
# 하는 일 (지우지 않고 옮기기만):
#   - 앞 실험의 데몬·체인·학습 프로세스를 끝냄(GPU를 비움).
#   - /content/out -> /content/out_prev, /content/run -> /content/run_prev, /content/dl -> /content/dl_prev 로 옮기고 빈 폴더를 새로 만듦
#     (_prev가 이미 있으면 _prev2 ...). 까닭: 실험마다 같은 이름(/content/out/chain.log·base.log, /content/run/vm_*.py, /content/dl)을 씀.
#   - GPU 메모리·디스크·남은 프로세스를 찍음. /content/models/* 등 앞 실험 파일은 지우지 않음.
#   - 디스크 빈 곳이 35GB 아래면(Nemo 베이스 24.5GB + 체크포인트·조각) "DISK LOW"를 찍음 -> 그때는 이어 가지 말고 요청자에게 알림.
import os, shutil, subprocess, time


def sh(c):
    r = subprocess.run(c, shell=True, capture_output=True, text=True)
    return (r.stdout + r.stderr).strip()[-2000:]


print(sh("pkill -f '[v]m_daemon.py'; pkill -f '[v]m_chain.py'; pkill -f '[t]rain_'; pkill -f '[v]m_get_base'; sleep 5; "
         "ps -eo pid,etime,cmd | grep -E '[v]m_daemon|[v]m_chain|[t]rain_' | cut -c1-120"))
for d in ("out", "run", "dl"):
    src = f"/content/{d}"
    dst, k = f"/content/{d}_prev", 1
    while os.path.exists(dst):
        k += 1
        dst = f"/content/{d}_prev{k}"
    if os.path.isdir(src):
        os.rename(src, dst)
        print("moved", src, "->", dst)
    os.makedirs(src, exist_ok=True)
print(sh("ls -A /content/out /content/run /content/dl | head; "
         "nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader; df -h /content | tail -1; du -sh /content/models/* 2>/dev/null"))
free_gb = shutil.disk_usage("/content").free / 1e9
print(f"disk free {free_gb:.1f}GB" + (" DISK LOW (< 35GB)" if free_gb < 35 else ""))
print("HANDOVER OK", time.strftime("%F %T"))
