# v18-H4 Colab: v18-H9 판 복사(v18-H4 학습 프로세스 train_h4v18c_run도 끔). 아래 'v17-H1'은 이 실험(v18-H4)을 뜻함.
# colab exec로 보내는 스크립트 (실험 v17-H1, v16-H4·v15-H11 vm_handover.py 복사, S8 반성 3회 R7): 앞 실험(v16-H6 등)이 끝난 A100 VM을 놓지 않고 v17-H1에 넘길 때,
# v17-H1 bootstrap.sh 전에 한 번 돌립니다. 앞 실험의 결과를 받아 둔 것과 앞 실험 fetcher·pinger를 끈 것을 확인한 뒤에만.
# 하는 일 (지우지 않고 옮기기만):
#   - 앞 실험의 데몬·체인·학습 프로세스를 끝냄(GPU를 비움).
#   - /content/out·run·dl -> /content/<이름>_prev_<시각> 으로 옮기고 빈 폴더를 새로 만듦.
#     까닭: 실험들이 같은 이름을 씀(/content/out/chain.log·gpu.log·daemon.log·base.log, /content/run/vm_*.py, /content/dl). 그대로 두면
#     v17-H1 fetcher가 앞 실험의 "== CHAIN DONE" 줄을 받아 오고, v17-H1 체인이 앞 base.log 뒤에 이어 씀.
#   - GPU 메모리·디스크·남은 프로세스를 찍음. /content/models(같은 14B면 v17-H1이 다시 받지 않음; 앞이 Mistral이면 14B를 새로 받음, .h6c_sha_ok)와 앞 파일은 지우지 않음.
import os, subprocess, time


def sh(c):
    r = subprocess.run(c, shell=True, capture_output=True, text=True)
    return (r.stdout + r.stderr).strip()[-2000:]


print(sh("pkill -f '[v]m_daemon.py'; pkill -f '[v]m_chain.py'; pkill -f '[t]rain_h9'; pkill -f '[t]rain_h11_run.py'; pkill -f '[t]rain_v16h6_run.py'; pkill -f '[t]rain_v17h1_run.py'; pkill -f '[t]rain_v18h9_run.py'; pkill -f '[t]rain_h4v18c_run.py'; sleep 5; "
         "ps -eo pid,etime,cmd | grep -E '[v]m_daemon|[v]m_chain|[t]rain_h' | cut -c1-120"))
for d in ("out", "run", "dl"):
    src, dst = f"/content/{d}", f"/content/{d}_prev_{time.strftime('%H%M%S')}"
    if os.path.isdir(src) and not os.path.exists(dst):
        os.rename(src, dst)
        print("moved", src, "->", dst)
    os.makedirs(src, exist_ok=True)
print(sh("ls -A /content/out /content/run /content/dl | head; "
         "nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader; df -h /content | tail -1; du -sh /content/models/* 2>/dev/null"))
print("HANDOVER OK", time.strftime("%F %T"))
