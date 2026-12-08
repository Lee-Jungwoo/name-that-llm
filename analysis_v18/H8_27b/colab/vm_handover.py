# v18-H8: make_colab.py가 H11 colab/vm_handover.py에서 만듦(경로·이름만 바꿈).
# colab exec로 보내는 스크립트 (실험 v15-H11, S1 msg_8bb7f55aed82, S8 반성 3회 R7): H9가 끝난 A100 VM을 놓지 않고 H11에 넘길 때,
# H11 bootstrap.sh 전에 한 번 돌립니다. H9 결과를 받아 둔 것(H9 README 7번 받기 확인)과 H9 fetcher·pinger를 끈 것을 확인한 뒤에만.
# 하는 일 (지우지 않고 옮기기만):
#   - H9의 데몬·체인·학습 프로세스를 끝냄(GPU를 비움).
#   - /content/out -> /content/out_h9, /content/run -> /content/run_h9, /content/dl -> /content/dl_h9 로 옮기고 빈 폴더를 새로 만듦.
#     까닭: H9와 H11이 같은 이름을 씀(/content/out/chain.log·gpu.log·daemon.log·base.log, /content/run/vm_*.py, /content/dl). 그대로 두면
#     H11 fetcher가 H9의 "== CHAIN DONE" 줄을 받아 오고, H11 체인이 H9의 base.log 뒤에 이어 씀.
#   - GPU 메모리·디스크·남은 프로세스를 찍음. /content/models/Qwen3-8B-Base, /content/out/H9 등 H9 파일은 지우지 않음(옮긴 자리에 남음).
import os, subprocess, time


def sh(c):
    r = subprocess.run(c, shell=True, capture_output=True, text=True)
    return (r.stdout + r.stderr).strip()[-2000:]


print(sh("pkill -f '[v]m_daemon.py'; pkill -f '[v]m_chain.py'; pkill -f '[t]rain_h9'; pkill -f '[t]rain_h8x_run.py'; sleep 5; "
         "ps -eo pid,etime,cmd | grep -E '[v]m_daemon|[v]m_chain|[t]rain_h' | cut -c1-120"))
for d in ("out", "run", "dl"):
    src, dst = f"/content/{d}", f"/content/{d}_h9"
    if os.path.isdir(src) and not os.path.exists(dst):
        os.rename(src, dst)
        print("moved", src, "->", dst)
    elif os.path.exists(dst):
        print("already", dst, "(옮김 생략, 덮어쓰지 않음)")
    os.makedirs(src, exist_ok=True)
print(sh("ls -A /content/out /content/run /content/dl | head; "
         "nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader; df -h /content | tail -1; du -sh /content/models/* 2>/dev/null"))
print("HANDOVER OK", time.strftime("%F %T"))
