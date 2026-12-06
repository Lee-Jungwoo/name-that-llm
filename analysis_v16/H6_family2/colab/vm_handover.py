# colab exec로 보내는 스크립트 (실험 v16-H6, S8 반성 5회 ②·R7): H11이 끝난 A100 VM을 놓지 않고 v16-H6에 넘길 때,
# H6 bootstrap.sh 전에 한 번 돌립니다. v15-H11 colab/vm_handover.py(H9 -> H11)를 복사해 이름만 바꿨습니다.
# H11 결과를 받아 둔 것(H11 README 받기 확인: fold 어댑터 5개·oof npz·fp16 점검)과 H11 fetcher·pinger를 끈 것을 확인한 뒤에만.
# 하는 일 (지우지 않고 옮기기만):
#   - H11의 데몬·체인·학습 프로세스를 끝냄(GPU를 비움).
#   - /content/out -> /content/out_h11, /content/run -> /content/run_h11, /content/dl -> /content/dl_h11 로 옮기고 빈 폴더를 새로 만듦.
#     까닭: H11과 H6이 같은 이름을 씀(/content/out/chain.log·gpu.log·daemon.log·base.log, /content/run/vm_*.py, /content/dl). 그대로 두면
#     H6 fetcher가 H11의 "== CHAIN DONE" 줄을 받아 오고, H6 체인이 H11의 base.log를 덮어씀.
#   - GPU 메모리·디스크·남은 프로세스를 찍음. /content/models/Qwen3-14B-Base, /content/repo 등 H11 파일은 지우지 않음(옮긴 자리에 남음).
#   - 디스크 빈 곳이 30GB 아래면(Mistral 베이스 14.5GB + 체크포인트·조각) "DISK LOW"를 찍음 -> 그때는 이어 가지 말고 요청자에게 알림.
import os, shutil, subprocess, time


def sh(c):
    r = subprocess.run(c, shell=True, capture_output=True, text=True)
    return (r.stdout + r.stderr).strip()[-2000:]


print(sh("pkill -f '[v]m_daemon.py'; pkill -f '[v]m_chain.py'; pkill -f '[t]rain_h11_run.py'; pkill -f '[t]rain_v16h6_run.py'; sleep 5; "
         "ps -eo pid,etime,cmd | grep -E '[v]m_daemon|[v]m_chain|[t]rain_' | cut -c1-120"))
for d in ("out", "run", "dl"):
    src, dst = f"/content/{d}", f"/content/{d}_h11"
    if os.path.isdir(src) and not os.path.exists(dst):
        os.rename(src, dst)
        print("moved", src, "->", dst)
    elif os.path.exists(dst):
        print("already", dst, "(옮김 생략, 덮어쓰지 않음)")
    os.makedirs(src, exist_ok=True)
print(sh("ls -A /content/out /content/run /content/dl | head; "
         "nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader; df -h /content | tail -1; du -sh /content/models/* 2>/dev/null"))
free_gb = shutil.disk_usage("/content").free / 1e9
print(f"disk free {free_gb:.1f}GB" + (" DISK LOW (< 30GB)" if free_gb < 30 else ""))
print("HANDOVER OK", time.strftime("%F %T"))
