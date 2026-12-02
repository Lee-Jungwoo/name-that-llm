# VM 안에서 nohup으로 돕니다(vm_launch.py가 시작). (v14-H8: analysis_v14/H4_modernbert/colab/vm_chain.py에서 고침, 실행 사본 하나)
# emb.ipynb 하나를 papermill로 돌립니다. NTL_STOP_AT = VM_START + 2.8시간(설계 3.4절, GPU 최대 3시간 -> 넘으면 조각 저장 후 "== H8 FAIL ==").
# 환경 변수: VM_START(VM을 잡은 유닉스 시각, 필수). 로그: /content/out/emb.log, 이 스크립트의 판단은 /content/out/chain.log(nohup 출력).
import os, subprocess, time

VM_START = float(os.environ["VM_START"])
STOP_H = 2.8


def say(msg):
    print(time.strftime("[%Y-%m-%d %H:%M:%S] ") + msg, flush=True)


def run(nb, log, stop_h, done):
    p = f"/content/out/{log}"
    if os.path.exists(p):  # 이어 하기: 앞 실행의 로그를 남겨 둠
        os.replace(p, f"{p}.{int(os.path.getmtime(p))}")
    stop_at = int(VM_START + stop_h * 3600)
    say(f"시작 {nb} -> {log} | NTL_STOP_AT {stop_at} ({time.strftime('%H:%M:%S', time.localtime(stop_at))})")
    cmd = (f"cd /content/run && PYTHONUNBUFFERED=1 NTL_STOP_AT={stop_at} papermill {nb}.ipynb /content/out/{nb}_executed.ipynb "
           f"--log-output --no-progress-bar --request-save-on-cell-execute > {p} 2>&1")
    rc = subprocess.run(cmd, shell=True).returncode
    ok = done in open(p, errors="replace").read()
    say(f"끝 {nb}: 종료 코드 {rc}, '{done}' {'있음' if ok else '없음'}")
    return ok


say(f"VM_START {int(VM_START)} ({time.strftime('%H:%M:%S', time.localtime(VM_START))}), 경과 {(time.time() - VM_START) / 3600:.2f}시간")
ok = run("emb", "emb.log", STOP_H, "== H8 EMB DONE ==")
print("== CHAIN DONE: EMB DONE ==" if ok else "== CHAIN STOP: EMB NOT DONE ==", flush=True)
