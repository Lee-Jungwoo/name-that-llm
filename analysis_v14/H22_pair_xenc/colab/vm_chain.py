# VM 안에서 nohup으로 돕니다(vm_launch.py가 시작). (v14-H22: analysis_v14/H9_pair_expert/colab/vm_chain.py에서 MODE·끝 표시·STOP_H만 고침)
# MODE=s42: s42.ipynb(seed 42, P0 = 본 학습), MODE=s142: s142.ipynb(seed 142, H22s)를 papermill로 돌립니다.
# NTL_STOP_AT = VM_START + STOP_H시간(기본 3.8, 설계 3.3절: GPU 최대 4시간 -> 넘으면 "== H22 FAIL ==").
# 환경 변수: VM_START(VM을 잡은 유닉스 시각, 필수), MODE(기본 s42), STOP_H. 로그: /content/out/<MODE>.log, 이 스크립트의 판단은 /content/out/chain.log.
import os, subprocess, time

VM_START = float(os.environ["VM_START"])
MODE = os.environ.get("MODE", "s42")
STOP_H = float(os.environ.get("STOP_H", "3.8"))
assert MODE in ("s42", "s142"), MODE


def say(msg):
    print(time.strftime("[%Y-%m-%d %H:%M:%S] ") + msg, flush=True)


def run(nb, log, stop_h, done):
    p = f"/content/out/{log}"
    if os.path.exists(p):  # 이어 하기: 앞 실행의 로그를 남겨 둠
        os.replace(p, f"{p}.{int(os.path.getmtime(p))}")
    stop_at = int(VM_START + stop_h * 3600)
    say(f"시작 {nb} -> {log} | NTL_STOP_AT {stop_at} ({time.strftime('%H:%M:%S', time.localtime(stop_at))})")
    cmd = (f"cd /content/run && PYTHONUNBUFFERED=1 NTL_STOP_AT={stop_at} NTL_H22_SEED={nb[1:]} papermill {nb}.ipynb /content/out/{nb}_executed.ipynb "
           f"--log-output --no-progress-bar --request-save-on-cell-execute > {p} 2>&1")
    rc = subprocess.run(cmd, shell=True).returncode
    ok = done in open(p, errors="replace").read()
    say(f"끝 {nb}: 종료 코드 {rc}, '{done}' {'있음' if ok else '없음'}")
    return ok


say(f"MODE {MODE} | VM_START {int(VM_START)} ({time.strftime('%H:%M:%S', time.localtime(VM_START))}), 경과 {(time.time() - VM_START) / 3600:.2f}시간, STOP_H {STOP_H}")
ok = run(MODE, f"{MODE}.log", STOP_H, "== H22 TRAIN DONE ==")
print(f"== CHAIN DONE: {MODE.upper()} DONE ==" if ok else f"== CHAIN STOP: {MODE.upper()} NOT DONE ==", flush=True)
