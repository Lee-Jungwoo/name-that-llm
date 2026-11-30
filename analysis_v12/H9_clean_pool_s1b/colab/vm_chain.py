# VM 안에서 nohup으로 돕니다(vm_launch.py가 시작): H9 실행 사본을 papermill로 끝까지 돌린 뒤, H9가 끝났고 남은 VM 수명이
# H9R_MIN_LEFT_H(45분) 이상이면 H9r 실행 사본을 돌립니다. 설계 3.6절: H9가 우선, H9r 때문에 H9를 늦추지 않음.
# (v12-H9: analysis_v11/H4_deb_stage1_ep2/colab/vm_chain.py에서 이름과 H9r 문턱(1시간 -> 45분)만 바꿈)
# 환경 변수: VM_START(VM을 잡은 유닉스 시각, 필수), H9_NB(기본 v12h9_deb), H9R_NB(기본 v12h9r_deb), RUN_H9R(기본 1. 0이면 H9r 안 함).
# NTL_STOP_AT: H9 = VM_START + 7.3시간(넘으면 Stage 1b 체크포인트를 저장하고 멈춤 -> 새 VM에서 이어 함), H9r = VM_START + 7.75시간.
# 로그: /content/out/v12h9.log, /content/out/v12h9r.log, 이 스크립트의 판단은 /content/out/chain.log(nohup 출력).
import os, subprocess, time

VM_START = float(os.environ["VM_START"])
H9_NB, H9R_NB = os.environ.get("H9_NB", "v12h9_deb"), os.environ.get("H9R_NB", "v12h9r_deb")
RUN_H9R = os.environ.get("RUN_H9R", "1") == "1"
VM_LIFE_H, H9_STOP_H, H9R_STOP_H, H9R_MIN_LEFT_H = 8.0, 7.3, 7.75, 0.75
DONE = "== DEB RUN DONE =="


def say(msg):
    print(time.strftime("[%Y-%m-%d %H:%M:%S] ") + msg, flush=True)


def run(nb, log, stop_h):
    p = f"/content/out/{log}"
    if os.path.exists(p):  # 이어 하기: 앞 실행의 로그를 남겨 둠
        os.replace(p, f"{p}.{int(os.path.getmtime(p))}")
    stop_at = int(VM_START + stop_h * 3600)
    say(f"시작 {nb} -> {log} | NTL_STOP_AT {stop_at} ({time.strftime('%H:%M:%S', time.localtime(stop_at))})")
    cmd = (f"cd /content/run && PYTHONUNBUFFERED=1 NTL_STOP_AT={stop_at} papermill {nb}.ipynb /content/out/{nb}_executed.ipynb "
           f"--log-output --no-progress-bar --request-save-on-cell-execute > {p} 2>&1")
    rc = subprocess.run(cmd, shell=True).returncode
    ok = DONE in open(p, errors="replace").read()
    say(f"끝 {nb}: 종료 코드 {rc}, '{DONE}' {'있음' if ok else '없음'}")
    return ok


say(f"VM_START {int(VM_START)} ({time.strftime('%H:%M:%S', time.localtime(VM_START))}), 경과 {(time.time() - VM_START) / 3600:.2f}시간")
h9_ok = run(H9_NB, "v12h9.log", H9_STOP_H)
left_h = (VM_START + VM_LIFE_H * 3600 - time.time()) / 3600
if not h9_ok:
    say("H9가 끝나지 않았습니다(NTL_STOP_AT이면 체크포인트에서 새 VM으로 이어 함). H9r은 돌리지 않습니다.")
    print("== CHAIN STOP: H9 NOT DONE ==", flush=True)
elif not RUN_H9R:
    say("RUN_H9R=0: H9r을 돌리지 않습니다.")
    print("== CHAIN DONE: H9 DONE, H9R SKIPPED ==", flush=True)
elif left_h < H9R_MIN_LEFT_H:
    say(f"남은 VM 수명 {left_h:.2f}시간 < {H9R_MIN_LEFT_H}시간: H9r을 돌리지 않습니다(설계 3.6절).")
    print("== CHAIN DONE: H9 DONE, H9R SKIPPED ==", flush=True)
else:
    say(f"남은 VM 수명 {left_h:.2f}시간: H9r을 돌립니다.")
    r_ok = run(H9R_NB, "v12h9r.log", H9R_STOP_H)
    print(f"== CHAIN DONE: H9 DONE, H9R {'DONE' if r_ok else 'NOT DONE'} ==", flush=True)
