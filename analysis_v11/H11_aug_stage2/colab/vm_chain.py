# VM 안에서 nohup으로 돕니다(vm_launch.py가 시작): H11 실행 사본을 papermill로 끝까지 돌린 뒤, H11이 끝났고 남은 VM 수명이
# C0_MIN_LEFT_H(1시간) 이상이면 C0b 실행 사본을 돌립니다. 설계 9장: H11이 우선, C0b 때문에 H11을 늦추지 않음. (H4 vm_chain.py에서 이름만 바꿈)
# 환경 변수: VM_START(VM을 잡은 유닉스 시각, 필수), H11_NB(기본 v11h11_deb), C0_NB(기본 v11h11c0_deb), RUN_C0(기본 1. 0이면 C0b 안 함).
# NTL_STOP_AT: H11 = VM_START + 7.3시간(넘으면 그 fold를 버리고 멈춤 -> 끝난 fold는 부분 파일로 새 VM에서 이어 함), C0b = VM_START + 7.75시간.
# 로그: /content/out/v11h11.log, /content/out/v11h11c0.log, 이 스크립트의 판단은 /content/out/chain.log(nohup 출력).
import os, subprocess, time

VM_START = float(os.environ["VM_START"])
H11_NB, C0_NB = os.environ.get("H11_NB", "v11h11_deb"), os.environ.get("C0_NB", "v11h11c0_deb")
RUN_C0 = os.environ.get("RUN_C0", "1") == "1"
VM_LIFE_H, H11_STOP_H, C0_STOP_H, C0_MIN_LEFT_H = 8.0, 7.3, 7.75, 1.0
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
h11_ok = run(H11_NB, "v11h11.log", H11_STOP_H)
left_h = (VM_START + VM_LIFE_H * 3600 - time.time()) / 3600
if not h11_ok:
    say("H11이 끝나지 않았습니다(NTL_STOP_AT이면 끝난 fold 부분 파일에서 새 VM으로 이어 함). C0b는 돌리지 않습니다.")
    print("== CHAIN STOP: H11 NOT DONE ==", flush=True)
elif not RUN_C0:
    say("RUN_C0=0: C0b를 돌리지 않습니다.")
    print("== CHAIN DONE: H11 DONE, C0 SKIPPED ==", flush=True)
elif left_h < C0_MIN_LEFT_H:
    say(f"남은 VM 수명 {left_h:.2f}시간 < {C0_MIN_LEFT_H}시간: C0b를 돌리지 않습니다(설계 9장, C0b 없음).")
    print("== CHAIN DONE: H11 DONE, C0 SKIPPED ==", flush=True)
else:
    say(f"남은 VM 수명 {left_h:.2f}시간: C0b를 돌립니다.")
    c0_ok = run(C0_NB, "v11h11c0.log", C0_STOP_H)
    print(f"== CHAIN DONE: H11 DONE, C0 {'DONE' if c0_ok else 'NOT DONE'} ==", flush=True)
