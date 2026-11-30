# VM 안에서 nohup으로 돕니다(vm_launch.py가 시작). 설계 3.4절 순서: H2(G1 -> G2 fold 5개 + 전체) -> S43(같은 G1, G2 seed 43, fold만)
# -> 남은 VM 수명이 C1_MIN_LEFT_H 이상이면 C1(G1 없이 H4 Stage 1b에서 G2, fold만). (v12-H2, H4 vm_chain.py에서 고침)
# H2가 끝나야 S43·C1을 돌립니다. S43은 판정 조건이라 H2 뒤에 늘 시작합니다(NTL_STOP_AT에 걸리면 끝난 fold 부분 파일로 새 VM에서 이어 함).
# 환경 변수: VM_START(VM을 잡은 유닉스 시각, 필수), H2_NB(기본 v12h2_deb), S43_NB(기본 v12h2s43_deb), C1_NB(기본 v12h2c1_deb),
#            RUN_S43(기본 1), RUN_C1(기본 1). 새 VM에서 S43만 이어 할 때는 H2_NB=skip.
# NTL_STOP_AT: H2 = VM_START + 7.3시간(넘으면 G1 체크포인트를 저장하고 멈춤 -> 새 VM에서 이어 함), S43·C1 = VM_START + 7.75시간.
# 로그: /content/out/v12h2.log, v12h2s43.log, v12h2c1.log, 이 스크립트의 판단은 /content/out/chain.log(nohup 출력).
import os, subprocess, time

VM_START = float(os.environ["VM_START"])
H2_NB = os.environ.get("H2_NB", "v12h2_deb")
S43_NB, C1_NB = os.environ.get("S43_NB", "v12h2s43_deb"), os.environ.get("C1_NB", "v12h2c1_deb")
RUN_S43, RUN_C1 = os.environ.get("RUN_S43", "1") == "1", os.environ.get("RUN_C1", "1") == "1"
VM_LIFE_H, H2_STOP_H, AUX_STOP_H, C1_MIN_LEFT_H = 8.0, 7.3, 7.75, 0.5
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


left = lambda: (VM_START + VM_LIFE_H * 3600 - time.time()) / 3600
say(f"VM_START {int(VM_START)} ({time.strftime('%H:%M:%S', time.localtime(VM_START))}), 경과 {(time.time() - VM_START) / 3600:.2f}시간")
if H2_NB == "skip":
    say("H2_NB=skip: H2는 앞 VM에서 끝났다고 보고 S43부터 합니다(/content/out에 ntl_deb_v12h2_g1.pt가 있어야 함).")
    h2_ok = os.path.exists("/content/out/ntl_deb_v12h2_g1.pt")
else:
    h2_ok = run(H2_NB, "v12h2.log", H2_STOP_H)
if not h2_ok:
    say("H2가 끝나지 않았습니다(NTL_STOP_AT이면 G1 체크포인트나 G2 부분 파일에서 새 VM으로 이어 함). S43·C1은 돌리지 않습니다.")
    print("== CHAIN STOP: H2 NOT DONE ==", flush=True)
    raise SystemExit
s43 = "SKIPPED"
if RUN_S43:
    say(f"남은 VM 수명 {left():.2f}시간: S43을 돌립니다(판정 조건).")
    s43 = "DONE" if run(S43_NB, "v12h2s43.log", AUX_STOP_H) else "NOT DONE"
c1 = "SKIPPED"
if not RUN_C1:
    say("RUN_C1=0: C1을 돌리지 않습니다.")
elif left() < C1_MIN_LEFT_H:
    say(f"남은 VM 수명 {left():.2f}시간 < {C1_MIN_LEFT_H}시간: C1을 돌리지 않습니다(설계 3.4절, C1 없음).")
else:
    say(f"남은 VM 수명 {left():.2f}시간: C1을 돌립니다(참고).")
    c1 = "DONE" if run(C1_NB, "v12h2c1.log", AUX_STOP_H) else "NOT DONE"
print(f"== CHAIN DONE: H2 DONE, S43 {s43}, C1 {c1} ==", flush=True)
