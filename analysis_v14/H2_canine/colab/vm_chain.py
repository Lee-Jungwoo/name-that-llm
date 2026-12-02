# VM 안에서 nohup으로 돕니다(vm_launch.py가 시작). (v14-H2: analysis_v12/H9_clean_pool_s1b/colab/vm_chain.py에서 고침)
# MODE=p0  : P0 실행 사본(p0.ipynb)만. NTL_STOP_AT = VM_START + 2.9시간(GPU 최대 3시간, 넘으면 멈춤 -> "== H2 FAIL ==").
# MODE=main: H2(main.ipynb, Stage 1 풀 전체 -> Stage 2 fold 5개 + 전체) -> H2가 끝났고 남은 VM 수명 ≥ 45분이면 H2s(main_s.ipynb).
#            NTL_STOP_AT: H2 = VM_START + 7.3시간(넘으면 Stage 1 체크포인트를 저장하고 멈춤 -> 새 VM에서 이어 함), H2s = VM_START + 7.75시간.
# 환경 변수: VM_START(VM을 잡은 유닉스 시각, 필수), MODE(기본 p0), RUN_H2S(기본 1. 0이면 H2s 안 함).
# 로그: /content/out/p0.log 또는 h2.log·h2s.log, 이 스크립트의 판단은 /content/out/chain.log(nohup 출력).
import os, subprocess, time

VM_START = float(os.environ["VM_START"])
MODE = os.environ.get("MODE", "p0")
RUN_H2S = os.environ.get("RUN_H2S", "1") == "1"
VM_LIFE_H, P0_STOP_H, H2_STOP_H, H2S_STOP_H, H2S_MIN_LEFT_H = 8.0, 2.9, 7.3, 7.75, 0.75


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


say(f"MODE {MODE} | VM_START {int(VM_START)} ({time.strftime('%H:%M:%S', time.localtime(VM_START))}), 경과 {(time.time() - VM_START) / 3600:.2f}시간")
if MODE == "p0":
    ok = run("p0", "p0.log", P0_STOP_H, "== H2 P0 DONE ==")
    print("== CHAIN DONE: P0 DONE ==" if ok else "== CHAIN STOP: P0 NOT DONE ==", flush=True)
else:
    assert MODE == "main", MODE
    ok = run("main", "h2.log", H2_STOP_H, "== H2 MAIN DONE ==")
    left_h = (VM_START + VM_LIFE_H * 3600 - time.time()) / 3600
    if not ok:
        say("H2가 끝나지 않았습니다(NTL_STOP_AT이면 체크포인트에서 새 VM으로 이어 함). H2s는 돌리지 않습니다.")
        print("== CHAIN STOP: H2 NOT DONE ==", flush=True)
    elif not RUN_H2S:
        print("== CHAIN DONE: H2 DONE, H2S SKIPPED ==", flush=True)
    elif left_h < H2S_MIN_LEFT_H:
        say(f"남은 VM 수명 {left_h:.2f}시간 < {H2S_MIN_LEFT_H}시간: H2s를 돌리지 않습니다(새 VM에서 RESTORE로 H2s만).")
        print("== CHAIN DONE: H2 DONE, H2S SKIPPED ==", flush=True)
    else:
        say(f"남은 VM 수명 {left_h:.2f}시간: H2s를 돌립니다.")
        s_ok = run("main_s", "h2s.log", H2S_STOP_H, "== H2 H2S DONE ==")
        print(f"== CHAIN DONE: H2 DONE, H2S {'DONE' if s_ok else 'NOT DONE'} ==", flush=True)
