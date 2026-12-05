# VM 안에서 nohup으로 돕니다(vm_launch.py가 시작). (v15-R14: R11 사본에서 이름만 다시 고침. 원 설명: analysis_v15/R8_xenc_clean/colab/vm_chain.py를 복사해 실행 사본 이름과 STOP_H 기본값만 고침)
# MODE=clean: pairs7.ipynb(seed 42, 쌍 머리 일곱, 대리 행이 든 짝을 뺌)를 papermill로 돌립니다. 끝 표시 "== H22 TRAIN DONE ==".
# MODE=px   : vm_px.py(저장된 가중치로 대리 순서쌍만 순전파). 끝 표시 "== R8 PX DONE ==".
# NTL_STOP_AT = VM_START + STOP_H시간(clean 기본 3.7, px 0.6). 넘으면 노트북이 "== H22 FAIL ==".
# 환경 변수: VM_START(VM을 잡은 유닉스 시각, 필수), MODE(기본 clean), STOP_H. 로그: /content/out/<MODE>.log, 이 스크립트의 판단은 /content/out/chain.log.
import os, subprocess, time

VM_START = float(os.environ["VM_START"])
MODE = os.environ.get("MODE", "clean")
assert MODE in ("clean", "px"), MODE
STOP_H = float(os.environ.get("STOP_H", "3.7" if MODE == "clean" else "0.6"))


def say(msg):
    print(time.strftime("[%Y-%m-%d %H:%M:%S] ") + msg, flush=True)


def run(cmd, log, done):
    p = f"/content/out/{log}"
    if os.path.exists(p):  # 이어 하기: 앞 실행의 로그를 남겨 둠
        os.replace(p, f"{p}.{int(os.path.getmtime(p))}")
    stop_at = int(VM_START + STOP_H * 3600)
    say(f"시작 {MODE} -> {log} | NTL_STOP_AT {stop_at} ({time.strftime('%H:%M:%S', time.localtime(stop_at))})")
    rc = subprocess.run(f"cd /content/run && PYTHONUNBUFFERED=1 NTL_STOP_AT={stop_at} {cmd} > {p} 2>&1", shell=True).returncode
    ok = done in open(p, errors="replace").read()
    say(f"끝 {MODE}: 종료 코드 {rc}, '{done}' {'있음' if ok else '없음'}")
    return ok


say(f"MODE {MODE} | VM_START {int(VM_START)} ({time.strftime('%H:%M:%S', time.localtime(VM_START))}), 경과 {(time.time() - VM_START) / 3600:.2f}시간, STOP_H {STOP_H}")
if MODE == "clean":
    ok = run("papermill pairs7.ipynb /content/out/pairs7_executed.ipynb --log-output --no-progress-bar --request-save-on-cell-execute", "clean.log", "== H22 TRAIN DONE ==")
else:
    ok = run("python vm_px.py /content/run/pairs7.ipynb", "px.log", "== R8 PX DONE ==")
print(f"== CHAIN DONE: {MODE.upper()} DONE ==" if ok else f"== CHAIN STOP: {MODE.upper()} NOT DONE ==", flush=True)
