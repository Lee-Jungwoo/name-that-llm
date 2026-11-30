# VM 안에서 nohup으로 돕니다(vm_launch.py가 시작). 설계 3.4절: 실행 사본 하나(v12h5_deb)가 fold마다 C0 -> p_ref -> H5, 그다음 전체를 합니다.
# (v12-H5, analysis_v12/H2_gpt_head/colab/vm_chain.py에서 고침: 실행 사본 하나만)
# 환경 변수: VM_START(VM을 잡은 유닉스 시각, 필수), H5_NB(기본 v12h5_deb).
# NTL_STOP_AT = VM_START + 7.3시간(넘으면 지금 단계를 멈춤 -> 끝난 단계의 부분 파일로 새 VM에서 이어 함).
# 로그: /content/out/v12h5.log, 이 스크립트의 판단은 /content/out/chain.log(nohup 출력).
import os, subprocess, time

VM_START = float(os.environ["VM_START"])
H5_NB = os.environ.get("H5_NB", "v12h5_deb")
H5_STOP_H = 7.3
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
if run(H5_NB, "v12h5.log", H5_STOP_H):
    print("== CHAIN DONE: H5 DONE ==", flush=True)
else:
    say("H5가 끝나지 않았습니다(NTL_STOP_AT이면 끝난 단계의 부분 파일에서 새 VM으로 이어 함).")
    print("== CHAIN STOP: H5 NOT DONE ==", flush=True)
