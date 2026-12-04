# VM 안에서 nohup으로 돕니다(vm_launch.py가 시작). v14-H48 design 8장 실행 순서 (v14-H12 colab/vm_chain.py를 복사해 고침).
#   CHAIN=H48_42,H48_43,C0_42,C0_43 (기본, P0): H48_42 = Stage 1b(v9 풀 28,869스텝, 체크포인트 이어 하기) -> fold 0,
#        H48_43 = 같은 Stage 1b 가중치 -> fold 0 (seed 43), C0_42·C0_43 = v9 Stage 1 -> fold 0.
#   VM마다 남은 군만 줄 수 있음(예 CHAIN=C0_42,C0_43). P1은 STAGE=p1(실행 사본 이름만 다름).
# 환경 변수: VM_START(VM을 잡은 유닉스 시각, 필수), CHAIN, STAGE(p0 | p1, 기본 p0), STOP_H(기본 7.3),
#   MIN_LEFT_MIN(기본 35: 둘째 군부터, NTL_STOP_AT까지 이보다 적게 남았으면 시작하지 않음), FULL_MIN_LEFT_MIN(기본 45).
# 실행 사본: /content/run/v14h48_<단계>_<군>.ipynb, 로그: /content/out/<군>.log(p1은 <군>_p1.log), 판단: /content/out/chain.log.
# 끝 표시: 군마다 "== H48 TRAIN DONE <tag> ==", 실패 "== H48 FAIL ==", 이어 할 멈춤 "== H48 STOP ==".
# 체인 전체: "== CHAIN DONE: ... ==" 또는 "== CHAIN STOP: ... ==".
import os, subprocess, time

VM_START = float(os.environ["VM_START"])
CHAIN = [g for g in os.environ.get("CHAIN", "H48_42,H48_43,C0_42,C0_43").split(",") if g]
STAGE = os.environ.get("STAGE", "p0")
STOP_H = float(os.environ.get("STOP_H", "7.3"))
MIN_LEFT_MIN = float(os.environ.get("MIN_LEFT_MIN", "35"))
FULL_MIN_LEFT_MIN = os.environ.get("FULL_MIN_LEFT_MIN", "45")
STOP_AT = int(VM_START + STOP_H * 3600)
TAGS = {"H48_42": "v14h48_42", "H48_43": "v14h48_43", "C0_42": "v14h48c0_42", "C0_43": "v14h48c0_43"}
assert all(g in TAGS for g in CHAIN) and STAGE in ("p0", "p1"), (CHAIN, STAGE)


def say(msg):
    print(time.strftime("[%Y-%m-%d %H:%M:%S] ") + msg, flush=True)


def left_min():
    return (STOP_AT - time.time()) / 60


def run(group):
    p = f"/content/out/{group}{'' if STAGE == 'p0' else '_p1'}.log"
    if os.path.exists(p):  # 이어 하기: 앞 실행의 로그를 남겨 둠
        os.replace(p, f"{p}.{int(os.path.getmtime(p))}")
    nb = f"v14h48_{STAGE}_{group}"
    say(f"시작 {nb} -> {p} | NTL_STOP_AT {STOP_AT} ({time.strftime('%H:%M:%S', time.localtime(STOP_AT))}), 남은 {left_min():.0f}분")
    cmd = (f"cd /content/run && PYTHONUNBUFFERED=1 NTL_STOP_AT={STOP_AT} NTL_FULL_MIN_LEFT_MIN={FULL_MIN_LEFT_MIN} "
           f"papermill {nb}.ipynb /content/out/{nb}_executed.ipynb --log-output --no-progress-bar --request-save-on-cell-execute > {p} 2>&1")
    rc = subprocess.run(cmd, shell=True).returncode
    txt = open(p, errors="replace").read()
    done = f"== H48 TRAIN DONE {TAGS[group]} ==" in txt
    state = "DONE" if done else "STOP" if "== H48 STOP ==" in txt else "FAIL"
    say(f"끝 {nb}: 종료 코드 {rc}, {state}" + (" (full 건너뜀)" if "full 건너뜀" in txt else ""))
    return state


say(f"VM_START {int(VM_START)} ({time.strftime('%H:%M:%S', time.localtime(VM_START))}), 경과 {(time.time() - VM_START) / 3600:.2f}시간 | "
    f"CHAIN {CHAIN} | STAGE {STAGE} | STOP_AT VM_START + {STOP_H}h")
res = {}
for i, g in enumerate(CHAIN):
    if i > 0 and left_min() < MIN_LEFT_MIN:
        say(f"NTL_STOP_AT까지 {left_min():.0f}분 < {MIN_LEFT_MIN:.0f}분: {g}부터는 이 VM에서 돌리지 않습니다(다음 VM에서 남은 군으로 CHAIN).")
        res[g] = "SKIPPED"
        print(f"== CHAIN STOP: {res} ==", flush=True)
        raise SystemExit
    res[g] = run(g)
    if res[g] != "DONE":
        say(f"{g}가 끝나지 않았습니다({res[g]}). 뒤 군은 돌리지 않습니다. STOP이면 받아 둔 체크포인트·fold로 새 VM에서 남은 군으로 이어 합니다.")
        print(f"== CHAIN STOP: {res} ==", flush=True)
        raise SystemExit
print(f"== CHAIN DONE: {res} ==", flush=True)
