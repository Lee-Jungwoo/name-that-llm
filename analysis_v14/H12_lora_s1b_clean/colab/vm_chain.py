# VM 안에서 nohup으로 돕니다(vm_launch.py가 시작). v14-H12 설계 4.4절 실행 순서 (v12-H2 colab/vm_chain.py를 본떠 새로 씀).
#   CHAIN=H12      : VM 1 = H12 (Stage 1b -> fold 5개 -> full; full은 NTL_STOP_AT까지 45분 이상 남았을 때만)
#   CHAIN=C0,H12r  : VM 2 = C0 (Stage 1b -> fold 5개), 이어서 NTL_STOP_AT까지 100분 이상 남았으면 H12r (fold 5개)
#   CHAIN=H12r     : VM 3 = H12r만 (VM 2에서 시간이 모자랐을 때), 다른 조합도 쉼표로 줄 수 있음 (예: CHAIN=H12 로 VM 1 이어 하기)
# 환경 변수: VM_START(VM을 잡은 유닉스 시각, 필수), CHAIN, STOP_H(기본 7.3), H12R_MIN_LEFT_MIN(기본 100), FULL_MIN_LEFT_MIN(기본 45).
# 실행 사본: /content/run/v14h12_<군>.ipynb, 로그: /content/out/<군>.log, 이 스크립트의 판단: /content/out/chain.log (nohup 출력).
# 끝 표시: 군마다 로그에 "== H12 TRAIN DONE <tag> ==", 실패 "== H12 FAIL ==", 이어 할 멈춤 "== H12 STOP ==".
# 체인 전체: "== CHAIN DONE: ... ==" 또는 "== CHAIN STOP: ... ==".
import os, subprocess, time

VM_START = float(os.environ["VM_START"])
CHAIN = [g for g in os.environ.get("CHAIN", "H12").split(",") if g]
STOP_H = float(os.environ.get("STOP_H", "7.3"))
H12R_MIN_LEFT_MIN = float(os.environ.get("H12R_MIN_LEFT_MIN", "100"))
FULL_MIN_LEFT_MIN = os.environ.get("FULL_MIN_LEFT_MIN", "45")
STOP_AT = int(VM_START + STOP_H * 3600)
TAGS = {"H12": "v14h12", "C0": "v14h12c0", "H12r": "v14h12r"}
assert all(g in TAGS for g in CHAIN), CHAIN


def say(msg):
    print(time.strftime("[%Y-%m-%d %H:%M:%S] ") + msg, flush=True)


def left_min():
    return (STOP_AT - time.time()) / 60


def run(group):
    p = f"/content/out/{group}.log"
    if os.path.exists(p):  # 이어 하기: 앞 실행의 로그를 남겨 둠
        os.replace(p, f"{p}.{int(os.path.getmtime(p))}")
    nb = f"v14h12_{group}"
    say(f"시작 {nb} -> {p} | NTL_STOP_AT {STOP_AT} ({time.strftime('%H:%M:%S', time.localtime(STOP_AT))}), 남은 {left_min():.0f}분")
    cmd = (f"cd /content/run && PYTHONUNBUFFERED=1 NTL_STOP_AT={STOP_AT} NTL_FULL_MIN_LEFT_MIN={FULL_MIN_LEFT_MIN} "
           f"papermill {nb}.ipynb /content/out/{nb}_executed.ipynb --log-output --no-progress-bar --request-save-on-cell-execute > {p} 2>&1")
    rc = subprocess.run(cmd, shell=True).returncode
    txt = open(p, errors="replace").read()
    done = f"== H12 TRAIN DONE {TAGS[group]} ==" in txt
    state = "DONE" if done else "STOP" if "== H12 STOP ==" in txt else "FAIL"
    say(f"끝 {nb}: 종료 코드 {rc}, {state}" + (" (full 건너뜀)" if "full 건너뜀" in txt else ""))
    return state


say(f"VM_START {int(VM_START)} ({time.strftime('%H:%M:%S', time.localtime(VM_START))}), 경과 {(time.time() - VM_START) / 3600:.2f}시간 | "
    f"CHAIN {CHAIN} | STOP_AT VM_START + {STOP_H}h")
res = {}
for i, g in enumerate(CHAIN):
    if g == "H12r" and i > 0 and left_min() < H12R_MIN_LEFT_MIN:
        say(f"NTL_STOP_AT까지 {left_min():.0f}분 < {H12R_MIN_LEFT_MIN:.0f}분: H12r를 이 VM에서 돌리지 않습니다(다음 VM에서 CHAIN=H12r).")
        res[g] = "SKIPPED"
        continue
    res[g] = run(g)
    if res[g] != "DONE":
        say(f"{g}가 끝나지 않았습니다({res[g]}). 뒤 군은 돌리지 않습니다. STOP이면 받아 둔 체크포인트·fold로 새 VM에서 같은 CHAIN으로 이어 합니다.")
        print(f"== CHAIN STOP: {res} ==", flush=True)
        raise SystemExit
print(f"== CHAIN DONE: {res} ==", flush=True)
