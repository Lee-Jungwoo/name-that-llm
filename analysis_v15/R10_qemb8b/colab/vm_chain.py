# VM 안에서 nohup으로 돕니다(vm_launch.py가 시작). v15-R10 design 6절 (v15-R3 colab/vm_chain.py를 복사해 고침).
#   CHAIN=S1,S2 (기본, VM 1·VM 2 모두): S1 = Stage 1(예산 A 5,623스텝, T4 약 326분. 체크포인트 이어 하기),
#        S2 = Stage 2 fold 0 (약 34분). S1이 STOP(시간 예산)이나 FAIL이면 S2를 돌리지 않습니다.
#   VM 1은 S1이 "== R10 STAGE1 STOP =="으로 멈추는 것이 정상입니다. VM 2는 bootstrap.sh가 되돌려 놓은 체크포인트에서 이어 합니다.
# 환경 변수: VM_START(VM을 잡은 유닉스 시각, 필수), CHAIN, STOP_H(기본 3.7, 그보다 크게 못 줌), MIN_LEFT_MIN(기본 40: S2를 시작하는 데 필요한 남은 분),
#   NTL_FOLD_MIN_LEFT_MIN(기본 36: S2가 fold 0 학습을 시작하는 데 필요한 남은 분), NTL_S1_MARGIN_MIN(기본 10: S1이 NTL_STOP_AT보다 이만큼 먼저 멈춤).
# 실행 사본: /content/run/v15r10_<군>.ipynb, 로그: /content/out/<군>.log, 판단: /content/out/chain.log.
# 끝 표시(줄 맨 앞): S1 "== R10 STAGE1 DONE ==", 이어 할 멈춤 "== R10 STAGE1 STOP ==". S2 "== R10 STAGE2 DONE ==", 이어 할 멈춤 "== R10 STOP ==". 실패 "== R10 FAIL ==".
# 체인 전체: "== CHAIN DONE: ... ==" 또는 "== CHAIN STOP: ... ==".
import os, re, subprocess, time

VM_START = float(os.environ["VM_START"])
CHAIN = [g for g in os.environ.get("CHAIN", "S1,S2").split(",") if g]
STOP_H = float(os.environ.get("STOP_H", "3.7"))
MIN_LEFT_MIN = float(os.environ.get("MIN_LEFT_MIN", "40"))
FOLD_MIN_LEFT_MIN = os.environ.get("NTL_FOLD_MIN_LEFT_MIN", "36")
S1_MARGIN_MIN = os.environ.get("NTL_S1_MARGIN_MIN", "10")
STOP_AT = int(VM_START + STOP_H * 3600)
assert all(g in ("S1", "S2") for g in CHAIN) and STOP_H <= 3.7, (CHAIN, STOP_H)
DONE = {"S1": "== R10 STAGE1 DONE ==", "S2": "== R10 STAGE2 DONE =="}
STOP = {"S1": "== R10 STAGE1 STOP ==", "S2": "== R10 STOP =="}


def say(msg):
    print(time.strftime("[%Y-%m-%d %H:%M:%S] ") + msg, flush=True)


def left_min():
    return (STOP_AT - time.time()) / 60


def has(txt, marker):  # 출력 줄 맨 앞의 표시만 셉니다(예외 추적에 찍힌 소스 줄은 세지 않음)
    return re.search(r"^" + re.escape(marker), txt, re.M) is not None


def run(group):
    p = f"/content/out/{group}.log"
    if os.path.exists(p):  # 같은 VM에서 다시 돌릴 때: 앞 실행의 로그를 남겨 둠
        os.replace(p, f"{p}.{int(os.path.getmtime(p))}")
    nb = f"v15r10_{group}"
    say(f"시작 {nb} -> {p} | NTL_STOP_AT {STOP_AT} ({time.strftime('%H:%M:%S', time.localtime(STOP_AT))}), 남은 {left_min():.0f}분")
    cmd = (f"cd /content/run && PYTHONUNBUFFERED=1 NTL_STOP_AT={STOP_AT} NTL_FOLD_MIN_LEFT_MIN={FOLD_MIN_LEFT_MIN} NTL_S1_MARGIN_MIN={S1_MARGIN_MIN} "
           f"papermill {nb}.ipynb /content/out/{nb}_executed.ipynb --log-output --no-progress-bar --request-save-on-cell-execute > {p} 2>&1")
    rc = subprocess.run(cmd, shell=True).returncode
    txt = open(p, errors="replace").read()
    if has(txt, "== R10 FAIL =="):
        state = "FAIL"
    elif rc == 0 and has(txt, DONE[group]):
        state = "DONE"
    elif has(txt, STOP[group]):
        state = "STOP"
    else:
        state = "FAIL"
    for pat in (r"^T2b .*", r"^T3 .*", r"^T5 .*", r"^T6 .*", r"^\[stage1\] 체크포인트에서 이어 하기.*", r"^\[stage1-val\] .*", r"^\[stage1\] 시간 예산 도달.*",
                r"^\[stage1\] 완료.*", r"^stage1 fold 0 BA.*", r"^fold \d: LoRA BA .*", r"^== R10 .*"):
        for line in re.findall(pat, txt, re.M):
            say(line[:300])
    say(f"끝 {nb}: 종료 코드 {rc}, {state}")
    return state


say(f"VM_START {int(VM_START)} ({time.strftime('%H:%M:%S', time.localtime(VM_START))}), 경과 {(time.time() - VM_START) / 3600:.2f}시간 | "
    f"CHAIN {CHAIN} | STOP_AT VM_START + {STOP_H}h")
res = {}
for i, g in enumerate(CHAIN):
    if g == "S2" and left_min() < MIN_LEFT_MIN:
        say(f"NTL_STOP_AT까지 {left_min():.0f}분 < {MIN_LEFT_MIN:.0f}분: S2는 이 VM에서 돌리지 않습니다(다음 VM에서 CHAIN=S2).")
        res[g] = "SKIPPED"
        print(f"== CHAIN STOP: {res} ==", flush=True)
        raise SystemExit
    res[g] = run(g)
    if res[g] != "DONE":
        say(f"{g}가 끝나지 않았습니다({res[g]}). 뒤 군은 돌리지 않습니다. STOP이면 받아 둔 체크포인트로 새 VM에서 같은 CHAIN으로 이어 합니다. "
            f"FAIL이면 이어 하지 않고 요청자에게 알립니다.")
        print(f"== CHAIN STOP: {res} ==", flush=True)
        raise SystemExit
print(f"== CHAIN DONE: {res} ==", flush=True)
