# VM 안에서 nohup으로 돕니다(vm_launch.py가 시작). v15-R6 design 6절 (v14-H48 colab/vm_chain.py를 복사해 고침).
#   CHAIN=REF42,S2042 (기본, VM 1): REF42 = seed 42 fold 0을 108스텝만 돌려 원 로그(Kaggle K2)와 비교(약 8분),
#        S2042 = Stage 2 seed 2042 fold 0~4 (fold 하나 약 32분). REF42가 FAIL이면 S2042를 돌리지 않습니다.
#   이어 하기(VM 2): CHAIN=S2042 (bootstrap.sh가 받아 둔 fold 가중치를 되돌려 놓음. 끝난 fold는 다시 학습하지 않음).
# 환경 변수: VM_START(VM을 잡은 유닉스 시각, 필수), CHAIN, STOP_H(기본 3.7), MIN_LEFT_MIN(기본 35: 둘째 군부터, NTL_STOP_AT까지
#   이보다 적게 남았으면 시작하지 않음), NTL_FOLD_MIN_LEFT_MIN(기본 33: S2042가 fold를 시작하는 데 필요한 남은 분).
# 실행 사본: /content/run/v15r6_<군>.ipynb, 로그: /content/out/<군>.log, 판단: /content/out/chain.log.
# 끝 표시(줄 맨 앞): S2042 "== R6 TRAIN DONE v15r6_s2042 ==", 실패 "== R6 FAIL ==", 이어 할 멈춤 "== R6 STOP ==".
#   REF42 "== R6 REF42 OK ==" / "== R6 REF42 NEAR ==" (둘 다 통과), 실패 "== R6 REF42 FAIL ==".
# 체인 전체: "== CHAIN DONE: ... ==" 또는 "== CHAIN STOP: ... ==".
import os, re, subprocess, time

VM_START = float(os.environ["VM_START"])
CHAIN = [g for g in os.environ.get("CHAIN", "REF42,S2042").split(",") if g]
STOP_H = float(os.environ.get("STOP_H", "3.7"))
MIN_LEFT_MIN = float(os.environ.get("MIN_LEFT_MIN", "35"))
FOLD_MIN_LEFT_MIN = os.environ.get("NTL_FOLD_MIN_LEFT_MIN", "33")
STOP_AT = int(VM_START + STOP_H * 3600)
assert all(g in ("REF42", "S2042") for g in CHAIN) and STOP_H <= 3.7, (CHAIN, STOP_H)


def say(msg):
    print(time.strftime("[%Y-%m-%d %H:%M:%S] ") + msg, flush=True)


def left_min():
    return (STOP_AT - time.time()) / 60


def has(txt, marker):  # 출력 줄 맨 앞의 표시만 셉니다(예외 추적에 찍힌 소스 줄은 세지 않음)
    return re.search(r"^" + re.escape(marker), txt, re.M) is not None


def run(group):
    p = f"/content/out/{group}.log"
    if os.path.exists(p):  # 이어 하기: 앞 실행의 로그를 남겨 둠
        os.replace(p, f"{p}.{int(os.path.getmtime(p))}")
    nb = f"v15r6_{group}"
    say(f"시작 {nb} -> {p} | NTL_STOP_AT {STOP_AT} ({time.strftime('%H:%M:%S', time.localtime(STOP_AT))}), 남은 {left_min():.0f}분")
    cmd = (f"cd /content/run && PYTHONUNBUFFERED=1 NTL_STOP_AT={STOP_AT} NTL_FOLD_MIN_LEFT_MIN={FOLD_MIN_LEFT_MIN} "
           f"papermill {nb}.ipynb /content/out/{nb}_executed.ipynb --log-output --no-progress-bar --request-save-on-cell-execute > {p} 2>&1")
    rc = subprocess.run(cmd, shell=True).returncode
    txt = open(p, errors="replace").read()
    if group == "REF42":
        state = "DONE" if rc == 0 and (has(txt, "== R6 REF42 OK ==") or has(txt, "== R6 REF42 NEAR ==")) else "FAIL"
        m = re.search(r"^R6 REF42 비교 .*", txt, re.M)
        say(f"REF42: {'OK' if has(txt, '== R6 REF42 OK ==') else 'NEAR' if has(txt, '== R6 REF42 NEAR ==') else 'FAIL'} | {m.group(0) if m else '비교 줄 없음'}")
    else:
        state = ("DONE" if rc == 0 and has(txt, "== R6 TRAIN DONE v15r6_s2042 ==") else "STOP" if has(txt, "== R6 STOP ==") else "FAIL")
        for line in re.findall(r"^fold \d: LoRA BA .*", txt, re.M):
            say(line)
    say(f"끝 {nb}: 종료 코드 {rc}, {state}")
    return state


say(f"VM_START {int(VM_START)} ({time.strftime('%H:%M:%S', time.localtime(VM_START))}), 경과 {(time.time() - VM_START) / 3600:.2f}시간 | "
    f"CHAIN {CHAIN} | STOP_AT VM_START + {STOP_H}h")
res = {}
for i, g in enumerate(CHAIN):
    if i > 0 and left_min() < MIN_LEFT_MIN:
        say(f"NTL_STOP_AT까지 {left_min():.0f}분 < {MIN_LEFT_MIN:.0f}분: {g}부터는 이 VM에서 돌리지 않습니다(다음 VM에서 남은 군으로 CHAIN).")
        res[g] = "SKIPPED"
        print(f"== CHAIN STOP: {res} ==", flush=True)
        raise SystemExit
    res[g] = run(g)
    if res[g] != "DONE":
        say(f"{g}가 끝나지 않았습니다({res[g]}). 뒤 군은 돌리지 않습니다. STOP이면 받아 둔 fold 가중치로 새 VM에서 CHAIN=S2042로 이어 합니다. "
            f"FAIL이면 이어 하지 않고 요청자에게 알립니다.")
        print(f"== CHAIN STOP: {res} ==", flush=True)
        raise SystemExit
print(f"== CHAIN DONE: {res} ==", flush=True)
