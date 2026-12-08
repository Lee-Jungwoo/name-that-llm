# VM 안에서 nohup으로 돕니다(vm_launch.py가 시작). v18-H4 Colab 이어 하기 (v18-H9 colab/vm_chain.py 복사, 학습 사본·표시 줄만 바꿈).
#   1) 베이스 받기·확인(vm_get_base.py, 로그 /content/out/base.log)  2) 학습 python train_h4v18c_run.py --stage main --struct L27A-Q14 (로그 /content/out/main.log)
# 환경 변수: VM_START(VM을 잡은 유닉스 시각, 필수), MODE(main만), STOP_H(기본 2.0, 3.7보다 크게 못 줌), MIN_LEFT_MIN(기본 30: 학습을 시작하는 데 필요한 남은 분).
# NTL_CFG는 늘 {} 입니다(배치·frac·예산은 PC 첫 실행의 probe.json 그대로, S1 12-09).
# 학습 종료 코드: 0 + "== H4v18 MAIN GPU DONE ==" -> DONE, 3 + "== H4v18 VM STOP ==" -> STOP(다음 VM에서 같은 MODE로 이어 함),
#   6 + "== H4v18 (DIVERGE|CURVE) STOP ==" -> CURVE_STOP, 4 + "== H4v18 RESUME MISMATCH ==" -> RESUME_MISMATCH (둘 다 이어 하지 말고 요청자에게), 그 밖 -> FAIL.
# 체인 전체 끝 줄: "== CHAIN DONE: ... ==" / "== CHAIN STOP: ... ==" / "== CHAIN FAIL: ... ==".
import os, re, subprocess, time

VM_START = float(os.environ["VM_START"])
MODE = os.environ.get("MODE", "main")
STOP_H = float(os.environ.get("STOP_H", "2.0"))
MIN_LEFT_MIN = float(os.environ.get("MIN_LEFT_MIN", "30"))
STOP_AT = int(VM_START + STOP_H * 3600)
assert MODE == "main" and STOP_H <= 3.7, (MODE, STOP_H)
DONE = "== H4v18 MAIN GPU DONE =="
TRAIN = "/content/repo/analysis_v18/H4_14b_data/train_h4v18c_run.py"


def say(msg):
    print(time.strftime("[%Y-%m-%d %H:%M:%S] ") + msg, flush=True)


def left_min():
    return (STOP_AT - time.time()) / 60


def has(txt, marker):  # 출력 줄 맨 앞의 표시만 셉니다
    return re.search(r"^" + re.escape(marker), txt, re.M) is not None


say(f"VM_START {int(VM_START)} ({time.strftime('%H:%M:%S', time.localtime(VM_START))}), 경과 {(time.time() - VM_START) / 3600:.2f}시간 | MODE {MODE} | "
    f"STOP_AT VM_START + {STOP_H}h ({time.strftime('%H:%M:%S', time.localtime(STOP_AT))})")
rc = subprocess.run("cd /content/run && python vm_get_base.py >> /content/out/base.log 2>&1", shell=True).returncode
base_txt = open("/content/out/base.log", errors="replace").read()
for line in re.findall(r"^(?:T0 .*|베이스 받음.*)", base_txt, re.M)[-2:]:
    say(line[:300])
if rc != 0:
    say(f"베이스 받기·확인 실패(종료 코드 {rc})")
    print(f"== CHAIN FAIL: {{'base': 'FAIL'}} ==", flush=True)
    raise SystemExit
if left_min() < MIN_LEFT_MIN:
    say(f"NTL_STOP_AT까지 {left_min():.0f}분 < {MIN_LEFT_MIN:.0f}분: 학습을 시작하지 않습니다(다음 VM에서 같은 MODE).")
    print(f"== CHAIN STOP: {{'{MODE}': 'SKIPPED'}} ==", flush=True)
    raise SystemExit
p = f"/content/out/{MODE}.log"
if os.path.exists(p):  # 같은 VM에서 다시 돌릴 때: 앞 실행의 로그를 남겨 둠
    os.replace(p, f"{p}.{int(os.path.getmtime(p))}")
say(f"시작 train_h4v18c_run.py --stage {MODE} --struct L27A-Q14 -> {p} | NTL_STOP_AT {STOP_AT}, 남은 {left_min():.0f}분 | NTL_CFG {{}}")
env = dict(os.environ, PYTHONUNBUFFERED="1", NTL_STOP_AT=str(STOP_AT), NTL_CFG="{}", H4C_ROOT="/content/repo", NTL_INPUT="/content/repo/data",
           NTL_BASE_MODEL="/content/models/Qwen3-14B-Base", PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True", TOKENIZERS_PARALLELISM="false")
with open(p, "w") as f:
    rc = subprocess.run(["python", "-u", TRAIN, "--stage", MODE, "--struct", "L27A-Q14"], stdout=f, stderr=subprocess.STDOUT,
                        env=env, cwd="/content/repo").returncode
txt = open(p, errors="replace").read()
if rc == 0 and has(txt, DONE):
    state = "DONE"
elif rc == 3 and has(txt, "== H4v18 VM STOP =="):
    state = "STOP"
elif rc == 6 and (has(txt, "== H4v18 CURVE STOP ==") or has(txt, "== H4v18 DIVERGE STOP ==")):
    state = "CURVE_STOP"
elif rc == 4 and has(txt, "== H4v18 RESUME MISMATCH =="):
    state = "RESUME_MISMATCH"
else:
    state = "FAIL"
for pat in (r"^T[1-8] .*", r"^H4c .*", r"^\[stage1\] H4c .*", r"^\[stage1\] 체크포인트에서 이어 하기.*", r"^탐침 결과를 씁니다.*",
            r"^\[stage1-val\] .*", r"^\[H4v18 곡선\] .*", r"^\[stage1\] 시간 예산 도달.*", r"^\[stage1\] 완료.*", r"^Stage-1만 fold 0 단독 BA.*",
            r"^stage2-fold\d-s\d+: fold \d 단독 BA.*", r"^합친 OOF BA.*", r"^Stage 2 fold 0 BA.*", r"^== H4v18 .*"):
    for line in re.findall(pat, txt, re.M):
        say(line[:300])
say(f"끝 train_h4v18c_run.py --stage {MODE}: 종료 코드 {rc}, {state}, 남은 {left_min():.0f}분")
print(f"== CHAIN {'DONE' if state == 'DONE' else ('STOP' if state == 'STOP' else 'FAIL')}: {{'{MODE}': '{state}'}} ==", flush=True)
