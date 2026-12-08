# v18-H8: make_colab.py가 H11 colab/vm_chain.py에서 만듦(경로·이름만 바꿈).
# VM 안에서 nohup으로 돕니다(vm_launch.py가 시작). 실험 v15-H8 design.md 3.2·4·5장 (H6c colab/vm_chain.py 복사).
#   1) 베이스 받기·확인(vm_get_base.py, 로그 /content/out/base.log)  2) 학습 python train_h8x_run.py --stage main (로그 /content/out/<MODE>.log)
# 환경 변수: VM_START(VM을 잡은 유닉스 시각, 필수), MODE(main만), STOP_H(기본 3.7, 그보다 크게 못 줌), MIN_LEFT_MIN(기본 30: 학습을 시작하는 데 필요한 남은 분).
# NTL_CFG는 bootstrap이 올린 /content/run/ntl_cfg.json(없으면 {}).
# 학습 종료 코드: 0 + "== H8 MAIN GPU DONE ==" -> DONE, 3 + "== H8 VM STOP ==" -> STOP(다음 VM에서 같은 MODE로 이어 함),
#   5 + "== H8 BUDGET STOP ==" -> BUDGET_STOP, 6 + "== H8 CURVE STOP ==" -> CURVE_STOP (둘 다 이어 하지 말고 요청자에게), 그 밖 -> FAIL.
# 체인 전체 끝 줄: "== CHAIN DONE: ... ==" / "== CHAIN STOP: ... ==" / "== CHAIN FAIL: ... ==".
import json, os, re, subprocess, time

VM_START = float(os.environ["VM_START"])
MODE = os.environ.get("MODE", "main")
STOP_H = float(os.environ.get("STOP_H", "3.7"))
MIN_LEFT_MIN = float(os.environ.get("MIN_LEFT_MIN", "30"))
STOP_AT = int(VM_START + STOP_H * 3600)
assert MODE == "main" and STOP_H <= 3.7, (MODE, STOP_H)
DONE = "== H8 MAIN GPU DONE =="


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
cfg = open("/content/run/ntl_cfg.json").read().strip() if os.path.exists("/content/run/ntl_cfg.json") else "{}"
json.loads(cfg)
p = f"/content/out/{MODE}.log"
if os.path.exists(p):  # 같은 VM에서 다시 돌릴 때: 앞 실행의 로그를 남겨 둠
    os.replace(p, f"{p}.{int(os.path.getmtime(p))}")
say(f"시작 train_h8x_run.py --stage {MODE} -> {p} | NTL_STOP_AT {STOP_AT}, 남은 {left_min():.0f}분 | NTL_CFG {cfg}")
env = dict(os.environ, PYTHONUNBUFFERED="1", NTL_STOP_AT=str(STOP_AT), NTL_CFG=cfg, H6C_ROOT="/content/repo", NTL_INPUT="/content/repo/data",
           NTL_BASE_MODEL="/content/models/Qwen3.8-27B-text32", PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True", TOKENIZERS_PARALLELISM="false")
with open(p, "w") as f:
    rc = subprocess.run(["python", "-u", "/content/repo/analysis_v18/H8_27b/train_h8x_run.py", "--stage", MODE], stdout=f, stderr=subprocess.STDOUT,
                        env=env, cwd="/content/repo").returncode
txt = open(p, errors="replace").read()
if rc == 0 and has(txt, DONE):
    state = "DONE"
elif rc == 3 and has(txt, "== H8 VM STOP =="):
    state = "STOP"
elif rc == 5 and has(txt, "== H8 BUDGET STOP =="):
    state = "BUDGET_STOP"
elif rc == 6 and has(txt, "== H8 CURVE STOP =="):
    state = "CURVE_STOP"
else:
    state = "FAIL"
for pat in (r"^T[1-8] .*", r"^H6c 정밀도.*", r"^H8 .*", r"^\[probe\] P\d .*", r"^\[stage1\] H6c .*", r"^\[stage1\] 체크포인트에서 이어 하기.*", r"^\[probe\] 고른 설정.*",
            r"^\[stage1-val\] .*", r"^\[stage1\] 시간 예산 도달.*", r"^\[stage1\] 완료.*", r"^Stage-1만 fold 0 단독 BA.*", r"^stage2-fold\d-s\d+: fold \d 단독 BA.*",
            r"^합친 OOF BA.*", r"^H6c seed .*", r"^== H8 .*"):
    for line in re.findall(pat, txt, re.M):
        say(line[:300])
say(f"끝 train_h8x_run.py --stage {MODE}: 종료 코드 {rc}, {state}, 남은 {left_min():.0f}분")
print(f"== CHAIN {'DONE' if state == 'DONE' else ('STOP' if state == 'STOP' else 'FAIL')}: {{'{MODE}': '{state}'}} ==", flush=True)
