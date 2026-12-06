# VM 안에서 nohup으로 돕니다(vm_launch.py가 시작). v16-H6 design.md 3·4·5장 (v16-H3 colab/vm_chain.py를 복사해 고침: 베이스 Mistral, 곡선 출구 CURVE STOP).
# V16H6: "== V16H6 CURVE STOP =="(R1′ 곡선 출구, 종료 코드 6)도 이어 하지 않음.
#   순서: 판 기록 -> 베이스 받기와 sha256(vm_get_base.py, /content/out/base.log) -> 학습(train_v16h6_run.py, /content/out/V16H6.log).
#   이어 하기 VM: bootstrap.sh가 되돌려 놓은 체크포인트·가중치·곡선에서 이어 함(같은 명령).
# 환경 변수: VM_START(VM을 잡은 유닉스 시각, 필수), STOP_H(<= 3.7), H9_GPU_USED_H(앞 VM들의 GPU 합, 시간 예상용), H9_FOLD_MIN.
# 끝 표시(줄 맨 앞, V16H6.log): "== V16H6 TRAIN DONE ==", 이어 할 멈춤 "== V16H6 STOP ==" (종료 코드 3), 실패 "== V16H6 FAIL ==", 발산 멈춤 "== V16H6 DIVERGE STOP ==" (종료 코드 6, 이어 하지 않음).
# 체인 전체(chain.log): "== CHAIN DONE: ... ==", 이어 할 멈춤 "== CHAIN STOP: ... ==", 실패·발산 "== CHAIN FAIL: ... ==".
import os, re, subprocess, time

VM_START = float(os.environ["VM_START"])
STOP_H = float(os.environ.get("STOP_H", "3.7"))
STOP_AT = int(VM_START + STOP_H * 3600)
assert 0 < STOP_H <= 3.7, STOP_H


def say(msg):
    print(time.strftime("[%Y-%m-%d %H:%M:%S] ") + msg, flush=True)


def has(txt, marker):  # 출력 줄 맨 앞의 표시만 셉니다
    return re.search(r"^" + re.escape(marker), txt, re.M) is not None


def sh(c):
    r = subprocess.run(c, shell=True, capture_output=True, text=True)
    return (r.stdout + r.stderr).strip()


say(f"VM_START {int(VM_START)} ({time.strftime('%H:%M:%S', time.localtime(VM_START))}), 경과 {(time.time() - VM_START) / 3600:.2f}시간 | "
    f"STOP_AT VM_START + {STOP_H}h ({time.strftime('%H:%M:%S', time.localtime(STOP_AT))}) | "
    f"GPU {sh('nvidia-smi --query-gpu=name,memory.total,compute_cap --format=csv,noheader')}")
res = {}
say("판: " + sh("python -c 'import torch, transformers, accelerate, numpy; print(\"torch\", torch.__version__, \"transformers\", "
                "transformers.__version__, \"accelerate\", accelerate.__version__, \"numpy\", numpy.__version__)' 2>&1 | tail -1"))
# 1. 베이스
rc = subprocess.run("cd /content/run && python vm_get_base.py > /content/out/base.log 2>&1", shell=True).returncode
btxt = open("/content/out/base.log", errors="replace").read()
say(f"베이스: 종료 코드 {rc} | " + (re.search(r"^T0 .*", btxt, re.M).group(0) if re.search(r"^T0 .*", btxt, re.M) else btxt[-300:]))
if rc != 0 or not has(btxt, "== V16H6 BASE OK =="):
    res["BASE"] = "FAIL"
    print(f"== CHAIN FAIL: {res} ==", flush=True)  # V16H6: 베이스 실패는 이어 하지 않음
    raise SystemExit
res["BASE"] = "DONE"
# 2. 학습
p = "/content/out/V16H6.log"
if os.path.exists(p):  # 같은 VM에서 다시 시작: 앞 로그를 남겨 둠
    os.replace(p, f"{p}.{int(os.path.getmtime(p))}")
say(f"학습 시작 -> {p} | NTL_STOP_AT {STOP_AT}, 남은 {(STOP_AT - time.time()) / 60:.0f}분 | H9_GPU_USED_H {os.environ.get('H9_GPU_USED_H', '0')}")
cmd = (f"cd /content/v16h6 && PYTHONUNBUFFERED=1 H9_ROOT=/content/v16h6 NTL_INPUT=/content/data NTL_WORK=/content/out/V16H6 NTL_OUT=/content/out/V16H6 "
       f"NTL_BASE_MODEL=/content/models/Mistral-7B-v0.3 NTL_STOP_AT={STOP_AT} H9_VM_START={int(VM_START)} "
       f"H9_GPU_USED_H={os.environ.get('H9_GPU_USED_H', '0')} "
       f"H9_FOLD_MIN={os.environ.get('H9_FOLD_MIN', '30')} "
       f"PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TOKENIZERS_PARALLELISM=false "
       f"python -u analysis_v16/H6_family2/train_v16h6_run.py --stage main --struct L24A > {p} 2>&1")
rc = subprocess.run(cmd, shell=True).returncode
txt = open(p, errors="replace").read()
for pat in (r"^V16H6 설정 .*", r"^T7 GPU .*", r"^\[probe\] 고른 설정: .*", r"^탐침 결과를 씁니다.*", r"^H9 GPU 바뀜.*", r"^H9 시간 예상 .*", r"^== V16H6 BUDGET WARN ==.*",
            r"^V16H6 곡선 점 .*", r"^\[stage1\] V16H6 lr .*", r"^\[stage1\] H9 epoch 1 배치 .*", r"^T4 Stage 1 .*", r"^H9 Stage 2가 쓸 .*",
            r"^stage2-fold\d-s\d+: fold \d 단독 BA .*", r"^합친 OOF BA .*", r"^T9 fp16 일치 .*", r"^== V16H6 STOP ==.*", r"^== V16H6 DIVERGE STOP ==.*", r"^== V16H6 CURVE STOP ==.*", r"^V16H6 발산 점검 .*", r"^T5b .*", r"^T5 .*", r"^== V16H6 FAIL ==.*"):
    for line in re.findall(pat, txt, re.M):
        say(line[:300])
if rc == 0 and has(txt, "== V16H6 TRAIN DONE =="):
    res["TRAIN"] = "DONE"
elif rc == 3 and has(txt, "== V16H6 STOP =="):
    res["TRAIN"] = "STOP"
elif rc == 6 and has(txt, "== V16H6 DIVERGE STOP =="):
    res["TRAIN"] = "DIVERGE"  # 이어 하지 않음
elif rc == 6 and has(txt, "== V16H6 CURVE STOP =="):
    res["TRAIN"] = "CURVE"  # V16H6: R1′ 곡선 출구, 이어 하지 않음
else:
    res["TRAIN"] = "FAIL"
say(f"끝 학습: 종료 코드 {rc}, {res['TRAIN']} | VM 경과 {(time.time() - VM_START) / 3600:.2f}시간")
print(f"== CHAIN {dict(DONE='DONE', STOP='STOP').get(res['TRAIN'], 'FAIL')}: {res} ==", flush=True)
