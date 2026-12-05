# VM 안에서 nohup으로 돕니다(vm_launch.py가 시작). 재는 일 v15-R15 design.md 3장 (v15-R9b colab/vm_chain.py를 복사해 고침: 학습 대신 추론).
#   순서: bitsandbytes 확인·설치(PC 0.50.2) -> 베이스 받기와 sha256(vm_get_base.py, /content/out/base.log) -> 추론(r15_infer.py, /content/out/R15.log).
#   이어 하기 VM: bootstrap.sh가 되돌려 놓은 fold 모델 파일·r15_plan.json은 다시 하지 않음(r15_infer.py가 건너뜀).
# 환경 변수: VM_START(VM을 잡은 유닉스 시각, 필수), STOP_H(기본 2.9, 최대 2.9).
# 끝 표시(줄 맨 앞, R15.log): "== R15 INFER DONE ==", 이어 할 멈춤 "== R15 STOP ==", 실패 "== R15 FAIL ==".
# 체인 전체(chain.log): "== CHAIN DONE: ... ==" 또는 "== CHAIN STOP: ... ==".
import os, re, subprocess, time

VM_START = float(os.environ["VM_START"])
STOP_H = float(os.environ.get("STOP_H", "2.9"))
STOP_AT = int(VM_START + STOP_H * 3600)
assert STOP_H <= 2.9, STOP_H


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
# 1. bitsandbytes (PC는 0.50.2)
v = sh("python -c 'import bitsandbytes; print(bitsandbytes.__version__)' 2>&1 | tail -1")
if not re.match(r"^\d+\.\d+", v):
    say("bitsandbytes 없음 -> 설치: " + sh("pip install -q bitsandbytes==0.50.2 2>&1 | tail -2 || true"))
    v = sh("python -c 'import bitsandbytes; print(bitsandbytes.__version__)' 2>&1 | tail -1")
    if not re.match(r"^\d+\.\d+", v):
        say("0.50.2 설치 실패 -> 최신판: " + sh("pip install -q -U bitsandbytes 2>&1 | tail -2"))
        v = sh("python -c 'import bitsandbytes; print(bitsandbytes.__version__)' 2>&1 | tail -1")
say("판: bitsandbytes " + v + " | " + sh("python -c 'import torch, transformers, accelerate; print(\"torch\", torch.__version__, \"transformers\", "
                                          "transformers.__version__, \"accelerate\", accelerate.__version__)' 2>&1 | tail -1"))
# 2. 베이스
rc = subprocess.run("cd /content/run && python vm_get_base.py > /content/out/base.log 2>&1", shell=True).returncode
btxt = open("/content/out/base.log", errors="replace").read()
say(f"베이스: 종료 코드 {rc} | " + (re.search(r"^T0 .*", btxt, re.M).group(0) if re.search(r"^T0 .*", btxt, re.M) else btxt[-300:]))
if rc != 0 or not has(btxt, "== R15 BASE OK =="):
    res["BASE"] = "FAIL"
    print(f"== CHAIN STOP: {res} ==", flush=True)
    raise SystemExit
res["BASE"] = "DONE"
# 3. 추론
p = "/content/out/R15.log"
if os.path.exists(p):  # 이어 하기: 앞 실행의 로그를 남겨 둠
    os.replace(p, f"{p}.{int(os.path.getmtime(p))}")
say(f"추론 시작 -> {p} | R15_STOP_AT {STOP_AT}, 남은 {(STOP_AT - time.time()) / 60:.0f}분")
cmd = (f"cd /content/r15 && PYTHONUNBUFFERED=1 R15_SRC=/content/r15/train_h3.py R15_IN=/content/r15/in R15_OUT=/content/out/R15 "
       f"NTL_BASE_MODEL=/content/models/Qwen3-8B-Base R15_VM_START={int(VM_START)} R15_STOP_AT={STOP_AT} "
       f"PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TOKENIZERS_PARALLELISM=false python -u r15_infer.py > {p} 2>&1")
rc = subprocess.run(cmd, shell=True).returncode
txt = open(p, errors="replace").read()
for pat in (r"^\[R15 .*(?:환경|판독기 올림|nf4 확인|대리 표본 정하기|PC OOF와 1순위 일치|RECHECK LOW|요약|멈춤).*", r"^== R15 STOP ==.*", r"^== R15 FAIL ==.*"):
    for line in re.findall(pat, txt, re.M):
        say(line[:300])
if rc == 0 and has(txt, "== R15 INFER DONE =="):
    res["INFER"] = "DONE"
elif rc == 3 and has(txt, "== R15 STOP =="):
    res["INFER"] = "STOP"
else:
    res["INFER"] = "FAIL"
say(f"끝 추론: 종료 코드 {rc}, {res['INFER']} | VM 경과 {(time.time() - VM_START) / 3600:.2f}시간")
print(f"== CHAIN {'DONE' if res['INFER'] == 'DONE' else 'STOP'}: {res} ==", flush=True)
