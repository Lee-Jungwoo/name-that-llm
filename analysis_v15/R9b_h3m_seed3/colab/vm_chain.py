# VM 안에서 nohup으로 돕니다(vm_launch.py가 시작). v15-R9b design.md 5장·8장 (v15-R3 colab/vm_chain.py를 복사해 고침: papermill 대신 python 스크립트).
#   순서: bitsandbytes 확인·설치 -> 베이스 받기와 sha256(vm_get_base.py, /content/out/base.log) -> 학습(train_r9b_run.py, /content/out/SEEDS.log).
#   CHAIN=REF,SEEDS (VM 1): 학습 프로세스가 먼저 재현 점검(seed 42 fold 0, 108스텝)을 하고 같음·가까움이면 seed 2042 -> 3042 -> 4042 (시드마다 fold 0~4).
#   CHAIN=SEEDS (이어 하기 VM): 재현 점검 없이, bootstrap.sh가 되돌려 놓은 fold 가중치·조각은 다시 학습하지 않고 남은 것만.
# 환경 변수: VM_START(VM을 잡은 유닉스 시각, 필수), CHAIN, STOP_H(기본 3.7), R9B_FOLD_MIN(재현 점검 전 fold 필요 분, 기본 50).
# 끝 표시(줄 맨 앞, SEEDS.log): "== R9b TRAIN DONE ==", 이어 할 멈춤 "== R9b STOP ==", 실패 "== R9b FAIL ==" / "== R9b REF FAIL ==".
# 체인 전체(chain.log): "== CHAIN DONE: ... ==" 또는 "== CHAIN STOP: ... ==".
import os, re, subprocess, time

VM_START = float(os.environ["VM_START"])
CHAIN = [g for g in os.environ.get("CHAIN", "REF,SEEDS").split(",") if g]
STOP_H = float(os.environ.get("STOP_H", "3.7"))
STOP_AT = int(VM_START + STOP_H * 3600)
assert CHAIN in (["REF", "SEEDS"], ["SEEDS"]) and STOP_H <= 3.7, (CHAIN, STOP_H)


def say(msg):
    print(time.strftime("[%Y-%m-%d %H:%M:%S] ") + msg, flush=True)


def has(txt, marker):  # 출력 줄 맨 앞의 표시만 셉니다
    return re.search(r"^" + re.escape(marker), txt, re.M) is not None


def sh(c):
    r = subprocess.run(c, shell=True, capture_output=True, text=True)
    return (r.stdout + r.stderr).strip()


say(f"VM_START {int(VM_START)} ({time.strftime('%H:%M:%S', time.localtime(VM_START))}), 경과 {(time.time() - VM_START) / 3600:.2f}시간 | "
    f"CHAIN {CHAIN} | STOP_AT VM_START + {STOP_H}h ({time.strftime('%H:%M:%S', time.localtime(STOP_AT))}) | "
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
if rc != 0 or not has(btxt, "== R9b BASE OK =="):
    res["BASE"] = "FAIL"
    print(f"== CHAIN STOP: {res} ==", flush=True)
    raise SystemExit
res["BASE"] = "DONE"
# 3. 학습 (재현 점검 포함)
p = "/content/out/SEEDS.log"
if os.path.exists(p):  # 이어 하기: 앞 실행의 로그를 남겨 둠
    os.replace(p, f"{p}.{int(os.path.getmtime(p))}")
ref = "1" if "REF" in CHAIN else "0"
say(f"학습 시작 -> {p} | R9B_REF {ref} | NTL_STOP_AT {STOP_AT}, 남은 {(STOP_AT - time.time()) / 60:.0f}분")
cmd = (f"cd /content/r9b && PYTHONUNBUFFERED=1 R9B_ROOT=/content/r9b NTL_INPUT=/content/data NTL_WORK=/content/out/R9b NTL_OUT=/content/out/R9b "
       f"NTL_BASE_MODEL=/content/models/Qwen3-8B-Base NTL_CFG='{{\"lora_stage2_seeds\": [2042, 3042, 4042]}}' NTL_STOP_AT={STOP_AT} "
       f"R9B_REF={ref} R9B_VM_START={int(VM_START)} R9B_FOLD_MIN={os.environ.get('R9B_FOLD_MIN', '50')} "
       f"PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TOKENIZERS_PARALLELISM=false "
       f"python -u analysis_v15/R9b_h3m_seed3/train_r9b_run.py --stage main --struct L18A > {p} 2>&1")
rc = subprocess.run(cmd, shell=True).returncode
txt = open(p, errors="replace").read()
for pat in (r"^R9b 정밀도: .*", r"^R9b REF 비교 .*", r"^== R9b REF \w+ ==.*", r"^R9b 시간 예상 .*", r"^stage2-fold\d-s\d+: fold \d 단독 BA .*",
            r"^R9b seed \d+ 합친 OOF BA .*", r"^== R9b STOP ==.*", r"^== R9b FAIL ==.*"):
    for line in re.findall(pat, txt, re.M):
        say(line[:300])
if rc == 0 and has(txt, "== R9b TRAIN DONE =="):
    res["SEEDS"] = "DONE"
elif rc == 3 and has(txt, "== R9b STOP =="):
    res["SEEDS"] = "STOP"
elif has(txt, "== R9b REF FAIL =="):
    res["SEEDS"] = "REF_FAIL"
else:
    res["SEEDS"] = "FAIL"
say(f"끝 학습: 종료 코드 {rc}, {res['SEEDS']} | VM 경과 {(time.time() - VM_START) / 3600:.2f}시간")
print(f"== CHAIN {'DONE' if res['SEEDS'] == 'DONE' else 'STOP'}: {res} ==", flush=True)
