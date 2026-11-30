# VM 안에서 nohup으로 돕니다(vm_launch.py가 시작). v12-H8: lm_tokens.py 한 번(HF Qwen/Qwen3-4B-Base fp16, train 2,699개).
# (analysis_v12/H5_pair_rank/colab/vm_chain.py에서 고침: 노트북 대신 스크립트 하나)
# 환경 변수: VM_START(VM을 잡은 유닉스 시각, 필수). NTL_STOP_AT = VM_START + 1.5시간(설계 3.1)을 lm_tokens.py에 넘깁니다.
# 로그: /content/out/colab_lm_tokens.log(lm_tokens.py 출력), 이 스크립트의 판단은 /content/out/chain.log(nohup 출력).
import os, subprocess, time

VM_START = float(os.environ["VM_START"])
STOP_H = 1.5
DONE = "### H8 LM 토큰 끝"


def say(msg):
    print(time.strftime("[%Y-%m-%d %H:%M:%S] ") + msg, flush=True)


stop_at = int(VM_START + STOP_H * 3600)
say(f"VM_START {int(VM_START)} ({time.strftime('%H:%M:%S', time.localtime(VM_START))}), 경과 {(time.time() - VM_START) / 3600:.2f}시간 | "
    f"NTL_STOP_AT {stop_at} ({time.strftime('%H:%M:%S', time.localtime(stop_at))})")
p = "/content/out/colab_lm_tokens.log"
if os.path.exists(p):  # 앞 실행의 로그를 남겨 둠
    os.replace(p, f"{p}.{int(os.path.getmtime(p))}")
cmd = (f"cd /content/run && PYTHONUNBUFFERED=1 NTL_STOP_AT={stop_at} timeout {max(60, stop_at - int(time.time()))} "
       f"python -W ignore lm_tokens.py --model Qwen/Qwen3-4B-Base --csv /content/data/name-that-llm/train.csv "
       f"--out /content/out/lm_tokens_train.npz --dtype fp16 --device cuda > {p} 2>&1")
say("시작: " + cmd)
rc = subprocess.run(cmd, shell=True).returncode
ok = DONE in open(p, errors="replace").read()
say(f"끝 lm_tokens.py: 종료 코드 {rc}, '{DONE}' {'있음' if ok else '없음'}")
print("== CHAIN DONE: H8 LM DONE ==" if ok else "== CHAIN STOP: H8 LM NOT DONE ==", flush=True)
