# VM 안에서 nohup으로 돕니다(vm_launch.py가 시작). (v14-H37: analysis_v14/H22_pair_xenc/colab/vm_chain.py에서 papermill 대신 h37_gpu.py를 돌리도록 고침)
# MODE=p0: h37_gpu.py p0 (fold 0, 군 C0:42 H37:42 C0:1042 H37:1042 R:42). MODE=main: h37_gpu.py main $ARGS (기본 fold 1~4, 군 4개).
# NTL_STOP_AT = VM_START + STOP_H시간(기본 2.75, 설계 4장: 넘으면 끝난 군까지 저장하고 멈춤).
# 환경 변수: VM_START(VM을 잡은 유닉스 시각, 필수), MODE(기본 p0), STOP_H, ARGS(h37_gpu.py에 넘길 군·--folds; 없으면 모드 기본값).
# 로그: /content/out/h37_gpu.log, 이 스크립트의 판단은 /content/out/chain.log.
import os, subprocess, time

VM_START = float(os.environ["VM_START"])
MODE = os.environ.get("MODE", "p0")
STOP_H = float(os.environ.get("STOP_H", "2.75"))
ARGS = os.environ.get("ARGS", "").replace(",,", " ")
assert MODE in ("p0", "main"), MODE


def say(msg):
    print(time.strftime("[%Y-%m-%d %H:%M:%S] ") + msg, flush=True)


p = "/content/out/h37_gpu.log"
if os.path.exists(p):  # 앞 실행의 로그를 남겨 둠
    os.replace(p, f"{p}.{int(os.path.getmtime(p))}")
stop_at = int(VM_START + STOP_H * 3600)
say(f"MODE {MODE} | VM_START {int(VM_START)} ({time.strftime('%H:%M:%S', time.localtime(VM_START))}), 경과 {(time.time() - VM_START) / 3600:.2f}시간, "
    f"STOP_H {STOP_H} -> NTL_STOP_AT {stop_at} ({time.strftime('%H:%M:%S', time.localtime(stop_at))}) | ARGS '{ARGS}'")
env = dict(os.environ, PYTHONUNBUFFERED="1", NTL_STOP_AT=str(stop_at), NTL_INPUT="/content/data", NTL_WORK="/content/out",
           NTL_DEB_MODEL="/content/data/ntl_deb_base", NTL_FOLD_REF="/content/run/oof_v4.npz", H37_STAGE1="/content/data/deb-init/ntl_deb_v11h4_stage1.pt",
           H37_CELLS="/content/run/h37_cells.json", H37_V11_OOF="/content/run/ntl_deb_v11h4_oof.npz", PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True",
           TOKENIZERS_PARALLELISM="false")
with open(p, "w") as f:
    rc = subprocess.run(f"cd /content/run && python h37_gpu.py {MODE} {ARGS}", shell=True, env=env, stdout=f, stderr=subprocess.STDOUT).returncode
txt = open(p, errors="replace").read()
ok = "== H37 TRAIN DONE ==" in txt and "== H37 FAIL ==" not in txt
say(f"끝 {MODE}: 종료 코드 {rc}, '== H37 TRAIN DONE ==' {'있음' if '== H37 TRAIN DONE ==' in txt else '없음'}, "
    f"'== H37 FAIL ==' {'있음' if '== H37 FAIL ==' in txt else '없음'}")
print(f"== CHAIN DONE: {MODE.upper()} DONE ==" if ok else f"== CHAIN STOP: {MODE.upper()} NOT DONE ==", flush=True)
