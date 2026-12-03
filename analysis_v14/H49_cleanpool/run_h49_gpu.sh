#!/usr/bin/env bash
# 실험 14-H49 GPU (이 PC RTX 3060, nohup). 저장소 루트에서: nohup bash analysis_v14/H49_cleanpool/run_h49_gpu.sh p0 > /dev/null 2>&1 &
# 모드: p0 (설계 3.4절 2번, 이어 하기 가능) | main (S2 지시 뒤에만, 설계 6장)
# 먼저 out/v14/H49/arms.npz가 있어야 합니다 (p00_audit.py arms).
# 로그: out/v14/H49/h49_gpu.log (p0) / out/v14/H49/h49_main.log (main), 덧붙여 씀.
# 끝 표시 "== H49 P0 GPU DONE ==" / "== H49 MAIN GPU DONE ==", 실패는 Traceback 또는 "== H49 FAIL ==".
# PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True는 쓰지 않습니다 (이 PC WSL에서 죽음).
set -uo pipefail
cd "$(dirname "$0")/../.."
MODE=${1:?p0|main}
PY=${PY:-/home/linux/jw/venv-ntl/bin/python}
unset PYTORCH_CUDA_ALLOC_CONF
mkdir -p out/v14/H49
LOG=out/v14/H49/h49_gpu.log
[ "$MODE" = main ] && LOG=out/v14/H49/h49_main.log
echo "[$(date '+%F %T')] run_h49_gpu.sh $MODE | PY $PY | git $(git rev-parse --short HEAD) | $(hostname)" >> $LOG
/usr/lib/wsl/lib/nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv >> $LOG 2>&1 || true
OMP_NUM_THREADS=${OMP_NUM_THREADS:-8} PYTHONUNBUFFERED=1 $PY -W ignore analysis_v14/H49_cleanpool/h49_gpu.py "$MODE" >> $LOG 2>&1
echo "[$(date '+%F %T')] 종료 코드 $?" >> $LOG
