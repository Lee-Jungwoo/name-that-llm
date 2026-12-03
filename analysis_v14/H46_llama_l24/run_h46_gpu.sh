#!/usr/bin/env bash
# 실험 14-H46 GPU 실행 (이 PC RTX 3060, nohup). 저장소 루트에서:
#   PY=/home/linux/jw/venv-ntl/bin/python nohup bash analysis_v14/H46_llama_l24/run_h46_gpu.sh p0 > /dev/null 2>&1 &
#   p0   : 탐침 -> Stage 1 -> Stage-1만 fold 0 로짓 -> Stage 2 fold 0 시드 42 -> 1042 (설계 4.1). 로그 out/v14/H46/h46_gpu.log
#   main : (P0 참 + 승인 뒤에만) 시드 42 fold 1~4 + 전체 (설계 7장, 이어 하기). 로그 out/v14/H46/h46_gpu_main.log
#   h46s : (승인 뒤에만) 시드 1042 fold 1~4. 로그 out/v14/H46/h46_gpu_h46s.log
# 같은 명령을 다시 돌리면 체크포인트·저장된 가중치에서 이어 합니다(out/v14/H46/run).
# 파이썬: PY (기본 .venv/bin/python; 이 PC는 PY=/home/linux/jw/venv-ntl/bin/python).
# 끝 표시: "== H46 P0 GPU DONE ==" / "== H46 MAIN GPU DONE ==" / "== H46S GPU DONE ==", 실패: Traceback 또는 "== H46 FAIL ==".
set -uo pipefail
MODE=${1:?p0|main|h46s}
cd "$(dirname "$0")/../.."
PY=${PY:-.venv/bin/python}
mkdir -p out/v14/H46
LOG=out/v14/H46/h46_gpu.log
[[ $MODE == main ]] && LOG=out/v14/H46/h46_gpu_main.log
[[ $MODE == h46s ]] && LOG=out/v14/H46/h46_gpu_h46s.log
export NTL_BASE_MODEL=${NTL_BASE_MODEL:-/home/linux/jw/models/Llama-3.1-8B}
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
export TOKENIZERS_PARALLELISM=false
{
  echo "[$(date '+%F %T')] run_h46_gpu.sh $MODE 시작 | PY $PY | git $(git rev-parse --short HEAD) | $(hostname) | 백본 $NTL_BASE_MODEL"
  /usr/lib/wsl/lib/nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader 2>/dev/null || nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader || true
  $PY -u analysis_v14/H46_llama_l24/train_h46.py --stage "$MODE"
  rc=$?
  [[ $rc -ne 0 ]] && echo "== H46 FAIL == (종료 코드 $rc, $(date '+%F %T'))"
  echo "[$(date '+%F %T')] run_h46_gpu.sh $MODE 끝 (종료 코드 $rc)"
} >> "$LOG" 2>&1
