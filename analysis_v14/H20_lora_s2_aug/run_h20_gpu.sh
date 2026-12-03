#!/usr/bin/env bash
# 실험 14-H20 GPU 실행 (이 PC RTX 3060, nohup). 저장소 루트에서:
#   PY=/home/linux/jw/venv-ntl/bin/python nohup bash analysis_v14/H20_lora_s2_aug/run_h20_gpu.sh p0 > /dev/null 2>&1 &
#   p0   : Stage-1만 fold 0 점검 -> 시드 42 -> 1042 -> 2042, 시드마다 C0 -> H20 fold 0 Stage 2 (설계 6.1). 로그 out/v14/H20/h20_gpu.log
#   main : (P0 참 + 승인 뒤에만) 시드 42·1042 × fold 1~4 × {C0, H20} (설계 7장, 이어 하기). 로그 out/v14/H20/h20_gpu_main.log
# 파이썬: PY (기본 .venv/bin/python; 이 PC는 PY=/home/linux/jw/venv-ntl/bin/python). 시간 한도: H20_MAX_HOURS (기본 3.5).
# 끝 표시: "== H20 P0 GPU DONE ==" / "== H20 MAIN GPU DONE ==", 실패: Traceback 또는 "== H20 FAIL ==".
set -uo pipefail
MODE=${1:?p0|main}
cd "$(dirname "$0")/../.."
PY=${PY:-.venv/bin/python}
mkdir -p out/v14/H20
LOG=out/v14/H20/h20_gpu.log
[[ $MODE == main ]] && LOG=out/v14/H20/h20_gpu_main.log
export NTL_BASE_MODEL=${NTL_BASE_MODEL:-/home/linux/jw/models/Qwen3-4B-Base}
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
{
  echo "[$(date '+%F %T')] run_h20_gpu.sh $MODE 시작 | PY $PY | git $(git rev-parse --short HEAD) | 시간 한도 ${H20_MAX_HOURS:-3.5}시간"
  /usr/lib/wsl/lib/nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader 2>/dev/null || nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader || true
  $PY -u analysis_v14/H20_lora_s2_aug/h20_gpu.py "$MODE" --max-hours "${H20_MAX_HOURS:-3.5}"
  rc=$?
  [[ $rc -ne 0 ]] && echo "== H20 FAIL == (종료 코드 $rc, $(date '+%F %T'))"
  echo "[$(date '+%F %T')] run_h20_gpu.sh $MODE 끝 (종료 코드 $rc)"
} >> "$LOG" 2>&1
