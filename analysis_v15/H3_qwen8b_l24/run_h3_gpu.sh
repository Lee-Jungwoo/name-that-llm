#!/usr/bin/env bash
# 실험 15-H3 GPU 실행 (이 PC RTX 3060, nohup). 저장소 루트에서:
#   PY=/home/linux/jw/venv-ntl/bin/python nohup bash analysis_v15/H3_qwen8b_l24/run_h3_gpu.sh p0 > /dev/null 2>&1 &
#   PY=/home/linux/jw/venv-ntl/bin/python nohup bash analysis_v15/H3_qwen8b_l24/run_h3_gpu.sh main L24M > /dev/null 2>&1 &   # 또는 L18A
#   p0   : 탐침 -> 예산 A Stage 1 -> Stage-1만 fold 0 로짓 -> Stage 2 fold 0 시드 42 -> 1042 (설계 4.1). 로그 out/v15/H3/h3_gpu_p0.log
#   main : 풀 전체 Stage 1 -> Stage 2 fold 0~4 시드 42 -> out/v15/H3/oof.npz (설계 6.1). 로그 out/v15/H3/h3_gpu_main.log
#          stage1_frac(설계 6.1-4(a) 기본값)은 NTL_CFG='{"stage1_frac": 0.6}'로 켭니다(이어 하기에도 같은 값).
# 같은 명령을 다시 돌리면 체크포인트·저장된 가중치에서 이어 합니다(out/v15/H3/run_p0, run_main).
# 파이썬: PY (기본 /home/linux/jw/venv-ntl/bin/python).
# 끝 표시: "== H3 P0 GPU DONE ==" / "== H3 MAIN GPU DONE ==", 실패: Traceback 또는 "== H3 FAIL ==".
set -uo pipefail
MODE=${1:?p0|main}
STRUCT=${2:-}
cd "$(dirname "$0")/../.."
PY=${PY:-/home/linux/jw/venv-ntl/bin/python}
mkdir -p out/v15/H3
LOG=out/v15/H3/h3_gpu_p0.log
ARGS=(--stage p0)
if [[ $MODE == main ]]; then
  [[ $STRUCT == L24M || $STRUCT == L18A ]] || { echo "main에는 구조 L24M|L18A가 필요합니다" >&2; exit 2; }
  LOG=out/v15/H3/h3_gpu_main.log
  ARGS=(--stage main --struct "$STRUCT")
fi
export NTL_BASE_MODEL=${NTL_BASE_MODEL:-/home/linux/jw/models/Qwen3-8B-Base}
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-8}
{
  echo "[$(date '+%F %T')] run_h3_gpu.sh $MODE $STRUCT 시작 | PY $PY | git $(git rev-parse --short HEAD) | $(hostname) | 백본 $NTL_BASE_MODEL | NTL_CFG ${NTL_CFG:-}"
  /usr/lib/wsl/lib/nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader 2>/dev/null || nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader || true
  $PY -u analysis_v15/H3_qwen8b_l24/train_h3.py "${ARGS[@]}"
  rc=$?
  [[ $rc -ne 0 ]] && echo "== H3 FAIL == (종료 코드 $rc, $(date '+%F %T'))"
  echo "[$(date '+%F %T')] run_h3_gpu.sh $MODE $STRUCT 끝 (종료 코드 $rc)"
} >> "$LOG" 2>&1
