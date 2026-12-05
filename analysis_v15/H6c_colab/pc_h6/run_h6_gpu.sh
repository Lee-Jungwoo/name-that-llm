#!/usr/bin/env bash
# 실험 15-H6 GPU 실행 (이 PC RTX 3060, nohup). analysis_v15/H3_qwen8b_l24/run_h3_gpu.sh를 복사해 백본·경로·구조만 바꿈. 저장소 루트에서:
#   PY=/home/linux/jw/venv-ntl/bin/python nohup bash analysis_v15/H6_qwen14b/run_h6_gpu.sh p0 > /dev/null 2>&1 &
#   PY=/home/linux/jw/venv-ntl/bin/python NTL_CFG='{"h3_speed_ratio": <r>}' nohup bash analysis_v15/H6_qwen14b/run_h6_gpu.sh main > /dev/null 2>&1 &
#   p0   : 탐침 -> 예산 A Stage 1 -> Stage-1만 fold 0 로짓 -> Stage 2 fold 0 시드 42 (설계 4장). 로그 out/v15/H6/h6_gpu_p0.log
#   main : 풀 전체 Stage 1 -> Stage 2 fold 0~4 시드 42 -> out/v15/H6/oof.npz (설계 6장). 로그 out/v15/H6/h6_gpu_main.log
#          stage1_frac(설계 6.1-4(a) 기본값)은 NTL_CFG='{"stage1_frac": 0.6, ...}'로 켭니다(이어 하기에도 같은 값).
# 구조는 L18A 하나(Qwen3-14B-Base 앞 18층 attention LoRA, echo). 같은 명령을 다시 돌리면 체크포인트·저장된 가중치에서 이어 합니다.
# 끝 표시: "== H6 P0 GPU DONE ==" / "== H6 MAIN GPU DONE ==", 실패: Traceback 또는 "== H6 FAIL ==".
set -uo pipefail
MODE=${1:?p0|main}
cd "$(dirname "$0")/../.."
PY=${PY:-/home/linux/jw/venv-ntl/bin/python}
mkdir -p out/v15/H6
case $MODE in
  p0) LOG=out/v15/H6/h6_gpu_p0.log; ARGS=(--stage p0) ;;
  main) LOG=out/v15/H6/h6_gpu_main.log; ARGS=(--stage main) ;;
  *) echo "p0|main" >&2; exit 2 ;;
esac
export NTL_BASE_MODEL=${NTL_BASE_MODEL:-/home/linux/jw/models/Qwen3-14B-Base}
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-8}
{
  echo "[$(date '+%F %T')] run_h6_gpu.sh $MODE 시작 | PY $PY | git $(git rev-parse --short HEAD) | $(hostname) | 백본 $NTL_BASE_MODEL | NTL_CFG ${NTL_CFG:-}"
  /usr/lib/wsl/lib/nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader 2>/dev/null || nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader || true
  free -g | head -2
  $PY -u analysis_v15/H6_qwen14b/train_h6.py "${ARGS[@]}"
  rc=$?
  [[ $rc -ne 0 ]] && echo "== H6 FAIL == (종료 코드 $rc, $(date '+%F %T'))"
  echo "[$(date '+%F %T')] run_h6_gpu.sh $MODE 끝 (종료 코드 $rc)"
} >> "$LOG" 2>&1
