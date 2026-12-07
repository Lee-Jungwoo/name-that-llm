#!/usr/bin/env bash
# 실험 v18-H3 GPU 실행 (이 PC RTX 3060, nohup). analysis_v16/H5_llama8b_l24/run_h5_gpu.sh를 복사해 v18-H3용으로 바꿈. 저장소 루트에서:
#   PY=/home/linux/jw/venv-ntl/bin/python nohup bash analysis_v18/H3_llama_ep2/run_v18h3_gpu.sh > /dev/null 2>&1 &
#   H5 Stage 1 끝 가중치에서 Stage 1 한 epoch 더(lr 5e-5, warmup 5%, 배치 seed 43) -> Stage 2 fold 0~4 seed 42 -> out/v18/H3/oof.npz (design.md 3장).
#   로그 out/v18/H3/v18h3_gpu_main.log. 같은 명령을 다시 돌리면 체크포인트·저장된 가중치에서 이어 합니다(발산 멈춤 뒤에는 이어 하지 않음).
# 시작 전 조건(design.md 6장): v16-H5 프로세스가 끝났고(GPU 비어 있음) W팀장의 "v18-H3 시작" 메시지가 있음. 이 스크립트는 GPU가 쓰이고 있으면 시작하지 않습니다.
# 파이썬: PY (기본 /home/linux/jw/venv-ntl/bin/python).
# 끝 표시: "== V18H3 MAIN GPU DONE ==", 실패: Traceback 또는 "== V18H3 FAIL ==", 발산: "== V18H3 DIVERGE STOP ==" (6), Stage 1 끝 실패: "== V18H3 STAGE1 END STOP ==" (6).
set -uo pipefail
cd "$(dirname "$0")/../.."
PY=${PY:-/home/linux/jw/venv-ntl/bin/python}
mkdir -p out/v18/H3
LOG=${V18H3_LOG:-out/v18/H3/v18h3_gpu_main.log}  # V18H3_LOG는 smoke 점검 전용
export NTL_BASE_MODEL=${NTL_BASE_MODEL:-/home/linux/jw/models/Llama-3.1-8B}
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-8}
SMI=/usr/lib/wsl/lib/nvidia-smi
{
  echo "[$(date '+%F %T')] run_v18h3_gpu.sh main 시작 | PY $PY | git $(git rev-parse --short HEAD) | $(hostname) | 백본 $NTL_BASE_MODEL | NTL_CFG ${NTL_CFG:-}"
  $SMI --query-gpu=name,memory.used,memory.total --format=csv,noheader 2>/dev/null || nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader || true
  # V18H3: GPU에 다른 계산 프로세스가 있으면 시작하지 않음 (한 번에 GPU 작업 하나)
  busy=$($SMI --query-compute-apps=pid --format=csv,noheader 2>/dev/null | grep -c '[0-9]' || true)
  if [[ "${V18H3_SKIP_GPU_CHECK:-0}" != "1" && "${busy:-0}" -gt 0 ]]; then
    echo "== V18H3 FAIL == GPU에 계산 프로세스 ${busy}개가 있어 시작하지 않음 ($(date '+%F %T'))"
    exit 1
  fi
  start_lines=$(wc -l < "$LOG" 2>/dev/null || echo 0)
  $PY -u analysis_v18/H3_llama_ep2/train_v18h3.py --stage main
  rc=$?
  if [[ $rc -eq 6 ]] && tail -n +"$((start_lines + 1))" "$LOG" | grep -q "== V18H3 DIVERGE STOP ==\|== V18H3 STAGE1 END STOP =="; then
    :  # V18H3: 발산 멈춤·Stage 1 끝 실패는 이미 표시됨 (FAIL 줄을 덧붙이지 않음)
  elif [[ $rc -ne 0 ]]; then
    echo "== V18H3 FAIL == (종료 코드 $rc, $(date '+%F %T'))"
  fi
  echo "[$(date '+%F %T')] run_v18h3_gpu.sh main 끝 (종료 코드 $rc)"
} >> "$LOG" 2>&1
