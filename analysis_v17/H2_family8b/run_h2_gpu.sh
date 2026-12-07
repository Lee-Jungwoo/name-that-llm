#!/usr/bin/env bash
# 실험 17-H2 GPU 실행 (이 PC RTX 3060, nohup). analysis_v16/H5_llama8b_l24/run_h5_gpu.sh를 복사해 H2용으로 바꿈. 저장소 루트에서:
#   PY=/home/linux/jw/venv-ntl/bin/python nohup bash analysis_v17/H2_family8b/run_h2_gpu.sh > /dev/null 2>&1 &
#   풀 전체 Stage 1 -> Stage 2 fold 0~4 시드 42 -> out/v17/H2/oof.npz (설계 7장). 로그 out/v17/H2/h2_gpu_main.log
#   40시간 규칙(설계 5장)의 stage1_frac 0.75는 코드가 정하고 probe.json에 남기므로, 이어 하기도 같은 명령입니다.
# 같은 명령을 다시 돌리면 체크포인트·저장된 가중치에서 이어 합니다(out/v17/H2/run_main). 발산·곡선 멈춤 뒤에는 이어 하지 않습니다.
# 파이썬: PY (기본 /home/linux/jw/venv-ntl/bin/python).
# 끝 표시: "== H2 MAIN GPU DONE ==", 실패: Traceback 또는 "== H2 FAIL ==", 발산 "== H2 DIVERGE STOP ==" / 곡선 출구 "== H2 CURVE STOP ==" (종료 코드 6).
set -uo pipefail
cd "$(dirname "$0")/../.."
PY=${PY:-/home/linux/jw/venv-ntl/bin/python}
mkdir -p out/v17/H2
LOG=${H2_LOG:-out/v17/H2/h2_gpu_main.log}  # H2_LOG는 smoke 점검 전용
export NTL_BASE_MODEL=${NTL_BASE_MODEL:-/home/linux/jw/models/OLMo-2-1124-7B}
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-8}
{
  echo "[$(date '+%F %T')] run_h2_gpu.sh main 시작 | PY $PY | git $(git rev-parse --short HEAD) | $(hostname) | 백본 $NTL_BASE_MODEL | NTL_CFG ${NTL_CFG:-}"
  /usr/lib/wsl/lib/nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader 2>/dev/null || nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader || true
  start_lines=$(wc -l < "$LOG" 2>/dev/null || echo 0)
  $PY -u analysis_v17/H2_family8b/train_h2.py --stage main
  rc=$?
  if [[ $rc -eq 6 ]] && tail -n +"$((start_lines + 1))" "$LOG" | grep -q "== H2 DIVERGE STOP ==\|== H2 CURVE STOP =="; then
    :  # 발산·곡선 멈춤은 이미 표시됨 (FAIL 줄을 덧붙이지 않음)
  elif [[ $rc -ne 0 ]]; then
    echo "== H2 FAIL == (종료 코드 $rc, $(date '+%F %T'))"
  fi
  echo "[$(date '+%F %T')] run_h2_gpu.sh main 끝 (종료 코드 $rc)"
} >> "$LOG" 2>&1
