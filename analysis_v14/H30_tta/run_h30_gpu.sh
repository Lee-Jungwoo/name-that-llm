#!/usr/bin/env bash
# 실험 14-H30 GPU 실행 (이 PC RTX 3060, nohup). 저장소 루트에서:
#   nohup bash analysis_v14/H30_tta/run_h30_gpu.sh p0 > /dev/null 2>&1 &
#   p0   : Stage 2 fold 0 -> B0 -> 적응 A + 변형 9개 -> 시간 재기 (설계 4.1). 로그 out/v14/H30/h30_gpu.log
#   main : (P0 참 + 승인 뒤에만) fold 1~4 (설계 5장). 로그 out/v14/H30/h30_gpu_main.log
# 파이썬: PY (기본 .venv/bin/python; 이 PC는 PY=/home/linux/jw/venv-ntl/bin/python). 적응 마이크로 배치: H30_M (기본 8, OOM이면 4 -> 2).
# 끝 표시: "== H30 P0 GPU DONE ==" / "== H30 MAIN GPU DONE ==", 실패: Traceback 또는 "== H30 FAIL ==".
set -uo pipefail
MODE=${1:?p0|main}
cd "$(dirname "$0")/../.."
PY=${PY:-.venv/bin/python}
mkdir -p out/v14/H30
LOG=out/v14/H30/h30_gpu.log
[[ $MODE == main ]] && LOG=out/v14/H30/h30_gpu_main.log
export NTL_INPUT=${NTL_INPUT:-data} NTL_WORK=out/v14/H30 NTL_DEB_MODEL=out/v11/H4/kaggle_ds/ntl_deb_base NTL_FOLD_REF=analysis_v4/oof_v4.npz
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
{
  echo "[$(date '+%F %T')] run_h30_gpu.sh $MODE 시작 | PY $PY | git $(git rev-parse --short HEAD) | H30_M ${H30_M:-8}"
  /usr/lib/wsl/lib/nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader 2>/dev/null || nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader || true
  $PY -u analysis_v14/H30_tta/h30_gpu.py "$MODE"
  rc=$?
  [[ $rc -ne 0 ]] && echo "== H30 FAIL == (종료 코드 $rc, $(date '+%F %T'))"
  echo "[$(date '+%F %T')] run_h30_gpu.sh $MODE 끝 (종료 코드 $rc)"
} >> "$LOG" 2>&1
