#!/usr/bin/env bash
# 실험 14-H35 GPU 실행 (이 PC RTX 3060, nohup). 저장소 루트에서:
#   PY=/home/linux/jw/venv-ntl/bin/python nohup bash analysis_v14/H35_wavg/run_h35_gpu.sh p0 > /dev/null 2>&1 &
#   p0   : fold 0 Stage 2, 시드 42 -> 1042 -> 2042 -> 3042 (훅 켬) -> C0·EMA·SWA (+ 시드 42·1042 변형·평평함 대리) (설계 5.1). 로그 out/v14/H35/h35_gpu.log
#   main : (P0 참 + 승인 뒤에만) 시드 42·1042 × fold 1~4 (설계 6장). 로그 out/v14/H35/h35_gpu_main.log
# 파이썬: PY (기본 .venv/bin/python; 이 PC는 PY=/home/linux/jw/venv-ntl/bin/python).
# 누적기: H35_ACC (cpu 기본 | gpu), 변형 빼기: H35_DROP (0~3, SWA75 -> EMA995 -> EMA98), 멈춤: H35_BUDGET_H (기본 2.5).
# 끝 표시: "== H35 P0 GPU DONE ==" / "== H35 MAIN GPU DONE ==", 실패: Traceback 또는 "== H35 FAIL ==".
set -uo pipefail
MODE=${1:?p0|main}
cd "$(dirname "$0")/../.."
PY=${PY:-.venv/bin/python}
mkdir -p out/v14/H35
LOG=out/v14/H35/h35_gpu.log
[[ $MODE == main ]] && LOG=out/v14/H35/h35_gpu_main.log
export NTL_INPUT=${NTL_INPUT:-data} NTL_WORK=out/v14/H35 NTL_DEB_MODEL=out/v11/H4/kaggle_ds/ntl_deb_base NTL_FOLD_REF=analysis_v4/oof_v4.npz
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
{
  echo "[$(date '+%F %T')] run_h35_gpu.sh $MODE 시작 | PY $PY | git $(git rev-parse --short HEAD) | H35_ACC ${H35_ACC:-cpu} | H35_DROP ${H35_DROP:-0}"
  /usr/lib/wsl/lib/nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader 2>/dev/null || nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader || true
  $PY -u analysis_v14/H35_wavg/h35_gpu.py "$MODE"
  rc=$?
  [[ $rc -ne 0 ]] && echo "== H35 FAIL == (종료 코드 $rc, $(date '+%F %T'))"
  echo "[$(date '+%F %T')] run_h35_gpu.sh $MODE 끝 (종료 코드 $rc)"
} >> "$LOG" 2>&1
