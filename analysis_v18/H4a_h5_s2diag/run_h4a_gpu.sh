#!/usr/bin/env bash
# 실험 18-H4 (가) H5 Stage 2 진단 GPU 실행 (이 PC RTX 3060, nohup). analysis_v16/H5_llama8b_l24/run_h5_gpu.sh를 복사해 바꿈. 저장소 루트에서:
#   1) fold 0 두 판 (lr1e4 다음 ep3, 한 줄로 이어서):
#      PY=/home/linux/jw/venv-ntl/bin/python nohup bash analysis_v18/H4a_h5_s2diag/run_h4a_gpu.sh fold0 > /dev/null 2>&1 &
#   2) 고른 판으로 fold 1~4 (fold 0은 저장된 조각을 다시 씀 -> out/v18/H4a/<판>/oof.npz):
#      PY=/home/linux/jw/venv-ntl/bin/python nohup bash analysis_v18/H4a_h5_s2diag/run_h4a_gpu.sh rest lr1e4|ep3 > /dev/null 2>&1 &
# 로그 out/v18/H4a/h4a_gpu.log (이어 씀). 판마다 끝 "== H4a GPU DONE ==" 또는 "== H4a FAIL ==".
# 단계 끝 표시: "== H4a STEP fold0 끝 ==" / "== H4a STEP rest 끝 ==" (줄에 판별 종료 코드). 같은 명령을 다시 돌리면 저장된 가중치·조각에서 이어 함.
set -uo pipefail
cd "$(dirname "$0")/../.."
PY=${PY:-/home/linux/jw/venv-ntl/bin/python}
MODE=${1:?fold0 또는 rest}
mkdir -p out/v18/H4a
LOG=${H4A_LOG:-out/v18/H4a/h4a_gpu.log}  # H4A_LOG는 smoke 점검 전용
export NTL_BASE_MODEL=${NTL_BASE_MODEL:-/home/linux/jw/models/Llama-3.1-8B}
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-8}
if [ -z "${NTL_CFG:-}" ]; then NTL_CFG='{}'; fi  # smoke 점검만 NTL_CFG를 줌
one() {  # $1 = 판, $2 = NTL_CFG
  echo "[$(date '+%F %T')] run_h4a_gpu.sh $MODE 판 $1 시작 | PY $PY | git $(git rev-parse --short HEAD) | $(hostname) | 백본 $NTL_BASE_MODEL | NTL_CFG $2"
  /usr/lib/wsl/lib/nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader 2>/dev/null || nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader || true
  NTL_CFG="$2" $PY -u analysis_v18/H4a_h5_s2diag/train_h4a.py --stage main --variant "$1"
  local rc=$?
  if [[ $rc -ne 0 ]]; then
    echo "== H4a FAIL == (판 $1, 종료 코드 $rc, $(date '+%F %T'))"
  fi
  echo "[$(date '+%F %T')] run_h4a_gpu.sh $MODE 판 $1 끝 (종료 코드 $rc)"
  return $rc
}
{
  case "$MODE" in
    fold0)
      one lr1e4 "$NTL_CFG"; rc1=$?
      one ep3 "$NTL_CFG"; rc2=$?
      echo "== H4a STEP fold0 끝 == lr1e4 종료 코드 $rc1, ep3 종료 코드 $rc2 ($(date '+%F %T'))"
      ;;
    rest)
      V=${2:?판 lr1e4 또는 ep3}
      cfg=$($PY -c 'import json,sys; d=json.loads(sys.argv[1]); d["lora_fold_subset"]=[0,1,2,3,4]; print(json.dumps(d))' "$NTL_CFG")
      one "$V" "$cfg"; rc=$?
      echo "== H4a STEP rest 끝 == $V 종료 코드 $rc ($(date '+%F %T'))"
      ;;
    *)
      echo "== H4a FAIL == 알 수 없는 MODE $MODE"
      ;;
  esac
} >> "$LOG" 2>&1
