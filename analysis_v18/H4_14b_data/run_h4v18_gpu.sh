#!/usr/bin/env bash
# 실험 v18-H4 (나) GPU 실행 (이 PC RTX 3060, nohup). analysis_v16/H5_llama8b_l24/run_h5_gpu.sh를 복사해 바꿈. 저장소 루트에서:
#   PY=/home/linux/jw/venv-ntl/bin/python nohup bash analysis_v18/H4_14b_data/run_h4v18_gpu.sh > /dev/null 2>&1 &
#   풀 D Stage 1 -> Stage 2 fold 0~4 시드 42 -> out/v18/H4/oof.npz (설계 8장). 로그 out/v18/H4/h4v18_gpu_main.log
# 25층 분기(설계 4.2): 27층 탐침이 메모리로 실패하면 train_h4v18.py가 out/v18/H4/LAYER25.json을 남기고 종료 코드 8 ->
#   이 스크립트가 같은 실행 안에서 --struct L25A-Q14로 다시 시작. 다음에 다시 돌려도 LAYER25.json이 있으면 25층으로 이어 함.
# 48시간 규칙(설계 6장)의 stage1_frac는 코드가 정하고 probe.json에 남기므로, 이어 하기도 같은 명령입니다.
# 끝 표시: "== H4v18 MAIN GPU DONE ==", 실패: Traceback 또는 "== H4v18 FAIL ==",
#   멈춤: "== H4v18 DIVERGE STOP ==" / "== H4v18 CURVE STOP ==" (종료 코드 6, FAIL 줄을 덧붙이지 않음).
set -uo pipefail
cd "$(dirname "$0")/../.."
PY=${PY:-/home/linux/jw/venv-ntl/bin/python}
mkdir -p out/v18/H4
LOG=${H4_LOG:-out/v18/H4/h4v18_gpu_main.log}  # H4_LOG는 smoke 점검 전용
L25=${H4_L25_FILE:-out/v18/H4/LAYER25.json}   # H4_L25_FILE은 smoke 점검 전용
export NTL_BASE_MODEL=${NTL_BASE_MODEL:-/home/linux/jw/models/Qwen3-14B-Base}
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-8}
run_one() {  # $1 = struct
  start_lines=$(wc -l < "$LOG" 2>/dev/null || echo 0)
  echo "[$(date '+%F %T')] train_h4v18.py --struct $1 시작"
  $PY -u analysis_v18/H4_14b_data/train_h4v18.py --stage main --struct "$1"
  rc=$?
  new=$(tail -n +"$((start_lines + 1))" "$LOG")
}
{
  echo "[$(date '+%F %T')] run_h4v18_gpu.sh main 시작 | PY $PY | git $(git rev-parse --short HEAD) | $(hostname) | 백본 $NTL_BASE_MODEL | NTL_CFG ${NTL_CFG:-}"
  /usr/lib/wsl/lib/nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader 2>/dev/null || nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader || true
  struct=L27A-Q14
  if [[ -f "$L25" ]]; then struct=L25A-Q14; echo "LAYER25 표시 파일 $L25 있음 -> 25층으로"; fi
  run_one "$struct"
  if [[ $rc -eq 8 && $struct == L27A-Q14 ]] && grep -q "== H4v18 LAYER25 ==" <<< "$new"; then
    echo "[$(date '+%F %T')] 25층 분기 (설계 4.2) -> --struct L25A-Q14로 다시 시작"
    struct=L25A-Q14
    run_one "$struct"
  fi
  if [[ $rc -eq 6 ]] && grep -Eq "== H4v18 (DIVERGE|CURVE) STOP ==" <<< "$new"; then
    :  # 멈춤은 이미 표시됨 (FAIL 줄을 덧붙이지 않음)
  elif [[ $rc -ne 0 ]]; then
    echo "== H4v18 FAIL == (종료 코드 $rc, struct $struct, $(date '+%F %T'))"
  fi
  echo "[$(date '+%F %T')] run_h4v18_gpu.sh main 끝 (종료 코드 $rc, struct $struct)"
} >> "$LOG" 2>&1
