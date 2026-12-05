#!/usr/bin/env bash
# 실험 15-H4 GPU 실행 (이 PC RTX 3060, nohup). analysis_v15/H3_qwen8b_l24/run_h3_gpu.sh를 복사해 H4에 맞게 바꿨습니다. 저장소 루트에서:
#   PY=/home/linux/jw/venv-ntl/bin/python nohup bash analysis_v15/H4_newrows/run_h4_gpu.sh > /dev/null 2>&1 &
#   H3m Stage 1 어댑터에서 새 행 38,193행 Stage 1b(1 epoch) -> Stage 2 fold 0~4 시드 42 -> out/v15/H4/oof.npz (design.md 3장).
#   로그 out/v15/H4/h4_gpu_main.log. 설계 4장 기본값(라벨당 3,000행)은 NTL_CFG='{"h4_cap_per_label": 3000}'로 켭니다(이어 하기에도 같은 값).
# 탐침은 돌리지 않습니다: H3m out/v15/H3/run_main/probe.json(md5 6f79b94b…)을 out/v15/H4/run_main/probe.json으로 복사합니다(심볼릭 링크 아님, 이미 있으면 그대로).
# 같은 명령을 다시 돌리면 체크포인트·저장된 가중치에서 이어 합니다(out/v15/H4/run_main).
# 파이썬: PY (기본 /home/linux/jw/venv-ntl/bin/python).
# 끝 표시: "== H4 MAIN GPU DONE ==", 실패: Traceback 또는 "== H4 FAIL ==", 예산 초과: "== H4 OVER BUDGET ==" (종료 코드 3).
set -uo pipefail
cd "$(dirname "$0")/../.."
PY=${PY:-/home/linux/jw/venv-ntl/bin/python}
mkdir -p out/v15/H4/run_main
LOG=out/v15/H4/h4_gpu_main.log
PROBE_SRC=out/v15/H3/run_main/probe.json
PROBE_DST=out/v15/H4/run_main/probe.json
export NTL_BASE_MODEL=${NTL_BASE_MODEL:-/home/linux/jw/models/Qwen3-8B-Base}
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-8}
{
  echo "[$(date '+%F %T')] run_h4_gpu.sh 시작 | PY $PY | git $(git rev-parse --short HEAD) | $(hostname) | 백본 $NTL_BASE_MODEL | NTL_CFG ${NTL_CFG:-}"
  /usr/lib/wsl/lib/nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader 2>/dev/null || nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader || true
  if [[ ! -e $PROBE_DST ]]; then
    cp -p "$PROBE_SRC" "$PROBE_DST" && echo "probe.json 복사: $PROBE_SRC -> $PROBE_DST (md5 $(md5sum < "$PROBE_DST" | cut -d' ' -f1))"
  else
    echo "probe.json 있음(복사 안 함): $PROBE_DST (md5 $(md5sum < "$PROBE_DST" | cut -d' ' -f1))"
  fi
  $PY -u analysis_v15/H4_newrows/train_h4.py --stage main --struct L18A
  rc=$?
  [[ $rc -ne 0 && $rc -ne 3 ]] && echo "== H4 FAIL == (종료 코드 $rc, $(date '+%F %T'))"
  echo "[$(date '+%F %T')] run_h4_gpu.sh 끝 (종료 코드 $rc)"
} >> "$LOG" 2>&1
