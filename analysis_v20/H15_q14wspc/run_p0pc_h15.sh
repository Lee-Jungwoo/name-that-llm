#!/usr/bin/env bash
# v20-H15 P0-PC fold 0 (PC 3060, nohup; design 5 · 6장). K0-PC PASS 뒤에만. 저장소 루트에서:
#   STOP_H=<K0 (d) stop> HARD_H=<K0 (d) hard> nohup bash analysis_v20/H15_q14wspc/run_p0pc_h15.sh > /dev/null 2>&1 &
# 공개 f0 → 추가 행 5,004 × 1 → B0 fold 1 ~ 4 대회 행 × 1, 점검 6점(학습 꼴), 저장, B0 fold 0 fp16 A 꼴(우리 + 공개).
# 서버 smoke 전용 덮어쓰기: ADAPTER · XARGS(예: --n_rows 40 --max_len 64) · CFG(K0만). PC에서는 쓰지 않음.
# CARD=q14(기본) | ll8(부록 B). FOLD=-1이면 full 어댑터(나머지 단계, 점검 · 판정 없음). 로그 $OUT/run.log.
# 끝 표시: "== P0PC EXIT <종료 코드> <시각>". 판정은 서버에서 judge_p0.py(ntl_eval 필요).
set -uo pipefail
cd "$(dirname "$0")/../.."
CARD=${CARD:-q14}
FOLD=${FOLD:-0}
STOP_H=${STOP_H:-2.9}
HARD_H=${HARD_H:-3.0}
PY=${PY:-/home/linux/jw/venv-ntl/bin/python}
DATA=${DATA:-$( [[ -f data/train.csv ]] && echo data || echo data/name-that-llm )}
AF=$( [[ $FOLD -lt 0 ]] && echo "" || echo "_f$FOLD" )
if [[ $CARD == q14 ]]; then
  BASE=${BASE:-/home/linux/jw/models/Qwen3-14B-Base}
  ARGS=(--adapter "${ADAPTER:-out/v20/H15/adapters_v5/q14v5$AF}" --quant nf4 --keep 24 --no_final_norm 1 --astyle_chunk 6 --name q14v5)
  BS=8
else
  BASE=${BASE:-/home/linux/jw/models/Llama-3.1-8B}
  ARGS=(--adapter "${ADAPTER:-out/v20/H15/adapters_v5/ll8v5$AF}" --quant fp16 --keep 24 --no_final_norm 0 --embed_cpu 1 --astyle_chunk 0 --name ll8v5)
  BS=16
fi
OUT=${OUT:-out/v20/H15/p0pc_$CARD}
mkdir -p "$OUT"
LOG=$OUT/run_fold$FOLD.log
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True} OMP_NUM_THREADS=${OMP_NUM_THREADS:-8}
TO=$(python3 -c "print(int(($HARD_H + 0.25) * 3600))")
{
  echo "[$(date '+%F %T')] run_p0pc_h15.sh $CARD fold $FOLD 시작 | stop $STOP_H h hard $HARD_H h timeout $TO s | git $(git rev-parse --short HEAD) | $(hostname) | base $BASE"
  /usr/lib/wsl/lib/nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader 2>/dev/null || nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader || true
  timeout --kill-after=60 "$TO" "$PY" -u analysis_v20/H15_q14wspc/q14ws.py fold --fold "$FOLD" --base "$BASE" --data "$DATA" \
    --rows out/v20/H2/rows_nq8_p0.parquet --out "$OUT" "${ARGS[@]}" ${XARGS:-} --config "{\"stop_h\": $STOP_H, \"hard_h\": $HARD_H, \"astyle_bs\": $BS}"
  rc=$?
  echo "== P0PC EXIT $rc $(date)"
} >> "$LOG" 2>&1
