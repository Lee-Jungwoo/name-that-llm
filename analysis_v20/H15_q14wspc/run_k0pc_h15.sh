#!/usr/bin/env bash
# v20-H15 K0-PC (PC 3060, nohup; design 4장). 저장소 루트에서:
#   nohup bash analysis_v20/H15_q14wspc/run_k0pc_h15.sh > /dev/null 2>&1 &
# 서버 smoke 전용 덮어쓰기: ADAPTER · XARGS(예: --n_rows 40 --max_len 64) · CFG(K0만). PC에서는 쓰지 않음.
# CARD=q14(기본: q14v5 nf4 학습 + fp16 스트리밍) | ll8(부록 B: ll8v5 fp16, 임베딩 CPU, 제자리 A식). 로그 $OUT/run.log.
# 끝 표시(로그 끝 줄): "== K0PC EXIT <종료 코드> <시각>". 판정 줄: "== K0 PASS|FAIL ..."(judge_k0.py, $OUT/judge_k0.json).
# (d) 줄의 "P0 stop … h, hard … h"를 run_p0pc_h15.sh의 STOP_H · HARD_H로 넘김.
set -uo pipefail
cd "$(dirname "$0")/../.."
CARD=${CARD:-q14}
PY=${PY:-/home/linux/jw/venv-ntl/bin/python}
DATA=${DATA:-$( [[ -f data/train.csv ]] && echo data || echo data/name-that-llm )}
if [[ $CARD == q14 ]]; then
  BASE=${BASE:-/home/linux/jw/models/Qwen3-14B-Base}
  ARGS=(--adapter "${ADAPTER:-out/v20/H15/adapters_v5/q14v5_f0}" --quant nf4 --keep 24 --no_final_norm 1 --astyle_chunk 6 --name q14v5)
  REF=out/v20/H7/kaushik_ref/judge_q14v5/q14v5_oof_B0.npz; CFG=${CFG:-'{"hard_h": 0.3, "astyle_bs": 8}'}
else
  BASE=${BASE:-/home/linux/jw/models/Llama-3.1-8B}
  ARGS=(--adapter "${ADAPTER:-out/v20/H15/adapters_v5/ll8v5_f0}" --quant fp16 --keep 24 --no_final_norm 0 --embed_cpu 1 --astyle_chunk 0 --name ll8v5)
  REF=out/v20/H7/kaushik_ref/judge_ll8v5/ll8v5_oof_B0.npz; CFG=${CFG:-'{"hard_h": 0.3, "astyle_bs": 16}'}
fi
OUT=${OUT:-out/v20/H15/k0pc_$CARD}
mkdir -p "$OUT"
LOG=$OUT/run.log
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True} OMP_NUM_THREADS=${OMP_NUM_THREADS:-8}
{
  echo "[$(date '+%F %T')] run_k0pc_h15.sh $CARD 시작 | git $(git rev-parse --short HEAD) | $(hostname) | base $BASE | data $DATA | PY $PY"
  /usr/lib/wsl/lib/nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader 2>/dev/null || nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader || true
  free -g | head -2; df -h . | tail -1
  timeout --kill-after=60 1260 "$PY" -u analysis_v20/H15_q14wspc/q14ws.py probe --base "$BASE" --data "$DATA" --out "$OUT" "${ARGS[@]}" ${XARGS:-} --config "$CFG"
  rc=$?
  "$PY" analysis_v20/H15_q14wspc/judge_k0.py "$OUT" --ref "$REF" || echo "judge_k0 실패(서버에서 다시 셈)"
  echo "== K0PC EXIT $rc $(date)"
} >> "$LOG" 2>&1
