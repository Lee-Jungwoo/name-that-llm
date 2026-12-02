#!/usr/bin/env bash
# 실험 14-H6 평가 (이 PC CPU, nohup). 저장소 루트에서 실행합니다. (analysis_v14/H4_modernbert/run_h4.sh를 복사해 이름·파이썬 경로만 바꿈)
# 사용: bash analysis_v14/H6_gemma_lora/run_h6.sh selftest   -> logs/h6_eval_selftest.log, logs/sim_h6_selftest.log (Gemma 자리 = v9 4B)
#       bash analysis_v14/H6_gemma_lora/run_h6.sh            -> logs/h6_eval.log, logs/sim_h6.log (out/v14/H6/ 산출물 필요)
# 이 PC: nohup bash ... > logs/h6_selftest.log (또는 logs/run_h6.log) 2>&1 &
set -euo pipefail
cd "$(dirname "$0")/../.."
D=analysis_v14/H6_gemma_lora
MODE=${1:-real}
PY=${PY:-.venv/bin/python}  # 서버 기본값. 이 PC는 PY=/home/linux/jw/venv-ntl/bin/python bash analysis_v14/H6_gemma_lora/run_h6.sh
if [ "$MODE" = selftest ]; then SFX=_selftest; OPT=--selftest; else SFX=; OPT=; fi
trap 'rc=$?; if [ $rc -ne 0 ]; then echo "### $(date "+%F %T") 실패 (종료 코드 $rc)"; for f in $D/logs/h6_eval$SFX.log $D/logs/sim_h6$SFX.log; do [ -f "$f" ] && { echo "--- $f 끝 30줄"; tail -n 30 "$f"; }; done; echo "### H6 run 실패"; fi' EXIT
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
mkdir -p "$D/logs" out/v14/H6
echo "### $(date '+%F %T') H6 run 시작 ($MODE, $(git rev-parse --short HEAD))"

echo "### $(date '+%F %T') h6_eval.py 시작 -> $D/logs/h6_eval$SFX.log"
"$PY" -I -W ignore "$D/h6_eval.py" $OPT > "$D/logs/h6_eval$SFX.log" 2>&1
grep -q '^### H6 평가 끝' "$D/logs/h6_eval$SFX.log"
echo "### $(date '+%F %T') h6_eval.py 끝"

echo "### $(date '+%F %T') sim_h6.py 시작 -> $D/logs/sim_h6$SFX.log"
"$PY" -I -W ignore "$D/sim_h6.py" $OPT > "$D/logs/sim_h6$SFX.log" 2>&1
grep -q '^### H6 시뮬레이션 끝' "$D/logs/sim_h6$SFX.log"
echo "### $(date '+%F %T') sim_h6.py 끝"

echo "--- 판정 입력 (h6_eval$SFX.log)"
sed -n '/^== 판정 입력/,/^### H6 평가 끝/p' "$D/logs/h6_eval$SFX.log"
echo "--- 판정 입력 (sim_h6$SFX.log)"
sed -n '/^== 판정 입력/,/^### H6 시뮬레이션 끝/p' "$D/logs/sim_h6$SFX.log"
if grep -q 'Traceback (most recent call last)' "$D/logs/h6_eval$SFX.log" "$D/logs/sim_h6$SFX.log"; then
  echo "Traceback 있음"; exit 1
fi
echo "### H6 run 끝"
