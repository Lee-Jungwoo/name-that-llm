#!/usr/bin/env bash
# 실험 14-H4 평가 (expq cpu 작업). 저장소 루트에서 실행합니다. (analysis_v14/H2_canine/run_h2.sh를 복사해 이름만 바꿈)
# 사용: bash analysis_v14/H4_modernbert/run_h4.sh selftest   -> logs/h4_eval_selftest.log, logs/sim_h4_selftest.log (ModernBERT 자리 = v9 4B)
#       bash analysis_v14/H4_modernbert/run_h4.sh            -> logs/h4_eval.log, logs/sim_h4.log (out/v14/H4/ 산출물 필요)
# expq 판정용 로그: logs/h4_selftest.log 또는 logs/run_h4.log (expq가 표준 출력·오류를 여기에 덧붙입니다)
set -euo pipefail
cd "$(dirname "$0")/../.."
D=analysis_v14/H4_modernbert
MODE=${1:-real}
if [ "$MODE" = selftest ]; then SFX=_selftest; OPT=--selftest; else SFX=; OPT=; fi
trap 'rc=$?; if [ $rc -ne 0 ]; then echo "### $(date "+%F %T") 실패 (종료 코드 $rc)"; for f in $D/logs/h4_eval$SFX.log $D/logs/sim_h4$SFX.log; do [ -f "$f" ] && { echo "--- $f 끝 30줄"; tail -n 30 "$f"; }; done; echo "### H4 run 실패"; fi' EXIT
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
mkdir -p "$D/logs" out/v14/H4
echo "### $(date '+%F %T') H4 run 시작 ($MODE, $(git rev-parse --short HEAD))"

echo "### $(date '+%F %T') h4_eval.py 시작 -> $D/logs/h4_eval$SFX.log"
.venv/bin/python -I -W ignore "$D/h4_eval.py" $OPT > "$D/logs/h4_eval$SFX.log" 2>&1
grep -q '^### H4 평가 끝' "$D/logs/h4_eval$SFX.log"
echo "### $(date '+%F %T') h4_eval.py 끝"

echo "### $(date '+%F %T') sim_h4.py 시작 -> $D/logs/sim_h4$SFX.log"
.venv/bin/python -I -W ignore "$D/sim_h4.py" $OPT > "$D/logs/sim_h4$SFX.log" 2>&1
grep -q '^### H4 시뮬레이션 끝' "$D/logs/sim_h4$SFX.log"
echo "### $(date '+%F %T') sim_h4.py 끝"

echo "--- 판정 입력 (h4_eval$SFX.log)"
sed -n '/^== 판정 입력/,/^### H4 평가 끝/p' "$D/logs/h4_eval$SFX.log"
echo "--- 판정 입력 (sim_h4$SFX.log)"
sed -n '/^== 판정 입력/,/^### H4 시뮬레이션 끝/p' "$D/logs/sim_h4$SFX.log"
if grep -q 'Traceback (most recent call last)' "$D/logs/h4_eval$SFX.log" "$D/logs/sim_h4$SFX.log"; then
  echo "Traceback 있음"; exit 1
fi
echo "### H4 run 끝"
