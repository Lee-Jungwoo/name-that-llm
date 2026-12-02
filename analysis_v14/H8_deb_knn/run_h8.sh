#!/usr/bin/env bash
# 실험 14-H8 평가 (expq cpu 작업). 저장소 루트에서 실행합니다. (analysis_v14/H4_modernbert/run_h4.sh를 복사해 이름만 바꿈)
# 사용: bash analysis_v14/H8_deb_knn/run_h8.sh selftest   -> logs/h8_eval_selftest.log, logs/sim_h8_selftest.log (H8·S1H 자리 = v9 4B)
#       bash analysis_v14/H8_deb_knn/run_h8.sh            -> logs/h8_eval.log, logs/sim_h8.log (out/v14/H8/ 산출물 필요)
# expq 판정용 로그: logs/h8_selftest.log 또는 logs/run_h8.log (expq가 표준 출력·오류를 여기에 덧붙입니다)
set -euo pipefail
cd "$(dirname "$0")/../.."
D=analysis_v14/H8_deb_knn
MODE=${1:-real}
if [ "$MODE" = selftest ]; then SFX=_selftest; OPT=--selftest; else SFX=; OPT=; fi
trap 'rc=$?; if [ $rc -ne 0 ]; then echo "### $(date "+%F %T") 실패 (종료 코드 $rc)"; for f in $D/logs/h8_eval$SFX.log $D/logs/sim_h8$SFX.log; do [ -f "$f" ] && { echo "--- $f 끝 30줄"; tail -n 30 "$f"; }; done; echo "### H8 run 실패"; fi' EXIT
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
mkdir -p "$D/logs" out/v14/H8
echo "### $(date '+%F %T') H8 run 시작 ($MODE, $(git rev-parse --short HEAD))"

echo "### $(date '+%F %T') h8_eval.py 시작 -> $D/logs/h8_eval$SFX.log"
.venv/bin/python -I -W ignore "$D/h8_eval.py" $OPT > "$D/logs/h8_eval$SFX.log" 2>&1
grep -q '^### H8 평가 끝' "$D/logs/h8_eval$SFX.log"
echo "### $(date '+%F %T') h8_eval.py 끝"

echo "### $(date '+%F %T') sim_h8.py 시작 -> $D/logs/sim_h8$SFX.log"
.venv/bin/python -I -W ignore "$D/sim_h8.py" $OPT > "$D/logs/sim_h8$SFX.log" 2>&1
grep -q '^### H8 시뮬레이션 끝' "$D/logs/sim_h8$SFX.log"
echo "### $(date '+%F %T') sim_h8.py 끝"

echo "--- 판정 입력 (h8_eval$SFX.log)"
sed -n '/^== 판정 입력/,/^### H8 평가 끝/p' "$D/logs/h8_eval$SFX.log"
echo "--- 판정 입력 (sim_h8$SFX.log)"
sed -n '/^== 판정 입력/,/^### H8 시뮬레이션 끝/p' "$D/logs/sim_h8$SFX.log"
if grep -q 'Traceback (most recent call last)' "$D/logs/h8_eval$SFX.log" "$D/logs/sim_h8$SFX.log"; then
  echo "Traceback 있음"; exit 1
fi
echo "### H8 run 끝"
