#!/usr/bin/env bash
# 실험 14-H19 (expq cpu 작업). 저장소 루트에서 실행합니다. (analysis_v14/H10_pair_ngram/run_h10.sh의 틀을 복사해 단계만 바꿈)
# 사용: bash analysis_v14/H19_pair_wide/run_h19.sh all -> h19_eval (R1·R2·R4·R5·R6, P0, 끝 줄 앞 "P0 통과" 또는 "P0 거짓")
#                                                        -> P0 통과일 때만 sim_h19 (R3, C2·C3, 종합). P0 거짓이면 sim을 건너뛰고 정상 종료.
# expq 판정용 로그: logs/run_h19_all.log (expq가 표준 출력·오류를 여기에 덧붙입니다). 단계별 로그는 logs/h19_eval.log, logs/sim_h19.log.
set -euo pipefail
cd "$(dirname "$0")/../.."
D=analysis_v14/H19_pair_wide
MODE=${1:?all}
PY=".venv/bin/python -I -W ignore"
CUR=""
trap 'rc=$?; if [ $rc -ne 0 ]; then echo "### $(date "+%F %T") 실패 (종료 코드 $rc, 단계 $CUR)"; [ -n "$CUR" ] && [ -f "$CUR" ] && { echo "--- $CUR 끝 30줄"; tail -n 30 "$CUR"; }; echo "### H19 실패"; fi' EXIT
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
mkdir -p "$D/logs" out/v14/H19
echo "### $(date '+%F %T') H19 run 시작 ($MODE, $(git rev-parse --short HEAD), pid $$)"

step() {  # step <로그> <끝 표시> <명령...>: 로그에 덧붙이고, 이번 실행분 끝에 끝 표시가 있어야 통과
  local log=$1 mark=$2; shift 2
  CUR=$log
  echo "### $(date '+%F %T') 시작: $* -> $log"
  local n0=0; [ -f "$log" ] && n0=$(wc -l < "$log")
  /usr/bin/time -v "$@" >> "$log" 2>&1
  tail -n +"$((n0 + 1))" "$log" | grep -q "^$mark" || { echo "끝 표시 '$mark' 없음"; return 1; }
  if tail -n +"$((n0 + 1))" "$log" | grep -q 'Traceback (most recent call last)'; then echo "Traceback 있음: $log"; return 1; fi
  echo "### $(date '+%F %T') 끝: $log ($(tail -n +"$((n0 + 1))" "$log" | grep -m1 'Maximum resident' | sed 's/^[[:space:]]*//'))"
  STEP_N0=$n0
}

if [ "$MODE" = all ]; then
  step "$D/logs/h19_eval.log" "### H19 평가 끝" $PY "$D/h19_eval.py"
  P0LINE=$(tail -n +"$((STEP_N0 + 1))" "$D/logs/h19_eval.log" | grep -E '^P0 (통과|거짓)' | tail -n 1)
  [ -n "$P0LINE" ] || { echo "P0 줄 없음"; exit 1; }
  echo "--- 판정 입력 (h19_eval.log)"
  tail -n +"$((STEP_N0 + 1))" "$D/logs/h19_eval.log" | sed -n '/^== 판정 입력/,/^### H19 평가 끝/p'
  if [[ "$P0LINE" == "P0 통과"* ]]; then
    step "$D/logs/sim_h19.log" "### H19 시뮬레이션 끝" $PY "$D/sim_h19.py"
    echo "--- 판정 입력 (sim_h19.log)"
    tail -n +"$((STEP_N0 + 1))" "$D/logs/sim_h19.log" | sed -n '/^== 판정 입력/,/^### H19 시뮬레이션 끝/p'
  else
    echo "### $(date '+%F %T') P0 거짓: sim_h19 건너뜀 (design 5.2절)"
  fi
else
  echo "모르는 단계: $MODE"; exit 2
fi
CUR=""
echo "### H19 run $MODE 끝 $(date '+%F %T')"
