#!/usr/bin/env bash
# 실험 14-H22 (expq cpu 작업). 저장소 루트에서 실행합니다. (analysis_v14/H10_pair_ngram/run_h10.sh를 복사해 단계를 H22에 맞게 바꿈)
# 사용: bash analysis_v14/H22_pair_xenc/run_h22.sh selftest -> p0_eval·h22_eval·sim_h22 selftest (s 자리 = 가짜 s(i, j) = d_i − d_j, 설계 5.5절 R1~R6)
#       bash analysis_v14/H22_pair_xenc/run_h22.sh p0       -> p0_eval (out/v14/H22/s42/) + sim_h22 --scen m18,m6,m3 (P0 보고용)
#       bash analysis_v14/H22_pair_xenc/run_h22.sh main     -> h22_eval -> sim_h22 (전체 17개 시나리오). H22s 산출(out/v14/H22/s142/)이 있으면 함께
# expq 판정용 로그: logs/run_h22_<단계>.log (expq가 표준 출력·오류를 여기에 덧붙입니다). 단계별 로그는 logs/ 아래.
set -euo pipefail
cd "$(dirname "$0")/../.."
D=analysis_v14/H22_pair_xenc
MODE=${1:?selftest|p0|main}
PY=".venv/bin/python -I -W ignore"
CUR=""
trap 'rc=$?; if [ $rc -ne 0 ]; then echo "### $(date "+%F %T") 실패 (종료 코드 $rc, 단계 $CUR)"; [ -n "$CUR" ] && [ -f "$CUR" ] && { echo "--- $CUR 끝 30줄"; tail -n 30 "$CUR"; }; echo "### H22 실패"; fi' EXIT
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
mkdir -p "$D/logs" out/v14/H22
echo "### $(date '+%F %T') H22 run 시작 ($MODE, $(git rev-parse --short HEAD), pid $$)"

step() {  # step <로그> <끝 표시> <명령...>: 로그에 덧붙이고, 이번 실행분 끝에 끝 표시가 있어야 통과
  local log=$1 mark=$2; shift 2
  CUR=$log
  echo "### $(date '+%F %T') 시작: $* -> $log"
  local n0=0; [ -f "$log" ] && n0=$(wc -l < "$log")
  /usr/bin/time -v "$@" >> "$log" 2>&1
  tail -n +"$((n0 + 1))" "$log" | grep -q "^$mark" || { echo "끝 표시 '$mark' 없음"; return 1; }
  if tail -n +"$((n0 + 1))" "$log" | grep -q 'Traceback (most recent call last)'; then echo "Traceback 있음: $log"; return 1; fi
  echo "### $(date '+%F %T') 끝: $log ($(tail -n +"$((n0 + 1))" "$log" | grep -m1 'Maximum resident' | sed 's/^[[:space:]]*//'))"
}

if [ "$MODE" = selftest ]; then
  step "$D/logs/p0_eval_selftest.log" "### H22 P0 평가 끝" $PY "$D/p0_eval.py" --selftest
  step "$D/logs/h22_eval_selftest.log" "### H22 평가 끝" $PY "$D/h22_eval.py" --selftest
  step "$D/logs/sim_h22_selftest.log" "### H22 시뮬레이션 끝" $PY "$D/sim_h22.py" --selftest
  echo "--- 판정 입력 (p0_eval_selftest.log)"; sed -n '/^== 판정 입력/,/^### H22 P0 평가 끝/p' "$D/logs/p0_eval_selftest.log"
  echo "--- 판정 입력 (h22_eval_selftest.log)"; sed -n '/^== 판정 입력/,/^### H22 평가 끝/p' "$D/logs/h22_eval_selftest.log"
  echo "--- 재현 점검 (sim_h22_selftest.log)"; grep -E '^  R[2356] |R3 ' "$D/logs/sim_h22_selftest.log" || true
  echo "--- 판정 입력 (sim_h22_selftest.log)"; sed -n '/^== 판정 입력/,/^### H22 시뮬레이션 끝/p' "$D/logs/sim_h22_selftest.log"
elif [ "$MODE" = p0 ]; then
  test -f out/v14/H22/s42/xenc_scores_s42.parquet || { echo "P0 산출 out/v14/H22/s42/xenc_scores_s42.parquet 없음"; exit 1; }
  step "$D/logs/p0_eval.log" "### H22 P0 평가 끝" $PY "$D/p0_eval.py"
  step "$D/logs/sim_h22_p0.log" "### H22 시뮬레이션 끝" $PY "$D/sim_h22.py" --scen m18,m6,m3 --csv out/v14/H22/sim_runs_p0.csv
  echo "--- 판정 입력 (p0_eval.log)"; sed -n '/^== 판정 입력/,/^### H22 P0 평가 끝/p' "$D/logs/p0_eval.log"
  echo "--- m18·m6·m3 (sim_h22_p0.log)"; grep -E '^  R[25] |^  (m18|m6|m3) ' "$D/logs/sim_h22_p0.log" || true
elif [ "$MODE" = main ]; then
  test -f out/v14/H22/s42/xenc_scores_s42.parquet || { echo "P0 산출 없음"; exit 1; }
  step "$D/logs/h22_eval.log" "### H22 평가 끝" $PY "$D/h22_eval.py"
  step "$D/logs/sim_h22.log" "### H22 시뮬레이션 끝" $PY "$D/sim_h22.py"
  echo "--- 판정 입력 (h22_eval.log)"; sed -n '/^== 판정 입력/,/^### H22 평가 끝/p' "$D/logs/h22_eval.log"
  echo "--- 판정 입력 (sim_h22.log)"; sed -n '/^== 판정 입력/,/^### H22 시뮬레이션 끝/p' "$D/logs/sim_h22.log"
else
  echo "모르는 단계: $MODE"; exit 2
fi
CUR=""
echo "### H22 run $MODE 끝 $(date '+%F %T')"
