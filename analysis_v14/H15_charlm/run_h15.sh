#!/usr/bin/env bash
# 실험 14-H15 (expq cpu 작업). 저장소 루트에서 실행합니다. (analysis_v14/H10_pair_ngram/run_h10.sh·H8 run_h8.sh를 복사해 단계와 이름을 바꿈)
# 사용: bash analysis_v14/H15_charlm/run_h15.sh selftest -> h15_lm selftest(R6·R7·R8, 줄인 경로), p0_eval·h15_eval·sim_h15·h15p_eval·sim_h15p selftest
#                                                           (LM 자리 = v9 4B 로짓 사본, 부 셀 z = v9 a − b), 줄인 경로 산출을 진짜 입력 경로로 읽어 보기
#       bash analysis_v14/H15_charlm/run_h15.sh p0       -> build (알파벳, 18라벨 LM n 4~7, train 점수) -> calib -> p0_eval
#                                                           (마지막 줄 "P0 주 통과|거짓, 부 통과|거짓", out/v14/H15/p0.json)
#       bash analysis_v14/H15_charlm/run_h15.sh main     -> p0.json을 읽어 통과한 셀만: build_s (H15s) -> calib (oof_s 포함) ->
#                                                           주 셀 통과면 h15_eval -> sim_h15, 부 셀 통과면 h15p_eval -> sim_h15p
# expq 판정용 로그: logs/run_h15_<단계>.log (expq가 표준 출력·오류를 여기에 덧붙입니다). 단계별 로그는 logs/ 아래(덧붙여 씀, 이번 실행분만 판정).
set -euo pipefail
cd "$(dirname "$0")/../.."
D=analysis_v14/H15_charlm
O=out/v14/H15
MODE=${1:?selftest|p0|main}
PY=".venv/bin/python -I -W ignore"
CUR=""
trap 'rc=$?; if [ $rc -ne 0 ]; then echo "### $(date "+%F %T") 실패 (종료 코드 $rc, 단계 $CUR)"; [ -n "$CUR" ] && [ -f "$CUR" ] && { echo "--- $CUR 끝 30줄"; tail -n 30 "$CUR"; }; echo "### H15 실패"; fi' EXIT
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
mkdir -p "$D/logs" "$O"
echo "### $(date '+%F %T') H15 run 시작 ($MODE, $(git rev-parse --short HEAD), pid $$)"

step() {  # step <로그> <끝 표시> <명령...>: 로그에 덧붙이고, 이번 실행분에 끝 표시가 있고 Traceback이 없어야 통과
  local log=$1 mark=$2; shift 2
  CUR=$log
  echo "### $(date '+%F %T') 시작: $* -> $log"
  local n0=0; [ -f "$log" ] && n0=$(wc -l < "$log")
  /usr/bin/time -v "$@" >> "$log" 2>&1
  tail -n +"$((n0 + 1))" "$log" | grep -q "^$mark" || { echo "끝 표시 '$mark' 없음"; return 1; }
  if tail -n +"$((n0 + 1))" "$log" | grep -q 'Traceback (most recent call last)'; then echo "Traceback 있음: $log"; return 1; fi
  echo "### $(date '+%F %T') 끝: $log ($(tail -n +"$((n0 + 1))" "$log" | grep -m1 'Maximum resident' | sed 's/^[[:space:]]*//'), $(tail -n +"$((n0 + 1))" "$log" | grep -m1 'Elapsed (wall' | sed 's/^[[:space:]]*//'))"
}
judge() {  # judge <로그> <시작 줄 패턴> <끝 줄 패턴>: 이번 실행분의 판정 입력 부분만 보임
  echo "--- 판정 입력 ($1)"; tail -n +"$(( $(grep -n "$2" "$1" | tail -n1 | cut -d: -f1) ))" "$1" | sed -n "/$2/,/$3/p"
}

if [ "$MODE" = selftest ]; then
  step "$D/logs/h15_lm_selftest.log" "### H15 selftest 끝" $PY "$D/h15_lm.py" selftest
  step "$D/logs/p0_eval_selftest.log" "### H15 P0 평가 끝" $PY "$D/p0_eval.py" --selftest
  step "$D/logs/p0_eval_selftest_path.log" "### H15 P0 평가 끝" $PY "$D/p0_eval.py" --oof $O/selftest/ntl_charlm_v14h15_oof.npz \
       --scores $O/selftest/lm_scores.npz --json $O/selftest/p0_path.json
  step "$D/logs/h15_eval_selftest.log" "### H15 평가 끝" $PY "$D/h15_eval.py" --selftest
  step "$D/logs/h15_eval_selftest_path.log" "### H15 평가 끝" $PY "$D/h15_eval.py" --oof $O/selftest/ntl_charlm_v14h15_oof.npz \
       --scores $O/selftest/lm_scores.npz --json $O/selftest/h15_eval_path.json
  step "$D/logs/sim_h15_selftest.log" "### H15 시뮬레이션 끝" $PY "$D/sim_h15.py" --selftest
  step "$D/logs/h15p_eval_selftest.log" "### H15P 평가 끝" $PY "$D/h15p_eval.py" --selftest
  step "$D/logs/h15p_eval_selftest_path.log" "### H15P 평가 끝" $PY "$D/h15p_eval.py" --scores $O/selftest/lm_scores.npz \
       --json $O/selftest/h15p_eval_path.json
  step "$D/logs/sim_h15p_selftest.log" "### H15P 시뮬레이션 끝" $PY "$D/sim_h15p.py" --selftest
  echo "--- selftest 판정 (h15_lm_selftest.log)"; grep '^== selftest 판정' "$D/logs/h15_lm_selftest.log" | tail -n1
  judge "$D/logs/p0_eval_selftest.log" "^== 판정 입력" "^P0 주"
  judge "$D/logs/h15_eval_selftest.log" "^== 판정 입력" "^### H15 평가 끝"
  judge "$D/logs/sim_h15_selftest.log" "^== 판정 입력" "^### H15 시뮬레이션 끝"
  judge "$D/logs/h15p_eval_selftest.log" "^== 판정 입력" "^### H15P 평가 끝"
  judge "$D/logs/sim_h15p_selftest.log" "^== 판정 입력" "^### H15P 시뮬레이션 끝"
elif [ "$MODE" = p0 ]; then
  step "$D/logs/h15_lm_build.log" "### H15 build 끝" $PY "$D/h15_lm.py" build
  step "$D/logs/h15_lm_calib_p0.log" "### H15 calib 끝" $PY "$D/h15_lm.py" calib
  step "$D/logs/p0_eval.log" "### H15 P0 평가 끝" $PY "$D/p0_eval.py"
  judge "$D/logs/p0_eval.log" "^== 판정 입력" "^P0 주"
elif [ "$MODE" = main ]; then
  test -f $O/p0.json || { echo "p0.json(P0 산출) 없음"; exit 1; }
  read -r MAIN_OK SUB_OK < <($PY -c "import json; j=json.load(open('$O/p0.json')); assert not j['selftest']; print(int(j['ok']['main']), int(j['ok']['sub']))")
  echo "### p0.json: 주 셀 P0 $MAIN_OK, 부 셀 P0 $SUB_OK (1 = 통과)"
  [ "$MAIN_OK" = 1 ] || [ "$SUB_OK" = 1 ] || { echo "P0 둘 다 거짓: main 안 함"; exit 1; }
  step "$D/logs/h15_lm_build_s.log" "### H15 build_s 끝" $PY "$D/h15_lm.py" build_s
  step "$D/logs/h15_lm_calib_main.log" "### H15 calib 끝" $PY "$D/h15_lm.py" calib
  if [ "$MAIN_OK" = 1 ]; then
    step "$D/logs/h15_eval.log" "### H15 평가 끝" $PY "$D/h15_eval.py"
    step "$D/logs/sim_h15.log" "### H15 시뮬레이션 끝" $PY "$D/sim_h15.py"
    judge "$D/logs/h15_eval.log" "^== 판정 입력" "^### H15 평가 끝"
    judge "$D/logs/sim_h15.log" "^== 판정 입력" "^### H15 시뮬레이션 끝"
  fi
  if [ "$SUB_OK" = 1 ]; then
    step "$D/logs/h15p_eval.log" "### H15P 평가 끝" $PY "$D/h15p_eval.py"
    step "$D/logs/sim_h15p.log" "### H15P 시뮬레이션 끝" $PY "$D/sim_h15p.py"
    judge "$D/logs/h15p_eval.log" "^== 판정 입력" "^### H15P 평가 끝"
    judge "$D/logs/sim_h15p.log" "^== 판정 입력" "^### H15P 시뮬레이션 끝"
  fi
else
  echo "모르는 단계: $MODE"; exit 2
fi
CUR=""
echo "### H15 run $MODE 끝 $(date '+%F %T')"
