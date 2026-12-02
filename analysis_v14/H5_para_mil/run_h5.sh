#!/usr/bin/env bash
# 실험 14-H5 (expq cpu 작업). 저장소 루트에서 실행합니다. (analysis_v14/H15_charlm/run_h15.sh를 복사해 단계와 이름을 바꿈)
# 사용: bash analysis_v14/H5_para_mil/run_h5.sh selftest -> h5_mil selftest(풀 라벨당 200행·fold 0·1: R5·R6·R7, agg),
#                                                          p0_eval·h5_eval·sim_h5 selftest(MIL 자리 = v9 4B 로짓 사본: R1·R3·R4),
#                                                          줄인 경로 산출을 진짜 입력 경로로 읽어 보기(p0_eval --oof selftest npz)
#       bash analysis_v14/H5_para_mil/run_h5.sh p0       -> prepare 0 (R2·R5·R6) -> fit 0 0 -> agg (fold 0만) -> p0_eval
#                                                          (마지막 줄 "P0 통과|거짓", out/v14/H5/p0.json)
#       bash analysis_v14/H5_para_mil/run_h5.sh main     -> p0.json이 통과일 때만: fit 0 1..4 -> fit 0 full -> prepare 1 -> fit 1 0..4 ->
#                                                          agg -> h5_eval -> sim_h5. 끝난 fold는 out/v14/H5/fit_s<seed>.json 완료 목록으로 건너뜀(이어 하기)
# expq 판정용 로그: logs/run_h5_<단계>.log (expq가 표준 출력·오류를 여기에 덧붙입니다). 단계별 로그는 logs/ 아래(덧붙여 씀, 이번 실행분만 판정).
set -euo pipefail
cd "$(dirname "$0")/../.."
D=analysis_v14/H5_para_mil
O=out/v14/H5
MODE=${1:?selftest|p0|main}
PY=".venv/bin/python -I -W ignore"
CUR=""
trap 'rc=$?; if [ $rc -ne 0 ]; then echo "### $(date "+%F %T") 실패 (종료 코드 $rc, 단계 $CUR)"; [ -n "$CUR" ] && [ -f "$CUR" ] && { echo "--- $CUR 끝 30줄"; tail -n 30 "$CUR"; }; echo "### H5 실패"; fi' EXIT
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
mkdir -p "$D/logs" "$O"
echo "### $(date '+%F %T') H5 run 시작 ($MODE, $(git rev-parse --short HEAD), pid $$)"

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
disk() {  # 큰 산출물(캐시 약 1.8GB) 쓰기 전 남은 공간 확인 (5GB 미만이면 멈춤)
  df -h . | sed 's/^/  /'
  local avail_kb; avail_kb=$(df -Pk . | awk 'NR==2 {print $4}')
  [ "$avail_kb" -ge $((5 * 1024 * 1024)) ] || { echo "디스크 남은 공간 5GB 미만: 멈춤"; return 1; }
}

if [ "$MODE" = selftest ]; then
  step "$D/logs/h5_mil_selftest.log" "### H5 selftest 끝" $PY "$D/h5_mil.py" selftest
  step "$D/logs/p0_eval_selftest.log" "### H5 P0 평가 끝" $PY "$D/p0_eval.py" --selftest
  step "$D/logs/p0_eval_selftest_path.log" "### H5 P0 평가 끝" $PY "$D/p0_eval.py" --oof $O/selftest/ntl_mil_v14h5_oof.npz \
       --json $O/selftest/p0_path.json
  step "$D/logs/h5_eval_selftest.log" "### H5 평가 끝" $PY "$D/h5_eval.py" --selftest
  step "$D/logs/sim_h5_selftest.log" "### H5 시뮬레이션 끝" $PY "$D/sim_h5.py" --selftest
  echo "--- selftest 판정 (h5_mil_selftest.log)"; grep '^== selftest 판정' "$D/logs/h5_mil_selftest.log" | tail -n1
  judge "$D/logs/p0_eval_selftest.log" "^== 판정 입력" "^P0 "
  judge "$D/logs/p0_eval_selftest_path.log" "^== 판정 입력" "^P0 "
  judge "$D/logs/h5_eval_selftest.log" "^== 판정 입력" "^### H5 평가 끝"
  judge "$D/logs/sim_h5_selftest.log" "^== 판정 입력" "^### H5 시뮬레이션 끝"
elif [ "$MODE" = p0 ]; then
  disk
  step "$D/logs/h5_mil_prepare_s0.log" "### H5 prepare s0 끝" $PY "$D/h5_mil.py" prepare 0
  du -sh $O/cache_s0 | sed 's/^/  캐시 /'
  step "$D/logs/h5_mil_fit_s0.log" "### H5 fit s0 0 끝" $PY "$D/h5_mil.py" fit 0 0
  step "$D/logs/h5_mil_agg_p0.log" "### H5 agg 끝" $PY "$D/h5_mil.py" agg
  step "$D/logs/p0_eval.log" "### H5 P0 평가 끝" $PY "$D/p0_eval.py"
  judge "$D/logs/p0_eval.log" "^== 판정 입력" "^P0 "
elif [ "$MODE" = main ]; then
  test -f $O/p0.json || { echo "p0.json(P0 산출) 없음"; exit 1; }
  P0_OK=$($PY -c "import json; j=json.load(open('$O/p0.json')); assert not j['selftest']; print(int(j['ok']['all']))")
  echo "### p0.json: P0 $P0_OK (1 = 통과)"
  [ "$P0_OK" = 1 ] || { echo "P0 거짓: main 안 함"; exit 1; }
  for k in 1 2 3 4 full; do
    step "$D/logs/h5_mil_fit_s0.log" "### H5 fit s0 $k 끝" $PY "$D/h5_mil.py" fit 0 $k
  done
  disk
  step "$D/logs/h5_mil_prepare_s1.log" "### H5 prepare s1 끝" $PY "$D/h5_mil.py" prepare 1
  du -sh $O/cache_s1 | sed 's/^/  캐시 /'
  for k in 0 1 2 3 4; do
    step "$D/logs/h5_mil_fit_s1.log" "### H5 fit s1 $k 끝" $PY "$D/h5_mil.py" fit 1 $k
  done
  step "$D/logs/h5_mil_agg_main.log" "### H5 agg 끝" $PY "$D/h5_mil.py" agg
  step "$D/logs/h5_eval.log" "### H5 평가 끝" $PY "$D/h5_eval.py"
  step "$D/logs/sim_h5.log" "### H5 시뮬레이션 끝" $PY "$D/sim_h5.py"
  judge "$D/logs/h5_eval.log" "^== 판정 입력" "^### H5 평가 끝"
  judge "$D/logs/sim_h5.log" "^== 판정 입력" "^### H5 시뮬레이션 끝"
else
  echo "모르는 단계: $MODE"; exit 2
fi
CUR=""
echo "### H5 run $MODE 끝 $(date '+%F %T')"
