#!/usr/bin/env bash
# 실험 14-H16 CPU 작업 (expq cpu). 저장소 루트에서 실행합니다. 결과는 out/v14/H16/ (git 제외), 로그는 analysis_v14/H16_lm_ratio/logs/.
# (analysis_v14/H12_lora_s1b_clean/run_h12.sh·analysis_v14/H19_pair_wide/run_h19.sh의 틀을 복사해 단계만 바꿈)
#
#   bash analysis_v14/H16_lm_ratio/run_h16.sh data      build_data.py (R7) -> 비공개 데이터셋 ntl-v14h16-data 올리기   끝 "### H16 data 끝"
#   bash analysis_v14/H16_lm_ratio/run_h16.sh smoke     노트북·커널 생성, CPU smoke(작은 무작위 Qwen3)                     끝 "### H16 smoke 끝"
#   bash analysis_v14/H16_lm_ratio/run_h16.sh selftest  평가 selftest (R1~R6, 가짜 점수 = v9·v4 로짓)                        끝 "### H16 selftest 끝"
#   bash analysis_v14/H16_lm_ratio/run_h16.sh p0        p0_eval.py (out/v14/H16/k_p0) -> out/v14/H16/p0.json, 'P0 통과/거짓'  끝 "### H16 p0 끝"
#   bash analysis_v14/H16_lm_ratio/run_h16.sh m1        h16_eval.py --interim (H16·C4·H16e1·C4b, H16s 없이)               끝 "### H16 m1 끝"
#   bash analysis_v14/H16_lm_ratio/run_h16.sh m2        h16_eval.py (전체) + sim_h16.py (G2 test 경로)                     끝 "### H16 m2 끝"
# 실패하면 "### H16 실패"를 찍습니다.
set -euo pipefail
cd "$(dirname "$0")/../.."
H=analysis_v14/H16_lm_ratio
L=$H/logs
PY=".venv/bin/python -I -W ignore"
MODE=${1:?mode}
mkdir -p "$L" out/v14/H16
stamp() { echo "### $(date '+%F %T') $*"; }
trap 'rc=$?; if [ $rc -ne 0 ]; then echo "### H16 실패 (단계 $MODE, 종료 코드 $rc, $(date "+%F %T"))"; fi' EXIT
stamp "H16 $MODE 시작 (commit $(git rev-parse --short HEAD), pid $$)"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2

run() {  # run <로그> <끝 표시> <명령...>: 로그는 덮어씀(이번 실행분만), 끝 표시·Traceback 확인
  local log=$1 mark=$2; shift 2
  stamp "$* -> $log"
  /usr/bin/time -v "$@" > "$log" 2>&1 || { tail -n 40 "$log"; return 1; }
  grep -q "^$mark" "$log" || { echo "끝 표시 '$mark' 없음: $log"; tail -n 20 "$log"; return 1; }
  if grep -q 'Traceback (most recent call last)' "$log"; then echo "Traceback 있음: $log"; return 1; fi
  echo "    $(grep -m1 'Maximum resident' "$log" | sed 's/^[[:space:]]*//') | $(grep -m1 'Elapsed (wall' "$log" | sed 's/^[[:space:]]*//')"
}

kds() {  # 비공개 데이터셋 올리기 (run_h12.sh kds 복사): 새 데이터셋이면 create, 있으면 version
  local DIR=$1 K=.venv/bin/kaggle ID st
  ID=$(.venv/bin/python -c "import json,sys; d=json.load(open(sys.argv[1])); assert d['isPrivate'] is True; print(d['id'])" $DIR/dataset-metadata.json)
  ls -la $DIR; md5sum $DIR/*.parquet
  if $K datasets status $ID 2>/dev/null | grep -qi ready; then
    $K datasets version -p $DIR -t -m "v14-H16 $(date '+%F %T')"
  else
    $K datasets create -p $DIR -t
  fi
  for i in $(seq 1 60); do
    st=$($K datasets status $ID 2>&1 | tail -1 || true); echo "[$(date +%T)] status $st"
    echo "$st" | grep -qi ready && break; sleep 20
  done
  echo "$st" | grep -qi ready || { echo "데이터셋이 ready가 아님"; return 1; }
  $K datasets files $ID
  echo "데이터셋 올림: $ID"
}

case $MODE in
data)
  run $L/build_data.log "### H16 data 끝" $PY $H/build_data.py
  grep -E "^\[R7\]|^R7 " $L/build_data.log
  kds out/v14/H16/data/kds
  ;;
smoke)
  run $L/make_v14_H16.log "### H16 make 끝" .venv/bin/python -I $H/make_v14_H16.py
  grep -E "^저장|^커널" $L/make_v14_H16.log
  OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 \
    run $L/smoke_cpu.log "### H16 smoke_cpu 끝" out/v11/H4/smoke/venv/bin/python -I -W ignore $H/smoke_cpu.py
  grep -E "^\[점검\]|^smoke 점검" $L/smoke_cpu.log
  ;;
selftest)
  run $L/h16_eval_selftest.log "### H16 평가 끝" $PY $H/h16_eval.py --selftest
  grep -E "^  R[1-8]|^  selftest|재현 점검" $L/h16_eval_selftest.log
  run $L/p0_eval_selftest.log "### H16 P0 끝" $PY $H/p0_eval.py --selftest
  grep -E "^P0 |^  R" $L/p0_eval_selftest.log
  run $L/sim_h16_selftest.log "### H16 시뮬레이션 끝" $PY $H/sim_h16.py --selftest --R 2 --scen m18,m6,imb
  grep -E "R3|^  C[23]" $L/sim_h16_selftest.log
  ;;
p0)
  run $L/p0_eval.log "### H16 P0 끝" $PY $H/p0_eval.py
  sed -n '/^== P0 판정 입력/,/^### H16 P0 끝/p' $L/p0_eval.log
  ;;
m1)
  run $L/h16_eval_m1.log "### H16 평가 끝" $PY $H/h16_eval.py --interim
  sed -n '/^== 판정 입력/,/^### H16 평가 끝/p' $L/h16_eval_m1.log
  ;;
m2)
  run $L/h16_eval.log "### H16 평가 끝" $PY $H/h16_eval.py
  sed -n '/^== 판정 입력/,/^### H16 평가 끝/p' $L/h16_eval.log
  run $L/sim_h16.log "### H16 시뮬레이션 끝" $PY $H/sim_h16.py
  sed -n '/^== 판정 입력/,/^### H16 시뮬레이션 끝/p' $L/sim_h16.log
  ;;
*) echo "모르는 단계: $MODE"; exit 2;;
esac
echo "### H16 $MODE 끝 ($(date '+%F %T'))"
