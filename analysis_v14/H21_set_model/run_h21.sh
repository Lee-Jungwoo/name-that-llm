#!/usr/bin/env bash
# 실험 14-H21 (expq cpu 작업). 저장소 루트에서 실행합니다. (analysis_v14/H1_style_emb/run_h1se.sh 틀)
# 사용: bash analysis_v14/H21_set_model/run_h21.sh <단계>
#   data     h21_data.py   (.venv)        -> out/v14/H21/data/pool_set.parquet, feat_s.npz (R2)
#   ngram    h21_ngram.py  (.venv)        -> out/v14/H21/data/feat_f.npz (R3)
#   smoke    h21_train.py --smoke (torch) -> out/v14/H21/smoke/ (풀 묶음 몇백 개, epoch 1, 코드 경로 확인)
#   train    h21_train.py  (torch)        -> out/v14/H21/models/
#   p0       p0_eval.py    (torch)        -> logs/p0_eval.log 끝에 "P0 통과" 또는 "P0 거짓"
#   post     (P0 통과일 때만) selftest(h21_eval·sim_h21·p0_eval --selftest) -> eval(h21_eval.py) -> sim(sim_h21.py)
#            P0 거짓이면 건너뛰고 정상 종료(끝 표시는 남김). selftest·eval·sim 단계를 하나씩 줄 수도 있습니다.
# expq 판정용 로그: logs/run_h21_<단계>.log (expq가 표준 출력·오류를 덧붙임). 스크립트 로그: logs/<스크립트>.log
set -euo pipefail
cd "$(dirname "$0")/../.."
D=analysis_v14/H21_set_model
PYV=.venv/bin/python
PYT=out/v11/H4/smoke/venv/bin/python
STAGE=${1:?단계 인자가 필요합니다 (data|ngram|smoke|train|p0|selftest|eval|sim|post)}
LOGS=()
trap 'rc=$?; if [ $rc -ne 0 ]; then echo "### $(date "+%F %T") 실패 (종료 코드 $rc)"; for f in "${LOGS[@]}"; do [ -f "$f" ] && { echo "--- $f 끝 30줄"; tail -n 30 "$f"; }; done; echo "### H21 run 실패"; fi' EXIT
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
mkdir -p "$D/logs" out/v14/H21
echo "### $(date '+%F %T') H21 run 단계 $STAGE 시작 ($(git rev-parse --short HEAD))"

run() {  # run <파이썬> <스크립트> <로그> <끝 표시> [인자...]
  local py=$1 sc=$2 lg=$3 mk=$4; shift 4
  LOGS+=("$lg")
  echo "### $(date '+%F %T') $sc $* 시작 -> $lg"
  "$py" -I -W ignore "$D/$sc" "$@" > "$lg" 2>&1
  grep -q "^$mk" "$lg"
  if grep -q 'Traceback (most recent call last)' "$lg"; then echo "Traceback 있음: $lg"; exit 1; fi
  echo "### $(date '+%F %T') $sc 끝: $(grep "^$mk" "$lg" | tail -n 1)"
}

p0_pass() {
  local lg=$D/logs/p0_eval.log
  [ -f "$lg" ] || { echo "p0_eval.log가 없습니다. p0 단계를 먼저 돌리세요."; exit 1; }
  grep -q '^### H21 P0 끝' "$lg" || { echo "p0_eval.log에 끝 표시가 없습니다."; exit 1; }
  grep -q '^P0 통과' "$lg"
}

stage_selftest() {
  run "$PYT" h21_eval.py "$D/logs/h21_eval_selftest.log" '### H21 평가 끝' --selftest
  run "$PYT" sim_h21.py "$D/logs/sim_h21_selftest.log" '### H21 시뮬레이션 끝' --selftest
  run "$PYT" p0_eval.py "$D/logs/p0_eval_selftest.log" '### H21 P0 끝' --selftest
}
stage_eval() {
  run "$PYT" h21_eval.py "$D/logs/h21_eval.log" '### H21 평가 끝'
  echo "--- 판정 입력 ($D/logs/h21_eval.log)"
  sed -n '/^== 판정 입력/,/^### H21 평가 끝/p' "$D/logs/h21_eval.log"
}
stage_sim() {
  run "$PYT" sim_h21.py "$D/logs/sim_h21.log" '### H21 시뮬레이션 끝'
  echo "--- 판정 입력 ($D/logs/sim_h21.log)"
  sed -n '/^== 판정 입력/,/^### H21 시뮬레이션 끝/p' "$D/logs/sim_h21.log"
}

case "$STAGE" in
  data)  run "$PYV" h21_data.py "$D/logs/h21_data.log" '### H21 데이터 끝' ;;
  ngram) run "$PYV" h21_ngram.py "$D/logs/h21_ngram.log" '### H21 n-gram 끝' ;;
  smoke) run "$PYT" h21_train.py "$D/logs/h21_train_smoke.log" '### H21 학습 끝' --smoke ;;
  train) run "$PYT" h21_train.py "$D/logs/h21_train.log" '### H21 학습 끝' ;;
  p0)
    run "$PYT" p0_eval.py "$D/logs/p0_eval.log" '### H21 P0 끝'
    echo "--- P0 ($D/logs/p0_eval.log)"; grep -E '^(P0-1|P0-2|P0 통과|P0 거짓)' "$D/logs/p0_eval.log" ;;
  selftest|eval|sim|post)
    if ! p0_pass; then
      echo "### $(date '+%F %T') P0 거짓: $STAGE 단계를 건너뜁니다 (design 5.1)"
    else
      case "$STAGE" in
        selftest) stage_selftest ;;
        eval) stage_eval ;;
        sim) stage_sim ;;
        post) stage_selftest; stage_eval; stage_sim ;;
      esac
    fi ;;
  *) echo "모르는 단계: $STAGE"; exit 2 ;;
esac
echo "### H21 run $STAGE 끝"
