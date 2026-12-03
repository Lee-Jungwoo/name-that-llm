#!/usr/bin/env bash
# v15-H2 제출 전: R6(커널 대리 점수로 P0-b 다시) → R1~R6 점검. r_checks가 틀리면 "run_r 실패"를 찍고 종료 코드 1.
set -e
cd "$(dirname "$0")/../.."
H=analysis_v15/H2_ng_folds
PY=.venv/bin/python
trap 'echo "### $(date "+%F %T") run_r 실패 (줄 $LINENO, 종료 코드 $?)"' ERR
echo "### $(date '+%F %T') p0b --src kernel"
$PY -I -W ignore $H/p0b.py --src kernel > $H/logs/p0b_kernel.log 2>&1
tail -n 12 $H/logs/p0b_kernel.log
echo "### $(date '+%F %T') r_checks"
$PY -I $H/r_checks.py > $H/logs/r_checks.log 2>&1 || { cat $H/logs/r_checks.log; false; }
cat $H/logs/r_checks.log
echo "### $(date '+%F %T') run_r 끝"
