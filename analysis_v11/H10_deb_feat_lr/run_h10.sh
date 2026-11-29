#!/usr/bin/env bash
# 실험 11-H10 평가 (expq cpu 작업, 4코어: LR fit을 joblib 4개 프로세스로, 프로세스마다 BLAS 1스레드). 저장소 루트에서 실행합니다.
# 로그: analysis_v11/H10_deb_feat_lr/logs/h10_eval.log (expq가 표준 출력·오류를 여기에 덧붙입니다)
set -euo pipefail
cd "$(dirname "$0")/../.."
trap 'rc=$?; if [ $rc -ne 0 ]; then echo "### $(date "+%F %T") H10 평가 실패 (종료 코드 $rc)"; echo "### H10 평가 실패"; fi' EXIT
echo "### $(date '+%F %T') H10 평가 시작 ($(git rev-parse --short HEAD))"
mkdir -p out/v11/H10
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  .venv/bin/python -I -W ignore analysis_v11/H10_deb_feat_lr/h10_eval.py --n-jobs 4 "$@"
echo "### $(date '+%F %T') H10 run_h10.sh 정상 종료"
