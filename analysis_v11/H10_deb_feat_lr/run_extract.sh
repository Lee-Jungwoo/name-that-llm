#!/usr/bin/env bash
# 실험 11-H10 피처 추출 (expq cpu 작업, 4코어). 저장소 루트에서 실행합니다.
# 로그: analysis_v11/H10_deb_feat_lr/logs/extract.log (expq가 표준 출력·오류를 여기에 덧붙입니다)
set -euo pipefail
cd "$(dirname "$0")/../.."
trap 'rc=$?; if [ $rc -ne 0 ]; then echo "### $(date "+%F %T") H10 추출 실패 (종료 코드 $rc)"; echo "### H10 추출 실패"; fi' EXIT
echo "### $(date '+%F %T') H10 추출 시작 ($(git rev-parse --short HEAD))"
mkdir -p out/v11/H10
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 \
  out/v11/H4/smoke/venv/bin/python -I -W ignore analysis_v11/H10_deb_feat_lr/extract_feats.py "$@"
echo "### $(date '+%F %T') H10 run_extract.sh 정상 종료"
