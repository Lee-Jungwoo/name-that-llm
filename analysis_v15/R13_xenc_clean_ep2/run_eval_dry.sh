#!/usr/bin/env bash
# R13 평가 도구 점검(dry): R11 clean s142 산출을 ep2·1 epoch 끝 자리에 넣어 run_eval.sh oof·proxy를 끝까지 돌림. 숫자는 쓰지 않음(도구 점검만).
set -uo pipefail
cd "$(dirname "$0")/../.."
R=out/v15/R11/clean
export R13_LOGS=out/v15/R13/dry/logs R13_OUT=out/v15/R13/dry R13_DIR=$R \
  R13_E2=$R/xenc_scores_clean_s142.parquet R13_E1=$R/xenc_scores_clean_s142.parquet \
  R13_V2=$R/val_scores_clean_s142.parquet R13_V1=$R/val_scores_clean_s142.parquet \
  R13_PX=$R/r8_pxs_h41.parquet,$R/r8_pxs_r7.parquet R13_PXE1=$R/r8_pxs_h41.parquet,$R/r8_pxs_r7.parquet
bash analysis_v15/R13_xenc_clean_ep2/run_eval.sh oof; a=$?
bash analysis_v15/R13_xenc_clean_ep2/run_eval.sh proxy; b=$?
[ $a = 0 ] && [ $b = 0 ] && echo "### R13 EVAL DRY 끝" || echo "### R13 EVAL DRY 실패 (oof $a, proxy $b)"
