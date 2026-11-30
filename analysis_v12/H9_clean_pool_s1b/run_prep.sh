#!/bin/bash
# 실험 12-H9 1단계: 풀 준비(D1·D2) -> D3 전이 AUC. expq cpu로 저장소 루트에서 실행합니다.
set -e
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
.venv/bin/python -I -W ignore analysis_v12/H9_clean_pool_s1b/prep_pool_h9.py
md5sum out/v12/H9/ntl_pool_v12h9.parquet
.venv/bin/python -I -W ignore analysis_v12/H9_clean_pool_s1b/d3_transfer_h9.py
echo "== H9 PREP RUN DONE =="
