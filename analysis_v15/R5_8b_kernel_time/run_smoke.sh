#!/usr/bin/env bash
# 재는 일 v15-R5 CPU 점검 (expq cpu 작업). 저장소 루트에서 실행합니다. 로그: analysis_v15/R5_8b_kernel_time/logs/smoke_cpu.log
set -euo pipefail
cd "$(dirname "$0")/../.."
D=analysis_v15/R5_8b_kernel_time
W=out/v15/R5/smoke
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1
echo "### $(date '+%F %T') R5 CPU 점검 시작 ($(git rev-parse --short HEAD))"
rm -rf "$W"   # 이 작업이 만드는 임시 폴더만 지움
mkdir -p out/v15/R5
md5sum analysis_v14/H41_test_folds/kernel/name-that-llm-v14-h41.ipynb $D/kernel/ntl-v15r5-8b-time.ipynb
out/v11/H4/smoke/venv/bin/python -I -W ignore $D/smoke_cpu.py $D/kernel/ntl-v15r5-8b-time.ipynb "$W"
echo "### R5 CPU 점검 끝"
