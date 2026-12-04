#!/usr/bin/env bash
# v15-B3k CPU 점검 L5 ~ L7 (expq cpu 작업). 저장소 루트에서 실행합니다. 로그: analysis_v15/B3k_kernel/logs/smoke_cpu.log
set -euo pipefail
cd "$(dirname "$0")/../.."
D=analysis_v15/B3k_kernel
W=out/v15/B3k/smoke
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1
echo "### $(date '+%F %T') B3k CPU 점검 시작 ($(git rev-parse --short HEAD))"
rm -rf "$W"   # 이 작업이 만드는 임시 폴더만 지움
mkdir -p out/v15/B3k
md5sum analysis_v14/H41_test_folds/kernel/name-that-llm-v14-h41.ipynb analysis_v15/R5_8b_kernel_time/kernel/ntl-v15r5-8b-time.ipynb $D/kernel/ntl-v15-b3k.ipynb
out/v11/H4/smoke/venv/bin/python -I -W ignore $D/smoke_cpu.py $D/kernel/ntl-v15-b3k.ipynb "$W"
echo "### B3k CPU 점검 끝"
