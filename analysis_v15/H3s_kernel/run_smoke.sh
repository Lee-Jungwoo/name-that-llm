#!/usr/bin/env bash
# v15-H3s CPU 점검 (expq cpu 작업, 저장소 루트에서). 인자: a 또는 b. 로그: analysis_v15/H3s_kernel/logs/smoke_cpu_<판>.log
set -euo pipefail
cd "$(dirname "$0")/../.."
V=$1
D=analysis_v15/H3s_kernel
W=out/v15/H3s/smoke_$V
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1
echo "### $(date '+%F %T') H3s($V) CPU 점검 시작 ($(git rev-parse --short HEAD))"
rm -rf "$W"   # 이 작업이 만드는 임시 폴더만 지움
mkdir -p out/v15/H3s
md5sum analysis_v14/H41_test_folds/kernel/name-that-llm-v14-h41.ipynb analysis_v15/H3_qwen8b_l24/train_h3.py $D/kernel_$V/ntl-v15-h3s-$V.ipynb $D/h3s_config.json
out/v11/H4/smoke/venv/bin/python -I -W ignore $D/smoke_cpu.py $V "$W"
echo "### H3s($V) CPU 점검 끝"
