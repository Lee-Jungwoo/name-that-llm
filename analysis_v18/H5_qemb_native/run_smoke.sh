#!/usr/bin/env bash
# v18-H5 CPU smoke (design 4.2). expq cpu 작업: 1코어, 약 2.5GB(진짜 풀 읽기), 약 15분(추정). 저장소 루트 기준.
set -uo pipefail
cd "$(dirname "$0")/../.."
D=analysis_v18/H5_qemb_native
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1
echo "### $(date '+%F %T') v18-H5 CPU smoke 시작 ($(git rev-parse --short HEAD))"
md5sum $D/qemb_lib.py $D/kernel_emb/ntl-v18-h5-qemb-emb.py $D/heads.py $D/h5_cell.py $D/make_kernel.py out/v15/R10/tok/emb/tokenizer.json
/usr/bin/time -v out/venv_torch/venv/bin/python -I -W ignore $D/smoke_cpu.py out/v18/H5/smoke 2>&1 | grep -v "^\s*\(Minor\|Major\|Volun\|Invol\|Swaps\|File sys\|Socket\|Signals\|Page size\|Average\|Exit status\|Percent\)"
