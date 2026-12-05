#!/usr/bin/env bash
# 재는 일 v15-R7 CPU 점검 (design.md 6장 P3, expq cpu 작업). 저장소 루트에서 실행합니다. 로그: analysis_v15/R7_proxy_wide/logs/smoke_cpu.log
set -euo pipefail
cd "$(dirname "$0")/../.."
D=analysis_v15/R7_proxy_wide
W=out/v15/R7/smoke
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1
echo "### $(date '+%F %T') R7 CPU 점검 시작 ($(git rev-parse --short HEAD))"
rm -rf "$W"   # 이 작업이 만드는 임시 폴더만 지움
mkdir -p out/v15/R7
md5sum analysis_v15/B3k_kernel/kernel/ntl-v15-b3k.ipynb $D/kernel/ntl-v15-r7-proxy.ipynb out/v15/R7/proxy/r7_proxy.parquet
out/v11/H4/smoke/venv/bin/python -I -W ignore $D/smoke_cpu.py $D/kernel/ntl-v15-r7-proxy.ipynb "$W"
echo "### R7 CPU 점검 끝"
