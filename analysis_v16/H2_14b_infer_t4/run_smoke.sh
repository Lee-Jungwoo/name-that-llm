#!/usr/bin/env bash
# v16-H2 CPU smoke (design.md 8장). 저장소 루트에서 실행. 작은 40층 Qwen3, 1코어, 약 5분·1GB 아래(추정).
set -euo pipefail
cd "$(dirname "$0")/../.."
D=analysis_v16/H2_14b_infer_t4
W=out/v16/H2/smoke
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1
trap 'rc=$?; if [ $rc -ne 0 ]; then echo "### H2 SMOKE 실패 (종료 코드 $rc)"; fi' EXIT
echo "### $(date '+%F %T') H2 CPU smoke 시작 ($(git rev-parse --short HEAD))"
rm -rf "${W:?}"   # 이 smoke가 만드는 폴더만 지움
mkdir -p out/v16/H2
md5sum $D/h2_measure.py $D/h2_rows.py $D/make_h2_kernel.py
/usr/bin/time -v out/v11/H4/smoke/venv/bin/python -I -W ignore $D/smoke_cpu.py $W out/v15/H9/smoke/tok8b 2>&1 | grep -v "^\s*\(Page size\|Exit status\|Socket\|Signals\|Swaps\|File system\|Average\|Minor\|Major\|Voluntary\|Involuntary\)"
