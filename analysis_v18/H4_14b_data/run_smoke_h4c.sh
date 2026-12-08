#!/usr/bin/env bash
# 실험 v18-H4 Colab 이어 하기 CPU smoke (smoke_cpu_h4c.py). 저장소 루트에서 expq로 돌립니다. 작은 무작위 Qwen3, 2스레드.
# 사용: bash analysis_v18/H4_14b_data/run_smoke_h4c.sh   (로그는 expq가 analysis_v18/H4_14b_data/logs/smoke_cpu_h4c.log에)
set -euo pipefail
cd "$(dirname "$0")/../.."
D=analysis_v18/H4_14b_data
W=out/v18/H4/smoke_h4c
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 SMOKE_THREADS=2
trap 'rc=$?; if [ $rc -ne 0 ]; then echo "### H4c SMOKE 실패 (종료 코드 $rc)"; fi' EXIT
echo "### $(date '+%F %T') H4c CPU smoke 시작 ($(git rev-parse --short HEAD))"
rm -rf "$W"   # 이 smoke가 만드는 폴더만 지움
md5sum $D/train_h4v18.py $D/make_h4v18c_run.py $D/train_h4v18c_run.py
/usr/bin/time -v out/venv_torch/venv/bin/python -I -W ignore $D/smoke_cpu_h4c.py $W
