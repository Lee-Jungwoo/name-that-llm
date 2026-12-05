#!/usr/bin/env bash
# v15-H3n CPU 점검 N3 ~ N5 (expq cpu 작업, analysis_v15/H3k_kernel/run_smoke.sh 사본). 저장소 루트에서 실행합니다. 로그: analysis_v15/H3n_kernel/logs/smoke_cpu.log
set -euo pipefail
cd "$(dirname "$0")/../.."
D=analysis_v15/H3n_kernel
W=out/v15/H3n/smoke
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1
echo "### $(date '+%F %T') H3n CPU 점검 시작 ($(git rev-parse --short HEAD))"
rm -rf "$W"   # 이 작업이 만드는 임시 폴더만 지움
mkdir -p out/v15/H3n
md5sum analysis_v14/H41_test_folds/kernel/name-that-llm-v14-h41.ipynb analysis_v15/H3_qwen8b_l24/train_h3.py $D/kernel/ntl-v15-h3n.ipynb $D/h3k_config.json out/v15/H3n/proxy_ds/h3k_proxy_saved.npz
out/v11/H4/smoke/venv/bin/python -I -W ignore $D/smoke_cpu.py $D/kernel/ntl-v15-h3n.ipynb "$W"
echo "### H3n CPU 점검 끝"
