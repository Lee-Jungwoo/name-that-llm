#!/usr/bin/env bash
# v12-H4 CPU 점검 (expq cpu 작업). 저장소 루트에서 실행합니다. 로그: analysis_v12/H4_lora_seed_avg/logs/cpu_check.log
set -euo pipefail
cd "$(dirname "$0")/../.."
D=analysis_v12/H4_lora_seed_avg
W=out/v12/H4/cpu_check
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1
echo "### $(date '+%F %T') H4 CPU 점검 시작 ($(git rev-parse --short HEAD))"
rm -rf "$W"   # 이 작업이 만드는 임시 폴더만 지움
.venv/bin/python $D/colab/make_lora_run.py name_that_llm_v12_H4.ipynb out/v12/H4/run/v12h4_lora_kaggle.ipynb '{}' kaggle 43,44
md5sum out/v12/H4/run/v12h4_lora_kaggle.ipynb
out/v11/H4/smoke/venv/bin/python -I -W ignore $D/cpu_check.py out/v12/H4/run/v12h4_lora_kaggle.ipynb "$W"
echo "### H4 CPU 점검 끝"
