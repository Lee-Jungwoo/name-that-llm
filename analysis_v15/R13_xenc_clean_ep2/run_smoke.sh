#!/usr/bin/env bash
# v15-R13 CPU smoke (design.md 6장). 저장소 루트에서 실행합니다. 1코어, 작은 무작위 DeBERTa. 로그: analysis_v15/R13_xenc_clean_ep2/logs/smoke_cpu.log
set -euo pipefail
cd "$(dirname "$0")/../.."
D=analysis_v15/R13_xenc_clean_ep2
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1
mkdir -p $D/logs out/v15/R13/run
{
echo "### $(date '+%F %T') R13 CPU smoke 시작 ($(git rev-parse --short HEAD))"
.venv/bin/python $D/colab/make_deb_run.py all | grep -E "^== |cells"
md5sum name_that_llm_v14_H22.ipynb out/v15/R8/run/clean.ipynb out/v15/R13/run/clean_ep2.ipynb out/v15/R8/clean/h22_s1h_clean.npz $D/r8_expect.json analysis_v15/R8_xenc_clean/r8_expect.json
/usr/bin/time -v out/v11/H4/smoke/venv/bin/python -I -W ignore $D/smoke_cpu.py && echo "### R13 CPU 점검 끝" || { echo "### R13 CPU 점검 실패"; exit 1; }
} 2>&1 | tee $D/logs/smoke_cpu.log
