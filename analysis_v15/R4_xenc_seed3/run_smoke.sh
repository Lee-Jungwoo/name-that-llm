#!/usr/bin/env bash
# v15-R4 CPU smoke (design.md 4.1). 저장소 루트에서 실행합니다. 1코어, 작은 무작위 DeBERTa. 로그: analysis_v15/R4_xenc_seed3/logs/smoke_cpu.log
set -euo pipefail
cd "$(dirname "$0")/../.."
D=analysis_v15/R4_xenc_seed3
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1
mkdir -p $D/logs out/v15/R4/run
{
echo "### $(date '+%F %T') R4 CPU smoke 시작 ($(git rev-parse --short HEAD))"
.venv/bin/python $D/colab/make_deb_run.py all
md5sum name_that_llm_v14_H22.ipynb out/v14/H22/run/s142.ipynb out/v15/R4/run/s242.ipynb out/v14/H22/s2/needed_pairs.parquet \
  out/v14/H22/inputs/glm53_low_texts_pool.parquet data/aug_pairs/matched_v14/pair_gemini37_38_matched_clean.parquet \
  data/aug_pairs/matched_v14/pair_glm53_flash_matched_clean.parquet data/aug_pairs/matched_v14/pair_fable_glm53_matched_clean.parquet \
  data/aug_pairs/matched_v14/pair_fable_glm53flash_matched_clean.parquet data/aug_pairs/matched_v14/triples_fable_glm53_flash_v14.parquet
/usr/bin/time -v out/v11/H4/smoke/venv/bin/python -I -W ignore $D/smoke_cpu.py
} 2>&1 | tee $D/logs/smoke_cpu.log
