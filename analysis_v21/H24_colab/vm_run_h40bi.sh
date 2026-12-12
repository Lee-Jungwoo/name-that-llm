#!/bin/bash
# v21-H24 카드 H40bi(S1 06:5x): H40 R2B-05 BiScope 특징을 Colab T4로 — lik_bi_t4.py(H40 lik_bi.py + fp16) Qwen3-8B-Base NF4, train 2,699행 22열.
# 하드 50분(시작부터). 200행마다 .part.npz 저장 → 못 끝나면 다음 세션에서 같은 파일로 이어 함(--out 같게, part 올림).
cd /content/h24 || exit 1; mkdir -p out/h40bi; L=out/run_h40bi.log; T0=$(date +%s)
echo "== H40BI START $(date) $(nvidia-smi --query-gpu=name --format=csv,noheader)" >> $L
export TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
python -c "import bitsandbytes" 2>/dev/null || pip install -q bitsandbytes >> out/pip.log 2>&1
M=/content/m/Qwen3-8B-Base
timeout 12m python -c "from huggingface_hub import snapshot_download; snapshot_download('Qwen/Qwen3-8B-Base', allow_patterns=['*.json','*.safetensors','merges.txt','vocab.json'], local_dir='$M')" >> out/dl_h40bi.log 2>&1 || { echo "== H40BI FAIL: download $(date)" >> $L; exit 1; }
sha256sum $M/*.safetensors >> $L; md5sum train.csv lik_bi_t4.py >> $L
if [ ! -f out/h40bi/bi_qwen3_8b_train.npz.part.npz ]; then
  timeout 6m python -u lik_bi_t4.py --model $M --csv train.csv --out out/h40bi/smoke.npz --max_tok 512 --bs 8 --limit 16 --dtype fp16 >> out/smoke_h40bi.log 2>&1 || { echo "== H40BI FAIL: smoke $(date)" >> $L; exit 1; }
  python -c "import numpy as np; F=np.load('out/h40bi/smoke.npz')['F']; print('smoke finite', np.isfinite(F).all(), F.shape, F[:2,:3])" >> $L; rm -f out/h40bi/smoke.npz
fi
echo "main start $(date)" >> $L
timeout $((T0 + 50 * 60 - $(date +%s))) python -u lik_bi_t4.py --model $M --csv train.csv --out out/h40bi/bi_qwen3_8b_train.npz --max_tok 512 --bs 8 --dtype fp16 >> out/main_h40bi.log 2>&1
RC=$?; echo "main exit $RC $(date)" >> $L; tail -2 out/main_h40bi.log >> $L
if [ -f out/h40bi/bi_qwen3_8b_train.npz ]; then md5sum out/h40bi/bi_qwen3_8b_train.npz >> $L; echo "== H40BI DONE $(date) $(( ($(date +%s) - T0) / 60 )) min" >> $L
else echo "== H40BI PART (rc $RC; part 받아 다음 세션에서 이어 함) $(date)" >> $L; fi
