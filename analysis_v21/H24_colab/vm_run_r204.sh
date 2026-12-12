#!/bin/bash
# v21-H24 카드 R2-04 VM: Qwen3-4B-Base 받기 → smoke 2 step → spo.py(쌍 최대 1,500, 시간 맞춤) → train 335행 특징. 하드 50분, deadline 시작 + 38분.
cd /content/h24 || exit 1; mkdir -p out; L=out/run_r204.log; T0=$(date +%s)
echo "== R204 START $(date) $(nvidia-smi --query-gpu=name --format=csv,noheader)" >> $L
export TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
M=/content/m/Qwen3-4B-Base
timeout 12m python -c "from huggingface_hub import snapshot_download; snapshot_download('Qwen/Qwen3-4B-Base', allow_patterns=['*.json','*.safetensors','merges.txt','vocab.json'], local_dir='$M')" >> out/dl_r204.log 2>&1 || { echo "== R204 FAIL: download $(date)" >> $L; exit 1; }
sha256sum $M/*.safetensors >> $L; md5sum pairs.parquet train.csv rows_mask.npy spo.py >> $L
timeout 10m python -u spo.py --base $M --pairs pairs.parquet --train_csv train.csv --out out/r204_smoke --max_steps 2 --score_n 8 --dev_n 4 >> out/smoke_r204.log 2>&1 || { echo "== R204 FAIL: smoke $(date)" >> $L; exit 1; }
grep -E "step 2/|eval|score first" out/smoke_r204.log | tail -3 >> $L; rm -rf out/r204_smoke
DL=$((T0 + 38 * 60)); echo "train start $(date) deadline $(date -d @$DL)" >> $L
timeout $((T0 + 50 * 60 - $(date +%s))) python -u spo.py --base $M --pairs pairs.parquet --train_csv train.csv --out out/r204 --rows_mask rows_mask.npy --deadline $DL >> out/train_r204.log 2>&1
RC=$?; echo "spo exit $RC $(date)" >> $L; grep -E "time-fit|eval|deadline|scored" out/train_r204.log | tail -8 >> $L
[ $RC -eq 0 ] && [ -f out/r204/train_feats.npz ] || { echo "== R204 FAIL: rc $RC $(date)" >> $L; exit 1; }
( cd out/r204 && md5sum train_feats.npz curve.json meta.json ) >> $L
echo "== R204 DONE $(date) $(( ($(date +%s) - T0) / 60 )) min" >> $L
