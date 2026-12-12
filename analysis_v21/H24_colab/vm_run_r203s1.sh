#!/bin/bash
# v21-H24 카드 R2-03 seed 2(--seed 1) VM: ModernBERT-base 받기 → smoke 3 step → supcon.py(2 epoch, 시간 맞춤) → 임베딩. 하드 45분, deadline 시작 + 37분(첫 띄움 smoke OOM 뒤, 세션 1h 안).
cd /content/h24 || exit 1; mkdir -p out; L=out/run_r203s1.log; T0=$(date +%s)
echo "== R203S1 START $(date) $(nvidia-smi --query-gpu=name --format=csv,noheader)" >> $L
export TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
M=/content/m/ModernBERT-base
timeout 10m python -c "from huggingface_hub import snapshot_download; snapshot_download('answerdotai/ModernBERT-base', allow_patterns=['*.json','model.safetensors'], local_dir='$M')" >> out/dl_r203s1.log 2>&1 || { echo "== R203S1 FAIL: download $(date)" >> $L; exit 1; }
sha256sum $M/model.safetensors >> $L; md5sum rows.parquet train.csv supcon.py >> $L
timeout 8m python -u supcon.py --base $M --rows rows.parquet --train_csv train.csv --out out/r203_smoke --max_steps 3 >> out/smoke_r203s1.log 2>&1 || { echo "== R203S1 FAIL: smoke $(date)" >> $L; exit 1; }
grep -E "step 3/|eval" out/smoke_r203s1.log | tail -2 >> $L; rm -rf out/r203_smoke
DL=$((T0 + 37 * 60)); echo "train start $(date) deadline $(date -d @$DL)" >> $L
timeout $((T0 + 45 * 60 - $(date +%s))) python -u supcon.py --base $M --rows rows.parquet --train_csv train.csv --out out/r203 --epochs 2 --seed 1 --deadline $DL >> out/train_r203s1.log 2>&1
RC=$?; echo "train exit $RC $(date)" >> $L; grep -E "time-fit|eval|deadline" out/train_r203s1.log | tail -8 >> $L
[ $RC -eq 0 ] && [ -f out/r203/emb_train.npy ] || { echo "== R203S1 FAIL: rc $RC $(date)" >> $L; exit 1; }
( cd out/r203 && md5sum emb_train.npy emb_train_pre.npy emb_dev.npy curve.json meta.json ) >> $L
echo "== R203S1 DONE $(date) $(( ($(date +%s) - T0) / 60 )) min" >> $L
