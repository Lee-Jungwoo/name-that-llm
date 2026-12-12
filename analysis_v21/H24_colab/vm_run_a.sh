#!/bin/bash
# v21-H24 카드 1(a) VM 실행: deberta-v3-base 받기 → enctrain_t4.py(fp16, adamw) → train 2,699행 12열 로짓. 스스로 멈춤: 시작 + 50분(timeout), 학습 deadline 시작 + 43분.
# 끝 표시: /content/h24/out/run.log '== H24a DONE' / '== H24a FAIL'
cd /content/h24 || exit 1; mkdir -p out/enc; L=out/run.log; T0=$(date +%s)
echo "== H24a START $(date) $(nvidia-smi --query-gpu=name --format=csv,noheader)" >> $L
export TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
M=/content/m/deberta-v3-base
timeout 10m python -c "from huggingface_hub import snapshot_download; snapshot_download('microsoft/deberta-v3-base', allow_patterns=['config.json','spm.model','tokenizer_config.json','pytorch_model.bin'], local_dir='$M')" >> out/dl.log 2>&1 || { echo "== H24a FAIL: download $(date)" >> $L; exit 1; }
sha256sum $M/pytorch_model.bin $M/spm.model >> $L
md5sum rows.parquet train.csv enctrain_t4.py >> $L
DL=$((T0 + 43 * 60)); echo "train start $(date) deadline $(date -d @$DL)" >> $L
timeout $((T0 + 50 * 60 - $(date +%s))) python -u enctrain_t4.py --base $M --rows rows.parquet --train_csv train.csv --out out/enc \
  --tok_budget 4096 --accum 1 --maxlen 512 --lr 2e-5 --epochs 1 --ckpt_every 0 --amp fp16 --optim adamw --seed 0 --deadline $DL >> out/train.log 2>&1
RC=$?; echo "train exit $RC $(date)" >> $L
grep -E "time-fit|eval|deadline|official within" out/train.log | tail -8 >> $L
[ $RC -eq 0 ] && [ -f out/enc/train_logits.npz ] || { echo "== H24a FAIL: rc $RC $(date)" >> $L; exit 1; }
( cd out/enc && md5sum train_logits.npz dev_logits.npz curve.json meta.json ) >> $L
echo "== H24a DONE $(date) $(( ($(date +%s) - T0) / 60 )) min" >> $L
