#!/bin/bash
# v21-H24 카드 b VM 실행: deberta-v3-base 받기 → ftfold.py(카드 a 가중치에서 B0 5 fold 이어 학습) → 2,699행 OOF 12열. 하드 50분.
cd /content/h24 || exit 1; mkdir -p out/b; L=out/run_b.log; T0=$(date +%s)
echo "== H24b START $(date) $(nvidia-smi --query-gpu=name --format=csv,noheader)" >> $L
export TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
M=/content/m/deberta-v3-base
timeout 10m python -c "from huggingface_hub import snapshot_download; snapshot_download('microsoft/deberta-v3-base', allow_patterns=['config.json','spm.model','tokenizer_config.json','pytorch_model.bin'], local_dir='$M')" >> out/dl_b.log 2>&1 || { echo "== H24b FAIL: download $(date)" >> $L; exit 1; }
sha256sum $M/pytorch_model.bin >> $L; md5sum a_final_bf16.safetensors train.csv ftfold.py enctrain_t4.py >> $L
timeout $((T0 + 50 * 60 - $(date +%s))) python -u ftfold.py --base $M --init a_final_bf16.safetensors --train_csv train.csv --out out/b --epochs 2 --lr 1e-5 >> out/train_b.log 2>&1
RC=$?; echo "ftfold exit $RC $(date)" >> $L
grep -E "fold [0-9]:|official within|rows with" out/train_b.log >> $L
[ $RC -eq 0 ] && [ -f out/b/train_logits.npz ] || { echo "== H24b FAIL: rc $RC $(date)" >> $L; exit 1; }
( cd out/b && md5sum train_logits.npz curve_ft.json meta.json ) >> $L
echo "== H24b DONE $(date) $(( ($(date +%s) - T0) / 60 )) min" >> $L
