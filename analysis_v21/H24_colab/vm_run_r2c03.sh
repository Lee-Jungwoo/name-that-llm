#!/bin/bash
# v21-H24 카드 R2C-03 VM: ATLAS 8B Claude source를 H46 공식 Claude 5종 글로 이어 학습 → Claude 1,121행 다시 점수. 하드 50분(T0 = 이 스크립트 시작).
cd /content/h24 || exit 1; mkdir -p out/r2c03; L=out/run_r2c03.log; T0=$(date +%s)
echo "== R2C03 START $(date) $(nvidia-smi --query-gpu=name --format=csv,noheader)" >> $L
export TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
M=/content/m/Qwen3-8B-Base
timeout 14m python -c "from huggingface_hub import snapshot_download; snapshot_download('Qwen/Qwen3-8B-Base', allow_patterns=['*.json','*.safetensors','merges.txt','vocab.json'], local_dir='$M', max_workers=8)" >> out/dl.log 2>&1 || { echo "== R2C03 FAIL: download $(date)" >> $L; exit 1; }
echo "download $(( $(date +%s) - T0 )) s" >> $L; md5sum atl8_stage1.safetensors train.csv h46_claude.parquet atlas_train_c.py atlas_member2_q.py rows_claude_a.npy >> $L
timeout $(( T0 + 50 * 60 - $(date +%s) )) python -u atlas_train_c.py --base $M --state atl8_stage1.safetensors --train_csv train.csv --h46 h46_claude.parquet \
  --rows rows_claude_a.npy --ref atl_ref16_t4.npz --ref_rows rows_ref.npy --out out/r2c03 --deadline $(( T0 + 48 * 60 )) >> out/r2c03_main.log 2>&1
RC=$?; echo "exit $RC $(date)" >> $L; grep -E "GATE|H46|dev acc|train until|train done|R2C03_DONE|Error|step [0-9]*00 " out/r2c03_main.log | cut -c1-400 >> $L
echo "== R2C03 END $(date) $(( ($(date +%s) - T0) / 60 )) min" >> $L
