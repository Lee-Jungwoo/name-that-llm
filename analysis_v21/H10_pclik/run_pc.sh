#!/usr/bin/env bash
# v21-H10 PC 실행(S1 ssh nohup). 베이스 받기(df 80 % 아래 확인) → train 우도 특징.
cd /home/linux/jw/name-that-llm; OUT=out/v21/H10; mkdir -p $OUT
U=$(df --output=pcent / | tail -1 | tr -dc 0-9); echo "df ${U}%" >> $OUT/run.log
[ "$U" -lt 70 ] || { echo "== H10 FAIL disk ${U}%" >> $OUT/run.log; exit 1; }
M=/home/linux/jw/models/Qwen3-8B-Base
if [ ! -f $M/config.json ] || [ $(ls $M/*.safetensors 2>/dev/null | wc -l) -lt 5 ]; then
  /home/linux/jw/venv-ntl/bin/hf download Qwen/Qwen3-8B-Base --local-dir $M --exclude "*.bin" >> $OUT/dl.log 2>&1 || { echo "== H10 FAIL download" >> $OUT/run.log; exit 1; }
fi
echo "df after dl $(df --output=pcent / | tail -1)" >> $OUT/run.log
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
timeout 90m /home/linux/jw/venv-ntl/bin/python -u analysis_v21/H10_pclik/lik.py --model $M --csv data/name-that-llm/train.csv --out $OUT/lik_qwen3_8b_train.npz --max_tok 512 --bs 8 >> $OUT/run.log 2>&1
echo "== H10 EXIT $? $(date)" >> $OUT/run.log
