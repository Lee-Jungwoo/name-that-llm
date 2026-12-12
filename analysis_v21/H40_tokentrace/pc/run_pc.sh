#!/usr/bin/env bash
# v21-H40 R2B-05 PC 실행(S1이 ssh nohup으로 띄움; PC는 R2-03이 08:4x까지 씀 → 그 뒤).
#   nohup bash analysis_v21/H40_tokentrace/pc/run_pc.sh > /dev/null 2>&1 &
# df 70 % 아래 확인 → Qwen3-8B-Base 없으면 받기(약 16GB) → train 2,699행 fwd + BiScope 역방향 CE 22열.
# 끝 표시: out/v21/H40/run.log 마지막 줄 "== H40 EXIT <code>". 결과: out/v21/H40/bi_qwen3_8b_train.npz(약 0.3 MB) → 서버로 가져와 judge_bi.py.
set -u
cd /home/linux/jw/name-that-llm; OUT=out/v21/H40; mkdir -p $OUT
U=$(df --output=pcent / | tail -1 | tr -dc 0-9); echo "df ${U}% $(date)" >> $OUT/run.log
[ "$U" -lt 70 ] || { echo "== H40 EXIT 2 disk ${U}%" >> $OUT/run.log; exit 1; }
M=/home/linux/jw/models/Qwen3-8B-Base
if [ ! -f $M/config.json ] || [ $(ls $M/*.safetensors 2>/dev/null | wc -l) -lt 5 ]; then
  /home/linux/jw/venv-ntl/bin/hf download Qwen/Qwen3-8B-Base --local-dir $M --exclude "*.bin" >> $OUT/dl.log 2>&1 || { echo "== H40 EXIT 3 download" >> $OUT/run.log; exit 1; }
fi
U=$(df --output=pcent / | tail -1 | tr -dc 0-9); echo "df after dl ${U}%" >> $OUT/run.log
[ "$U" -lt 80 ] || { echo "== H40 EXIT 2 disk ${U}% after dl" >> $OUT/run.log; exit 1; }
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
# smoke 16행(1분 안) → 본판
timeout 5m /home/linux/jw/venv-ntl/bin/python -u analysis_v21/H40_tokentrace/pc/lik_bi.py --model $M --csv data/name-that-llm/train.csv --out $OUT/smoke.npz --max_tok 512 --bs 8 --limit 16 >> $OUT/run.log 2>&1 \
  || { echo "== H40 EXIT 4 smoke" >> $OUT/run.log; exit 1; }
rm -f $OUT/smoke.npz
timeout 40m /home/linux/jw/venv-ntl/bin/python -u analysis_v21/H40_tokentrace/pc/lik_bi.py --model $M --csv data/name-that-llm/train.csv --out $OUT/bi_qwen3_8b_train.npz --max_tok 512 --bs 8 >> $OUT/run.log 2>&1
echo "== H40 EXIT $? $(date)" >> $OUT/run.log
