#!/usr/bin/env bash
# v21-H53 PC 실행(비교용, S1이 ssh nohup으로 띄움):
#   cd /home/linux/jw/name-that-llm && nohup bash analysis_v21/H53_renyi/pc/run_pc53.sh > /dev/null 2>&1 &
# 순서: df < 75 % → 다른 venv-ntl python이 없고 GPU 사용 < 1.5 GB일 때까지 기다림(최대 2h, 5분마다 로그)
#       → Qwen3-8B-Base 없으면 받기 → smoke 16행 → train 2,699행 Rényi 토큰 흔적(체크포인트 이어 하기).
# 상한: 받기 뺀 GPU 시간 1.5h(smoke 5분 + 본판 timeout 80분). 다시 띄우면 .part.npz에서 이어 함.
# 끝 표시: out/v21/H53/run.log 마지막 줄 "== H53 EXIT <code>" (0 = 성공).
# 결과: out/v21/H53/renyi_qwen3_8b_train.npz(약 15–25 MB) → 서버 같은 경로로 가져와 `p0.py qfeats` · `arm Q` · `arm Qsh` · `arm Q 2`.
set -u
cd /home/linux/jw/name-that-llm; OUT=out/v21/H53; mkdir -p $OUT; LOG=$OUT/run.log
PY=/home/linux/jw/venv-ntl/bin/python; SMI=/usr/lib/wsl/lib/nvidia-smi; M=/home/linux/jw/models/Qwen3-8B-Base
disk() { df --output=pcent / | tail -1 | tr -dc 0-9; }
U=$(disk); echo "start $(date) df ${U}%" >> $LOG
[ "$U" -lt 75 ] || { echo "== H53 EXIT 2 disk ${U}%" >> $LOG; exit 1; }
# GPU 기다림: 대괄호 패턴이라 pgrep 자신의 명령줄에 안 걸림
W0=$(date +%s)
while :; do
  BUSY=$(pgrep -f "[v]env-ntl/bin/python" | wc -l); MEM=$($SMI --query-gpu=memory.used --format=csv,noheader,nounits | head -1 | tr -dc 0-9)
  [ "$BUSY" -eq 0 ] && [ "${MEM:-99999}" -lt 1536 ] && break
  [ $(( $(date +%s) - W0 )) -gt 7200 ] && { echo "== H53 EXIT 5 gpu busy 2h (procs $BUSY, ${MEM}MiB)" >> $LOG; exit 1; }
  [ $(( ($(date +%s) - W0) % 300 )) -lt 30 ] && echo "wait gpu: procs $BUSY ${MEM}MiB $(date +%T)" >> $LOG
  sleep 30
done
echo "gpu free $(date +%T) (${MEM}MiB)" >> $LOG
if [ ! -f $M/config.json ] || [ $(ls $M/*.safetensors 2>/dev/null | wc -l) -lt 5 ]; then
  echo "download Qwen/Qwen3-8B-Base $(date +%T)" >> $LOG
  /home/linux/jw/venv-ntl/bin/hf download Qwen/Qwen3-8B-Base --local-dir $M --exclude "*.bin" >> $OUT/dl.log 2>&1 || { echo "== H53 EXIT 3 download" >> $LOG; exit 1; }
  U=$(disk); echo "df after dl ${U}%" >> $LOG
  [ "$U" -lt 80 ] || { echo "== H53 EXIT 2 disk ${U}% after dl" >> $LOG; exit 1; }
fi
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
S=analysis_v21/H53_renyi/pc/lik_renyi.py
timeout 5m $PY -u $S --model $M --csv data/name-that-llm/train.csv --out $OUT/smoke.npz --max_tok 512 --bs 4 --limit 16 >> $LOG 2>&1 \
  || { echo "== H53 EXIT 4 smoke" >> $LOG; exit 1; }
rm -f $OUT/smoke.npz
timeout 80m $PY -u $S --model $M --csv data/name-that-llm/train.csv --out $OUT/renyi_qwen3_8b_train.npz --max_tok 512 --bs 4 >> $LOG 2>&1
RC=$?; echo "df end $(disk)%" >> $LOG
echo "== H53 EXIT $RC $(date)" >> $LOG
