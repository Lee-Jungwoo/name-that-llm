#!/usr/bin/env bash
# v21-H24 R2-03 PC판(S1 06:1x): supcon.py 그대로(Colab판과 같은 코드 · 같은 문턱), 예산만 계획한 2 epoch 전부(Colab T4는 시간 맞춤으로 785 / 2,877 step).
# S1 띄우기:
#   ssh linux@6p-wsl 'cd /home/linux/jw/name-that-llm && git pull -q --ff-only --rebase=false && nohup bash analysis_v21/H24_colab/run_pc_r203.sh > /dev/null 2>&1 &'
# 끝 표시: out/v21/H24/r203pc/run.log 의 '== R203PC DONE' 또는 '== R203PC FAIL: <까닭>'. 산출 out/v21/H24/r203pc/enc/{emb_train.npy,emb_train_pre.npy,emb_dev.npy,y_dev.npy,curve.json,meta.json}
# 판정은 서버: rsync -a linux@6p-wsl:/home/linux/jw/name-that-llm/out/v21/H24/r203pc/enc/ out/v21/H24/r203pc/enc/
#   → .venv/bin/python analysis_v21/H24_colab/knn_head.py out/v21/H24/r203pc/enc
#   → OMP_NUM_THREADS=2 nice -n 10 .venv/bin/python analysis_v21/H24_colab/measure_h24.py out/v21/H24/r203pc/enc r203pc > analysis_v21/H24_colab/logs/measure_r203pc.log
# 상한: GPU가 빈 뒤 2.5h(timeout). 학습 deadline = 학습 시작 + 2h. 디스크 + 0.6GB(ModernBERT-base) + 임베딩 < 20MB.
set -u
cd /home/linux/jw/name-that-llm || exit 1
OUT=out/v21/H24/r203pc; mkdir -p $OUT/enc; L=$OUT/run.log
PY=/home/linux/jw/venv-ntl/bin/python; SMI=/usr/lib/wsl/lib/nvidia-smi; [ -x $SMI ] || SMI=nvidia-smi
M=/home/linux/jw/models/ModernBERT-base; M_SHA=340ac08b74eef0d7bdec2d7981a6a3d4249bf0e6aab60634b72ad02c2b8023a9
ROWS=out/v20/H18/ds/rows_h18_adisak.parquet; ROWS_SHA=6cb36dfd25709672a933571f654080945ae34d216093ff562d0f2908ced93352
TR=data/name-that-llm/train.csv; TR_SHA=40a22ce8d88c5f46feb4637a099db815bef5f713ffe53e89dbe1b7b21de77707
CODE=analysis_v21/H24_colab/supcon.py
fail() { echo "== R203PC FAIL: $* ($(date))" >> $L; exit 1; }
echo "== R203PC START $(date) pid $$ git $(git rev-parse --short HEAD)" >> $L
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
# GPU 빌 때까지(최대 6h): 메모리 < 1500 MiB ∧ 다른 venv-ntl python 없음(이 스크립트는 bash라 안 걸림), 2분 잇달아
W0=$(date +%s); FREE=0
while :; do
  USED=$($SMI --query-gpu=memory.used --format=csv,noheader,nounits | head -1 | tr -dc 0-9)
  OTHER=$(pgrep -u "$(id -u)" -f "venv-ntl/bin/python" | grep -vx "$$" | wc -l)
  if [ "${USED:-99999}" -lt 1500 ] && [ "$OTHER" -eq 0 ]; then FREE=$((FREE + 1)); else FREE=0; fi
  [ $FREE -ge 2 ] && break
  [ $(( $(date +%s) - W0 )) -gt $((6 * 3600)) ] && fail "GPU 6h 동안 안 빔 (${USED} MiB)"
  [ $(( ($(date +%s) - W0) % 300 )) -lt 60 ] && echo "wait GPU ${USED} MiB, other py ${OTHER} $(date +%H:%M)" >> $L
  sleep 60
done
echo "gpu free ${USED} MiB $(date)" >> $L
T0=$(date +%s); HARD=$((T0 + 150 * 60))
U=$(df --output=pcent / | tail -1 | tr -dc 0-9); echo "df ${U}%" >> $L; [ "$U" -lt 75 ] || fail "disk ${U}%"
[ "$(sha256sum $ROWS | cut -d' ' -f1)" = "$ROWS_SHA" ] || fail "rows sha256"
[ "$(sha256sum $TR | cut -d' ' -f1)" = "$TR_SHA" ] || fail "train.csv sha256"
if [ "$(sha256sum $M/model.safetensors 2>/dev/null | cut -d' ' -f1)" != "$M_SHA" ]; then
  echo "download answerdotai/ModernBERT-base $(date)" >> $L
  HF_HUB_OFFLINE=0 timeout 15m /home/linux/jw/venv-ntl/bin/hf download answerdotai/ModernBERT-base config.json tokenizer.json tokenizer_config.json special_tokens_map.json model.safetensors \
    --local-dir $M >> $OUT/dl.log 2>&1 || fail "download"
  [ "$(sha256sum $M/model.safetensors | cut -d' ' -f1)" = "$M_SHA" ] || fail "modernbert sha256"
fi
U=$(df --output=pcent / | tail -1 | tr -dc 0-9); echo "df after dl ${U}%" >> $L; [ "$U" -lt 75 ] || fail "disk after download ${U}%"
C="--base $M --rows $ROWS --train_csv $TR"
rm -rf $OUT/smoke
timeout 10m $PY -u $CODE $C --out $OUT/smoke --max_steps 3 >> $OUT/smoke.log 2>&1 || fail "smoke (smoke.log)"
grep -E "step 3/|eval" $OUT/smoke.log | tail -2 >> $L; rm -rf $OUT/smoke
TS=$(date +%s); DL=$((TS + 2 * 3600)); [ $DL -gt $((HARD - 900)) ] && DL=$((HARD - 900))
echo "train start $(date) deadline $(date -d @$DL)" >> $L
timeout $((HARD - $(date +%s) - 60)) $PY -u $CODE $C --out $OUT/enc --epochs 2 --deadline $DL >> $OUT/train.log 2>&1
RC=$?; echo "train exit $RC $(date)" >> $L
grep -E "time-fit|eval|deadline" $OUT/train.log | tail -8 >> $L
[ $RC -eq 0 ] && [ -f $OUT/enc/emb_train.npy ] || fail "rc $RC (train.log)"
( cd $OUT/enc && md5sum emb_train.npy emb_train_pre.npy emb_dev.npy curve.json meta.json ) >> $L
echo "== R203PC DONE $(date) $(( ($(date +%s) - T0) / 60 )) min" >> $L
