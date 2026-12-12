#!/usr/bin/env bash
# v21-H22 PC 실행 (S1이 ssh로 띄움):
#   ssh linux@6p-wsl 'cd /home/linux/jw/name-that-llm && git pull -q --ff-only --rebase=false && nohup bash analysis_v21/H22_adkgpu/run_pc.sh > /dev/null 2>&1 &'
# 순서: GPU 빌 때까지 기다림(최대 6h) → df < 75 % → 입력 sha256 → deberta-v3-large 있는지(없으면 받기 ≤ 1GB, 15분) → GPU 비었는지 → smoke(가장 긴 묶음 3 step, 메모리)
#       → 학습(adisak GPT · Claude · GLM 무리 안 12열, 1 epoch, 시간 맞춤, ckpt 400 step, 다시 띄우면 재개) → train 2,699행 12열 로짓.
# 상한: 스크립트 시작부터 3h(timeout). 학습 deadline = 학습 시작 + 2h(그리고 시작 + 3h − 25분 안). 시간 맞춤이 그 안에 끝나도록 step을 줄임.
# 끝 표시: out/v21/H22/run.log의 '== H22 DONE' 또는 '== H22 FAIL: <까닭>'. 산출물 out/v21/H22/enc/{train_logits.npz,dev_logits.npz,curve.json,meta.json,final_bf16.safetensors}.
# 판정은 서버: rsync -a linux@6p-wsl:/home/linux/jw/name-that-llm/out/v21/H22/enc/{train_logits.npz,dev_logits.npz,curve.json,meta.json} out/v21/H22/enc/
#   → OMP_NUM_THREADS=2 nice -n 10 .venv/bin/python analysis_v21/H22_adkgpu/measure_h22.py out/v21/H22/enc --with_adk > analysis_v21/H22_adkgpu/logs/measure.log
set -u
cd /home/linux/jw/name-that-llm || exit 1
OUT=out/v21/H22; mkdir -p $OUT/enc; L=$OUT/run.log
PY=/home/linux/jw/venv-ntl/bin/python
M=/home/linux/jw/models/deberta-v3-large; M_SHA=dd5b5d93e2db101aaf281df0ea1216c07ad73620ff59c5b42dccac4bf2eef5b5
ROWS=out/v20/H18/ds/rows_h18_adisak.parquet; ROWS_SHA=6cb36dfd25709672a933571f654080945ae34d216093ff562d0f2908ced93352
TR=data/name-that-llm/train.csv; TR_SHA=40a22ce8d88c5f46feb4637a099db815bef5f713ffe53e89dbe1b7b21de77707
CODE=analysis_v21/H22_adkgpu/enctrain.py
fail() { echo "== H22 FAIL: $* ($(date))" >> $L; exit 1; }
echo "== H22 START $(date) pid $$ git $(git rev-parse --short HEAD)" >> $L
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4
SMI=/usr/lib/wsl/lib/nvidia-smi; [ -x $SMI ] || SMI=nvidia-smi
# 다른 카드가 GPU를 쓰면 비기를 기다림(최대 6h, 5분마다 한 줄). 3h 상한은 GPU가 빈 뒤부터 잼.
W0=$(date +%s); FREE=0
while :; do
  USED=$($SMI --query-gpu=memory.used --format=csv,noheader,nounits | head -1 | tr -dc 0-9)
  # 다른 venv-ntl python(받기 hf 빼고)이 돌면 양보 — 14B 같은 큰 모델은 GPU 잡기 전 적재가 길어 메모리만으로는 경합을 못 봄
  OTHER=$(pgrep -u "$(id -u)" -af "venv-ntl/bin/python" | grep -v -e "bin/hf" -e "pgrep" | wc -l)
  if [ "${USED:-99999}" -lt 1500 ] && [ "$OTHER" -eq 0 ]; then FREE=$((FREE + 1)); else FREE=0; fi
  [ $FREE -ge 2 ] && break                                   # 2분 잇달아 비어야(다른 카드의 다음 단계와 겹치지 않게)
  [ $(( $(date +%s) - W0 )) -gt $((6 * 3600)) ] && fail "GPU 6h 동안 안 빔 (${USED} MiB)"
  [ $(( ($(date +%s) - W0) % 300 )) -lt 60 ] && echo "wait GPU ${USED} MiB, other py ${OTHER} $(date +%H:%M)" >> $L
  sleep 60
done
echo "gpu free ${USED} MiB $(date) (기다림 $(( ($(date +%s) - W0) / 60 )) 분)" >> $L
T0=$(date +%s); HARD=$((T0 + 3 * 3600))

U=$(df --output=pcent / | tail -1 | tr -dc 0-9); echo "df ${U}%" >> $L
[ "$U" -lt 75 ] || fail "disk ${U}%"
[ "$(sha256sum $ROWS 2>/dev/null | cut -d' ' -f1)" = "$ROWS_SHA" ] || fail "rows sha256 (rsync $ROWS)"
[ "$(sha256sum $TR 2>/dev/null | cut -d' ' -f1)" = "$TR_SHA" ] || fail "train.csv sha256"

if [ "$(sha256sum $M/pytorch_model.bin 2>/dev/null | cut -d' ' -f1)" != "$M_SHA" ] || [ ! -f $M/spm.model ]; then
  echo "download microsoft/deberta-v3-large $(date)" >> $L
  HF_HUB_OFFLINE=0 timeout 15m /home/linux/jw/venv-ntl/bin/hf download microsoft/deberta-v3-large config.json spm.model tokenizer_config.json pytorch_model.bin \
    --local-dir $M >> $OUT/dl.log 2>&1 || fail "download"
  [ "$(sha256sum $M/pytorch_model.bin | cut -d' ' -f1)" = "$M_SHA" ] || fail "deberta sha256"
fi
U=$(df --output=pcent / | tail -1 | tr -dc 0-9); echo "df after dl ${U}%" >> $L
[ "$U" -lt 75 ] || fail "disk after download ${U}%"

USED=$($SMI --query-gpu=memory.used --format=csv,noheader,nounits | head -1 | tr -dc 0-9); echo "gpu used ${USED} MiB" >> $L
[ "${USED:-99999}" -lt 1500 ] || fail "GPU busy ${USED} MiB"

C="--base $M --rows $ROWS --train_csv $TR --tok_budget 2048 --accum 2 --maxlen 512"
GC=""
if [ ! -f $OUT/enc/ckpt.pt ] && [ ! -f $OUT/enc/final_bf16.safetensors ]; then
  rm -rf $OUT/smoke
  if ! timeout 10m $PY -u $CODE $C --out $OUT/smoke --max_steps 3 --smoke_longest --dev_n 32 --official_n 64 >> $OUT/smoke.log 2>&1; then
    echo "smoke OOM/err → grad_ckpt 다시" >> $L; rm -rf $OUT/smoke; GC="--grad_ckpt"
    timeout 10m $PY -u $CODE $C $GC --out $OUT/smoke --max_steps 3 --smoke_longest --dev_n 32 --official_n 64 >> $OUT/smoke.log 2>&1 || fail "smoke (smoke.log)"
  fi
  grep -E "step 3/3|tok len" $OUT/smoke.log | tail -2 >> $L
  rm -rf $OUT/smoke
fi

TS=$(date +%s); DL=$((TS + 2 * 3600)); [ $DL -gt $((HARD - 1500)) ] && DL=$((HARD - 1500))
echo "train start $(date) deadline $(date -d @$DL)" >> $L
if [ ! -f $OUT/enc/final_bf16.safetensors ]; then
  timeout $((HARD - $(date +%s) - 120)) $PY -u $CODE $C $GC --out $OUT/enc --lr 1.5e-5 --epochs 1 --ckpt_every 400 --deadline $DL >> $OUT/train.log 2>&1
  RC=$?
else
  timeout $((HARD - $(date +%s) - 60)) $PY -u $CODE $C --out $OUT/enc --score_only >> $OUT/train.log 2>&1
  RC=$?
fi
echo "train/score exit $RC $(date)" >> $L
grep -E "time-fit|eval|deadline|official within" $OUT/train.log | tail -8 >> $L
[ $RC -eq 0 ] && [ -f $OUT/enc/train_logits.npz ] || fail "rc $RC (train.log; 다시 띄우면 ckpt에서 재개, final 있으면 읽기만)"
rm -f $OUT/enc/ckpt.pt $OUT/enc/ckpt.pt.tmp
U=$(df --output=pcent / | tail -1 | tr -dc 0-9); echo "df end ${U}%" >> $L
( cd $OUT/enc && md5sum train_logits.npz dev_logits.npz curve.json meta.json ) >> $L
echo "== H22 DONE $(date) $(( ($(date +%s) - T0) / 60 )) min" >> $L
