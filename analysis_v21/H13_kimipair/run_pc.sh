#!/usr/bin/env bash
# v21-H13 PC 실행 (S1이 ssh로 띄움):
#   ssh linux@6p-wsl 'cd /home/linux/jw/name-that-llm && git pull -q --ff-only --rebase=false && nohup bash analysis_v21/H13_kimipair/run_pc.sh > /dev/null 2>&1 &'
# 순서: df < 70 % → 입력 sha256 → Qwen3-4B-Base 받기(없을 때만, 약 8GB) → GPU 비었는지 → 5분 smoke(같은 배치) → 학습(sanpier 어댑터에서 이어,
#       ckpt 100 step마다, 다시 띄우면 ckpt에서 재개) → train 2,699행 2태그 읽기. 상한: 이 스크립트 시작부터 3h(학습은 3h − 25분에 스스로 멈춤).
# 끝 표시: run.log의 '== H13 DONE' 또는 '== H13 FAIL: <까닭>'. 산출물 out/v21/H13/sib/{adapter.safetensors,meta.json,curve.json,train_feats.npz}.
# 판정은 서버: wsl_sync.sh pull out/v21/H13/sib/ → .venv/bin/python analysis_v21/H13_kimipair/judge_h13.py out/v21/H13/sib/train_feats.npz out/v21/H13/judge
set -u
cd /home/linux/jw/name-that-llm || exit 1
OUT=out/v21/H13; mkdir -p $OUT/sib; L=$OUT/run.log
PY=/home/linux/jw/venv-ntl/bin/python
M=/home/linux/jw/models/Qwen3-4B-Base
ROWS=$OUT/ds/rows_pair.parquet; ROWS_SHA=c9b3a17699f39ff44aa979f2306e017d742643e89740c0361190d7fcb84002eb
SAN=out/v21/H12/sanpier/ntl_classlm_adapter.safetensors; SAN_SHA=5920b178ca9f226a71c684f1d700ac083ee3c161b6f911fa9ff14fa7c9f6e171
CODE=analysis_v21/H12_gptclm
T0=$(date +%s); HARD=$((T0 + 3 * 3600))
fail() { echo "== H13 FAIL: $* ($(date))" >> $L; exit 1; }
echo "== H13 START $(date) pid $$ git $(git rev-parse --short HEAD)" >> $L
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1

U=$(df --output=pcent / | tail -1 | tr -dc 0-9); echo "df ${U}%" >> $L
[ "$U" -lt 70 ] || fail "disk ${U}%"
[ "$(sha256sum $ROWS 2>/dev/null | cut -d' ' -f1)" = "$ROWS_SHA" ] || fail "rows sha256 (wsl_sync push $ROWS)"
[ "$(sha256sum $SAN 2>/dev/null | cut -d' ' -f1)" = "$SAN_SHA" ] || fail "sanpier adapter sha256 (wsl_sync push $SAN)"
[ -f data/name-that-llm/train.csv ] || fail "train.csv 없음"

if [ ! -f $M/config.json ] || [ $(ls $M/*.safetensors 2>/dev/null | wc -l) -lt 3 ]; then
  echo "download Qwen/Qwen3-4B-Base $(date)" >> $L
  HF_HUB_OFFLINE=0 timeout 40m /home/linux/jw/venv-ntl/bin/hf download Qwen/Qwen3-4B-Base --local-dir $M --exclude "*.bin" >> $OUT/dl.log 2>&1 || fail "download"
fi
U=$(df --output=pcent / | tail -1 | tr -dc 0-9); echo "df after dl ${U}% $(date)" >> $L
[ "$U" -lt 80 ] || fail "disk after download ${U}%"

SMI=/usr/lib/wsl/lib/nvidia-smi; [ -x $SMI ] || SMI=nvidia-smi
USED=$($SMI --query-gpu=memory.used --format=csv,noheader,nounits | head -1 | tr -dc 0-9); echo "gpu used ${USED} MiB" >> $L
[ "${USED:-99999}" -lt 1500 ] || fail "GPU busy ${USED} MiB"

C="--base $M --rows $ROWS --classes gpt-5.5,kimi-k3 --init_adapter $SAN --maxt 288 --micro 1 --accum 8"
# 5분 smoke: 같은 배치 꼴, 3 step, 메모리 · 속도 확인(재개 ckpt 쓰지 않음)
if [ ! -f $OUT/sib/ckpt.pt ]; then
  rm -rf $OUT/smoke
  timeout 15m $PY -u $CODE/sibtrain.py $C --out $OUT/smoke --limit 48 --max_steps 3 --dev_n 16 --evals 0,1 >> $OUT/smoke.log 2>&1 || fail "smoke (smoke.log)"
  grep -E "step 3/3|init adapter|dev " $OUT/smoke.log | tail -4 >> $L
  rm -rf $OUT/smoke
fi

echo "train start $(date)" >> $L
timeout $((HARD - $(date +%s) - 900)) $PY -u $CODE/sibtrain.py $C --out $OUT/sib --lr 1e-4 --epochs 1 --dev_n 300 --ckpt_every 100 \
  --deadline $((HARD - 1500)) >> $OUT/train.log 2>&1
RC=$?; echo "train exit $RC $(date)" >> $L
[ -f $OUT/sib/adapter.safetensors ] || fail "train rc $RC, adapter 없음 (train.log; 다시 띄우면 ckpt에서 재개)"
grep -E "^\[sib.*(dev|saved|deadline)" $OUT/train.log | tail -7 >> $L

timeout $((HARD - $(date +%s) - 60)) $PY -u $CODE/sibscore.py --base $M --adapter_dir $OUT/sib --texts data/name-that-llm/train.csv \
  --out $OUT/sib/train_feats.npz --device cuda:0 --bs 8 --deadline $((HARD - 120)) >> $OUT/score.log 2>&1
RC=$?; tail -1 $OUT/score.log >> $L
[ $RC -eq 0 ] && [ -f $OUT/sib/train_feats.npz ] || fail "score rc $RC (score.log)"
rm -f $OUT/sib/ckpt.pt
( cd $OUT/sib && md5sum adapter.safetensors train_feats.npz meta.json curve.json ) >> $L
echo "== H13 DONE $(date) $(( ($(date +%s) - T0) / 60 )) min" >> $L
