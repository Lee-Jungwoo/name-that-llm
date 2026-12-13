#!/usr/bin/env bash
# v21-H67 K1 PC run (3060 12 GB): public class-tagged LM module (sanpier C17_2 꼴, A에서는 GPT 넷에만 켜짐) → Claude 5태그.
#   Qwen3-4B-Base fp16 + LoRA r16, sanpier GPT 어댑터에서 이어 학습(Open Pool 판 20 + adisak Claude 행, 대회 train 글 없음),
#   그다음 train 2,699행 × 5태그 읽기 → train_feats.npz(70열). 판정은 서버 judge_h67.py(Cq 위).
# Before (server): tools/workflow/wsl_sync.sh push out/v21/H67/ds/rows_gem.parquet   (sanpier 어댑터는 H13 때 PC에 있음, sha 확인)
# S1 launches:
#   ssh linux@6p-wsl 'cd /home/linux/jw/name-that-llm && git pull -q --ff-only --rebase=false && nohup bash analysis_v21/H67_pubpart/run_pc67.sh > /dev/null 2>&1 &'
# Limits: df < 75 % at every step (Qwen3-4B-Base 약 8.1 GB 받기는 예상 df < 75 %일 때만), GPU 기다림 최대 2h(nvidia-smi 메모리만 봄,
#   pgrep 안 씀 → 자기 명령줄에 안 걸림), GPU 구간 하드 85분(smoke ≤ 10분 · 학습 마감 GPU 시작 + 55분 · 읽기 마감 + 83분).
# End marker in out/v21/H67/run.log: '== H67 PC DONE …' or '== H67 PC FAIL: <reason>'.
# Bring back: tools/workflow/wsl_sync.sh pull out/v21/H67/sib/  (train_feats.npz ~2 MB · curve.json · meta.json · adapter 132 MB는 PC에 둠)
set -u
cd /home/linux/jw/name-that-llm 2>/dev/null || cd "${H67_ROOT:?}" || exit 1
OUT=${H67_OUT:-out/v21/H67}; mkdir -p $OUT/sib; L=$OUT/run.log
PY=${H67_PY:-/home/linux/jw/venv-ntl/bin/python}
M=${H67_BASE:-/home/linux/jw/models/Qwen3-4B-Base}
ROWS=out/v21/H67/ds/rows_gem.parquet; ROWS_SHA=66f48eb380bd8b18e6fb3f7415ca87232b765b9b93c0d4cd6ac2dde1c543cbbd
SAN=out/v21/H12/sanpier/ntl_classlm_adapter.safetensors; SAN_SHA=5920b178ca9f226a71c684f1d700ac083ee3c161b6f911fa9ff14fa7c9f6e171
CODE=analysis_v21/H12_gptclm
CLA=claude-fable-5,claude-opus-4-6,claude-opus-4-8,claude-opus-5,claude-sonnet-5
DRY=${H67_DRY:-0}   # 1 = 서버 CPU dry-run(R80): 작은 베이스 · 몇 글, 받기 · GPU 단계 건너뜀
fail() { echo "== H67 PC FAIL: $* ($(date))" >> $L; exit 1; }
dfck() { U=$(df --output=pcent "$PWD" | tail -1 | tr -dc 0-9); echo "df ${U}% ($1)" >> $L; [ "$DRY" = 1 ] || [ "$U" -lt 75 ] || fail "disk ${U}% at $1"; }
echo "== H67 PC START $(date) pid $$ git $(git rev-parse --short HEAD) dry $DRY" >> $L
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
dfck start
[ "$(sha256sum $ROWS 2>/dev/null | cut -d' ' -f1)" = "$ROWS_SHA" ] || fail "rows sha256 (wsl_sync push $ROWS)"
[ "$(sha256sum $SAN 2>/dev/null | cut -d' ' -f1)" = "$SAN_SHA" ] || fail "sanpier adapter sha256 (wsl_sync push $SAN)"
[ -f data/name-that-llm/train.csv ] || fail "train.csv 없음"

if [ "$DRY" != 1 ] && { [ ! -f $M/config.json ] || [ $(ls $M/*.safetensors 2>/dev/null | wc -l) -lt 3 ]; }; then
  read SZ US <<< "$(df -B1G --output=size,used "$PWD" | tail -1)"
  PROJ=$(( (US + 9) * 100 / SZ )); echo "Qwen3-4B-Base 받기 약 8.1 GB: 예상 df ${PROJ}%" >> $L
  [ "$PROJ" -lt 75 ] || fail "base download projected df ${PROJ}% >= 75 % (S1 decides)"
  echo "download Qwen/Qwen3-4B-Base $(date)" >> $L
  HF_HUB_OFFLINE=0 timeout 40m /home/linux/jw/venv-ntl/bin/hf download Qwen/Qwen3-4B-Base --local-dir $M --exclude "*.bin" >> $OUT/dl.log 2>&1 || fail "download (dl.log)"
fi
[ -f $M/config.json ] || fail "no base $M"
dfck "after base"

if [ "$DRY" != 1 ]; then
  SMI=/usr/lib/wsl/lib/nvidia-smi; [ -x $SMI ] || SMI=nvidia-smi
  W0=$(date +%s)
  while :; do
    USED=$($SMI --query-gpu=memory.used --format=csv,noheader,nounits | head -1 | tr -dc 0-9)
    [ "${USED:-99999}" -lt 1500 ] && break
    [ $(( $(date +%s) - W0 )) -lt 7200 ] || fail "GPU busy ${USED} MiB (2h wait)"
    [ $(( ($(date +%s) - W0) % 600 )) -lt 60 ] && echo "wait gpu ${USED} MiB $(date +%H:%M)" >> $L
    sleep 60
  done
  echo "gpu used ${USED} MiB, waited $(( ($(date +%s) - W0) / 60 )) min" >> $L
  DEV=cuda:0; SM="--limit 48 --max_steps 3 --dev_n 15 --evals 0,1"; TR="--epochs 0.10 --dev_n 150"; SC=""
else
  DEV=cpu; SM="--limit 10 --max_steps 1 --dev_n 5 --evals 0,1 --maxt 32 --dtype fp32 --threads 2"
  TR="--limit 12 --epochs 1 --dev_n 5 --maxt 32 --dtype fp32 --threads 2 --evals 0,0.25,0.5,0.75,1"; SC="--dtype fp32 --threads 2"
fi
T0=$(date +%s); HARD=$((T0 + 85 * 60))
C="--base $M --rows $ROWS --classes $CLA --init_adapter $SAN --micro 1 --accum 8"
if [ "$DRY" = 1 ]; then C="${C/--init_adapter $SAN /}"; else C="$C --maxt 288"; fi   # dry: 작은 베이스라 sanpier 어댑터 모양이 안 맞음
# smoke: 같은 배치 꼴 3 step(재개 ckpt 있으면 건너뜀)
if [ ! -f $OUT/sib/ckpt.pt ]; then
  rm -rf $OUT/smoke
  timeout 10m $PY -u $CODE/sibtrain.py $C --out $OUT/smoke $SM >> $OUT/smoke.log 2>&1 || fail "smoke (smoke.log)"
  grep -E "step .*/|init adapter|dev " $OUT/smoke.log | tail -4 >> $L
  rm -rf $OUT/smoke
fi
echo "train start $(date)" >> $L
timeout $(( T0 + 60 * 60 - $(date +%s) )) $PY -u $CODE/sibtrain.py $C --out $OUT/sib --lr 1e-4 $TR --ckpt_every 50 \
  --deadline $(( T0 + 55 * 60 )) >> $OUT/train.log 2>&1
RC=$?; echo "train exit $RC $(date)" >> $L
[ -f $OUT/sib/adapter.safetensors ] || fail "train rc $RC, adapter 없음 (train.log; 다시 띄우면 ckpt에서 재개)"
grep -E "dev |saved|deadline" $OUT/train.log | tail -7 >> $L
dfck "after train"
TXT=data/name-that-llm/train.csv
if [ "$DRY" = 1 ]; then $PY -c "import pandas as p,sys;p.read_csv(sys.argv[1]).head(12).to_csv(sys.argv[2],index=False)" $TXT $OUT/train_head12.csv; TXT=$OUT/train_head12.csv; fi
timeout $(( HARD - $(date +%s) )) $PY -u $CODE/sibscore.py --base $M --adapter_dir $OUT/sib --texts $TXT \
  --out $OUT/sib/train_feats.npz --device $DEV --bs 8 --deadline $(( HARD - 60 )) $SC >> $OUT/score.log 2>&1
RC=$?; tail -1 $OUT/score.log >> $L
[ $RC -eq 0 ] && [ -f $OUT/sib/train_feats.npz ] || fail "score rc $RC (score.log)"
rm -f $OUT/sib/ckpt.pt
( cd $OUT/sib && md5sum adapter.safetensors train_feats.npz meta.json curve.json ) >> $L
dfck end
echo "== H67 PC DONE $(date) $(( ($(date +%s) - T0) / 60 )) min GPU-part" >> $L
