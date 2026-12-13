#!/usr/bin/env bash
# v21-H89 design A2: PC 3060 does folds 3,4 from the shared Colab Stage-1 weights (Colab does 0,1,2). S1 launches by ssh:
#   ssh linux@6p-wsl 'cd /home/linux/jw/name-that-llm && git pull -q --ff-only --rebase=false && nohup bash analysis_v21/H89_colabrelay/run_pc89.sh > /dev/null 2>&1 &'
# Steps: (1) disk guard (df + 7 GB < 75 %); (2) download unsloth/Llama-3.2-3B rev d4446454 (6.4 GB, shards sha256 = official meta-llama);
#        (3) wait (max 3 h) for out/v21/H89/pc_in/{ledger.json,s1_lora_head.pt,folds.txt} — pushed by the H89 T1 (seed_split.py) once the Colab
#            Stage 1 is pulled; (4) GPU wait (< 1.5 GB used, no other venv-ntl python, max 2 h); (5) h89_train.py --dtype bf16 (nf4 compute bf16,
#            no GradScaler), max_len 256, bs 4 (H77 lesson), deadline 3 h. Relaunch resumes from out/v21/H89/pc/{ledger.json,ckpt.pt}.
# End marker in out/v21/H89/pc/run.log: '== H89 PC DONE …' / '== H89 PC FAIL: <reason>'. Server: wsl_sync.sh pull out/v21/H89/pc.
# Dry-run overrides (server only): H89_ROOT, H89_PY, H89_MODEL, H89_NODL=1, H89_NOGPU=1, H89_EXTRA, H89_WAIT_S.
set -u
cd "${H89_ROOT:-/home/linux/jw/name-that-llm}" || exit 1
OUT=out/v21/H89/pc; IN=out/v21/H89/pc_in; mkdir -p $OUT; L=$OUT/run.log
PY=${H89_PY:-/home/linux/jw/venv-ntl/bin/python}; M=${H89_MODEL:-/home/linux/jw/models/llama32_3b}; HF=$(dirname $PY)/hf
REV=d4446454d87d51aa42e1fb174f25acc5f8762331
S1=out/v21/H85/data/h85_s1.parquet; FN=out/v20/H7/kaushik_ref/judge_q8v5/q8v5_oof_B0.npz
fail() { echo "== H89 PC FAIL: $* ($(date))" >> $L; exit 1; }
dfp() { df --output=pcent "$PWD" | tail -1 | tr -dc 0-9; }
echo "== H89 PC START $(date) pid $$ git $(git rev-parse --short HEAD)" >> $L
export HF_HUB_DISABLE_TELEMETRY=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
chk() { [ "$(sha256sum $1 2>/dev/null | cut -d' ' -f1)" = "$2" ] || fail "sha256 $1"; }
chk data/name-that-llm/train.csv 40a22ce8d88c5f46feb4637a099db815bef5f713ffe53e89dbe1b7b21de77707
chk $S1 ccfbf79f90ad62a3084f2793c693997ba9ae6842c1054216a8d24937e31d1136
chk $FN 299bdef9cecbabe656dd999cbd5a1f4d973ed31b31309d46b35522d9093f06a4
if [ "${H89_NODL:-0}" != 1 ] && [ ! -f $M/.h89_ready ]; then
  read -r SZ AV <<< "$(df --output=size,avail -B1G "$PWD" | tail -1)"; NEED=$(( (SZ - AV + 7) * 100 / SZ ))
  [ "$NEED" -lt 75 ] || fail "disk: ${NEED}% after download would pass 75%"
  mkdir -p $M; T0=$(date +%s)
  timeout 3600 $HF download unsloth/Llama-3.2-3B config.json generation_config.json tokenizer.json tokenizer_config.json special_tokens_map.json \
    model.safetensors.index.json model-00001-of-00002.safetensors model-00002-of-00002.safetensors --revision $REV --local-dir $M >> $OUT/download.log 2>&1 \
    || fail "download (download.log)"
  chk $M/model-00001-of-00002.safetensors 584d8d3e3f82f7964955174dfe5e3b1cf117a9d859f022cfdf7fcb884856e002
  chk $M/model-00002-of-00002.safetensors 4719a04514ec2f060240711b7c33ab21187cac730ecaba3040b7a0fd95a9cefb
  chk $M/tokenizer.json 6b9e4e7fb171f92fd137b777cc2714bf87d11576700a1dcd7a399e7bbe39537b
  touch $M/.h89_ready; echo "download $(( ($(date +%s) - T0) / 60 )) min, $(du -sh $M | cut -f1), df $(dfp)%" >> $L
fi
[ -f $M/config.json ] && [ -f $M/tokenizer.json ] || fail "no model files in $M"
if [ ! -f $OUT/ledger.json ]; then
  W0=$(date +%s)
  until [ -f $IN/ledger.json ] && [ -f $IN/s1_lora_head.pt ] && [ -f $IN/folds.txt ]; do
    [ $(( $(date +%s) - W0 )) -lt ${H89_WAIT_S:-10800} ] || fail "no pc_in after $(( ${H89_WAIT_S:-10800} / 60 )) min"
    sleep 30
  done
  sleep 10; cp $IN/ledger.json $IN/s1_lora_head.pt $IN/folds.txt $OUT/; echo "seeded from pc_in ($(cat $OUT/folds.txt)), waited $(( ($(date +%s) - W0) / 60 )) min" >> $L
fi
if [ "${H89_NOGPU:-0}" != 1 ]; then
  SMI=/usr/lib/wsl/lib/nvidia-smi; [ -x $SMI ] || SMI=nvidia-smi
  W0=$(date +%s); FREE=0
  while :; do
    USED=$($SMI --query-gpu=memory.used --format=csv,noheader,nounits | head -1 | tr -dc 0-9)
    OTHER=$(pgrep -u "$(id -u)" -f "venv-ntl/bin/python" | wc -l)
    if [ "${USED:-99999}" -lt 1500 ] && [ "$OTHER" -eq 0 ]; then FREE=$((FREE + 1)); else FREE=0; fi
    [ $FREE -ge 2 ] && break
    [ $(( $(date +%s) - W0 )) -lt 7200 ] || fail "GPU busy ${USED} MiB (2h wait)"
    sleep 60
  done
  echo "gpu used ${USED} MiB, waited $(( ($(date +%s) - W0) / 60 )) min" >> $L
  DEVARGS="--dtype bf16"
else
  DEVARGS="--no_quant --device cpu"
fi
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
T0=$(date +%s); DL=$(( T0 + 3 * 3600 ))
timeout $(( 3 * 3600 + 600 )) $PY -u analysis_v21/H89_colabrelay/h89_train.py --base $M --s1 $S1 --train_csv data/name-that-llm/train.csv --fold_npz $FN \
  --out $OUT --deadline $DL --max_len 256 --bs 4 $DEVARGS ${H89_EXTRA:-} >> $OUT/train.log 2>&1
RC=$?
grep -E "model |gpu peak|CHECK|resume|fold . done|deadline|H89 TRAIN|H89 CHUNK|non-finite|Error|error" $OUT/train.log | tail -20 | cut -c1-300 >> $L
tail -3 $OUT/train.log | grep -q "== H89 TRAIN DONE" || fail "rc $RC, not done (train.log; relaunch resumes)"
echo "== H89 PC DONE rc $RC $(date) $(( ($(date +%s) - T0) / 60 )) min" >> $L
