#!/usr/bin/env bash
# v21-H85 PC overnight run (S1 launches by ssh; download, disk guard and GPU wait are inside):
#   (server, done by T1) tools/workflow/wsl_sync.sh push out/v21/H85/data/h85_s1.parquet   # sha256 below
#   ssh linux@6p-wsl 'cd /home/linux/jw/name-that-llm && git pull -q --ff-only --rebase=false && nohup bash analysis_v21/H85_overnight/run_pc85.sh > /dev/null 2>&1 &'
# Steps: (1) disk: if df + 25 GB would pass 75 %, delete /home/linux/jw/models/Qwen3.8-27B-bnb-4bit (S1-approved, logged with size);
#        (2) download google/gemma-2-9b rev 33c19302 shards 1-5 of 8 (layers 0-26 + embeddings, 24.66 GB < 25 GB approval; keep 26 layers) + tokenizer/config,
#            sha256 = HF LFS values, filtered index (only keys in the downloaded shards; model.norm.weight lives in shard 8 -> not loaded, zeroed in code);
#        (3) GPU wait (< 1.5 GB used, no other venv-ntl python, max 2 h); (4) h85_train.py, hard timeout 590 min (time-fit total 540 min).
# Resumable: relaunching skips the download, Stage 1 if s1_lora_head.pt exists, and every finished fold{k}.npz.
# End marker in out/v21/H85/pc/run.log: '== H85 PC DONE …' / '== H85 PC FAIL: <reason>'.
# Dry-run overrides (server R80 only): H85_ROOT, H85_PY, H85_MODEL, H85_NODL=1, H85_NOGPU=1, H85_EXTRA, H85_DFMAX.
set -u
cd "${H85_ROOT:-/home/linux/jw/name-that-llm}" || exit 1
OUT=out/v21/H85/pc; mkdir -p $OUT; L=$OUT/run.log
PY=${H85_PY:-/home/linux/jw/venv-ntl/bin/python}; M=${H85_MODEL:-/home/linux/jw/models/gemma-2-9b}; HF=$(dirname $PY)/hf
REV=33c193028431c2fde6c6e51f29e6f17b60cbfac6; BIG=/home/linux/jw/models/Qwen3.8-27B-bnb-4bit
S1=out/v21/H85/data/h85_s1.parquet; FN=out/v20/H7/kaushik_ref/judge_q8v5/q8v5_oof_B0.npz
fail() { echo "== H85 PC FAIL: $* ($(date))" >> $L; exit 1; }
dfp() { df --output=pcent "$PWD" | tail -1 | tr -dc 0-9; }
echo "== H85 PC START $(date) pid $$ git $(git rev-parse --short HEAD)" >> $L
export HF_HUB_DISABLE_TELEMETRY=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
chk() { [ "$(sha256sum $1 2>/dev/null | cut -d' ' -f1)" = "$2" ] || fail "sha256 $1"; }
chk data/name-that-llm/train.csv 40a22ce8d88c5f46feb4637a099db815bef5f713ffe53e89dbe1b7b21de77707
chk $S1 ccfbf79f90ad62a3084f2793c693997ba9ae6842c1054216a8d24937e31d1136
chk $FN 299bdef9cecbabe656dd999cbd5a1f4d973ed31b31309d46b35522d9093f06a4
U=$(dfp); echo "df ${U}% (start)" >> $L
if [ "${H85_NODL:-0}" != 1 ] && [ ! -f $M/.h85_ready ]; then
  read -r SZ AV <<< "$(df --output=size,avail -B1G "$PWD" | tail -1)"
  NEED=$(( (SZ - AV + 26) * 100 / SZ ))
  if [ "$NEED" -ge ${H85_DFMAX:-75} ] && [ -d $BIG ]; then
    echo "df after download would be ${NEED}% -> delete $BIG ($(du -sh $BIG | cut -f1), S1-approved: q38r PC probe base, replaced by Kaggle rehearsal)" >> $L
    rm -rf $BIG; echo "deleted $BIG, df $(dfp)%" >> $L
  fi
  read -r SZ AV <<< "$(df --output=size,avail -B1G "$PWD" | tail -1)"; NEED=$(( (SZ - AV + 26) * 100 / SZ ))
  [ "$NEED" -lt ${H85_DFMAX:-75} ] || fail "disk: ${NEED}% after download would pass ${H85_DFMAX:-75}%"
  mkdir -p $M; T0=$(date +%s)
  timeout 7200 $HF download google/gemma-2-9b config.json generation_config.json tokenizer.json tokenizer.model tokenizer_config.json special_tokens_map.json \
    model.safetensors.index.json model-00001-of-00008.safetensors model-00002-of-00008.safetensors model-00003-of-00008.safetensors \
    model-00004-of-00008.safetensors model-00005-of-00008.safetensors --revision $REV --local-dir $M >> $OUT/download.log 2>&1 \
    || fail "download (download.log)"
  echo "download $(( ($(date +%s) - T0) / 60 )) min, $(du -sh $M | cut -f1), df $(dfp)%" >> $L
  chk $M/model-00001-of-00008.safetensors 72e486c145f30afdc43a507764a146fd545d26f166e60232c25d01a1510738c0
  chk $M/model-00002-of-00008.safetensors 73b2e0b94e18b25a2f7a3abda70ab350053be6c615599cb3772f27efb2ae21eb
  chk $M/model-00003-of-00008.safetensors 95310f8181c07b98a18facfbbbdaa7bcf28aafaddb9c33cd9dfa008706206970
  chk $M/model-00004-of-00008.safetensors f4aa5f7d5510456fba5eb22421432a65487b1d0864fbd59ca6f8dfac65184d32
  chk $M/model-00005-of-00008.safetensors 96336ba3f200b986fa952df49998420a9ca1185853449b10a26eccc9bc7fc581
  chk $M/tokenizer.json 3f289bc05132635a8bc7aca7aa21255efd5e18f3710f43e3cdb96bcd41be4922
  $PY - "$M" >> $L 2>&1 <<'PYEOF' || fail "filtered index"
import json, os, sys
m = sys.argv[1]; fn = os.path.join(m, 'model.safetensors.index.json'); d = json.load(open(fn))
if not os.path.exists(fn + '.orig'): json.dump(d, open(fn + '.orig', 'w'))
wm = {k: v for k, v in d['weight_map'].items() if os.path.exists(os.path.join(m, v))}
json.dump(dict(metadata=d.get('metadata', {}), weight_map=wm), open(fn, 'w'), indent=1)
print('filtered index: kept', len(wm), 'of', len(d['weight_map']), 'keys; dropped e.g.', sorted(set(d['weight_map']) - set(wm))[:2])
PYEOF
  touch $M/.h85_ready
fi
[ -f $M/config.json ] && [ -f $M/tokenizer.json ] && [ -f $M/model.safetensors.index.json ] || fail "no model files in $M"
U=$(dfp); echo "df ${U}% (before train)" >> $L; [ "$U" -lt ${H85_DFMAX:-75} ] || fail "disk ${U}%"
if [ "${H85_NOGPU:-0}" != 1 ]; then
  SMI=/usr/lib/wsl/lib/nvidia-smi; [ -x $SMI ] || SMI=nvidia-smi
  W0=$(date +%s); FREE=0
  while :; do
    USED=$($SMI --query-gpu=memory.used --format=csv,noheader,nounits | head -1 | tr -dc 0-9)
    OTHER=$(pgrep -u "$(id -u)" -f "venv-ntl/bin/python" | wc -l)
    if [ "${USED:-99999}" -lt 1500 ] && [ "$OTHER" -eq 0 ]; then FREE=$((FREE + 1)); else FREE=0; fi
    [ $FREE -ge 2 ] && break
    [ $(( $(date +%s) - W0 )) -lt 7200 ] || fail "GPU busy ${USED} MiB (2h wait)"
    [ $(( ($(date +%s) - W0) % 600 )) -lt 60 ] && echo "wait gpu ${USED} MiB other py ${OTHER} $(date +%H:%M)" >> $L
    sleep 60
  done
  echo "gpu used ${USED} MiB, waited $(( ($(date +%s) - W0) / 60 )) min" >> $L
  DEVARGS=""
else
  DEVARGS="--no_quant --device cpu"
fi
free -g | head -2 >> $L
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
T0=$(date +%s)
timeout 35400 $PY -u analysis_v21/H85_overnight/h85_train.py --base $M --s1 $S1 --train_csv data/name-that-llm/train.csv --fold_npz $FN \
  --out $OUT --keep 26 --max_len 512 --bs 4 --total_min 540 $DEVARGS ${H85_EXTRA:-} >> $OUT/train.log 2>&1
RC=$?
grep -E "model |time-fit|gpu peak|CHECK|stage1 done|S1SCORED|R1' exit|fold . done|OOFDONE|H85 TRAIN|Error|error" $OUT/train.log | tail -40 | cut -c1-400 >> $L
U=$(dfp); echo "df ${U}% (end)" >> $L
[ $RC -eq 0 ] && [ -f $OUT/h85_oof.npz ] || fail "rc $RC, no h85_oof.npz (train.log; finished folds: $(ls $OUT | grep -c '^fold.\.npz'); relaunch resumes)"
echo "== H85 PC DONE rc $RC $(date) $(( ($(date +%s) - T0) / 60 )) min; md5 $(md5sum $OUT/h85_oof.npz | cut -c1-12)" >> $L
