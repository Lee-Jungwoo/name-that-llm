#!/bin/bash
# v21-H89 one chunk on a Colab T4 VM (design.md §4). Started detached by relay_h89.sh; resumes from /content/h89/out/{ledger.json,ckpt.pt}.
# Layout R=/content/h89 (H89_ROOT): h89_train.py, data/{train.csv,h85_s1.parquet,q8v5_oof_B0.npz}, out/ (state; train.log, run.log, status.txt).
# Chunk = at most H89_CHUNK_MIN (52) min from this script's start, hard timeout +5 min. status.txt: running | chunk_end | done | fail.
# Base: unsloth/Llama-3.2-3B rev d4446454 (shards byte-identical to meta-llama/Llama-3.2-3B, sha256 checked), downloaded once per VM.
R=${H89_ROOT:-/content/h89}; cd $R || exit 1; mkdir -p out; L=out/run.log; ST=out/status.txt; T0=$(date +%s)
CH=${H89_CHUNK_MIN:-52}; DL=$((T0 + CH * 60)); HARD=$(( CH * 60 + 300 ))
fail() { echo "== H89 VM FAIL: $* $(date)" >> $L; echo fail > $ST; exit 1; }
echo running > $ST
echo "== H89 VM START $(date) chunk ${CH} min" >> $L
PY=${H89_PY:-python}
export TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_DISABLE_TELEMETRY=1
M=${H89_BASE:-/content/llama32_3b}; REV=d4446454d87d51aa42e1fb174f25acc5f8762331
if [ "${H89_DRY:-0}" != 1 ]; then
  nvidia-smi -L >> $L 2>&1; df -h /content | tail -1 >> $L; free -g | head -2 >> $L
  $PY -c "import bitsandbytes" 2>/dev/null || pip install -q bitsandbytes >> out/pip.log 2>&1
  $PY -c "import torch, transformers, bitsandbytes as b; print('env', torch.__version__, transformers.__version__, 'bnb', b.__version__, 'cuda', torch.cuda.is_available())" >> $L 2>&1 || fail "env"
fi
chk() { [ "$(sha256sum $1 2>/dev/null | cut -d' ' -f1)" = "$2" ] || fail "sha256 $1"; }
chk data/train.csv 40a22ce8d88c5f46feb4637a099db815bef5f713ffe53e89dbe1b7b21de77707
chk data/h85_s1.parquet ccfbf79f90ad62a3084f2793c693997ba9ae6842c1054216a8d24937e31d1136
chk data/q8v5_oof_B0.npz 299bdef9cecbabe656dd999cbd5a1f4d973ed31b31309d46b35522d9093f06a4
if [ "${H89_DRY:-0}" != 1 ] && [ ! -f $M/.h89_ready ]; then
  TD=$(date +%s)
  timeout 1200 $PY - "$M" "$REV" >> $L 2>&1 <<'EOF' || fail "HF download"
import sys, time
from huggingface_hub import snapshot_download
t = time.time(); M, REV = sys.argv[1], sys.argv[2]
snapshot_download('unsloth/Llama-3.2-3B', revision=REV, local_dir=M, max_workers=8,
                  allow_patterns=['model-00001-of-00002.safetensors', 'model-00002-of-00002.safetensors', 'model.safetensors.index.json', 'config.json',
                                  'generation_config.json', 'tokenizer.json', 'tokenizer_config.json', 'special_tokens_map.json'])
print('downloaded', M, round(time.time() - t), 's')
EOF
  chk $M/model-00001-of-00002.safetensors 584d8d3e3f82f7964955174dfe5e3b1cf117a9d859f022cfdf7fcb884856e002
  chk $M/model-00002-of-00002.safetensors 4719a04514ec2f060240711b7c33ab21187cac730ecaba3040b7a0fd95a9cefb
  chk $M/tokenizer.json 6b9e4e7fb171f92fd137b777cc2714bf87d11576700a1dcd7a399e7bbe39537b
  touch $M/.h89_ready; echo "base ok rev $REV (shards = official meta-llama sha256), $(( $(date +%s) - TD )) s, $(du -sh $M | cut -f1)" >> $L
fi
[ -f $M/config.json ] && [ -f $M/tokenizer.json ] || fail "no model files in $M"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
DEVARGS=""; [ "${H89_DRY:-0}" = 1 ] && DEVARGS="--no_quant --device cpu"
timeout $HARD $PY -u h89_train.py --base $M --s1 data/h85_s1.parquet --train_csv data/train.csv --fold_npz data/q8v5_oof_B0.npz --out out \
  --deadline $DL $DEVARGS ${H89_EXTRA:-} >> out/train.log 2>&1
RC=$?
grep -E "model |time-fit|gpu peak|CHECK|CKPT|resume|S1SCORED|R1' exit|fold . done|deadline|H89 TRAIN|H89 CHUNK|non-finite|Error|error" out/train.log | tail -25 | cut -c1-300 >> $L
if [ $RC -eq 0 ] && tail -3 out/train.log | grep -q "== H89 TRAIN DONE"; then
  echo "== H89 VM DONE $(date) $(( ($(date +%s) - T0) / 60 )) min" >> $L; echo done > $ST
elif [ $RC -eq 0 ] && tail -3 out/train.log | grep -q "== H89 CHUNK END"; then
  echo "== H89 VM CHUNK END $(date) $(( ($(date +%s) - T0) / 60 )) min" >> $L; echo chunk_end > $ST
else
  fail "trainer rc $RC (train.log)"
fi
