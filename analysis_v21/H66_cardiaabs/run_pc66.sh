#!/usr/bin/env bash
# v21-H66 K1 PC run (3060 12 GB, about 30-50 min GPU, hard 1.25h): honest abs-only OOF of the public CARDIA 5-fold LoRA adapters
#   (fcscardia/cardia-qwen3-lora-v1, Apache-2.0) on Qwen3-8B NF4 4-bit (QLoRA base, fp16 compute). probe_cardia.py = 5 adapters x 2,699
#   rows in 4 quarters (20 units = 20 mid-check log lines), G1 cosine vs the public oof_features, fold = argmax cosine (judge rule fallback).
# Before (server): data in out/v21/H66/pc_in/cardia/ (the unpacked dataset) + out/v21/H66/pc_in/SHA256SUMS, then
#   tools/workflow/wsl_sync.sh push out/v21/H66/pc_in/cardia out/v21/H66/pc_in/SHA256SUMS
# S1 launches:
#   ssh linux@6p-wsl 'cd /home/linux/jw/name-that-llm && git pull -q --ff-only --rebase=false && nohup bash analysis_v21/H66_cardiaabs/run_pc66.sh > /dev/null 2>&1 &'
# Base: adapter_config base_model_name_or_path. '*Qwen3-8B-Base*' -> /home/linux/jw/models/Qwen3-8B-Base (on the PC, no download).
#   'Qwen/Qwen3-8B' (instruct) -> HF download (about 16.4 GB, Apache-2.0) only if projected df < 75 %, else FAIL (S1 decides).
# Limits: df < 75 % at every step, GPU wait < 1.5 GB used (max 2h, a log line each 10 min), probe --stop_h 1.0 + hard timeout 1.25h.
# End marker in out/v21/H66/pc/run.log: '== H66 PC DONE <units>/20 G1 … ' or '== H66 PC FAIL: <reason>'.
# Bring back (S1 / T1): out/v21/H66/pc/cardia_oof_lp.npz (~5 MB) · cardia_oof_feat.npy (~66 MB fp16) · cardia_stats.json · probe.log.
#   feats_all.npy (about 1.3 GB, all variants x 5 adapters) stays on the PC and is deleted by the T1 after the verdict input.
set -u
cd /home/linux/jw/name-that-llm || exit 1
OUT=out/v21/H66/pc; IN=out/v21/H66/pc_in; mkdir -p $OUT; L=$OUT/run.log
for f in $L $OUT/probe.log $OUT/cardia_oof_lp.npz; do [ -f $f ] && mv $f $f.prev$(date +%m%d-%H%M%S); done
PY=/home/linux/jw/venv-ntl/bin/python
fail() { echo "== H66 PC FAIL: $* ($(date))" >> $L; exit 1; }
dfck() { U=$(df --output=pcent /home/linux | tail -1 | tr -dc 0-9); echo "df ${U}% ($1)" >> $L; [ "$U" -lt 75 ] || fail "disk ${U}% at $1"; }
echo "== H66 PC START $(date) pid $$ git $(git rev-parse --short HEAD)" >> $L
export TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
dfck start
( cd $IN && sha256sum -c --quiet SHA256SUMS ) >> $L 2>&1 || fail "pc_in sha256 (server push)"
CFG=$(find $IN/cardia -name adapter_config.json | head -1); [ -n "$CFG" ] || fail "no adapter_config.json under $IN/cardia"
BASE=$($PY -c "import json,sys;print(json.load(open(sys.argv[1])).get('base_model_name_or_path',''))" "$CFG")
echo "adapter base_model_name_or_path: $BASE" >> $L
case "$BASE" in
  *Qwen3-8B-Base*|*qwen-3/transformers/8b-base*) M=/home/linux/jw/models/Qwen3-8B-Base; [ -f $M/config.json ] || fail "no $M" ;;
  *Qwen3-8B|*Qwen3-8B/|*qwen3-8b*|*Qwen3-8B-bnb*|*Qwen3-8B*4bit*)
    M=/home/linux/jw/models/Qwen3-8B
    if [ ! -f $M/H66_OK ]; then
      read SZ US <<< "$(df -B1G --output=size,used /home/linux | tail -1)"
      PROJ=$(( (US + 17) * 100 / SZ )); echo "instruct base download 16.4 GB: projected df ${PROJ}%" >> $L
      [ "$PROJ" -lt 75 ] || fail "base $BASE needs a 16.4 GB download, projected df ${PROJ}% >= 75 % (S1 decides)"
      timeout 3600 $PY - "$M" >> $L 2>&1 <<'EOF' || fail "HF download Qwen/Qwen3-8B"
import sys, time
from huggingface_hub import snapshot_download
t = time.time()
snapshot_download('Qwen/Qwen3-8B', local_dir=sys.argv[1], max_workers=4,
                  allow_patterns=['model-*.safetensors', 'model.safetensors.index.json', 'config.json', 'tokenizer.json', 'tokenizer_config.json',
                                  'vocab.json', 'merges.txt', 'LICENSE', 'generation_config.json'])
open(sys.argv[1] + '/H66_OK', 'w').write('Qwen/Qwen3-8B main (Apache-2.0)\n'); print('downloaded', round(time.time() - t), 's')
EOF
    fi ;;
  *) fail "unknown adapter base '$BASE' (S1 decides)" ;;
esac
echo "base ok: $M" >> $L
dfck "after base"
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
T0=$(date +%s)
timeout 4500 $PY -u analysis_v21/H66_cardiaabs/probe_cardia.py --src $IN/cardia --model_path $M --data data/name-that-llm --out $OUT \
  --t0 $T0 --stop_h 1.0 --quarters 4 --bs 8 --max_len 512 --device cuda:0 --load nf4 >> $OUT/probe.log 2>&1 \
  || { tail -5 $OUT/probe.log >> $L; fail "probe (probe.log)"; }
grep -E "^\[.*unit q|== H66 PROBE" $OUT/probe.log | tail -21 >> $L
dfck end
echo "== H66 PC DONE $(grep -o '== H66 PROBE DONE.*' $OUT/probe.log | tail -1 | cut -c19-) | $(date) $(( ($(date +%s) - T0) / 60 )) min probe; out $OUT/cardia_oof_lp.npz" >> $L
