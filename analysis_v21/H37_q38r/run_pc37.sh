#!/usr/bin/env bash
# v21-H37 PC P0 (gates R · C · P; T is info only off Kaggle T4) — S1 07:3x. S1 launches by ssh:
#   ssh linux@6p-wsl 'cd /home/linux/jw/name-that-llm && git pull -q --ff-only --rebase=false && nohup bash analysis_v21/H37_q38r/run_pc37.sh > /dev/null 2>&1 &'
# What (design b9721e0 4장 + 덧붙임 2): base = greghavens/Qwen3.8-27B-bnb-4bit rev 26157380225e (Apache-2.0; the same files as A's attached
#   lightningv08 qwen38-27b-nf4, sizes equal), 7 shards sha256-checked (greghavens_shards.sha256). q38r_split.py: copy the language-model
#   NF4 bytes into 3 parts (layers 0-20 + embed, 21-41, 42-63; visual · mtp · lm_head dropped; config = the bundle's seq-cls config,
#   fp16 compute), run them one after the other on the 3060 (layer outputs handed on as inputs_embeds; CPU test logs/test_split.log),
#   R (stage1, train 32 rows vs public stage1 OOF, eos both), C (check_l63_mean cos), P (full probe accuracy).
# Inputs: out/v21/H37/pc_in/ (server scp, SHA256SUMS): q38r__{stage1,full}.pt, check_l63_mean.npy, oof__q38r4__stage1_on_train.npz, bundle_config.json.
# Limits: df < 80 % at every step (S1), GPU waits < 1.5 GB (max 2h), hard 1.5h after the wait. The parts (about 16 GB) are deleted at the end;
#   the HF base (19.4 GB) is kept for S1 to decide (/home/linux/jw/models/Qwen3.8-27B-bnb-4bit).
# End marker in out/v21/H37/pc/run.log: '== H37 PC DONE <PASS|FAIL> …' or '== H37 PC FAIL: <reason>'. Result out/v21/H37/pc/p0_pc.json.
set -u
cd /home/linux/jw/name-that-llm || exit 1
OUT=out/v21/H37/pc; IN=out/v21/H37/pc_in; mkdir -p $OUT; L=$OUT/run.log
PY=/home/linux/jw/venv-ntl/bin/python; M=/home/linux/jw/models/Qwen3.8-27B-bnb-4bit; PARTS=/home/linux/jw/h37_parts
REV=26157380225e427827263c34df23018a1e28dff5
fail() { echo "== H37 PC FAIL: $* ($(date))" >> $L; rm -rf $PARTS; exit 1; }
dfck() { U=$(df --output=pcent /home/linux | tail -1 | tr -dc 0-9); echo "df ${U}% ($1)" >> $L; [ "$U" -lt 80 ] || fail "disk ${U}% at $1"; }
echo "== H37 PC START $(date) pid $$ git $(git rev-parse --short HEAD)" >> $L
export TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
dfck start
( cd $IN && sha256sum -c --quiet SHA256SUMS ) >> $L 2>&1 || fail "pc_in sha256 (server scp)"
# 1. base download (HF, public, Apache-2.0) — model shards + index + tokenizer only
if ! ( cd $M 2>/dev/null && sha256sum -c --quiet /home/linux/jw/name-that-llm/analysis_v21/H37_q38r/greghavens_shards.sha256 ) >/dev/null 2>&1; then
  U=$(df --output=pcent /home/linux | tail -1 | tr -dc 0-9); [ "$U" -lt 68 ] || fail "disk ${U}% before a 19.4 GB download (need < 68 %)"
  timeout 7200 $PY - "$M" "$REV" >> $L 2>&1 <<'EOF' || fail "HF download"
import sys, time
from huggingface_hub import snapshot_download
t = time.time()
p = snapshot_download('greghavens/Qwen3.8-27B-bnb-4bit', revision=sys.argv[2], local_dir=sys.argv[1], max_workers=4,
                      allow_patterns=['model-*.safetensors', 'model.safetensors.index.json', 'config.json', 'tokenizer.json', 'tokenizer_config.json',
                                      'vocab.json', 'merges.txt', 'LICENSE', 'README.md', 'chat_template.jinja', 'generation_config.json'])
print('downloaded', p, round(time.time() - t), 's')
EOF
  ( cd $M && sha256sum -c --quiet /home/linux/jw/name-that-llm/analysis_v21/H37_q38r/greghavens_shards.sha256 ) >> $L 2>&1 || fail "base shard sha256"
fi
echo "base ok: $M rev $REV (7 shards sha256 = HF lfs oid)" >> $L
dfck "after base"
# 2. parts (byte copies; about 16 GB)
rm -rf $PARTS
timeout 1800 $PY -I analysis_v21/H37_q38r/q38r_split.py make --base $M --config $IN/bundle_config.json --out $PARTS >> $L 2>&1 || fail "make parts"
dfck "after parts"
# 3. wait for the GPU (< 1.5 GB used), max 2h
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
# 4. gates R · C · P
T0=$(date +%s)
timeout 5400 $PY -u analysis_v21/H37_q38r/q38r_split.py p0 --halves $PARTS --code $IN --train data/name-that-llm/train.csv --tokenizer $M \
  --out $OUT/p0_pc.json --bs 4 >> $OUT/p0.log 2>&1 || { tail -5 $OUT/p0.log >> $L; fail "p0 run (p0.log)"; }
grep -E "^C |== Q38R PC RCP" $OUT/p0.log >> $L
V=$($PY -c "import json;d=json.load(open('$OUT/p0_pc.json'));print('PASS' if d['RCP_PASS'] else 'FAIL', 'R', d['R']['chosen'], d['R']['cands'][d['R']['chosen']]['agree'], 'P', d['P']['acc'], 'C', d['C']['verdict'], d['C']['best_cos'])")
rm -rf $PARTS; dfck end
echo "== H37 PC DONE $V $(date) $(( ($(date +%s) - T0) / 60 )) min gates; parts deleted, base kept at $M" >> $L
