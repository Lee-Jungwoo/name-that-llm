#!/usr/bin/env bash
# v21-H69 PC (R2e-02 q38r profile, design.md 6장) — S1 launches by ssh:
#   ssh linux@6p-wsl 'cd /home/linux/jw/name-that-llm && git pull -q --ff-only --rebase=false && nohup bash analysis_v21/H69_stack/run_pc69.sh > /dev/null 2>&1 &'
# What: the H37 PC two-part form (q38r_split make → parts 0-31 / 32-63 from the greghavens NF4 base already on the PC, sha-checked),
#   then prof_h69.py: P1 s/row bs {4,8,16} × LoRA {off, full} on 64 train rows, P2 torch.profiler, P3 synced scope timers.
# Inputs on the PC: /home/linux/jw/models/Qwen3.8-27B-bnb-4bit (H37), out/v21/H37/pc_in (H37, SHA256SUMS) — nothing new to send.
# Limits: df < 73 % before the parts (about 16 GB), < 80 % at every step; GPU waits < 1.5 GB used (max 2h); profile hard 40 min.
#   The parts are deleted at the end; the base is kept.
# End marker in out/v21/H69/pc/run.log: '== H69 PC DONE …' or '== H69 PC FAIL: <reason>'. Result out/v21/H69/pc/prof_h69.json, log prof.log.
set -u
cd /home/linux/jw/name-that-llm || exit 1
OUT=out/v21/H69/pc; IN=out/v21/H37/pc_in; mkdir -p $OUT; L=$OUT/run.log
PY=/home/linux/jw/venv-ntl/bin/python; M=/home/linux/jw/models/Qwen3.8-27B-bnb-4bit; PARTS=/home/linux/jw/h69_parts
fail() { echo "== H69 PC FAIL: $* ($(date))" >> $L; rm -rf $PARTS; exit 1; }
pct() { df --output=pcent /home/linux | tail -1 | tr -dc 0-9; }
dfck() { U=$(pct); echo "df ${U}% ($1)" >> $L; [ "$U" -lt 80 ] || fail "disk ${U}% at $1"; }
echo "== H69 PC START $(date) pid $$ git $(git rev-parse --short HEAD)" >> $L
export TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
dfck start
( cd $IN && sha256sum -c --quiet SHA256SUMS ) >> $L 2>&1 || fail "pc_in sha256"
( cd $M && sha256sum -c --quiet /home/linux/jw/name-that-llm/analysis_v21/H37_q38r/greghavens_shards.sha256 ) >> $L 2>&1 || fail "base shard sha256 (H37 base gone?)"
echo "base ok: $M" >> $L
U=$(pct); [ "$U" -lt 73 ] || fail "disk ${U}% before the 16 GB parts (need < 73 %)"
rm -rf $PARTS
timeout 1800 $PY -I analysis_v21/H37_q38r/q38r_split.py make --base $M --config $IN/bundle_config.json --out $PARTS >> $L 2>&1 || fail "make parts"
dfck "after parts"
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
timeout 2400 $PY -u analysis_v21/H69_stack/prof_h69.py --halves $PARTS --code $IN --train data/name-that-llm/train.csv --tokenizer $M \
  --out $OUT/prof_h69.json --rows 64 --prof-rows 32 --bs-list 4,8,16 --pbs 16 > $OUT/prof.log 2>&1 || { tail -5 $OUT/prof.log >> $L; fail "profile run (prof.log)"; }
V=$($PY -c "import json;d=json.load(open('$OUT/prof_h69.json'))['summary'];print(d['verdict'],'|',d['category_frac'],'| s/row',d['s_per_row'],'| cover_est',d.get('cover_est'))")
rm -rf $PARTS; dfck end
echo "== H69 PC DONE $V $(date) $(( ($(date +%s) - T0) / 60 )) min GPU; parts deleted, base kept" >> $L
