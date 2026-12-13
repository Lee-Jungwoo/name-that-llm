#!/usr/bin/env bash
# v21-H65 card 1 PC run (S1 launches by ssh; the GPU wait is inside this script, not on the launch line):
#   ssh linux@6p-wsl 'cd /home/linux/jw/name-that-llm && git pull -q --ff-only --rebase=false && nohup bash analysis_v21/H65_kimint4pc/run_pc65.sh > /dev/null 2>&1 &'
# What (design.md card 1): LoRA-off masked-mean + last-token pools at layers [16, 26, 35, 45, 54, 63] of the q38r 27B NF4 base
#   (greghavens/Qwen3.8-27B-bnb-4bit rev 26157380225e, Apache-2.0, already on the PC from v21-H37, 7 shards sha256-checked) on ALL
#   2,699 train rows, two parts made ONE AT A TIME (peak disk = part 0, 8.8 GB; each part deleted after use). No download.
# Inputs already on the PC: the base, out/v21/H37/pc_in/{bundle_config.json, check_l63_mean.npy} (SHA256SUMS), data/name-that-llm/train.csv.
# Limits: df < 75 % at every step (part made only if df < 71 % first), GPU wait until < 1.5 GB used (max 2h, not GPU time),
#   hard 1.5h for the GPU run (timeout 5400). Expected about 45 ~ 55 min (H37 0.93 s/row two parts; LoRA off is a little faster).
# End marker in out/v21/H65/pc/run.log: '== H65 PC DONE <C PASS|C FAIL> …' or '== H65 PC FAIL: <reason>'.
# Result: out/v21/H65/pc/pool_h65.npz (about 330 MB float16) + pool_h65.json; S1 pulls both (wsl_sync.sh pull out/v21/H65/pc).
set -u
cd /home/linux/jw/name-that-llm || exit 1
OUT=out/v21/H65/pc; IN=out/v21/H37/pc_in; mkdir -p $OUT; L=$OUT/run.log
PY=/home/linux/jw/venv-ntl/bin/python; M=/home/linux/jw/models/Qwen3.8-27B-bnb-4bit; WORK=/home/linux/jw/h65_parts
fail() { echo "== H65 PC FAIL: $* ($(date))" >> $L; rm -rf $WORK; exit 1; }
dfp() { df --output=pcent /home/linux | tail -1 | tr -dc 0-9; }
dfck() { U=$(dfp); echo "df ${U}% ($1)" >> $L; [ "$U" -lt 75 ] || fail "disk ${U}% at $1"; }
echo "== H65 PC START $(date) pid $$ git $(git rev-parse --short HEAD)" >> $L
export TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
dfck start
U=$(dfp); [ "$U" -lt 71 ] || fail "disk ${U}% before an 8.8 GB part (need < 71 %)"
( cd $IN && sha256sum -c --quiet SHA256SUMS ) >> $L 2>&1 || fail "pc_in sha256"
[ -s $IN/bundle_config.json ] && [ -s $IN/check_l63_mean.npy ] || fail "pc_in files missing"
( cd $M && sha256sum -c --quiet /home/linux/jw/name-that-llm/analysis_v21/H37_q38r/greghavens_shards.sha256 ) >> $L 2>&1 || fail "base shard sha256 (no download in this card)"
echo "base ok: $M (7 shards sha256 = HF lfs oid, v21-H37)" >> $L
# GPU wait (< 1.5 GB used), max 2h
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
timeout 5400 $PY -u analysis_v21/H65_kimint4pc/pool_h65.py --base $M --config $IN/bundle_config.json --work $WORK \
  --train data/name-that-llm/train.csv --check $IN/check_l63_mean.npy --out $OUT/pool_h65.npz --bs 4 --df-max 75 >> $OUT/pool.log 2>&1
RC=$?
rm -rf $WORK
[ $RC -eq 0 ] || { tail -5 $OUT/pool.log >> $L; fail "pool run rc $RC (pool.log)"; }
grep -E "== H65 POOL" $OUT/pool.log >> $L
V=$($PY -c "import json;d=json.load(open('$OUT/pool_h65.json'));print('C PASS' if d['C']['pass_'] else 'C FAIL', 'rows', d['rows'], 'nan', d['nan'], 's/row', d['s_per_row'], 'best', d['C']['best_per_ref'])")
dfck end
echo "== H65 PC DONE $V $(date) $(( ($(date +%s) - T0) / 60 )) min; parts deleted, base kept; md5 $(md5sum $OUT/pool_h65.npz | cut -c1-12)" >> $L
