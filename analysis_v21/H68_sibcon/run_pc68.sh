#!/usr/bin/env bash
# v21-H68 K1 PC run (S1 launches by ssh; the GPU wait is inside this script, not on the launch line):
#   ssh linux@6p-wsl 'cd /home/linux/jw/name-that-llm && git pull -q --ff-only --rebase=false && nohup bash analysis_v21/H68_sibcon/run_pc68.sh > /dev/null 2>&1 &'
# What (design.md K1): DeBERTa-v3-large (base pre-trained, already on the PC from v21-H22) trained as a Claude 5-way reader with
#   CE + same-prompt sibling listwise loss. Stage A on the v21-H46 official-API Claude texts (9,985; no train text) -> scores all 2,699
#   train rows (HA); stage B = 5 folds x short fine-tune from stage A on train Claude rows fold != j -> honest OOF (HB).
# Inputs already on the PC, no push and no download: out/v21/H24/r2c03/h46_claude.parquet (sha256 d820ff51…, byte-identical to the
#   server out/v21/H68/pc_in/h46_claude.parquet), analysis_v21/H68_sibcon/folds_h68.csv (git), data/name-that-llm/train.csv.
# Limits: df < 75 % (run adds < 0.1 GB: no checkpoint files, weights kept in RAM only), GPU wait until < 1.5 GB used (max 2h, not GPU time),
#   hard 85 min for the GPU run (timeout 5100); stage A time-fit 40 min (R55 17:2x after PC smoke ~2.5-4 s/step), stage B 4 min per fold. Expected about 65 ~ 70 min.
# End marker in out/v21/H68/pc/run.log: '== H68 PC DONE …' or '== H68 PC FAIL: <reason>'.
# Result: out/v21/H68/pc/{h68_scores.npz (~0.2 MB), curve.json, meta.json, train.log}; S1 pulls (wsl_sync.sh pull out/v21/H68/pc).
set -u
cd /home/linux/jw/name-that-llm || exit 1
OUT=out/v21/H68/pc; mkdir -p $OUT; L=$OUT/run.log
PY=/home/linux/jw/venv-ntl/bin/python; M=/home/linux/jw/models/deberta-v3-large
H46=out/v21/H24/r2c03/h46_claude.parquet; FO=analysis_v21/H68_sibcon/folds_h68.csv
fail() { echo "== H68 PC FAIL: $* ($(date))" >> $L; exit 1; }
dfp() { df --output=pcent /home/linux | tail -1 | tr -dc 0-9; }
echo "== H68 PC START $(date) pid $$ git $(git rev-parse --short HEAD)" >> $L
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
U=$(dfp); echo "df ${U}% (start)" >> $L; [ "$U" -lt 75 ] || fail "disk ${U}%"
chk() { [ "$(sha256sum $1 2>/dev/null | cut -d' ' -f1)" = "$2" ] || fail "sha256 $1"; }
chk data/name-that-llm/train.csv 40a22ce8d88c5f46feb4637a099db815bef5f713ffe53e89dbe1b7b21de77707
chk $H46 d820ff51a4c0b45891fd40b23b4db6db1651c36c3d92341e87dee2e2b7ed9e88
chk $FO ecc7d2d6a7a5b8c211d7070cf674b045923cad2735e7f6047afad71713c8dec1
[ -f $M/config.json ] && [ -f $M/spm.model ] || fail "no $M"
# GPU wait (< 1.5 GB used and no other venv-ntl python, 2 checks in a row), max 2h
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
free -g | head -2 >> $L
T0=$(date +%s)
timeout 5100 $PY -u analysis_v21/H68_sibcon/sibcon_h68.py --base $M --h46 $H46 --folds $FO --train_csv data/name-that-llm/train.csv \
  --out $OUT --grad_ckpt --a_min 40 --b_min 4 >> $OUT/train.log 2>&1
RC=$?
grep -E "time-fit|CHECK|HA scored|B[0-4] done|H68 TRAIN DONE|Error|error" $OUT/train.log | cut -c1-400 >> $L
[ -f $OUT/h68_scores.npz ] || fail "rc $RC, no scores (train.log)"
[ $RC -eq 0 ] || echo "rc $RC: partial scores kept (HB may have nan folds -> judge uses HA as primary)" >> $L
U=$(dfp); echo "df ${U}% (end)" >> $L
echo "== H68 PC DONE rc $RC $(date) $(( ($(date +%s) - T0) / 60 )) min; md5 $(md5sum $OUT/h68_scores.npz | cut -c1-12)" >> $L
