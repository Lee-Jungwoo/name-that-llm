#!/usr/bin/env bash
# v21-H77 PC run (S1 launches by ssh; the GPU wait is inside this script, not on the launch line):
#   (server, first) tools/workflow/wsl_sync.sh push out/v21/H77/data/h77_train.parquet out/v21/H77/data/h77_panel.parquet   # then ssh-verify
#   ssh linux@6p-wsl 'cd /home/linux/jw/name-that-llm && git pull -q --ff-only --rebase=false && nohup bash analysis_v21/H77_gemini38/run_pc77.sh > /dev/null 2>&1 &'
# What (design.md 3): Qwen3-8B-Base (official base, on the PC) first 24 layers nf4 + LoRA, 2-way Gemini 3.7 vs 3.8 reader trained on
#   13,610 external rows with a checked served model / documented Vertex route (no train.csv row), then scores all 2,699 train rows + panel.
# Inputs: out/v21/H77/data/{h77_train,h77_panel}.parquet (pushed; sha256 below = server data_meta.json), data/name-that-llm/train.csv.
# Limits: df < 75 % (run adds ~45 MB: scores + final LoRA/head weights, no checkpoints), GPU wait until < 1.5 GB used (max 2h, not GPU time),
#   training time-fit 60 min, hard timeout 100 min for the GPU run (PC GPU approval 2h). Expected total about 75 min.
# End marker in out/v21/H77/pc/run.log: '== H77 PC DONE …' or '== H77 PC FAIL: <reason>'.
# Result: out/v21/H77/pc/{h77_scores.npz, curve.json, meta.json, train.log, h77_lora_head.pt}; S1 pulls (wsl_sync.sh pull out/v21/H77/pc).
# Dry-run overrides (server R80 only): H77_ROOT, H77_PY, H77_MODEL, H77_NOGPU=1, H77_EXTRA (extra trainer args), H77_TRAIN_MIN, H77_DFMAX.
set -u
cd "${H77_ROOT:-/home/linux/jw/name-that-llm}" || exit 1
OUT=out/v21/H77/pc; mkdir -p $OUT; L=$OUT/run.log
PY=${H77_PY:-/home/linux/jw/venv-ntl/bin/python}; M=${H77_MODEL:-/home/linux/jw/models/Qwen3-8B-Base}
DA=out/v21/H77/data/h77_train.parquet; PA=out/v21/H77/data/h77_panel.parquet
fail() { echo "== H77 PC FAIL: $* ($(date))" >> $L; exit 1; }
dfp() { df --output=pcent "$PWD" | tail -1 | tr -dc 0-9; }
echo "== H77 PC START $(date) pid $$ git $(git rev-parse --short HEAD)" >> $L
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
U=$(dfp); echo "df ${U}% (start)" >> $L; [ "$U" -lt ${H77_DFMAX:-75} ] || fail "disk ${U}%"
chk() { [ "$(sha256sum $1 2>/dev/null | cut -d' ' -f1)" = "$2" ] || fail "sha256 $1"; }
chk data/name-that-llm/train.csv 40a22ce8d88c5f46feb4637a099db815bef5f713ffe53e89dbe1b7b21de77707
chk $DA 562627f81e143eccd537da10a22bb94cb05e928272117e1198cbce5870aa0ca3
chk $PA 88918fa009d10d84cfaa90bb29027259024534272f056980c28f0394a855ec32
[ -f $M/config.json ] && [ -f $M/tokenizer.json ] && ls $M/*.safetensors >/dev/null 2>&1 || fail "no model files in $M"
if [ "${H77_NOGPU:-0}" != 1 ]; then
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
  DEVARGS=""
else
  DEVARGS="--no_quant --device cpu"
fi
free -g | head -2 >> $L
T0=$(date +%s)
timeout 6000 $PY -u analysis_v21/H77_gemini38/h77_train.py --base $M --data $DA --panel $PA --train_csv data/name-that-llm/train.csv \
  --out $OUT --train_min ${H77_TRAIN_MIN:-60} $DEVARGS ${H77_EXTRA:-} >> $OUT/train.log 2>&1
RC=$?
grep -E "model layers|time-fit|gpu peak|CHECK|train done|HSCORED|H77 TRAIN|Error|error" $OUT/train.log | cut -c1-400 >> $L
[ $RC -eq 0 ] && [ -f $OUT/h77_scores.npz ] || fail "rc $RC, no scores (train.log)"
U=$(dfp); echo "df ${U}% (end)" >> $L
echo "== H77 PC DONE rc $RC $(date) $(( ($(date +%s) - T0) / 60 )) min; md5 $(md5sum $OUT/h77_scores.npz | cut -c1-12)" >> $L
