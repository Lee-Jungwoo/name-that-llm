#!/usr/bin/env bash
# v21-H81 PC run, one arm per launch (S1 launches by ssh; the GPU wait is inside this script):
#   v2-A (budget arm): H81_ARM=a — H77 final weights + 1 more epoch (3,402 steps fixed) on the same H77 data, new data order (perm seed 78);
#                      also scores the lechmazur date-pure panel before (= H77 weights, R3f-05) and after training.
#   v2-B (data arm):   H81_ARM=b — H77 final weights + the same 3,402 steps on h81b_train.parquet (widened data, design 4); panel after only.
#   (server, first) tools/workflow/wsl_sync.sh push out/v21/H81/data/h81_lm.parquet [out/v21/H81/data/h81b_train.parquet]  # then ssh sha256
#   ssh linux@6p-wsl 'cd /home/linux/jw/name-that-llm && git pull -q --ff-only --rebase=false && H81_ARM=a nohup bash analysis_v21/H81_gemini38v2/run_pc81.sh > /dev/null 2>&1 &'
# Inputs on the PC: out/v21/H77/data/{h77_train,h77_panel}.parquet and out/v21/H77/pc/h77_lora_head.pt (left there by H77; sha256 below),
#   out/v21/H81/data/h81_lm.parquet (+ h81b_train.parquet for arm b; pushed), data/name-that-llm/train.csv.
# Training settings = H77 verdict run (bs 4, max_len 256, lr 5e-5, head 2.5e-4; bs 8 / max_len 320 hit the WSL GPU mapping error).
# Limits: df < 75 % (adds ~45 MB per arm), GPU wait < 1.5 GB used (max 2h, not GPU time), hard timeout 120 min (expected ~88 min).
# End marker in out/v21/H81/pc_<arm>/run.log: '== H81<arm> PC DONE …' or '== H81<arm> PC FAIL: <reason>'.
# Dry-run overrides (server R80 only): H81_ROOT, H81_PY, H81_MODEL, H81_NOGPU=1, H81_EXTRA, H81_DFMAX, H81_STEPS, H81_INIT_SHA (tiny init).
set -u
ARM=${H81_ARM:?H81_ARM=a|b}; TAG=H81$ARM
cd "${H81_ROOT:-/home/linux/jw/name-that-llm}" || exit 1
OUT=out/v21/H81/pc_$ARM; mkdir -p $OUT; L=$OUT/run.log
PY=${H81_PY:-/home/linux/jw/venv-ntl/bin/python}; M=${H81_MODEL:-/home/linux/jw/models/Qwen3-8B-Base}
PA=out/v21/H77/data/h77_panel.parquet; INIT=out/v21/H77/pc/h77_lora_head.pt; LMP=out/v21/H81/data/h81_lm.parquet
fail() { echo "== $TAG PC FAIL: $* ($(date))" >> $L; exit 1; }
dfp() { df --output=pcent "$PWD" | tail -1 | tr -dc 0-9; }
echo "== $TAG PC START $(date) pid $$ git $(git rev-parse --short HEAD)" >> $L
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
U=$(dfp); echo "df ${U}% (start)" >> $L; [ "$U" -lt ${H81_DFMAX:-75} ] || fail "disk ${U}%"
chk() { [ "$(sha256sum $1 2>/dev/null | cut -d' ' -f1)" = "$2" ] || fail "sha256 $1"; }
chk data/name-that-llm/train.csv 40a22ce8d88c5f46feb4637a099db815bef5f713ffe53e89dbe1b7b21de77707
chk $PA 88918fa009d10d84cfaa90bb29027259024534272f056980c28f0394a855ec32
chk $INIT "${H81_INIT_SHA:-add8830fe07dead44e60f4ad2d3821e02d17012dda33de10be355f69fe393830}"
chk $LMP e7743f47d257fb62605fafab27fd82acea26456b38b2951957decfa4d5adcc8d
if [ "$ARM" = a ]; then
  DA=out/v21/H77/data/h77_train.parquet; chk $DA 562627f81e143eccd537da10a22bb94cb05e928272117e1198cbce5870aa0ca3; LMI=--lm_init
else
  DA=out/v21/H81/data/h81b_train.parquet; chk $DA "${H81B_SHA:-cf4ed74da37b0197ed2583ca64f2331f637dccdd5c86237d189e054ef05e4a87}"; LMI=
fi
[ -f $M/config.json ] && [ -f $M/tokenizer.json ] && ls $M/*.safetensors >/dev/null 2>&1 || fail "no model files in $M"
if [ "${H81_NOGPU:-0}" != 1 ]; then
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
timeout 7200 $PY -u analysis_v21/H81_gemini38v2/h81_train.py --base $M --data $DA --panel $PA --train_csv data/name-that-llm/train.csv \
  --out $OUT --bs 4 --max_len 256 --lr 5e-5 --head_lr 2.5e-4 --max_steps ${H81_STEPS:-3402} --init $INIT --perm_seed 78 \
  --lm $LMP $LMI --tag $TAG $DEVARGS ${H81_EXTRA:-} >> $OUT/train.log 2>&1
RC=$?
grep -E "model layers|init from|LM0|gpu peak|CHECK|train done|HSCORED|$TAG TRAIN|Error|error" $OUT/train.log | cut -c1-400 >> $L
[ $RC -eq 0 ] && [ -f $OUT/${TAG}_scores.npz ] || fail "rc $RC, no scores (train.log)"
U=$(dfp); echo "df ${U}% (end)" >> $L
echo "== $TAG PC DONE rc $RC $(date) $(( ($(date +%s) - T0) / 60 )) min; md5 $(md5sum $OUT/${TAG}_scores.npz | cut -c1-12)" >> $L
