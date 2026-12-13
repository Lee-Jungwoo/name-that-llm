#!/usr/bin/env bash
# v21-H59 PC P0 (R1d-01 + R3d-03): per-token NLL of 1,561 train rows under six Qwen3.5-9B GGUF Q4_K_M (same base; teachers
#   Claude-Opus-4.6 v2 · GLM-5.1 · Kimi-K3 · base · Gemini-3.1-Pro · DeepSeek-V4-Flash), Apache-2.0, sha256 pinned in models_h59.py.
# S1 launches by ssh (no files to push; everything comes from git + HF):
#   ssh linux@6p-wsl 'cd /home/linux/jw/name-that-llm && git pull -q --ff-only --rebase=false && nohup bash analysis_v21/H59_teachers/run_pc59.sh > /dev/null 2>&1 &'
# Steps: gguf-py 0.19.0 into venv-ntl (uv, --no-deps; yaml/tqdm already there) · tokenizer files of Qwen/Qwen3.5-9B rev c2022362 (20 MB) ·
#   GGUF i downloads while model i-1 scores (two files at most on disk, 11.4 GB) · sha256 check · nll_h59.py (NF4, bs 8, 256 tok) · delete GGUF.
# Limits: df < 75 % at every step (a download starts only at df < 72 %), GPU wait < 1.5 GB used (max 2h, nvidia-smi absolute path, no pgrep),
#   GPU budget 75 min from the first score start: a model starts only if >= 10 min remain, its --stop_min = min(14, remaining - 4).
#   Downloads <= 6 × 5.7 GB = 34 GB.
# End marker in out/v21/H59/pc/run.log: '== H59 PC DONE <k>/6 models …' or '== H59 PC FAIL: <reason>'.
# Output: out/v21/H59/pc/nll_<key>.npz (about 1 MB each) + nll_<key>.log; S1 pulls them to the server, then judge_h59.py there.
set -u
cd /home/linux/jw/name-that-llm || exit 1
H=analysis_v21/H59_teachers; OUT=out/v21/H59/pc; mkdir -p $OUT; L=$OUT/run.log
[ -f $L ] && mv $L $L.prev$(date +%m%d-%H%M%S)
PY=/home/linux/jw/venv-ntl/bin/python; G=/home/linux/jw/h59_gguf; TOK=/home/linux/jw/models/Qwen3.5-9B-tok; mkdir -p $G
fail() { echo "== H59 PC FAIL: $* ($(date))" >> $L; rm -f $G/*.gguf $G/*.ok $G/*.bad; exit 1; }
pct() { df --output=pcent /home/linux | tail -1 | tr -dc 0-9; }
dfck() { U=$(pct); echo "df ${U}% ($1)" >> $L; [ "$U" -lt 75 ] || fail "disk ${U}% at $1"; }
echo "== H59 PC START $(date) pid $$ git $(git rev-parse --short HEAD)" >> $L
export TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
dfck start
$PY -c "import gguf" 2>/dev/null || /home/linux/.local/bin/uv pip install -q --python $PY --no-deps gguf==0.19.0 >> $L 2>&1 || fail "gguf install"
$PY -c "import gguf, yaml; from gguf import GGUFReader, quants; print('gguf', gguf.__file__)" >> $L 2>&1 || fail "gguf import"
if [ ! -f $TOK/tokenizer.json ]; then
  $PY - "$TOK" >> $L 2>&1 <<'PYEOF' || fail "tokenizer download"
import sys
from huggingface_hub import snapshot_download
snapshot_download('Qwen/Qwen3.5-9B', revision='c202236235762e1c871ad0ccb60c8ee5ba337b9a', local_dir=sys.argv[1],
                  allow_patterns=['tokenizer.json', 'tokenizer_config.json', 'vocab.json', 'config.json', 'LICENSE'])
PYEOF
fi
dl() {   # background: download + sha256 → $G/$1.ok or $G/$1.bad
  local k=$1; read -r REPO REV FILE SHA <<< "$($PY $H/models_h59.py $k)"
  ( T=$(date +%s)
    $PY -c "
import sys; from huggingface_hub import hf_hub_download
p = hf_hub_download('$REPO', '$FILE', revision='$REV', local_dir='$G/$k.d'); print(p)" > $G/$k.dl.log 2>&1 \
      && mv "$G/$k.d/$FILE" $G/$k.gguf && rm -rf $G/$k.d \
      && echo "$SHA  $G/$k.gguf" | sha256sum -c --quiet >> $G/$k.dl.log 2>&1 \
      && echo "$(( $(date +%s) - T ))" > $G/$k.ok || { tail -3 $G/$k.dl.log > $G/$k.bad; rm -rf $G/$k.d $G/$k.gguf; } ) &
}
waitdl() {   # wait for $1.ok (max 20 min)
  local W=$(date +%s)
  while [ ! -f $G/$1.ok ]; do
    [ -f $G/$1.bad ] && return 1
    [ $(( $(date +%s) - W )) -lt 1200 ] || return 1
    sleep 10
  done; return 0
}
KEYS=($($PY -c "import sys; sys.path.insert(0, '$H'); from models_h59 import RUN_ORDER; print(' '.join(RUN_ORDER))"))
rm -f $G/*.ok $G/*.bad
[ "$(pct)" -lt 72 ] || fail "disk $(pct)% before first download (need < 72 %)"
dl ${KEYS[0]}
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
T0=$(date +%s); NDONE=0
for i in "${!KEYS[@]}"; do
  k=${KEYS[$i]}; nk=${KEYS[$((i+1))]:-}
  waitdl $k || { echo "skip $k: download failed/timeout: $(cat $G/$k.bad 2>/dev/null | tr '\n' ' ')" >> $L; [ -n "$nk" ] && [ "$(pct)" -lt 72 ] && dl $nk; continue; }
  echo "$k gguf ok (download+sha $(cat $G/$k.ok) s)" >> $L
  dfck "before $k"
  [ -n "$nk" ] && { if [ "$(pct)" -lt 72 ]; then dl $nk; else echo "prefetch $nk later (disk $(pct)%)" >> $L; fi; }
  EL=$(( ($(date +%s) - T0) / 60 )); REM=$(( 75 - EL ))
  if [ $REM -lt 10 ]; then echo "budget: $EL min used, stop before $k" >> $L; rm -f $G/$k.gguf; break; fi
  SM=$(( REM - 4 < 14 ? REM - 4 : 14 ))
  timeout $(( (SM + 8) * 60 )) env HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 $PY -u $H/nll_h59.py --gguf $G/$k.gguf --name $k --cfg $H/qwen35_9b_config.json \
     --tok $TOK --csv data/name-that-llm/train.csv --ids $H/rows/rows_h59.txt --out $OUT/nll_$k.npz --max_tok 256 --bs 8 --stop_min $SM > $OUT/nll_$k.log 2>&1
  RC=$?; grep -E "loaded|/1561|== H59" $OUT/nll_$k.log | tail -12 >> $L
  rm -f $G/$k.gguf $G/$k.ok
  if [ -n "$nk" ] && [ ! -f $G/$nk.ok ] && [ ! -f $G/$nk.gguf ] && [ ! -d $G/$nk.d ] && [ ! -f $G/$nk.bad ]; then dl $nk; fi
  if [ $RC -eq 3 ]; then fail "sanity (nll/tok > 6) on $k: mapping broken"; fi
  if [ $RC -ne 0 ]; then tail -5 $OUT/nll_$k.log >> $L; echo "model $k rc $RC" >> $L; [ $NDONE -eq 0 ] && [ $i -ge 1 ] && fail "first two models failed"; continue; fi
  NDONE=$((NDONE + 1))
done
wait
rm -rf $G/*.gguf $G/*.d $G/*.ok $G/*.bad; dfck end
[ $NDONE -ge 3 ] || fail "only $NDONE models scored"
echo "== H59 PC DONE $NDONE/6 models $(date) gpu $(( ($(date +%s) - T0) / 60 )) min; out $OUT/nll_*.npz" >> $L
