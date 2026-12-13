#!/usr/bin/env bash
# v21-H55 PC P0: honest OOF of public LoRA24 fold adapters (mathleteutd/ntl-two-stage-lora24-members-q8-glm9, licence "other":
#   adapters inherit the base licences — Qwen3-8B-Base Apache-2.0, GLM-4-9B-0414 MIT). One member per run (about 1h each):
#   MEMBER=q8v7   base /home/linux/jw/models/Qwen3-8B-Base (already on the PC), keep 24, no download
#   MEMBER=glm9v3 base zai-org/GLM-4-9B-0414 rev 645b8482 (MIT), only shards 1-2 (embed + layers 0-19, about 10 GB; keep 20 reads layers <= 20),
#                 index trimmed to the shards present. = lucasboesen glm4_9b_trunc25 source (trunc_info: zai-org/GLM-4-9B-0414, fp16 cast)
# S1 launches by ssh after pushing the adapters (server: tools/workflow/wsl_sync.sh push out/v21/H55/pc_in/<MEMBER>_f0 … _f4 out/v21/H55/pc_in/SHA256SUMS_<MEMBER>):
#   ssh linux@6p-wsl 'cd /home/linux/jw/name-that-llm && git pull -q --ff-only --rebase=false && nohup bash analysis_v21/H55_foldoof/run_pc55.sh q8v7 > /dev/null 2>&1 &'
# Probe: probe_l24.py (v20-H7 probe_v5 = A l24_predict copy; meta.json cfg; v21-H57: whole keep-24 fp16 body on cuda:0, feats_q8 load), 5 adapters x 2,699 train rows in 4 quarters
#   (20 units, a log line + npz save per unit = the 4+ mid checks). Time guard: --stop_h 1.0 from the probe start (npz keeps finished quarters;
#   judge needs >= 2 full quarters). Limits: df < 80 % at every step, GPU wait < 1.5 GB used (max 2h), hard timeout 1.25h for the probe.
# End marker in out/v21/H55/pc/run_<MEMBER>.log: '== H55 PC DONE <MEMBER> <units>/20 …' or '== H55 PC FAIL <MEMBER>: <reason>'.
# Output: out/v21/H55/pc/<MEMBER>_lp.npz (about 1 MB; S1 pulls it to the server, then judge.py + measure_h55.py there).
set -u
MEMBER=${1:-q8v7}
cd /home/linux/jw/name-that-llm || exit 1
OUT=out/v21/H55/pc; IN=out/v21/H55/pc_in; mkdir -p $OUT; L=$OUT/run_${MEMBER}.log
# v21-H57: keep an earlier attempt's logs/npz under a time suffix so the end marker in $L is this run's only
for f in $L $OUT/probe_${MEMBER}.log $OUT/${MEMBER}_lp.npz; do [ -f $f ] && mv $f $f.prev$(date +%m%d-%H%M%S); done
PY=/home/linux/jw/venv-ntl/bin/python
fail() { echo "== H55 PC FAIL ${MEMBER}: $* ($(date))" >> $L; exit 1; }
dfck() { U=$(df --output=pcent /home/linux | tail -1 | tr -dc 0-9); echo "df ${U}% ($1)" >> $L; [ "$U" -lt 80 ] || fail "disk ${U}% at $1"; }
echo "== H55 PC START ${MEMBER} $(date) pid $$ git $(git rev-parse --short HEAD)" >> $L
export TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 NTL_PIPE_WORKERS=1
dfck start
( cd $IN && sha256sum -c --quiet SHA256SUMS_${MEMBER} ) >> $L 2>&1 || fail "pc_in sha256 (server push)"
AD=$(for k in 0 1 2 3 4; do printf '%s,' "$IN/${MEMBER}_f$k"; done); AD=${AD%,}
case $MEMBER in
  q8v7) M=/home/linux/jw/models/Qwen3-8B-Base; [ -f $M/config.json ] || fail "no $M" ;;
  glm9v3)
    M=/home/linux/jw/models/GLM-4-9B-0414-s12; REV=645b8482494e31b6b752272bf7f7f273ef0f3caf
    if [ ! -f $M/H55_TRIMMED ]; then
      U=$(df --output=pcent /home/linux | tail -1 | tr -dc 0-9); [ "$U" -lt 72 ] || fail "disk ${U}% before a 10 GB download (need < 72 %)"
      timeout 3600 $PY - "$M" "$REV" >> $L 2>&1 <<'EOF' || fail "HF download / index trim"
import sys, time, json, os
from huggingface_hub import snapshot_download
t = time.time(); M, REV = sys.argv[1], sys.argv[2]
snapshot_download('zai-org/GLM-4-9B-0414', revision=REV, local_dir=M, max_workers=4,
                  allow_patterns=['model-00001-of-00004.safetensors', 'model-00002-of-00004.safetensors', 'model.safetensors.index.json', 'config.json',
                                  'tokenizer.json', 'tokenizer_config.json', 'special_tokens_map.json', 'generation_config.json', 'LICENSE'])
ix = json.load(open(f'{M}/model.safetensors.index.json'))
keep = {k: v for k, v in ix['weight_map'].items() if os.path.exists(f'{M}/{v}')}
dropped = len(ix['weight_map']) - len(keep); ix['weight_map'] = keep
json.dump(ix, open(f'{M}/model.safetensors.index.json', 'w'), indent=1)
open(f'{M}/H55_TRIMMED', 'w').write(f'rev {REV}; index trimmed to shards 1-2, dropped {dropped} keys (layers >= 20 only matter for keep <= 20)\n')
print('downloaded + trimmed', M, round(time.time() - t), 's, dropped keys', dropped)
EOF
    fi ;;
  *) fail "unknown member" ;;
esac
echo "base ok: $M" >> $L
dfck "after base"
# wait for the GPU (< 1.5 GB used), max 2h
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
timeout 4500 $PY -u analysis_v21/H55_foldoof/probe_l24.py --data data/name-that-llm --out $OUT --t0 $T0 --stop_h 1.0 --quarters 4 \
  --model_path $M --adapters "$AD" --name $MEMBER --bs 4 --device cuda:0 >> $OUT/probe_${MEMBER}.log 2>&1 || { tail -5 $OUT/probe_${MEMBER}.log >> $L; fail "probe (probe_${MEMBER}.log)"; }
grep -E "quarter|== H55 PROBE" $OUT/probe_${MEMBER}.log | tail -21 >> $L
V=$($PY -c "import numpy as np;d=np.load('$OUT/${MEMBER}_lp.npz');print(int(d['done'].sum()), 'quarters_full', int(d['done'].all(0).sum()), 'stopped', repr(str(d['stopped'])))")
dfck end
echo "== H55 PC DONE ${MEMBER} ${V} $(date) $(( ($(date +%s) - T0) / 60 )) min probe; out $OUT/${MEMBER}_lp.npz" >> $L
