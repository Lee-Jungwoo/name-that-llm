#!/usr/bin/env bash
# v21-H54 K4 PC 3060 (R2C-03d 뒤): K2와 같은 길(27B 베이스 LoRA 끔 중간층 pooled)을 Claude · GLM · Kimi · Qwen 무리 행(참 라벨 ∪ Cq top1, 1,394행)에.
# S1이 ssh로 띄움:
#   ssh linux@6p-wsl 'cd /home/linux/jw/name-that-llm && git pull -q --ff-only --rebase=false && nohup bash analysis_v21/H54_cqerr/run_pc54.sh > /dev/null 2>&1 &'
# 베이스 = PC에 남은 greghavens/Qwen3.8-27B-bnb-4bit rev 26157380(H37, sha256 재확인), 설정 = out/v21/H37/pc_in/bundle_config.json(H37 scp, sha 520fd0d2…).
# 제한: df < 80 %, GPU 1.5 GB 아래 기다림 최대 2h, 특징 하드 1.5h. 토막(약 15 GB)은 끝에 지움, 베이스는 남김.
# 끝 표시(out/v21/H54/pc/run.log): '== H54 PC DONE …' 또는 '== H54 PC FAIL: <까닭>'. 결과 out/v21/H54/pc/feat_ck.npz(약 0.2 GB) → 서버 out/v21/H54/feat/.
set -u
cd /home/linux/jw/name-that-llm || exit 1
OUT=out/v21/H54/pc; mkdir -p $OUT; L=$OUT/run.log
PY=/home/linux/jw/venv-ntl/bin/python; M=/home/linux/jw/models/Qwen3.8-27B-bnb-4bit; PARTS=/home/linux/jw/h54_parts; CFG=out/v21/H37/pc_in/bundle_config.json
fail() { echo "== H54 PC FAIL: $* ($(date))" >> $L; rm -rf $PARTS; exit 1; }
dfck() { U=$(df --output=pcent /home/linux | tail -1 | tr -dc 0-9); echo "df ${U}% ($1)" >> $L; [ "$U" -lt 80 ] || fail "disk ${U}% at $1"; }
echo "== H54 PC START $(date) pid $$ git $(git rev-parse --short HEAD)" >> $L
export TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
dfck start
echo "520fd0d23659ad894485410b373e6eef2a6f40fb1c67d792a03c213d2597a4e8  $CFG" | sha256sum -c --quiet >> $L 2>&1 || fail "bundle_config sha256"
( cd $M && sha256sum -c --quiet /home/linux/jw/name-that-llm/analysis_v21/H37_q38r/greghavens_shards.sha256 ) >> $L 2>&1 || fail "base shard sha256 (베이스 없음/바뀜)"
U=$(df --output=pcent /home/linux | tail -1 | tr -dc 0-9); [ "$U" -lt 72 ] || fail "disk ${U}% before 15 GB parts (need < 72 %)"
rm -rf $PARTS
timeout 1800 $PY -I analysis_v21/H37_q38r/q38r_split.py make --base $M --config $CFG --out $PARTS >> $L 2>&1 || fail "make parts"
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
timeout 5400 $PY -u analysis_v21/H54_cqerr/feat_h54.py --halves $PARTS --code analysis_v21/H37_q38r --train data/name-that-llm/train.csv \
  --ids analysis_v21/H54_cqerr/rows/rows_h54_ck.txt --tokenizer $M --out $OUT/feat_ck.npz --bs 4 --max-len 256 > $OUT/feat.log 2>&1 \
  || { tail -5 $OUT/feat.log >> $L; fail "feat (feat.log)"; }
grep -E "info|== H54 FEAT" $OUT/feat.log >> $L
rm -rf $PARTS; dfck end
echo "== H54 PC DONE $(date) feat $(( ($(date +%s) - T0) / 60 )) min; parts deleted, base kept at $M" >> $L
