#!/usr/bin/env bash
# v21-H18 안정성 P0 PC 실행 (S1이 ssh로 띄움):
#   ssh linux@6p-wsl 'cd /home/linux/jw/name-that-llm && git pull -q --ff-only --rebase=false && nohup bash analysis_v21/H18_q8oof/run_pc18s.sh > /dev/null 2>&1 &'
# 무엇: q8v5_f0..f4 전체 행 특징(H16 run_pc3과 같은 feats_q8, 약 17분) → gauss_stab.py(CPU, 약 15 ~ 25분): H16 카드 3 판정을 반복 20번 · 프롬프트 군집 bootstrap · m 2/3/6 · W_G 0.05/0.073/0.15 · cfg d64/d256/sp0.5로 다시 잼.
# 상한 1.5h, df < 70 %, 특징 0.9GB 끝나면 지움. 끝 표시 out/v21/H18/stab.log '== H18S DONE <판정>' / '== H18S FAIL: <까닭>'. 산출물 out/v21/H18/stab/gauss_stab.json.
set -u
cd /home/linux/jw/name-that-llm || exit 1
OUT=out/v21/H18; F=$OUT/sfeat; mkdir -p $OUT/stab $F; L=$OUT/stab.log
PY=/home/linux/jw/venv-ntl/bin/python; M=/home/linux/jw/models/Qwen3-8B-Base; AD=out/v20/H14/adapters_v5
T0=$(date +%s); HARD=$((T0 + 5400))
fail() { echo "== H18S FAIL: $* ($(date))" >> $L; rm -rf $F; exit 1; }
echo "== H18S START $(date) pid $$ git $(git rev-parse --short HEAD)" >> $L
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
U=$(df --output=pcent /home/linux | tail -1 | tr -dc 0-9); echo "df ${U}%" >> $L; [ "$U" -lt 70 ] || fail "disk ${U}%"
( cd $AD && sha256sum -c --quiet /home/linux/jw/name-that-llm/analysis_v21/H16_pcprep/adapters_q8v5.sha256 ) >> $L 2>&1 || fail "adapter sha256"
for n in q14v5 q8v5 ll8v5; do [ -f out/v20/H7/kaushik_ref/judge_$n/${n}_oof_B0.npz ] || fail "B0 npz $n 없음"; done
SMI=/usr/lib/wsl/lib/nvidia-smi; [ -x $SMI ] || SMI=nvidia-smi
USED=$($SMI --query-gpu=memory.used --format=csv,noheader,nounits | head -1 | tr -dc 0-9); echo "gpu used ${USED} MiB" >> $L; [ "${USED:-99999}" -lt 1500 ] || fail "GPU busy ${USED} MiB"
timeout $((HARD - $(date +%s) - 1800)) $PY -u analysis_v21/H16_pcprep/feats_q8.py --base $M --adapters $AD --train data/name-that-llm/train.csv --out $F \
  --names q8v5_f0,q8v5_f1,q8v5_f2,q8v5_f3,q8v5_f4 >> $OUT/sfeats.log 2>&1 || fail "feats (sfeats.log)"
grep -E "q8v5|DONE" $OUT/sfeats.log | tail -6 >> $L
timeout $((HARD - $(date +%s) - 60)) nice -n 5 $PY -u analysis_v21/H18_q8oof/gauss_stab.py $F $OUT/stab >> $OUT/stab_run.log 2>&1 || fail "stab (stab_run.log)"
grep -E "^main\|m3|== H18 STAB" $OUT/stab_run.log | cut -c1-400 >> $L
V=$($PY -c "import json;print(json.load(open('$OUT/stab/gauss_stab.json'))['verdict'])")
S=$(du -sh $F | cut -f1); rm -rf $F
echo "== H18S DONE $V $(date) $(( ($(date +%s) - T0) / 60 )) min, 지움 $F ($S)" >> $L
