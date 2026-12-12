#!/usr/bin/env bash
# v21-H25 gauss 단계 PC 실행 (S1 결정 뒤 S1이 ssh로 띄움; design c5a59eb 3장 (b)):
#   ssh linux@6p-wsl 'cd /home/linux/jw/name-that-llm && git pull -q --ff-only --rebase=false && nohup bash analysis_v21/H25_all/run_pc25.sh > /dev/null 2>&1 &'
# 무엇: q8v5_f0..f4 전체 행 특징(H18S와 같은 feats_q8 호출, 약 17분) → gauss_frame.py(CPU, 약 5분): proxy_all.py와 같은 표본의 gauss 기준 · 후보 점수.
# 상한 1h, df < 70 %, 특징 약 0.9 GB 끝나면 지움. 끝 표시 out/v21/H25/pc.log '== H25PC DONE' / '== H25PC FAIL: <까닭>'.
# 산출물 out/v21/H25/gauss_scores.npz(약 3 MB) → 서버 같은 경로로 복사 → 서버에서 proxy_all.py out/v21/H25/proxy3 --gauss out/v21/H25/gauss_scores.npz
set -u
cd /home/linux/jw/name-that-llm || exit 1
OUT=out/v21/H25; F=$OUT/feat; mkdir -p $OUT $F; L=$OUT/pc.log
PY=/home/linux/jw/venv-ntl/bin/python; M=/home/linux/jw/models/Qwen3-8B-Base; AD=out/v20/H14/adapters_v5
T0=$(date +%s); HARD=$((T0 + 3600))
fail() { echo "== H25PC FAIL: $* ($(date))" >> $L; rm -rf $F; exit 1; }
echo "== H25PC START $(date) pid $$ git $(git rev-parse --short HEAD)" >> $L
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
U=$(df --output=pcent /home/linux | tail -1 | tr -dc 0-9); echo "df ${U}%" >> $L; [ "$U" -lt 70 ] || fail "disk ${U}%"
( cd $AD && sha256sum -c --quiet /home/linux/jw/name-that-llm/analysis_v21/H16_pcprep/adapters_q8v5.sha256 ) >> $L 2>&1 || fail "adapter sha256"
for n in q14v5 q8v5 ll8v5; do [ -f out/v20/H7/kaushik_ref/judge_$n/${n}_oof_B0.npz ] || fail "B0 npz $n 없음"; done
SMI=/usr/lib/wsl/lib/nvidia-smi; [ -x $SMI ] || SMI=nvidia-smi
USED=$($SMI --query-gpu=memory.used --format=csv,noheader,nounits | head -1 | tr -dc 0-9); echo "gpu used ${USED} MiB" >> $L; [ "${USED:-99999}" -lt 1500 ] || fail "GPU busy ${USED} MiB"
timeout $((HARD - $(date +%s) - 900)) $PY -u analysis_v21/H16_pcprep/feats_q8.py --base $M --adapters $AD --train data/name-that-llm/train.csv --out $F \
  --names q8v5_f0,q8v5_f1,q8v5_f2,q8v5_f3,q8v5_f4 >> $OUT/feats.log 2>&1 || fail "feats (feats.log)"
grep -E "q8v5|DONE" $OUT/feats.log | tail -6 >> $L
timeout $((HARD - $(date +%s) - 60)) nice -n 5 $PY -u analysis_v21/H25_all/gauss_frame.py $F $OUT/gauss_scores.npz >> $OUT/gauss_run.log 2>&1 || fail "gauss (gauss_run.log)"
grep -E "== H25 GAUSS" $OUT/gauss_run.log >> $L
S=$(du -sh $F | cut -f1); rm -rf $F
echo "== H25PC DONE $(sha256sum $OUT/gauss_scores.npz | cut -c1-16) $(date) $(( ($(date +%s) - T0) / 60 )) min, 지움 $F ($S)" >> $L
