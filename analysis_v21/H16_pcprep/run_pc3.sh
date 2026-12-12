#!/usr/bin/env bash
# v21-H16 카드 3 P0 PC 실행 (S1이 ssh로 띄움):
#   ssh linux@6p-wsl 'cd /home/linux/jw/name-that-llm && git pull -q --ff-only --rebase=false && nohup bash analysis_v21/H16_pcprep/run_pc3.sh > /dev/null 2>&1 &'
# 무엇: q8v5 어댑터 6개로 train 2,699행 L24 특징(A featurize 그대로) → gauss 머리를 in-sample(A) vs 정직 OOF 특징으로 맞춰 B0 fold 행에서 비교(CPU).
# 입력(서버가 scp로 넣음): out/v20/H14/adapters_v5/q8v5{,_f0..f4}(sha = analysis_v21/H16_pcprep/adapters_q8v5.sha256), out/v20/H7/kaushik_ref/judge_*/*_oof_B0.npz.
# 상한: 시작부터 2h(특징 6벌 약 20 ~ 40분 + 판정 약 5분). df < 70 %. 특징 npy 1.1GB(out/v21/H16/c3feat, 판정 뒤 지움 — 판정 입력이 나오면 R 삭제 규칙).
# 끝 표시: out/v21/H16/run3.log의 '== H16C3 DONE <판정>' 또는 '== H16C3 FAIL: <까닭>'. 산출물 out/v21/H16/c3/{gauss_oof.json,feats_info.json}.
set -u
cd /home/linux/jw/name-that-llm || exit 1
OUT=out/v21/H16; F=$OUT/c3feat; mkdir -p $OUT/c3 $F; L=$OUT/run3.log
PY=/home/linux/jw/venv-ntl/bin/python
M=/home/linux/jw/models/Qwen3-8B-Base
AD=out/v20/H14/adapters_v5
CODE=analysis_v21/H16_pcprep
T0=$(date +%s); HARD=$((T0 + 7200))
fail() { echo "== H16C3 FAIL: $* ($(date))" >> $L; exit 1; }
echo "== H16C3 START $(date) pid $$ git $(git rev-parse --short HEAD)" >> $L
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4

U=$(df --output=pcent /home/linux | tail -1 | tr -dc 0-9); echo "df ${U}%" >> $L
[ "$U" -lt 70 ] || fail "disk ${U}%"
( cd $AD && sha256sum -c --quiet /home/linux/jw/name-that-llm/$CODE/adapters_q8v5.sha256 ) >> $L 2>&1 || fail "adapter sha256 (서버에서 scp)"
for n in q14v5 q8v5 ll8v5; do [ -f out/v20/H7/kaushik_ref/judge_$n/${n}_oof_B0.npz ] || fail "B0 npz $n 없음"; done
[ -f $M/model.safetensors.index.json ] || fail "Qwen3-8B-Base 없음"
SMI=/usr/lib/wsl/lib/nvidia-smi; [ -x $SMI ] || SMI=nvidia-smi
USED=$($SMI --query-gpu=memory.used --format=csv,noheader,nounits | head -1 | tr -dc 0-9); echo "gpu used ${USED} MiB" >> $L
[ "${USED:-99999}" -lt 1500 ] || fail "GPU busy ${USED} MiB"

if [ ! -f $F/feats_info.json ]; then
  rm -rf $OUT/c3smoke
  timeout 15m $PY -u $CODE/feats_q8.py --base $M --adapters $AD --train data/name-that-llm/train.csv --out $OUT/c3smoke --names q8v5_f0 --limit 32 >> $OUT/c3smoke.log 2>&1 || fail "smoke (c3smoke.log)"
  grep -E "loaded|q8v5_f0" $OUT/c3smoke.log | tail -2 >> $L; rm -rf $OUT/c3smoke
  echo "feats start $(date)" >> $L
  timeout $((HARD - $(date +%s) - 900)) $PY -u $CODE/feats_q8.py --base $M --adapters $AD --train data/name-that-llm/train.csv --out $F >> $OUT/c3feats.log 2>&1 || fail "feats (c3feats.log)"
  grep -E "q8v5|DONE" $OUT/c3feats.log | tail -7 >> $L
fi
cp $F/feats_info.json $OUT/c3/
timeout $((HARD - $(date +%s) - 60)) nice -n 5 $PY -u $CODE/gauss_oof.py $F $OUT/c3 >> $OUT/c3judge.log 2>&1 || fail "judge (c3judge.log)"
grep -E "K0 gate|== H16 card3" $OUT/c3judge.log | cut -c1-700 >> $L
V=$($PY -c "import json;print(json.load(open('$OUT/c3/gauss_oof.json'))['verdict'])")
S=$(du -sh $F | cut -f1); rm -rf $F
U=$(df --output=pcent /home/linux | tail -1 | tr -dc 0-9)
echo "== H16C3 DONE $V $(date) $(( ($(date +%s) - T0) / 60 )) min, df ${U}%, 지움 $F ($S)" >> $L
