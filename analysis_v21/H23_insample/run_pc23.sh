#!/usr/bin/env bash
# v21-H23 P0 PC 실행 (S1이 ssh로 띄움):
#   ssh linux@6p-wsl 'cd /home/linux/jw/name-that-llm && git pull -q --ff-only --rebase=false && nohup bash analysis_v21/H23_insample/run_pc23.sh > /dev/null 2>&1 &'
# 무엇: q8v5 fold 어댑터 5벌(f0..f4)로 train 2,699행 L24 특징(A featurize 그대로, H16 feats_q8.py) → plain 머리를
#       in-sample(A, 어댑터와 함께 학습) vs 정직 OOF 특징 LR 다시 맞춤을 B0 fold 행에서 비교(head_oof.py, GPU) + 배포용 머리 저장.
# 입력(이미 PC에 있음, H16/H18): out/v20/H14/adapters_v5/q8v5_f0..f4(sha = analysis_v21/H16_pcprep/adapters_q8v5.sha256),
#       out/v20/H7/kaushik_ref/judge_*/*_oof_B0.npz, /home/linux/jw/models/Qwen3-8B-Base. 받기 0 B.
# 상한: 시작부터 2.5h(GPU 빔 기다림 ≤ 60분 포함; 특징 5벌 약 17 ~ 35분 + 판정 약 10 ~ 20분). df < 75 %.
# 체크포인트: 특징 npy는 어댑터마다 저장(out/v21/H23/feat), feats_info.json이 있으면 특징 단계를 건너뜀 → 다시 띄우면 판정부터.
# 끝 표시: out/v21/H23/run.log의 '== H23 DONE <판정>' 또는 '== H23 FAIL: <까닭>'. 산출물 out/v21/H23/p0/{head_oof.json,feats_info.json,q8v5_oofplain_B0.npz,plain_head_oof_q8v5.npz}.
# 판정 뒤 특징 npy(약 0.9 GB)를 지움.
set -u
cd /home/linux/jw/name-that-llm || exit 1
OUT=out/v21/H23; F=$OUT/feat; P=$OUT/p0; mkdir -p $P $F; L=$OUT/run.log
PY=/home/linux/jw/venv-ntl/bin/python
M=/home/linux/jw/models/Qwen3-8B-Base
AD=out/v20/H14/adapters_v5
CODE=analysis_v21/H23_insample
T0=$(date +%s); HARD=$((T0 + 9000))
fail() { echo "== H23 FAIL: $* ($(date))" >> $L; exit 1; }
echo "== H23 START $(date) pid $$ git $(git rev-parse --short HEAD)" >> $L
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4

U=$(df --output=pcent /home/linux | tail -1 | tr -dc 0-9); echo "df ${U}%" >> $L
[ "$U" -lt 75 ] || fail "disk ${U}%"
( cd $AD && grep -E "q8v5_f[0-4]/" /home/linux/jw/name-that-llm/analysis_v21/H16_pcprep/adapters_q8v5.sha256 | sha256sum -c --quiet ) >> $L 2>&1 || fail "adapter sha256 (서버에서 rsync)"
for n in q14v5 q8v5 ll8v5; do [ -f out/v20/H7/kaushik_ref/judge_$n/${n}_oof_B0.npz ] || fail "B0 npz $n 없음"; done
[ -f $M/model.safetensors.index.json ] || fail "Qwen3-8B-Base 없음"
SMI=/usr/lib/wsl/lib/nvidia-smi; [ -x $SMI ] || SMI=nvidia-smi
gpu_used() { $SMI --query-gpu=memory.used --format=csv,noheader,nounits | head -1 | tr -dc 0-9; }
W0=$(date +%s)
while [ "$(gpu_used)" -ge 1500 ]; do
  [ $(( $(date +%s) - W0 )) -lt 3600 ] || fail "GPU busy $(gpu_used) MiB for 60 min"
  sleep 60
done
echo "gpu used $(gpu_used) MiB (waited $(( ($(date +%s) - W0) / 60 )) min)" >> $L

if [ ! -f $F/feats_info.json ]; then
  rm -rf $OUT/smoke
  timeout 15m $PY -u analysis_v21/H16_pcprep/feats_q8.py --base $M --adapters $AD --train data/name-that-llm/train.csv --out $OUT/smoke --names q8v5_f0 --limit 32 >> $OUT/smoke.log 2>&1 || fail "smoke (smoke.log)"
  grep -E "loaded|q8v5_f0" $OUT/smoke.log | tail -2 >> $L; rm -rf $OUT/smoke
  echo "feats start $(date)" >> $L
  timeout $((HARD - $(date +%s) - 1800)) $PY -u analysis_v21/H16_pcprep/feats_q8.py --base $M --adapters $AD --train data/name-that-llm/train.csv --out $F \
      --names q8v5_f0,q8v5_f1,q8v5_f2,q8v5_f3,q8v5_f4 >> $OUT/feats.log 2>&1 || fail "feats (feats.log)"
  grep -E "q8v5|DONE" $OUT/feats.log | tail -6 >> $L
fi
cp $F/feats_info.json $P/
U=$(df --output=pcent /home/linux | tail -1 | tr -dc 0-9); [ "$U" -lt 75 ] || fail "disk ${U}% after feats"
timeout $((HARD - $(date +%s) - 60)) nice -n 5 $PY -u $CODE/head_oof.py $F $P >> $OUT/judge.log 2>&1 || fail "judge (judge.log)"
grep -E "K0 gate|^\[.*fold|== H23 P0" $OUT/judge.log | cut -c1-900 >> $L
V=$($PY -c "import json;print(json.load(open('$P/head_oof.json'))['verdict'])")
S=$(du -sh $F | cut -f1); rm -rf $F
U=$(df --output=pcent /home/linux | tail -1 | tr -dc 0-9)
echo "== H23 DONE $V $(date) $(( ($(date +%s) - T0) / 60 )) min, df ${U}%, 지움 $F ($S)" >> $L
