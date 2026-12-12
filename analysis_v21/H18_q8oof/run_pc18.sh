#!/usr/bin/env bash
# v21-H18 PC 실행 (S1이 ssh로 띄움):
#   ssh linux@6p-wsl 'cd /home/linux/jw/name-that-llm && git pull -q --ff-only --rebase=false && nohup bash analysis_v21/H18_q8oof/run_pc18.sh > /dev/null 2>&1 &'
# 무엇: q8v5_f0..f4는 자기 B0 fold 행만(정직 OOF), full은 모든 행 특징(A featurize, fp16) → CPU에서 prm_q8v5_oof.npz 맞춤 + PC 대 T4(H11 prm) 점검.
# 입력: out/v20/H14/adapters_v5/q8v5*(H16 때 넣음, sha 점검), out/v20/H7/kaushik_ref/judge_q8v5/q8v5_oof_B0.npz, out/v21/H11/ds/{prm_q8v5.npz,trpre_manifest.json}(서버가 scp).
# 상한 1h(특징 약 7분 + fit 약 2분). df < 70 %. 특징 npy(약 1.1GB)는 끝나면 지움. 끝 표시 out/v21/H18/run.log '== H18 DONE <점검>' / '== H18 FAIL: <까닭>'.
# 산출물 out/v21/H18/{prm_q8v5_oof.npz,oof_prm.json,feats_info.json}.
set -u
cd /home/linux/jw/name-that-llm || exit 1
OUT=out/v21/H18; F=$OUT/feat; mkdir -p $OUT $F; L=$OUT/run.log
PY=/home/linux/jw/venv-ntl/bin/python; M=/home/linux/jw/models/Qwen3-8B-Base; AD=out/v20/H14/adapters_v5
T0=$(date +%s); HARD=$((T0 + 3600))
fail() { echo "== H18 FAIL: $* ($(date))" >> $L; rm -rf $F; exit 1; }
echo "== H18 START $(date) pid $$ git $(git rev-parse --short HEAD)" >> $L
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
U=$(df --output=pcent /home/linux | tail -1 | tr -dc 0-9); echo "df ${U}%" >> $L; [ "$U" -lt 70 ] || fail "disk ${U}%"
( cd $AD && sha256sum -c --quiet /home/linux/jw/name-that-llm/analysis_v21/H16_pcprep/adapters_q8v5.sha256 ) >> $L 2>&1 || fail "adapter sha256"
[ "$(sha256sum out/v21/H11/ds/prm_q8v5.npz | cut -d' ' -f1)" = "f6d6efd90f755844344a990989555b8af3c4d9f28bbb63f1111d7c93987fb482" ] || fail "T4 prm sha (서버에서 scp)"
[ -f out/v20/H7/kaushik_ref/judge_q8v5/q8v5_oof_B0.npz ] || fail "B0 npz 없음"
SMI=/usr/lib/wsl/lib/nvidia-smi; [ -x $SMI ] || SMI=nvidia-smi
USED=$($SMI --query-gpu=memory.used --format=csv,noheader,nounits | head -1 | tr -dc 0-9); echo "gpu used ${USED} MiB" >> $L; [ "${USED:-99999}" -lt 1500 ] || fail "GPU busy ${USED} MiB"
timeout $((HARD - $(date +%s) - 600)) $PY -u analysis_v21/H16_pcprep/feats_q8.py --base $M --adapters $AD --train data/name-that-llm/train.csv --out $F \
  --fold_npz out/v20/H7/kaushik_ref/judge_q8v5/q8v5_oof_B0.npz >> $OUT/feats.log 2>&1 || fail "feats (feats.log)"
grep -E "q8v5|DONE" $OUT/feats.log | tail -7 >> $L; cp $F/feats_info.json $OUT/
timeout $((HARD - $(date +%s) - 60)) nice -n 5 $PY -u analysis_v21/H18_q8oof/oof_prm.py $F out/v21/H11/ds $OUT >> $OUT/prm.log 2>&1 || fail "prm (prm.log)"
grep "== H18 PRM" $OUT/prm.log | cut -c1-900 >> $L
V=$($PY -c "import json;print(json.load(open('$OUT/oof_prm.json'))['pc_t4_check'])")
S=$(du -sh $F | cut -f1); rm -rf $F
echo "== H18 DONE $V $(date) $(( ($(date +%s) - T0) / 60 )) min, 지움 $F ($S)" >> $L
