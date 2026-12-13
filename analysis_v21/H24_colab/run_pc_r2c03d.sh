#!/usr/bin/env bash
# v21-H24 카드 R2C-03d PC(S1 10:3x): atlas_pc_disc.py — 판별 목적(Claude 5 source 평균 우도 ÷ τ 0.03의 5-way CE)으로 B 묶음 v/o Δb 학습(1,000글 × 5 source A 캐시, seed 1, lr 1e-4, 30분)
# → Claude 1,121행 다시 점수. Colab l(전 층 v/o + Δcontrol, seed 0, lr 1e-4)과 짝; 판정 judge_r2c03.py 그대로(문턱 design d06b468).
# S1 띄우기:
#   ssh linux@6p-wsl 'cd /home/linux/jw/name-that-llm && git pull -q --ff-only --rebase=false && nohup bash analysis_v21/H24_colab/run_pc_r2c03d.sh > /dev/null 2>&1 &'
# 끝 표시: out/v21/H24/r2c03/pcd/run.log 의 '== R2C03PCD DONE' 또는 '== R2C03PCD FAIL: <까닭>'. 산출 out/v21/H24/r2c03/pcd/{claude_pcd.npy, meta.json}
# 입력(서버 scp, git 밖): out/v21/H24/atlas/{atl8_stage1.safetensors, atl_ref16_t4.npz, rows_ref.npy, rows_claude.npy}, out/v21/H24/r2c03/h46_claude.parquet
# 상한: GPU 빈 뒤 2h(timeout), 디스크 추가 ≈ 0, RAM: 모델 16GB + A 캐시 ≈ 4GB(3,000글 × 256토큰).
set -u
cd /home/linux/jw/name-that-llm || exit 1
A=out/v21/H24/atlas; OUT=out/v21/H24/r2c03/pcd; mkdir -p $OUT; L=$OUT/run.log
PY=/home/linux/jw/venv-ntl/bin/python; SMI=/usr/lib/wsl/lib/nvidia-smi; [ -x $SMI ] || SMI=nvidia-smi
M=/home/linux/jw/models/Qwen3-8B-Base
fail() { echo "== R2C03PCD FAIL: $* ($(date))" >> $L; exit 1; }
echo "== R2C03PCD START $(date) pid $$ git $(git rev-parse --short HEAD)" >> $L
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
# GPU 빌 때까지(최대 6h): 메모리 < 1500 MiB ∧ 다른 venv-ntl python 없음(이 스크립트는 bash라 안 걸림), 2분 잇달아
W0=$(date +%s); FREE=0
while :; do
  USED=$($SMI --query-gpu=memory.used --format=csv,noheader,nounits | head -1 | tr -dc 0-9)
  OTHER=$(pgrep -u "$(id -u)" -f "venv-ntl/bin/python" | grep -vx "$$" | wc -l)
  if [ "${USED:-99999}" -lt 1500 ] && [ "$OTHER" -eq 0 ]; then FREE=$((FREE + 1)); else FREE=0; fi
  [ $FREE -ge 2 ] && break
  [ $(( $(date +%s) - W0 )) -gt $((6 * 3600)) ] && fail "GPU 6h 동안 안 빔 (${USED} MiB)"
  [ $(( ($(date +%s) - W0) % 300 )) -lt 60 ] && echo "wait GPU ${USED} MiB, other py ${OTHER} $(date +%H:%M)" >> $L
  sleep 60
done
echo "gpu free ${USED} MiB $(date)" >> $L
T0=$(date +%s)
U=$(df --output=pcent / | tail -1 | tr -dc 0-9); echo "df ${U}%" >> $L; [ "$U" -lt 75 ] || fail "disk ${U}%"
chk() { [ "$(sha256sum $1 2>/dev/null | cut -d' ' -f1)" = "$2" ] || fail "sha256 $1"; }
chk data/name-that-llm/train.csv 40a22ce8d88c5f46feb4637a099db815bef5f713ffe53e89dbe1b7b21de77707
chk $A/atl8_stage1.safetensors bfc1d332c72602c685c81e0325d37f5936d7ed8943cc5bf5ba6be9b69e14c37a
chk $A/atl_ref16_t4.npz 1acf6b396870d8f8c6184c2d12cc518954ad687172b8424eacde330dccc27b7f
[ -f $M/model.safetensors.index.json ] || fail "no $M"
free -g | head -2 >> $L
chk out/v21/H24/r2c03/h46_claude.parquet d820ff51a4c0b45891fd40b23b4db6db1651c36c3d92341e87dee2e2b7ed9e88
timeout $((120 * 60)) $PY -u analysis_v21/H24_colab/atlas_pc_disc.py --base $M --state $A/atl8_stage1.safetensors --train_csv data/name-that-llm/train.csv \
  --h46 out/v21/H24/r2c03/h46_claude.parquet --rows $A/rows_claude.npy --ref $A/atl_ref16_t4.npz --ref_rows $A/rows_ref.npy --out $OUT --train_min 30 >> $OUT/main.log 2>&1
RC=$?; echo "exit $RC $(date)" >> $L; grep -E "GATE|dev acc|A cache|train done|R2C03PCD_DONE|Error|step [0-9]*00 " $OUT/main.log | cut -c1-400 >> $L
[ $RC -eq 0 ] && [ -f $OUT/claude_pcd.npy ] || fail "rc $RC (main.log)"
( cd $OUT && md5sum *.npy ) >> $L
echo "== R2C03PCD DONE $(date) $(( ($(date +%s) - T0) / 60 )) min" >> $L
