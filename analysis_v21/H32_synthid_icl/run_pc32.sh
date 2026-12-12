#!/usr/bin/env bash
# v21-H32 K4 PC 실행(S1이 ssh로 띄움, v21-H21이 GPU를 놓은 뒤):
#   (서버) tools/workflow/wsl_sync.sh push out/v21/H32/k4/icl_plan.json   # 행 · 예시 id만(글 없음)
#   ssh linux@6p-wsl 'cd /home/linux/jw/name-that-llm && git pull -q --ff-only --rebase=false && nohup bash analysis_v21/H32_synthid_icl/run_pc32.sh > /dev/null 2>&1 &'
# 무엇(design.md K4): Qwen3-8B-Base NF4로 fold 0 무리 행 조건부 우도 — ① 저마진 69행 팔 A → ② U → ③ 팔 B → ④ 나머지 무리 행 팔 A. 학습 0.
# 상한 60분(스크립트 안 시간 가드 55분, 끝난 열까지 저장). df < 80 %. GPU < 1.5GB가 될 때까지 기다림(최대 3h, H21 끝 대기).
# 끝 표시 out/v21/H32/k4/run.log '== H32 ICL DONE …' / '== H32 FAIL: <까닭>'. 산출물 out/v21/H32/k4/icl_scores.npz → 서버 judge_k4.py.
set -u
cd /home/linux/jw/name-that-llm || exit 1
OUT=out/v21/H32/k4; mkdir -p $OUT; L=$OUT/run.log
PY=/home/linux/jw/venv-ntl/bin/python; M=/home/linux/jw/models/Qwen3-8B-Base
fail() { echo "== H32 FAIL: $* ($(date))" >> $L; exit 1; }
echo "== H32 START $(date) pid $$ git $(git rev-parse --short HEAD)" >> $L
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4
U=$(df --output=pcent /home/linux | tail -1 | tr -dc 0-9); echo "df ${U}%" >> $L; [ "$U" -lt 80 ] || fail "disk ${U}%"
[ -f $M/config.json ] && [ "$(ls $M/*.safetensors 2>/dev/null | wc -l)" -ge 5 ] || fail "Qwen3-8B-Base 없음 ($M)"
[ -f $OUT/icl_plan.json ] || fail "icl_plan.json 없음 (서버에서 wsl_sync push)"
[ -f data/name-that-llm/train.csv ] || fail "train.csv 없음"
SMI=/usr/lib/wsl/lib/nvidia-smi; [ -x $SMI ] || SMI=nvidia-smi   # nohup 셸 PATH에 nvidia-smi 없음(05:39 첫 띄움이 여기서 멈춤)
W0=$(date +%s)
while :; do
  G=$($SMI --query-gpu=memory.used --format=csv,noheader,nounits | head -1 | tr -dc 0-9)
  [ "${G:-99999}" -lt 1500 ] && break
  [ $(( $(date +%s) - W0 )) -gt 10800 ] && fail "GPU 3h 동안 안 비었음 (${G} MiB)"
  sleep 60
done
echo "GPU free after $(( $(date +%s) - W0 ))s; sha config $(sha256sum $M/config.json | cut -c1-16)" >> $L
timeout 62m $PY -u analysis_v21/H32_synthid_icl/icl_lik.py --model $M --csv data/name-that-llm/train.csv --plan $OUT/icl_plan.json \
  --out $OUT/icl_scores.npz --budget_min 55 --bs 4 >> $L 2>&1
RC=$?
[ $RC -eq 0 ] && [ -f $OUT/icl_scores.npz ] || fail "icl_lik exit $RC"
echo "== H32 EXIT 0 $(date) df $(df --output=pcent /home/linux | tail -1)" >> $L
