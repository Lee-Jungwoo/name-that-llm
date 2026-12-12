#!/usr/bin/env bash
# v21-H16 카드 1 P0 PC 실행 (S1이 ssh로 띄움):
#   ssh linux@6p-wsl 'cd /home/linux/jw/name-that-llm && git pull -q --ff-only --rebase=false && nohup bash analysis_v21/H16_pcprep/run_pc.sh > /dev/null 2>&1 &'
# 무엇: Qwen3-8B-Base를 A q8v5 꼴(keep 24)로 올릴 때 안 쓰는 층(24 ~ 35 · lm_head)을 디스크에서 읽는지 잼.
#   keep 사본 만들기(약 10.5GB, 끝나면 지움) → page cache 비우기 → 원판 · 사본을 번갈아 2번씩 차갑게 올림(새 프로세스) → judge.
# 상한: 시작부터 1h(GPU는 올리기 + 4글 특징만, 약 10분 안). df < 70 % 확인, 사본 뒤 75 % 넘으면 지우고 멈춤. 체크포인트 없음(다시 띄우면 처음부터, 약 25분).
# 끝 표시: out/v21/H16/run.log의 '== H16 DONE <판정>' 또는 '== H16 FAIL: <까닭>'. 산출물 out/v21/H16/{build.json,load_*.json,feat_*.npy,verdict.json}.
set -u
cd /home/linux/jw/name-that-llm || exit 1
OUT=out/v21/H16; mkdir -p $OUT; L=$OUT/run.log
PY=/home/linux/jw/venv-ntl/bin/python
M=/home/linux/jw/models/Qwen3-8B-Base
TR=/home/linux/jw/scratch_h16/q8keep24
CODE=analysis_v21/H16_pcprep
T0=$(date +%s); HARD=$((T0 + 3600))
cleanup() { rm -rf /home/linux/jw/scratch_h16; }
fail() { echo "== H16 FAIL: $* ($(date))" >> $L; cleanup; exit 1; }
trap cleanup EXIT
echo "== H16 START $(date) pid $$ git $(git rev-parse --short HEAD)" >> $L
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2

U=$(df --output=pcent /home/linux | tail -1 | tr -dc 0-9); echo "df ${U}%" >> $L
[ "$U" -lt 70 ] || fail "disk ${U}%"
[ -f $M/model.safetensors.index.json ] || fail "Qwen3-8B-Base 없음 ($M)"
[ -f data/name-that-llm/train.csv ] || fail "train.csv 없음"
SMI=/usr/lib/wsl/lib/nvidia-smi; [ -x $SMI ] || SMI=nvidia-smi
USED=$($SMI --query-gpu=memory.used --format=csv,noheader,nounits | head -1 | tr -dc 0-9); echo "gpu used ${USED} MiB" >> $L
[ "${USED:-99999}" -lt 1500 ] || fail "GPU busy ${USED} MiB"
rm -f $OUT/load_*.json $OUT/feat_*.npy $OUT/verdict.json

rm -rf $TR; mkdir -p $TR
timeout 20m $PY -u $CODE/trunc_probe.py build --base $M --keep 24 --out $TR >> $OUT/probe.log 2>&1 || fail "build (probe.log)"
cp $TR/h16_build.json $OUT/build.json; tail -1 $OUT/probe.log >> $L
U=$(df --output=pcent /home/linux | tail -1 | tr -dc 0-9); echo "df after build ${U}% $(date)" >> $L
[ "$U" -lt 75 ] || fail "disk after build ${U}%"

for rep in 1 2; do
  for k in orig trunc; do
    [ $(date +%s) -lt $((HARD - 300)) ] || fail "1h 상한"
    P=$M; [ $k = trunc ] && P=$TR
    $PY -u $CODE/trunc_probe.py evict $M $TR >> $OUT/probe.log 2>&1 || fail "evict"
    timeout 15m $PY -u $CODE/trunc_probe.py load --path $P --keep 24 --out $OUT/load_${k}_${rep}.json \
      --feat $OUT/feat_${k}_${rep}.npy --train data/name-that-llm/train.csv >> $OUT/probe.log 2>&1 || fail "load $k $rep (probe.log)"
    $PY -c "import json;r=json.load(open('$OUT/load_${k}_${rep}.json'));print('$k $rep',r['device'],r['load_s'],'s',round(r['read_bytes']/2**30,2),'GiB',r['param_sha256'][:12],r.get('feat_sha256','')[:12])" >> $L
  done
done
$PY $CODE/judge_h16.py $OUT >> $L 2>&1 || fail "judge"
V=$($PY -c "import json;print(json.load(open('$OUT/verdict.json'))['verdict'])")
cleanup
U=$(df --output=pcent /home/linux | tail -1 | tr -dc 0-9)
echo "== H16 DONE $V $(date) $(( ($(date +%s) - T0) / 60 )) min, df ${U}% (사본 지움)" >> $L
