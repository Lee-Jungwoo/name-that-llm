#!/usr/bin/env bash
# 실험 14-H12 CPU 작업 (expq cpu). 저장소 루트에서 실행합니다. 결과는 out/v14/H12/ (git 제외), 로그는 analysis_v14/H12_lora_s1b_clean/logs/.
#
#   bash analysis_v14/H12_lora_s1b_clean/run_h12.sh data       add → check → sample → p0 (design 2·3·5장)            끝 "### H12 data 끝"
#   bash analysis_v14/H12_lora_s1b_clean/run_h12.sh p0ref      5장 참고: 풀 전체 T·G 쌍 AUC (판정 무관)                 끝 "### H12 p0ref 끝"
#   bash analysis_v14/H12_lora_s1b_clean/run_h12.sh selftest   노트북·실행 사본 생성, CPU smoke, 평가 R1~R5 + selftest   끝 "### H12 eval 끝"
#   bash analysis_v14/H12_lora_s1b_clean/run_h12.sh interim    중간 평가: H12 − V11만 (C0·H12r 없이, design 7장 중간 멈춤) 끝 "### H12 eval 끝"
#   bash analysis_v14/H12_lora_s1b_clean/run_h12.sh siminterim G2 시뮬레이션 H12 − V11만 (VM 2 안 함, S2 결정)        끝 "### H12 eval 끝"
#   bash analysis_v14/H12_lora_s1b_clean/run_h12.sh            본 평가: h12_eval + sim_h12 (V11·C0·H12·H12r)             끝 "### H12 eval 끝"
# 실패하면 "### H12 eval 실패"(평가 모드) 또는 "### H12 실패"(data·p0ref)를 찍습니다.
set -euo pipefail
cd "$(dirname "$0")/../.."
H=analysis_v14/H12_lora_s1b_clean
L=$H/logs
PY=".venv/bin/python -I -W ignore"
MODE=${1:-run}
mkdir -p "$L" out/v14/H12
stamp() { echo "### $(date '+%F %T') $*"; }
case $MODE in data|p0ref|kds) FAILMSG="### H12 실패";; *) FAILMSG="### H12 eval 실패";; esac
trap 'rc=$?; if [ $rc -ne 0 ]; then echo "$FAILMSG (종료 코드 $rc, $(date "+%F %T"))"; fi' EXIT
stamp "H12 $MODE 시작 (commit $(git rev-parse --short HEAD))"

if [[ $MODE == data ]]; then
  export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
  for c in add check sample p0; do
    stamp "h12_data.py $c -> $L/h12_$c.log"
    $PY $H/h12_data.py $c > $L/h12_$c.log 2>&1 || { tail -n 30 $L/h12_$c.log; exit 1; }
    grep -E "^### H12 (add|check|sample|P0) 끝" $L/h12_$c.log
  done
  echo "--- 점검 요약"
  grep -E "^R-D1|v9 Stage 1 풀 라벨별|3.2 표와 같음|결정성|뺀 행이|합계 .*뺀 행" $L/h12_check.log $L/h12_sample.log $L/h12_add.log || true
  echo "--- P0 판정 입력"
  sed -n '/^== P0 판정 입력/,/^### H12 P0 끝/p' $L/h12_p0.log
  if grep -q 'Traceback (most recent call last)' $L/h12_add.log $L/h12_check.log $L/h12_sample.log $L/h12_p0.log; then echo "Traceback 있음"; exit 1; fi
  echo "### H12 data 끝 ($(date '+%F %T'))"
  exit 0
fi

if [[ $MODE == kds ]]; then
  # Kaggle 비공개 데이터셋 올리기 (S1 조건부 Kaggle 전환, 2026-12-03): run_h12.sh kds <폴더(dataset-metadata.json 있음)>
  #   새 데이터셋이면 create(기본 비공개, -t: parquet을 CSV로 바꾸지 않음), 있으면 version. ready가 될 때까지 기다린 뒤 파일 목록을 찍음.
  DIR=$2; K=.venv/bin/kaggle
  ID=$(.venv/bin/python -c "import json,sys; print(json.load(open(sys.argv[1]))['id'])" $DIR/dataset-metadata.json)
  ls -la $DIR; md5sum $DIR/*.p* 2>/dev/null || true
  if $K datasets status $ID 2>/dev/null | grep -qi ready; then
    $K datasets version -p $DIR -t -m "v14-H12 $(date '+%F %T')"
  else
    $K datasets create -p $DIR -t
  fi
  for i in $(seq 1 60); do
    st=$($K datasets status $ID 2>&1 | tail -1); echo "[$(date +%T)] status $st"
    echo "$st" | grep -qi ready && break; sleep 20
  done
  echo "$st" | grep -qi ready || { echo "데이터셋이 ready가 아님"; exit 1; }
  $K datasets files $ID
  echo "### H12 kds 끝 ($ID, $(date '+%F %T'))"
  exit 0
fi

if [[ $MODE == p0ref ]]; then
  export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
  stamp "h12_data.py p0ref -> $L/h12_p0ref.log"
  $PY $H/h12_data.py p0ref > $L/h12_p0ref.log 2>&1 || { tail -n 30 $L/h12_p0ref.log; exit 1; }
  sed -n '/^== P0 참고 표/,/^### H12 P0 참고 끝/p' $L/h12_p0ref.log
  echo "### H12 p0ref 끝 ($(date '+%F %T'))"
  exit 0
fi

export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
if [[ $MODE == selftest ]]; then
  stamp "노트북 생성 (make_v14_H12.py) -> $L/make_v14_H12.log"
  .venv/bin/python $H/make_v14_H12.py > $L/make_v14_H12.log 2>&1
  grep -E "^원본|^저장|^바뀐 코드 셀" $L/make_v14_H12.log
  stamp "CPU smoke (작은 무작위 Qwen3) -> $L/smoke_cpu.log"
  OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 \
    out/v11/H4/smoke/venv/bin/python -I -W ignore $H/smoke_cpu.py > $L/smoke_cpu.log 2>&1 || { tail -n 40 $L/smoke_cpu.log; exit 1; }
  grep -E "^\[점검\]|^smoke " $L/smoke_cpu.log
  EF=--selftest; EL=$L/h12_eval_selftest.log; SL=$L/sim_h12_selftest.log
elif [[ $MODE == interim ]]; then
  EF=--interim; EL=$L/h12_interim.log; SL=
elif [[ $MODE == siminterim ]]; then
  SL=$L/sim_h12_interim.log
  stamp "sim_h12.py --interim -> $SL"
  $PY $H/sim_h12.py --interim > $SL 2>&1 || { tail -n 30 $SL; exit 1; }
  grep -q '^### H12 시뮬레이션 끝' $SL
  echo "--- 재현 점검"; grep -E "R3|추가 점검" $SL || true
  echo "--- 판정 입력"; sed -n '/^== 판정 입력/,/^### H12 시뮬레이션 끝/p' $SL
  if grep -q 'Traceback (most recent call last)' $SL; then echo "Traceback 있음"; exit 1; fi
  echo "### H12 eval 끝 ($MODE, $(date '+%F %T'))"
  exit 0
else
  EF=; EL=$L/h12_eval.log; SL=$L/sim_h12.log
fi
stamp "h12_eval.py $EF -> $EL"
$PY $H/h12_eval.py $EF > $EL 2>&1 || { tail -n 30 $EL; exit 1; }
grep -q '^### H12 평가 끝' $EL
if [[ -n $SL ]]; then
  stamp "sim_h12.py $EF -> $SL"
  $PY $H/sim_h12.py $EF > $SL 2>&1 || { tail -n 30 $SL; exit 1; }
  grep -q '^### H12 시뮬레이션 끝' $SL
fi
echo "--- 재현 점검"
grep -E "^  R[1-5]|재현 점검|^  selftest" $EL ${SL:-/dev/null} || true
echo "--- 판정 입력"
sed -n '/^== 판정 입력/,/^### H12 평가 끝/p' $EL
[[ -n $SL ]] && sed -n '/^== 판정 입력/,/^### H12 시뮬레이션 끝/p' $SL
if grep -q 'Traceback (most recent call last)' $EL ${SL:-/dev/null}; then echo "Traceback 있음"; exit 1; fi
echo "### H12 eval 끝 ($MODE, $(date '+%F %T'))"
