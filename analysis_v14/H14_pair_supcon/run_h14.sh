#!/usr/bin/env bash
# 실험 14-H14 CPU 작업 (expq cpu). 저장소 루트에서 실행합니다. 결과는 out/v14/H14/ (git 제외), 로그는 analysis_v14/H14_pair_supcon/logs/.
#
#   bash analysis_v14/H14_pair_supcon/run_h14.sh data       짝 데이터 (design 3.1) + Kaggle 데이터셋 폴더 준비          끝 "### H14 data 끝"
#   bash analysis_v14/H14_pair_supcon/run_h14.sh kds <폴더>  Kaggle 비공개 데이터셋 올리기 (create 또는 version)        끝 "### H14 kds 끝"
#   bash analysis_v14/H14_pair_supcon/run_h14.sh selftest   노트북·실행 사본 생성, CPU smoke(T5 등), p0_eval·평가 selftest (R1~R6)  끝 "### H14 selftest 끝"
#   bash analysis_v14/H14_pair_supcon/run_h14.sh p0eval     P0 평가 (design 4·5장) -> out/v14/H14/p0.json                 끝 "### H14 p0eval 끝"
#   bash analysis_v14/H14_pair_supcon/run_h14.sh            본 평가: h14_merge + h14_eval + sim_h14 (V11·C0_42·H14_42·H14_43·S43·S44) 끝 "### H14 eval 끝"
# 실패하면 "### H14 <단계> 실패"를 찍습니다.
set -euo pipefail
cd "$(dirname "$0")/../.."
H=analysis_v14/H14_pair_supcon
L=$H/logs
PY=".venv/bin/python -I -W ignore"
MODE=${1:-eval}
mkdir -p "$L" out/v14/H14
stamp() { echo "### $(date '+%F %T') $*"; }
trap 'rc=$?; if [ $rc -ne 0 ]; then echo "### H14 $MODE 실패 (종료 코드 $rc, $(date "+%F %T"))"; fi' EXIT
stamp "H14 $MODE 시작 (commit $(git rev-parse --short HEAD))"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

if [[ $MODE == data ]]; then
  stamp "h14_data.py -> $L/h14_data.log"
  $PY $H/h14_data.py > $L/h14_data.log 2>&1 || { tail -n 30 $L/h14_data.log; exit 1; }
  cat $L/h14_data.log
  grep -q '^### H14 data 끝' $L/h14_data.log
  D=out/v14/H14/kaggle_ds/pairs
  mkdir -p $D
  for f in pairs_train.parquet pairs_heldout.parquet eext_squares.json manifest.json; do cp -p out/v14/H14/pairs/$f $D/$f; done
  echo '{"title": "ntl-v14h14-pairs", "id": "blkbeansoymilk/ntl-v14h14-pairs", "licenses": [{"name": "CC-BY-SA-4.0"}]}' > $D/dataset-metadata.json
  echo "--- Kaggle 데이터셋 폴더 $D"; ls -la $D; md5sum $D/*.parquet $D/*.json
  if grep -q 'Traceback (most recent call last)' $L/h14_data.log; then echo "Traceback 있음"; exit 1; fi
  echo "### H14 data 끝 ($(date '+%F %T'))"
  exit 0
fi

if [[ $MODE == kds ]]; then
  # 새 데이터셋이면 create(기본 비공개, -t: parquet을 CSV로 바꾸지 않음), 있으면 version. ready가 될 때까지 기다린 뒤 파일 목록을 찍음.
  DIR=$2; K=.venv/bin/kaggle
  ID=$(.venv/bin/python -c "import json,sys; print(json.load(open(sys.argv[1]))['id'])" $DIR/dataset-metadata.json)
  ls -la $DIR; md5sum $DIR/*.parquet $DIR/*.json 2>/dev/null || true
  if $K datasets status $ID 2>/dev/null | grep -qi ready; then
    $K datasets version -p $DIR -t -m "v14-H14 $(date '+%F %T')"
  else
    $K datasets create -p $DIR -t
  fi
  st=""
  for i in $(seq 1 60); do
    st=$($K datasets status $ID 2>&1 | tail -1 || true); echo "[$(date +%T)] status $st"
    echo "$st" | grep -qi ready && break; sleep 20
  done
  echo "$st" | grep -qi ready || { echo "데이터셋이 ready가 아님"; exit 1; }
  $K datasets files $ID
  echo "### H14 kds 끝 ($ID, $(date '+%F %T'))"
  exit 0
fi

if [[ $MODE == selftest ]]; then
  stamp "노트북·실행 사본 생성 (make_v14_H14.py) -> $L/make_v14_H14.log"
  .venv/bin/python $H/make_v14_H14.py > $L/make_v14_H14.log 2>&1 || { tail -n 30 $L/make_v14_H14.log; exit 1; }
  grep -E "^원본|^저장|^바뀐 코드 셀|^Kaggle 실행 사본" $L/make_v14_H14.log
  stamp "CPU smoke (작은 무작위 Qwen3) -> $L/smoke_cpu.log"
  OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 \
    out/v11/H4/smoke/venv/bin/python -I -W ignore $H/smoke_cpu.py > $L/smoke_cpu.log 2>&1 || { tail -n 40 $L/smoke_cpu.log; exit 1; }
  grep -E "^\[점검\]|^smoke " $L/smoke_cpu.log
  stamp "p0_eval.py --selftest -> $L/p0_eval_selftest.log"
  $PY $H/p0_eval.py --selftest > $L/p0_eval_selftest.log 2>&1 || { tail -n 30 $L/p0_eval_selftest.log; exit 1; }
  grep -E "^  R[56]|^  selftest|^### H14 P0 평가" $L/p0_eval_selftest.log
  stamp "h14_eval.py --selftest -> $L/h14_eval_selftest.log"
  $PY $H/h14_eval.py --selftest > $L/h14_eval_selftest.log 2>&1 || { tail -n 30 $L/h14_eval_selftest.log; exit 1; }
  grep -q '^### H14 평가 끝' $L/h14_eval_selftest.log
  stamp "sim_h14.py --selftest -> $L/sim_h14_selftest.log"
  $PY $H/sim_h14.py --selftest > $L/sim_h14_selftest.log 2>&1 || { tail -n 30 $L/sim_h14_selftest.log; exit 1; }
  grep -q '^### H14 시뮬레이션 끝' $L/sim_h14_selftest.log
  echo "--- 재현 점검"
  grep -E "^  R[1-6]|재현 점검|^  selftest" $L/p0_eval_selftest.log $L/h14_eval_selftest.log $L/sim_h14_selftest.log || true
  if grep -q 'Traceback (most recent call last)' $L/p0_eval_selftest.log $L/h14_eval_selftest.log $L/sim_h14_selftest.log; then echo "Traceback 있음"; exit 1; fi
  echo "### H14 selftest 끝 ($(date '+%F %T'))"
  exit 0
fi

if [[ $MODE == p0eval ]]; then
  stamp "p0_eval.py -> $L/p0_eval.log"
  $PY $H/p0_eval.py > $L/p0_eval.log 2>&1 || { tail -n 30 $L/p0_eval.log; exit 1; }
  sed -n '/^== P0 판정 입력/,/^### H14 P0 평가 끝/p' $L/p0_eval.log
  if grep -q 'Traceback (most recent call last)' $L/p0_eval.log; then echo "Traceback 있음"; exit 1; fi
  echo "### H14 p0eval 끝 ($(date '+%F %T'))"
  exit 0
fi

# 본 평가 (h14_merge: P0 fold 0 + 본 단계 fold 1~4 -> 군별 OOF)
stamp "h14_merge.py -> $L/h14_merge.log"
$PY $H/h14_merge.py > $L/h14_merge.log 2>&1 || { tail -n 30 $L/h14_merge.log; exit 1; }
cat $L/h14_merge.log
stamp "h14_eval.py -> $L/h14_eval.log"
$PY $H/h14_eval.py > $L/h14_eval.log 2>&1 || { tail -n 30 $L/h14_eval.log; exit 1; }
grep -q '^### H14 평가 끝' $L/h14_eval.log
stamp "sim_h14.py -> $L/sim_h14.log"
$PY $H/sim_h14.py > $L/sim_h14.log 2>&1 || { tail -n 30 $L/sim_h14.log; exit 1; }
grep -q '^### H14 시뮬레이션 끝' $L/sim_h14.log
echo "--- 재현 점검"
grep -E "^  R[1-5]|재현 점검" $L/h14_eval.log $L/sim_h14.log || true
echo "--- 판정 입력"
sed -n '/^== 판정 입력/,/^### H14 평가 끝/p' $L/h14_eval.log
sed -n '/^== 판정 입력/,/^### H14 시뮬레이션 끝/p' $L/sim_h14.log
if grep -q 'Traceback (most recent call last)' $L/h14_eval.log $L/sim_h14.log; then echo "Traceback 있음"; exit 1; fi
echo "### H14 eval 끝 ($(date '+%F %T'))"
