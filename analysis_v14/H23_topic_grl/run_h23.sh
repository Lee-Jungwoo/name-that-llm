#!/usr/bin/env bash
# 실험 14-H23 단계 실행 (expq cpu 작업용). 저장소 루트에서: bash analysis_v14/H23_topic_grl/run_h23.sh <단계>
#   kds      : Kaggle 비공개 입력 데이터셋 blkbeansoymilk/ntl-v14h23-in 만들기/새 판 (v10 Stage 1 가중치, pool_topic.parquet, probe_ids.npy, oof_v4.npz)
#   p0b      : P0b 평가 (p0b_eval.py, 설계 5.2)
#   selftest : 본 평가 selftest (H23 = H23r = V11 OOF -> Δ 정확히 0)
#   eval     : 본 평가 (h23_eval.py) + test 경로 시뮬레이션 (sim_h23.py)
# 끝 표시: "### H23 <단계> 끝", 실패: "### H23 실패"
set -euo pipefail
MODE=${1:?단계}
H=analysis_v14/H23_topic_grl
PY=.venv/bin/python
stamp() { echo "[$(date '+%F %T')] $*"; }
trap 'echo "### H23 실패 ($MODE, 줄 $LINENO, $(date "+%F %T"))"' ERR

if [[ $MODE == kds ]]; then
  D=out/v14/H23/kaggle_in
  mkdir -p $D
  test "$(md5sum out/v10/ntl_deb_v10_stage1.pt | cut -d' ' -f1)" = 5bd3cb4c0fcaeeb13d4a0e556e40e2a9
  [[ -f $D/ntl_deb_v10_stage1.pt ]] || cp -p out/v10/ntl_deb_v10_stage1.pt $D/
  for f in pool_topic.parquet probe_ids.npy; do cp -p out/v14/H23/topic/$f $D/$f; done
  cp -p analysis_v4/oof_v4.npz $D/oof_v4.npz
  echo '{"title": "ntl-v14h23-in", "id": "blkbeansoymilk/ntl-v14h23-in", "licenses": [{"name": "CC0-1.0"}]}' > $D/dataset-metadata.json
  ls -la $D; md5sum $D/*
  test "$(md5sum $D/ntl_deb_v10_stage1.pt | cut -d' ' -f1)" = 5bd3cb4c0fcaeeb13d4a0e556e40e2a9
  K=.venv/bin/kaggle; ID=blkbeansoymilk/ntl-v14h23-in
  # 새 데이터셋이면 create(기본 비공개, -t: 표 파일을 바꾸지 않음), 있으면 version
  if $K datasets status $ID 2>/dev/null | grep -qi ready; then
    $K datasets version -p $D -t -m "v14-H23 $(date '+%F %T')"
  else
    $K datasets create -p $D -t
  fi
  st=""
  for i in $(seq 1 90); do
    st=$($K datasets status $ID 2>&1 | tail -1 || true); echo "[$(date +%T)] status $st"
    echo "$st" | grep -qi ready && break; sleep 20
  done
  echo "$st" | grep -qi ready || { echo "데이터셋이 ready가 아님"; false; }
  $K datasets files $ID
  echo "### H23 kds 끝 ($ID, $(date '+%F %T'))"
  exit 0
fi

if [[ $MODE == p0b ]]; then
  stamp "P0b 평가"
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 $PY -I -W ignore $H/p0b_eval.py
  echo "### H23 p0b 끝 ($(date '+%F %T'))"
  exit 0
fi

if [[ $MODE == selftest ]]; then
  stamp "h23_eval selftest"
  OMP_NUM_THREADS=1 $PY -I -W ignore $H/h23_eval.py --selftest
  stamp "sim_h23 selftest"
  OMP_NUM_THREADS=1 $PY -I -W ignore $H/sim_h23.py --selftest
  echo "### H23 selftest 끝 ($(date '+%F %T'))"
  exit 0
fi

if [[ $MODE == eval ]]; then
  stamp "h23_eval"
  OMP_NUM_THREADS=1 $PY -I -W ignore $H/h23_eval.py
  stamp "sim_h23"
  OMP_NUM_THREADS=1 $PY -I -W ignore $H/sim_h23.py
  echo "### H23 eval 끝 ($(date '+%F %T'))"
  exit 0
fi

echo "모르는 단계: $MODE"; false
