#!/usr/bin/env bash
# 실험 14-H32 단계 실행. 저장소 루트에서: bash analysis_v14/H32_sent_aug/run_h32_p0.sh <단계>
#   kds      : Kaggle 비공개 입력 데이터셋 blkbeansoymilk/ntl-v14h32-in 만들기/새 판 (expq cpu 작업으로)
#              Stage 1b 가중치 out/v11/H4/ntl_deb_v11h4_stage1.pt (하드 링크, 원본은 건드리지 않음), h32_aug.parquet, manifest.json,
#              h32_folds.npz (analysis_v4/oof_v4.npz의 y·prompt_id·fold·labels만)
#   selftest : P0 평가 selftest (R5: H32 로짓 = C0 로짓 -> 모든 Δ 정확히 0)
#   p0       : selftest 뒤 P0 평가 (p0_eval.py, 설계 4·5장). 결과 out/v14/H32/p0_eval.json
# 끝 표시: "### H32 <단계> 끝", 실패: "### H32 실패"
set -euo pipefail
MODE=${1:?단계}
H=analysis_v14/H32_sent_aug
PY=.venv/bin/python
stamp() { echo "[$(date '+%F %T')] $*"; }
trap 'echo "### H32 실패 ($MODE, 줄 $LINENO, $(date "+%F %T"))"' ERR

if [[ $MODE == kds ]]; then
  D=out/v14/H32/kaggle_in
  S1=out/v11/H4/ntl_deb_v11h4_stage1.pt
  mkdir -p $D
  test "$(md5sum $S1 | cut -d' ' -f1)" = 7e8c71a25a23d3d0ec04957bab563d6c
  [[ -f $D/ntl_deb_v11h4_stage1.pt ]] || ln $S1 $D/ntl_deb_v11h4_stage1.pt || cp -p $S1 $D/ntl_deb_v11h4_stage1.pt
  test "$(md5sum out/v14/H32/aug/h32_aug.parquet | cut -d' ' -f1)" = "$($PY -c 'import json;print(json.load(open("out/v14/H32/aug/manifest.json"))["md5"])')"
  cp -p out/v14/H32/aug/h32_aug.parquet out/v14/H32/aug/manifest.json $D/
  $PY -I -c '
import numpy as np
z = np.load("analysis_v4/oof_v4.npz", allow_pickle=True)
np.savez("out/v14/H32/kaggle_in/h32_folds.npz", y=z["y"], prompt_id=np.asarray(z["prompt_id"]).astype("U"), fold=z["fold"], labels=np.asarray(z["labels"]).astype("U"))
w = np.load("out/v14/H32/kaggle_in/h32_folds.npz")
assert (w["y"] == z["y"]).all() and (w["prompt_id"] == z["prompt_id"]).all() and (w["fold"] == z["fold"]).all() and w["prompt_id"].dtype.kind == "U"
print("h32_folds.npz:", {k: (w[k].shape, str(w[k].dtype)) for k in w.files}, "fold별", np.bincount(w["fold"]).tolist())
'
  echo '{"title": "ntl-v14h32-in", "id": "blkbeansoymilk/ntl-v14h32-in", "licenses": [{"name": "CC0-1.0"}]}' > $D/dataset-metadata.json
  ls -la $D; md5sum $D/*
  test "$(md5sum $D/ntl_deb_v11h4_stage1.pt | cut -d' ' -f1)" = 7e8c71a25a23d3d0ec04957bab563d6c
  K=.venv/bin/kaggle; ID=blkbeansoymilk/ntl-v14h32-in
  # 새 데이터셋이면 create(기본 비공개, -t: 표 파일을 바꾸지 않음), 있으면 version
  if $K datasets status $ID 2>/dev/null | grep -qi ready; then
    $K datasets version -p $D -t -m "v14-H32 $(date '+%F %T')"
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
  echo "### H32 kds 끝 ($ID, $(date '+%F %T'))"
  exit 0
fi

if [[ $MODE == selftest || $MODE == p0 ]]; then
  stamp "P0 평가 selftest (R5)"
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 $PY -I -W ignore $H/p0_eval.py --selftest
  if [[ $MODE == p0 ]]; then
    stamp "P0 평가"
    OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 $PY -I -W ignore $H/p0_eval.py
  fi
  echo "### H32 $MODE 끝 ($(date '+%F %T'))"
  exit 0
fi

echo "모르는 단계: $MODE"; false
