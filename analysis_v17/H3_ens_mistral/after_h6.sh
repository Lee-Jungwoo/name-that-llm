#!/usr/bin/env bash
# v17-H3: H6 어댑터·OOF가 서버에 온 뒤 (design.md 3.1 R16′). 저장소 루트 어디서든 실행.
#   bash analysis_v17/H3_ens_mistral/after_h6.sh start    # H6 파일 점검 → expq 셋: 데이터셋 올리기·E1 X·E1 X 없음 → select --equal → make_h3(같은 가중 1/3)
#   bash analysis_v17/H3_ens_mistral/after_h6.sh commit   # 올리기 끝난 뒤: check_real → expq 커밋 실행 1(같은 가중 1/3)
#   bash analysis_v17/H3_ens_mistral/after_h6.sh finish   # E1 X 끝난 뒤: select(규칙) → 가중이 1/3과 다르고 H6 몫 > 0이면 make_h3 → check_real → 커밋 실행 2; 그다음 짝 차이
# 커밋 실행은 스크립트 커널 새 슬러그 ntl-v17-h3-s(고정 이미지 없음). Kaggle에서 10분 넘게 QUEUED면 지우고 새 슬러그로(R14) — 사람(워커)이 봄.
set -euo pipefail
cd "$(dirname "$0")/../.."
D=analysis_v17/H3_ens_mistral; L=$D/logs; Q=".venv/bin/python tools/exp_queue/expq.py"
H=out/v16/H6; AD=$H/run_main; [ -s $AD/ntl_lora_v16h6_fold0_s42.pt ] || AD=$H
mkdir -p $L
case "${1:-}" in
  start)
    for k in 0 1 2 3 4; do [ -s $AD/ntl_lora_v16h6_fold${k}_s42.pt ] || { echo "H6 fold $k 어댑터 없음 ($AD)"; exit 1; }; done
    [ -s $H/ntl_lora_v16h6_oof.npz ] || { echo "H6 OOF 없음"; exit 1; }
    .venv/bin/python -I -c "import numpy as np; z=np.load('$H/ntl_lora_v16h6_oof.npz'); print('H6 oof', z.files, z['oof'].shape)"
    for r in upload_h6_ds e1_x e1; do $Q submit --file $D/req/$r.json; done
    OMP_NUM_THREADS=1 .venv/bin/python -I -W ignore $D/select_h3.py --equal > $L/select_h3_eq.log 2>&1 || { tail -5 $L/select_h3_eq.log; exit 1; }
    grep -E "^\(r_h9_mi_h14\)" $L/select_h3_eq.log | cut -c1-200
    cp $D/h3_config.json $D/h3_config_eq.json
    .venv/bin/python -I $D/make_h3.py h3_config.json > $L/make_h3_eq.log 2>&1 || { tail -5 $L/make_h3_eq.log; exit 1; }
    tail -3 $L/make_h3_eq.log
    ;;
  commit)
    grep -q "### H3 H6 데이터셋 올림" $L/upload_h6_ds.log || { echo "데이터셋 올리기가 아직 안 끝남"; exit 1; }
    out/venv_torch/venv/bin/python -I $D/check_real.py > $L/check_real_eq.log 2>&1 || { grep -E "^FAIL|실패|Error" $L/check_real_eq.log; exit 1; }
    grep -E "^(PASS|FAIL)" $L/check_real_eq.log | cut -c1-120
    $Q submit --file $D/req/commit.json
    ;;
  finish)
    grep -q "^### E1 끝" $L/run_e1_h6_x.log || { echo "E1 X 판이 아직 안 끝남"; exit 1; }
    OMP_NUM_THREADS=1 .venv/bin/python -I -W ignore $D/select_h3.py > $L/select_h3.log 2>&1 || { tail -5 $L/select_h3.log; exit 1; }
    grep -E "E1 X 판|nested fold|H6 몫 0|^\(r_h9_mi_h14\)" $L/select_h3.log | cut -c1-220
    if grep -q "H6 몫 0" $L/select_h3.log; then
      cp $D/h3_config_eq.json $D/h3_config.json; echo "H6 몫 0: 다시 push하지 않음 (h3_config.json = 같은 가중 판 그대로)"
    elif .venv/bin/python -I -c "import json,sys; c=json.load(open('$D/h3_config.json')); sys.exit(0 if c['pick']['source']=='equal_1/3_rule' else 1)"; then
      cp $D/h3_config_eq.json $D/h3_config.json; echo "규칙이 같은 가중 1/3: 다시 push하지 않음 (커밋 실행 1이 최종)"
    else
      .venv/bin/python -I $D/make_h3.py h3_config.json > $L/make_h3.log 2>&1 || { tail -5 $L/make_h3.log; exit 1; }
      tail -3 $L/make_h3.log
      out/venv_torch/venv/bin/python -I $D/check_real.py > $L/check_real.log 2>&1 || { grep -E "^FAIL|실패|Error" $L/check_real.log; exit 1; }
      grep -E "^(PASS|FAIL)" $L/check_real.log | cut -c1-120
      $Q submit --file $D/req/commit2.json
    fi
    $Q submit --file $D/req/pair.json
    ;;
  *) echo "인자: start | commit | finish"; exit 1 ;;
esac
