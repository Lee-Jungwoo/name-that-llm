#!/usr/bin/env bash
# v18-H2 (나): H5 어댑터·OOF가 서버에 온 뒤 (design.md 나.3). 저장소 루트 어디서든 실행.
#   bash analysis_v18/H2_probe_w08/after_h5.sh start    # H5 파일 점검 → expq 셋: 데이터셋 올리기·E1 X 판·E1 X 없는 판
#   [R24=1] bash analysis_v18/H2_probe_w08/after_h5.sh finish   # E1 X·올리기 끝난 뒤: select(규칙·실패 기준·R24) → 쓰면 make_ll → check_real → expq 커밋 실행 → 짝 차이
#   R24=1은 (가) 탐침 LB ≥ 0.662일 때만 (design.md 가.4).
# 커밋 실행은 스크립트 커널 새 슬러그 ntl-v18-h2-ll-s(고정 이미지 없음). Kaggle에서 10분 넘게 QUEUED면 지우고 새 슬러그로(R14) — 사람(워커)이 봄.
set -euo pipefail
cd "$(dirname "$0")/../.."
D=analysis_v18/H2_probe_w08; L=$D/logs; Q=".venv/bin/python tools/exp_queue/expq.py"
H=out/v16/H5; AD=$H/run_main; [ -s $AD/ntl_lora_v16h5_fold0_s42.pt ] || AD=$H
mkdir -p $L
case "${1:-}" in
  start)
    for k in 0 1 2 3 4; do [ -s $AD/ntl_lora_v16h5_fold${k}_s42.pt ] || { echo "H5 fold $k 어댑터 없음 ($AD)"; exit 1; }; done
    [ -s $H/oof.npz ] || { echo "H5 OOF 없음"; exit 1; }
    .venv/bin/python -I -c "import numpy as np; z=np.load('$H/oof.npz'); print('H5 oof', z.files, z['oof'].shape); import sys; sys.exit(0 if z['oof'].shape==(2699,18) else 1)"
    for r in upload_h5_ds e1_x e1; do $Q submit --file $D/req/$r.json; done
    ;;
  finish)
    grep -q "^### E1 끝" $L/run_e1_h5_x.log || { echo "E1 X 판이 아직 안 끝남"; exit 1; }
    grep -q "### v18-H2 H5 데이터셋 올림" $L/upload_h5_ds.log || { echo "데이터셋 올리기가 아직 안 끝남"; exit 1; }
    A=""; [ "${R24:-0}" = 1 ] && A="--r24"
    OMP_NUM_THREADS=1 .venv/bin/python -I -W ignore $D/select_ll.py $A > $L/select_ll.log 2>&1 || { tail -5 $L/select_ll.log; exit 1; }
    grep -E "E1 X 판|nested fold|실패 기준|R24|H5 몫 0|^\(r_h9_ll_h14\)" $L/select_ll.log | cut -c1-220
    if grep -q "쓰지 않음" $L/select_ll.log; then echo "push하지 않음 (select_ll.log)"; exit 0; fi
    .venv/bin/python -I $D/make_ll.py ll_config.json > $L/make_ll.log 2>&1 || { tail -5 $L/make_ll.log; exit 1; }
    tail -3 $L/make_ll.log
    out/venv_torch/venv/bin/python -I $D/check_real_ll.py > $L/check_real_ll.log 2>&1 || { grep -E "^FAIL|실패|Error" $L/check_real_ll.log; exit 1; }
    grep -E "^(PASS|FAIL)" $L/check_real_ll.log | cut -c1-120
    $Q submit --file $D/req/commit_ll.json
    $Q submit --file $D/req/pair_ll.json
    ;;
  *) echo "인자: start | finish"; exit 1 ;;
esac
