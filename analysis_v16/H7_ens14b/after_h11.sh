#!/usr/bin/env bash
# v16-H7: H11 어댑터·OOF가 서버에 온 뒤 1시간 안 커밋 실행 push (S1 msg_e924b28f49f9). 저장소 루트 어디서든 실행.
#   bash analysis_v16/H7_ens14b/after_h11.sh start    # H11 파일 점검 → expq 셋 동시: 데이터셋 올리기(약 10분)·E1 X 없음·E1 X(각 약 35분, 1코어)
#   bash analysis_v16/H7_ens14b/after_h11.sh finish   # E1 X·올리기 끝난 뒤: select → make_h7(fp16-split) → check_real → expq 커밋 실행 + 짝 차이
# 커밋 실행은 스크립트 커널 새 슬러그 ntl-v16-h7-s(고정 이미지 없음). Kaggle에서 10분 넘게 QUEUED면 지우고 새 슬러그로(R14) — 사람(워커)이 봄.
set -euo pipefail
cd "$(dirname "$0")/../.."
D=analysis_v16/H7_ens14b; L=$D/logs; Q=".venv/bin/python tools/exp_queue/expq.py"
H=out/v15/H11
case "${1:-}" in
  start)
    for k in 0 1 2 3 4; do [ -s $H/run_main/ntl_lora_v15h11_fold${k}_s42.pt ] || { echo "H11 fold $k 어댑터 없음"; exit 1; }; done
    [ -s $H/oof.npz ] || { echo "H11 oof.npz 없음"; exit 1; }
    .venv/bin/python -I -c "import numpy as np; z=np.load('$H/oof.npz'); print('H11 oof', z.files, z['oof'].shape)"
    for r in upload_h11_ds e1_h11_x e1_h11; do $Q submit --file $D/req/$r.json; done
    ;;
  finish)
    grep -q "^### E1 끝" $L/run_e1_h11_x.log || { echo "E1 X 판이 아직 안 끝남"; exit 1; }
    grep -q "### H7 H11 데이터셋 올림" $L/upload_h11_ds.log || { echo "데이터셋 올리기가 아직 안 끝남"; exit 1; }
    .venv/bin/python -I -W ignore $D/select_h7.py --h11 $H/oof.npz:oof > $L/select_h7.log 2>&1 || { tail -5 $L/select_h7.log; exit 1; }
    grep -E "고름|nested|같은 가중" $L/select_h7.log | tail -6
    .venv/bin/python -I $D/make_h7.py h7_config.json fp16-split > $L/make_h7.log 2>&1 || { tail -5 $L/make_h7.log; exit 1; }
    tail -3 $L/make_h7.log
    out/venv_torch/venv/bin/python -I $D/check_real.py > $L/check_real.log 2>&1 || { grep -E "^FAIL|실패|Error" $L/check_real.log; exit 1; }
    grep -E "^(PASS|FAIL)" $L/check_real.log | cut -c1-120
    $Q submit --file $D/req/commit.json
    $Q submit --file $D/req/pair.json
    ;;
  *) echo "인자: start | finish"; exit 1 ;;
esac
