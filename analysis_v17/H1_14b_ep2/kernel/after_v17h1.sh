#!/usr/bin/env bash
# v17-H1 커널 (design.md 11장): V17H1 어댑터·OOF가 서버에 온 뒤. 저장소 루트 어디서든 실행. v18-H2 after_h5.sh 사본.
#   bash analysis_v17/H1_14b_ep2/kernel/after_v17h1.sh start    # 파일 점검 → expq 넷: 데이터셋 올리기·E1 더하기 X 판·E1 바꾸기 X 판·짝 차이 swap(10장)
#   bash analysis_v17/H1_14b_ep2/kernel/after_v17h1.sh finish   # E1 둘·올리기 끝난 뒤: select(단독 문턱·더할지/바꿀지·가중·실패 기준) → 쓰면 make_k → check_real_k → expq 커밋 실행 + 짝 차이 k
# 커밋 실행은 스크립트 커널 새 슬러그 ntl-v17-h1-k-s(고정 이미지 없음). Kaggle에서 10분 넘게 QUEUED면 지우고 새 슬러그로(R14) — 사람(워커)이 봄.
# push 전 Kaggle 인증 확인(S1 msg_ae9aff6f8e81): kaggle kernels list --mine이 실패하면 멈추고 S1에 알림.
set -euo pipefail
cd "$(dirname "$0")/../../.."
D=analysis_v17/H1_14b_ep2/kernel; L=$D/logs; Q=".venv/bin/python tools/exp_queue/expq.py"
H=out/v17/H1
mkdir -p $L
case "${1:-}" in
  start)
    for k in 0 1 2 3 4; do [ -s $H/run_main/ntl_lora_v17h1_fold${k}_s42.pt ] || { echo "V17H1 fold $k 어댑터 없음"; exit 1; }; done
    [ -s $H/oof.npz ] || { echo "V17H1 OOF 없음"; exit 1; }
    .venv/bin/python -I -c "import numpy as np, sys; z=np.load('$H/oof.npz'); print('V17H1 oof', z.files, z['oof'].shape); sys.exit(0 if z['oof'].shape==(2699,18) else 1)"
    for r in e1_add_x e1_rep_x pair_swap; do $Q submit --file $D/req/$r.json; done
    .venv/bin/kaggle kernels list --mine --page-size 1 > /dev/null && $Q submit --file $D/req/upload_v17_ds.json || echo "Kaggle 인증 안 됨: 데이터셋 올리기 미룸 (S1에 알림)"
    ;;
  finish)
    for t in add rep; do grep -q "^### E1 끝" $L/run_e1_$t\_x.log || { echo "E1 $t 판이 아직 안 끝남"; exit 1; }; done
    OMP_NUM_THREADS=1 .venv/bin/python -I -W ignore $D/select_k.py > $L/select_k.log 2>&1 || { tail -5 $L/select_k.log; exit 1; }
    grep -E "단독 OOF|^E1 |더할지|실패 기준|몫 0|^\(r_|저장" $L/select_k.log | cut -c1-240
    if grep -q "쓰지 않음" $L/select_k.log; then echo "push하지 않음 (select_k.log)"; exit 0; fi
    grep -q "### v17-H1 V17H1 데이터셋 올림" $L/upload_v17_ds.log || { echo "데이터셋 올리기가 아직 안 끝남"; exit 1; }
    .venv/bin/python -I $D/make_k.py k_config.json > $L/make_k.log 2>&1 || { tail -5 $L/make_k.log; exit 1; }
    tail -3 $L/make_k.log
    out/venv_torch/venv/bin/python -I $D/check_real_k.py > $L/check_real_k.log 2>&1 || { grep -E "^FAIL|실패|Error" $L/check_real_k.log; exit 1; }
    grep -E "^(PASS|FAIL)" $L/check_real_k.log | cut -c1-120
    .venv/bin/kaggle kernels list --mine --page-size 1 > /dev/null || { echo "Kaggle 인증 안 됨: push 미룸 (S1에 알림)"; exit 1; }
    $Q submit --file $D/req/commit_k.json
    $Q submit --file $D/req/pair_k.json
    ;;
  *) echo "인자: start | finish"; exit 1 ;;
esac
