#!/usr/bin/env bash
# v17-H1 짝 차이 (design.md 10장·11.3). 모두 가중 고정(--readers-w), ntl_eval --save, 그다음 R6 pair2.py(프롬프트 150개 paired bootstrap, 고침/망침). v18-H2 run_pair_ll.sh 사본.
#   k   (기본): 커널 구성 = k_config.json(더하기 H9/H11/V17H1 또는 바꾸기 H9/V17H1, 고른 가중) + clean3 X  대  v18 기준 = H9 0.4 / H11 0.6 + clean3 X  (커널 판정 입력 주, 11.3)
#   swap      : 10장 가설 주 입력 = H9 0.4 / V17H1 0.6 + X  대  v18 기준 (H11 자리 바꾸기, 같은 고정 가중)
# 기대: v18 기준 SK = 0.677594 (v18-H2 pair와 같은 식; 4B·H3m2 몫 0을 뺀 두 판독기 판과 같은 값)
set -uo pipefail
cd "$(dirname "$0")/../../.."
M=${1:-k}
D=analysis_v17/H1_14b_ep2/kernel; L=$D/logs; O=out/v17/H1/pair; PY=".venv/bin/python -I -W ignore"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
R17=V17=out/v17/H1/oof.npz:oof; R9=H9=out/v15/H9/ntl_lora_v15h9_oof.npz:oof; R11=H11=out/v15/H11/oof.npz:oof
XC3=c3=out/v15/R12/s_avg3/xenc_scores_clean_avg3.parquet
mkdir -p $L $O; rc=0
ev() { local n=$1; shift; /usr/bin/time -f "  [%e초, 최대 %MKB]" $PY tools/eval/ntl_eval.py "$@" --readers-gate mix --xslot $XC3 --save $O/sk_$n.npz > $L/pair_k_$n.log 2>&1 || rc=1
       grep -q "^### NTL_EVAL 끝" $L/pair_k_$n.log || { rc=1; echo "  ※ $n 끝 표시 없음"; tail -n 5 $L/pair_k_$n.log | sed "s/Traceback/TRACE-BACK/g"; }
       echo "--- $n"; grep -E "^  \[판독기|게이트 \+ Sinkhorn\(SK\): 0|작은 묶음 경로 Δ \(세" $L/pair_k_$n.log | head -5; }
echo "### $(date '+%F %T') v17-H1 짝 차이 ($M) 시작 ($(git rev-parse --short HEAD))"
md5sum tools/eval/ntl_eval.py analysis_v15/R6_8b_seed3/pair2.py out/v15/H9/ntl_lora_v15h9_oof.npz out/v15/H11/oof.npz out/v17/H1/oof.npz ${XC3#c3=}
[ -s $O/sk_v18.npz ] || ev v18 --readers "$R9,$R11" --readers-w 0.4/0.6 --no-path
case "$M" in
  swap)
    ev swap --readers "$R9,$R17" --readers-w 0.4/0.6
    echo "--- 짝 차이 H11 자리 바꾸기 − v18 기준 (10장 가설 판정 입력 주), 바꾸기 − V11"
    $PY analysis_v15/R6_8b_seed3/pair2.py "swap=$O/sk_swap.npz:v18=$O/sk_v18.npz" "swap=$O/sk_swap.npz:V11=$O/sk_swap.npz@base" || rc=1
    ;;
  k)
    RW=$($PY -c "
import json; c=json.load(open('$D/k_config.json')); assert not c['standin']
rd={'H9':'$R9','H11':'$R11','V17':'$R17'}
print(c['mode'], ','.join(rd[n] for n in c['names']), '/'.join(repr(x) for x in c['w']))")
    read -r MODE RD WK <<< "$RW"
    echo "커널 구성 $MODE: 판독기 $RD 가중 $WK"
    ev k --readers "$RD" --readers-w $WK
    echo "--- 짝 차이 커널 구성 − v18 기준 (11.3 판정 입력 주), 커널 − V11, v18 − V11"
    $PY analysis_v15/R6_8b_seed3/pair2.py "k=$O/sk_k.npz:v18=$O/sk_v18.npz" "k=$O/sk_k.npz:V11=$O/sk_k.npz@base" "v18=$O/sk_v18.npz:V11=$O/sk_v18.npz@base" || rc=1
    ;;
  *) echo "인자: k | swap"; exit 1 ;;
esac
[ $rc = 0 ] && echo "### K PAIR 끝" || echo "== K PAIR 실패 =="
