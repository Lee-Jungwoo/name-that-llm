#!/usr/bin/env bash
# v18-H2 짝 차이 (design.md 가.4 참고·나.4 주 입력). 모두 가중 고정(--readers-w), ntl_eval --save, 그다음 R6 pair2.py(프롬프트 150개 paired bootstrap, 고침/망침).
#   ll  (기본): (나) 커널 구성 = ll_config.json 고른 가중(H9 / H5 / H11) + clean3 X  대  v18 기준 = H9 0.4 / H11 0.6 + clean3 X  (판정 입력 주, R18)
#   w08       : (가) 탐침 = H9 0.2 / H11 0.8 + clean3 X  대  v18 기준 (참고, OOF는 판정에 안 씀; mde.py 입력 고침·망침)
# 기대: v18 기준 SK = 0.677594, 탐침 SK = 0.673149, (나) SK = ll_config.json cfgs.r_h9_ll_h14.expect.sk
set -uo pipefail
cd "$(dirname "$0")/../.."
M=${1:-ll}
D=analysis_v18/H2_probe_w08; L=$D/logs; O=out/v18/H2/pair; PY=".venv/bin/python -I -W ignore"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
R5=H5=out/v16/H5/oof.npz:oof; R9=H9=out/v15/H9/ntl_lora_v15h9_oof.npz:oof; R11=H11=out/v15/H11/oof.npz:oof
XC3=c3=out/v15/R12/s_avg3/xenc_scores_clean_avg3.parquet
mkdir -p $L $O; rc=0
ev() { local n=$1; shift; /usr/bin/time -f "  [%e초, 최대 %MKB]" $PY tools/eval/ntl_eval.py "$@" --readers-gate mix --xslot $XC3 --save $O/sk_$n.npz > $L/pair_ll_$n.log 2>&1 || rc=1
       grep -q "^### NTL_EVAL 끝" $L/pair_ll_$n.log || { rc=1; echo "  ※ $n 끝 표시 없음"; tail -n 5 $L/pair_ll_$n.log | sed "s/Traceback/TRACE-BACK/g"; }
       echo "--- $n"; grep -E "^  \[판독기|게이트 \+ Sinkhorn\(SK\): 0|작은 묶음 경로 Δ \(세" $L/pair_ll_$n.log | head -5; }
echo "### $(date '+%F %T') v18-H2 짝 차이 ($M) 시작 ($(git rev-parse --short HEAD))"
md5sum tools/eval/ntl_eval.py analysis_v15/R6_8b_seed3/pair2.py out/v15/H9/ntl_lora_v15h9_oof.npz out/v15/H11/oof.npz ${XC3#c3=}
[ -s $O/sk_v18.npz ] || ev v18 --readers "$R9,$R11" --readers-w 0.4/0.6 --no-path
case "$M" in
  w08)
    ev w08 --readers "$R9,$R11" --readers-w 0.2/0.8
    echo "--- 짝 차이 탐침 − v18 기준 (참고)"
    $PY analysis_v15/R6_8b_seed3/pair2.py "w08=$O/sk_w08.npz:v18=$O/sk_v18.npz" "w08=$O/sk_w08.npz:V11=$O/sk_w08.npz@base" || rc=1
    ;;
  ll)
    md5sum out/v16/H5/oof.npz
    WL=$($PY -c "import json; c=json.load(open('$D/ll_config.json')); assert c['names']==['H9','H5','H11'] and not c['standin']; print('/'.join(repr(x) for x in c['w']))")
    echo "(나) 가중 H9/H5/H11 $WL"
    ev ll --readers "$R9,$R5,$R11" --readers-w $WL
    echo "--- 짝 차이 (나) − v18 기준 (판정 입력 주), (나) − V11, v18 − V11"
    $PY analysis_v15/R6_8b_seed3/pair2.py "ll=$O/sk_ll.npz:v18=$O/sk_v18.npz" "ll=$O/sk_ll.npz:V11=$O/sk_ll.npz@base" "v18=$O/sk_v18.npz:V11=$O/sk_v18.npz@base" || rc=1
    ;;
  *) echo "인자: ll | w08"; exit 1 ;;
esac
[ $rc = 0 ] && echo "### LL PAIR 끝" || echo "== LL PAIR 실패 =="
