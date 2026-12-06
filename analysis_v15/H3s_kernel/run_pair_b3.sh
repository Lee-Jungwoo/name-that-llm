#!/usr/bin/env bash
# v15-H3s (b″) 짝 차이 (S1 msg_ad5f6b3e12bf 1): (b″) = 4B 1/3 / H3m2 1/3 / H9 1/3 (게이트 입력 mix) + clean3 X  대  (b′) = 4B 0.2 / H3m2 0.8 + clean3 X.
# 두 구성 모두 가중 고정(--readers-w, 고르기 없음), ntl_eval --save, 그다음 R6 pair2.py(프롬프트 150개 paired bootstrap, 고침/망침).
# 기대: (b″) SK = E1 e1_next_4B_H3m2_H9_x.log 같은 가중 1/3 줄 0.6616, (b′) SK = h3s_b2_config.json ii 0.659055.
set -uo pipefail
cd "$(dirname "$0")/../.."
D=analysis_v15/H3s_kernel; L=$D/logs; O=out/v15/H3s/pair_b3; PY=".venv/bin/python -I -W ignore"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
R4B=4B=analysis_v10/oof_v10.npz:lora_logits; R8M2=H3m2=out/v15/H3/s1042/oof_mean2.npz:oof; R9=H9=out/v15/H9/ntl_lora_v15h9_oof.npz:oof
XC3=c3=out/v15/R12/s_avg3/xenc_scores_clean_avg3.parquet
W3=0.3333333333333333/0.3333333333333333/0.3333333333333334
mkdir -p $L $O; rc=0
echo "### $(date '+%F %T') H3s b3 짝 차이 시작 ($(git rev-parse --short HEAD))"
md5sum tools/eval/ntl_eval.py analysis_v15/R6_8b_seed3/pair2.py analysis_v10/oof_v10.npz out/v15/H3/s1042/oof_mean2.npz out/v15/H9/ntl_lora_v15h9_oof.npz ${XC3#c3=}
ev() { local n=$1; shift; /usr/bin/time -f "  [%e초, 최대 %MKB]" $PY tools/eval/ntl_eval.py "$@" --readers-gate mix --xslot $XC3 --no-path --save $O/sk_$n.npz > $L/pair_b3_$n.log 2>&1 || rc=1
       grep -q "^### NTL_EVAL 끝" $L/pair_b3_$n.log || { rc=1; echo "  ※ $n 끝 표시 없음"; tail -n 5 $L/pair_b3_$n.log | sed "s/Traceback/TRACE-BACK/g"; }
       echo "--- $n"; grep -E "^  \[판독기|게이트 \+ Sinkhorn\(SK\): 0" $L/pair_b3_$n.log | head -4; }
ev b3_eq3 --readers "$R4B,$R8M2,$R9" --readers-w $W3
ev b2_ii  --readers "$R4B,$R8M2" --readers-w 0.2/0.8
echo "--- 짝 차이 (b″) − (b′), (b″) − V11, (b′) − V11"
$PY analysis_v15/R6_8b_seed3/pair2.py "b3=$O/sk_b3_eq3.npz:b2=$O/sk_b2_ii.npz" "b3=$O/sk_b3_eq3.npz:V11=$O/sk_b3_eq3.npz@base" "b2=$O/sk_b2_ii.npz:V11=$O/sk_b2_ii.npz@base" || rc=1
[ $rc = 0 ] && echo "### H3S PAIR B3 끝" || echo "== H3S PAIR B3 실패 =="
