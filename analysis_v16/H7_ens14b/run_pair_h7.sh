#!/usr/bin/env bash
# v16-H7 짝 차이 (design.md 3장 3): H7 = h7_config.json 고른 가중(4B / H3m2 / H9 / H11, 게이트 입력 mix) + clean3 X  대  (b″) = 같은 가중 1/3(4B / H3m2 / H9) + clean3 X.
# 두 구성 모두 가중 고정(--readers-w, 고르기 없음), ntl_eval --save, 그다음 R6 pair2.py(프롬프트 150개 paired bootstrap, 고침/망침). H7 판은 작은 묶음 경로도 냄.
# 기대: (b″) SK = 0.6616 (H3s run_pair_b3), H7 SK = h7_config.json cfgs.ii_h9_h14.expect.sk
set -uo pipefail
cd "$(dirname "$0")/../.."
D=analysis_v16/H7_ens14b; L=$D/logs; O=out/v16/H7/pair; PY=".venv/bin/python -I -W ignore"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
R11=${H11:-H11=out/v15/H11/oof.npz:oof}
P11=${R11#H11=}; P11=${P11%%:*}
R4B=4B=analysis_v10/oof_v10.npz:lora_logits; R8M2=H3m2=out/v15/H3/s1042/oof_mean2.npz:oof; R9=H9=out/v15/H9/ntl_lora_v15h9_oof.npz:oof
XC3=c3=out/v15/R12/s_avg3/xenc_scores_clean_avg3.parquet
W3=0.3333333333333333/0.3333333333333333/0.3333333333333334
W4=$($PY -c "import json; w=json.load(open('$D/h7_config.json'))['w']; print('/'.join(repr(x) for x in w))")
mkdir -p $L $O; rc=0
echo "### $(date '+%F %T') H7 짝 차이 시작 ($(git rev-parse --short HEAD)) H7 가중 $W4"
md5sum tools/eval/ntl_eval.py analysis_v15/R6_8b_seed3/pair2.py analysis_v10/oof_v10.npz out/v15/H3/s1042/oof_mean2.npz out/v15/H9/ntl_lora_v15h9_oof.npz $P11 ${XC3#c3=}
ev() { local n=$1; shift; /usr/bin/time -f "  [%e초, 최대 %MKB]" $PY tools/eval/ntl_eval.py "$@" --readers-gate mix --xslot $XC3 --save $O/sk_$n.npz > $L/pair_h7_$n.log 2>&1 || rc=1
       grep -q "^### NTL_EVAL 끝" $L/pair_h7_$n.log || { rc=1; echo "  ※ $n 끝 표시 없음"; tail -n 5 $L/pair_h7_$n.log | sed "s/Traceback/TRACE-BACK/g"; }
       echo "--- $n"; grep -E "^  \[판독기|게이트 \+ Sinkhorn\(SK\): 0|작은 묶음 경로 Δ \(세" $L/pair_h7_$n.log | head -5; }
ev h7  --readers "$R4B,$R8M2,$R9,${R11}" --readers-w $W4
ev b3  --readers "$R4B,$R8M2,$R9" --readers-w $W3 --no-path
echo "--- 짝 차이 H7 − (b″), H7 − V11, (b″) − V11"
$PY analysis_v15/R6_8b_seed3/pair2.py "h7=$O/sk_h7.npz:b3=$O/sk_b3.npz" "h7=$O/sk_h7.npz:V11=$O/sk_h7.npz@base" "b3=$O/sk_b3.npz:V11=$O/sk_b3.npz@base" || rc=1
[ $rc = 0 ] && echo "### H7 PAIR 끝" || echo "== H7 PAIR 실패 =="
