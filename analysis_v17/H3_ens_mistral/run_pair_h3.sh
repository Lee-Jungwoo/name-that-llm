#!/usr/bin/env bash
# v17-H3 짝 차이 (design.md 5장·5.1): H3 = h3_config.json 고른 가중(H9 / H6 / H11, 게이트 입력 mix) + clean3 X
#   대  v18 기준 = H9 0.4 / H11 0.6 + clean3 X  (v16-H7, LB 0.655; 판정 입력 주, design.md 5.1 결과 전 덧붙임)
#   대  (b″) = 같은 가중 1/3(4B / H3m2 / H9) + clean3 X  (v17 기준, 참고)
# 모두 가중 고정(--readers-w, 고르기 없음), ntl_eval --save, 그다음 R6 pair2.py(프롬프트 150개 paired bootstrap, 고침/망침). H3 판은 작은 묶음 경로도 냄.
# 기대: v18 기준 SK = 0.677594, (b″) SK = 0.6616, H3 SK = h3_config.json cfgs.r_h9_mi_h14.expect.sk
set -uo pipefail
cd "$(dirname "$0")/../.."
D=analysis_v17/H3_ens_mistral; L=$D/logs; O=out/v17/H3/pair; PY=".venv/bin/python -I -W ignore"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
R6=${H6:-H6=out/v16/H6/ntl_lora_v16h6_oof.npz:oof}
P6=${R6#H6=}; P6=${P6%%:*}
R4B=4B=analysis_v10/oof_v10.npz:lora_logits; R8M2=H3m2=out/v15/H3/s1042/oof_mean2.npz:oof; R9=H9=out/v15/H9/ntl_lora_v15h9_oof.npz:oof; R11=H11=out/v15/H11/oof.npz:oof
XC3=c3=out/v15/R12/s_avg3/xenc_scores_clean_avg3.parquet
W3=0.3333333333333333/0.3333333333333333/0.3333333333333334
W18=0.4/0.6
WH3=$($PY -c "import json; c=json.load(open('$D/h3_config.json')); assert c['names']==['H9','H6','H11'] and not c['standin']; print('/'.join(repr(x) for x in c['w']))")
mkdir -p $L $O; rc=0
echo "### $(date '+%F %T') H3 짝 차이 시작 ($(git rev-parse --short HEAD)) H3 가중 H9/H6/H11 $WH3"
md5sum tools/eval/ntl_eval.py analysis_v15/R6_8b_seed3/pair2.py analysis_v10/oof_v10.npz out/v15/H3/s1042/oof_mean2.npz out/v15/H9/ntl_lora_v15h9_oof.npz out/v15/H11/oof.npz $P6 ${XC3#c3=}
ev() { local n=$1; shift; /usr/bin/time -f "  [%e초, 최대 %MKB]" $PY tools/eval/ntl_eval.py "$@" --readers-gate mix --xslot $XC3 --save $O/sk_$n.npz > $L/pair_h3_$n.log 2>&1 || rc=1
       grep -q "^### NTL_EVAL 끝" $L/pair_h3_$n.log || { rc=1; echo "  ※ $n 끝 표시 없음"; tail -n 5 $L/pair_h3_$n.log | sed "s/Traceback/TRACE-BACK/g"; }
       echo "--- $n"; grep -E "^  \[판독기|게이트 \+ Sinkhorn\(SK\): 0|작은 묶음 경로 Δ \(세" $L/pair_h3_$n.log | head -5; }
ev h3  --readers "$R9,$R6,$R11" --readers-w $WH3
ev v18  --readers "$R9,$R11" --readers-w $W18 --no-path
ev b3  --readers "$R4B,$R8M2,$R9" --readers-w $W3 --no-path
echo "--- 짝 차이 H3 − v18 기준 (판정 입력 주), H3 − (b″) (참고), H3 − V11, v18 − V11, (b″) − V11"
$PY analysis_v15/R6_8b_seed3/pair2.py "h3=$O/sk_h3.npz:v18=$O/sk_v18.npz" "h3=$O/sk_h3.npz:b3=$O/sk_b3.npz" "h3=$O/sk_h3.npz:V11=$O/sk_h3.npz@base" \
  "v18=$O/sk_v18.npz:V11=$O/sk_v18.npz@base" "b3=$O/sk_b3.npz:V11=$O/sk_b3.npz@base" || rc=1
[ $rc = 0 ] && echo "### H3 PAIR 끝" || echo "== H3 PAIR 실패 =="
