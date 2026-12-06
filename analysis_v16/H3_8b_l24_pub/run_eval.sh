#!/usr/bin/env bash
# v16-H3 평가 (design.md 6장, 결과 전 고정). 저장소 루트에서 실행. 1코어, 0.5GB 아래, 약 30~40분(추정).
# 판정 입력(주): (c4) 4B / H3m2 / H9 / V16H3 각 1/4 + clean3 X − (b″) 4B / H3m2 / H9 각 1/3 + clean3 X (가중 고정, 게이트 입력 mix), R6 pair2.py.
# 함께 적는 것: (c4) − (b′), (c4) − V11, (c3h) 4B / H3m2 / V16H3 각 1/3 + X − (b″), nested 판독기 가중(넷, 0.1 격자) "판정 입력" 줄, 단독 OOF BA(교체 모드).
# 사용: bash analysis_v16/H3_8b_l24_pub/run_eval.sh > analysis_v16/H3_8b_l24_pub/logs/run_eval.log 2>&1
set -uo pipefail
cd "$(dirname "$0")/../.."
D=analysis_v16/H3_8b_l24_pub; L=$D/logs; O=out/v16/H3/eval; PY=".venv/bin/python -I -W ignore"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
R4B=4B=analysis_v10/oof_v10.npz:lora_logits; R8M2=H3m2=out/v15/H3/s1042/oof_mean2.npz:oof; R9=H9=out/v15/H9/ntl_lora_v15h9_oof.npz:oof
RH=V16H3=out/v16/H3/ntl_lora_v16h3_oof.npz:oof
XC3=c3=out/v15/R12/s_avg3/xenc_scores_clean_avg3.parquet
W3=0.3333333333333333/0.3333333333333333/0.3333333333333334; W4=0.25/0.25/0.25/0.25
mkdir -p $L $O; rc=0
echo "### $(date '+%F %T') V16H3 평가 시작 ($(git rev-parse --short HEAD))"
for f in analysis_v10/oof_v10.npz out/v15/H3/s1042/oof_mean2.npz out/v15/H9/ntl_lora_v15h9_oof.npz out/v16/H3/ntl_lora_v16h3_oof.npz ${XC3#c3=}; do
  [ -s $f ] || { echo "### V16H3 EVAL 실패: 입력 없음 $f"; exit 1; }; done
md5sum tools/eval/ntl_eval.py analysis_v15/R6_8b_seed3/pair2.py analysis_v10/oof_v10.npz out/v15/H3/s1042/oof_mean2.npz out/v15/H9/ntl_lora_v15h9_oof.npz out/v16/H3/ntl_lora_v16h3_oof.npz ${XC3#c3=}
ev() { local n=$1; shift; /usr/bin/time -f "  [%e초, 최대 %MKB]" $PY tools/eval/ntl_eval.py "$@" --save $O/sk_$n.npz > $L/eval_$n.log 2>&1 || rc=1
       grep -q "^### NTL_EVAL 끝" $L/eval_$n.log || { rc=1; echo "  ※ $n 끝 표시 없음"; tail -n 5 $L/eval_$n.log | sed "s/Traceback/TRACE-BACK/g"; }
       echo "--- $n"; grep -E "^  \[판독기|^  \[nested|^  \[같은 가중|게이트 \+ Sinkhorn\(SK\): 0|단독 OOF BA" $L/eval_$n.log | head -8
       sed -n '/^== 판정 입력/,/^### NTL_EVAL 끝/p' $L/eval_$n.log; }
# 1. 가중 고정 구성 (고르기 없음)
ev c4_eq4 --readers "$R4B,$R8M2,$R9,$RH" --readers-w $W4 --readers-gate mix --xslot $XC3
ev b3_eq3 --readers "$R4B,$R8M2,$R9" --readers-w $W3 --readers-gate mix --xslot $XC3 --no-path
ev b2_ii  --readers "$R4B,$R8M2" --readers-w 0.2/0.8 --readers-gate mix --xslot $XC3 --no-path
ev c3h_eq3 --readers "$R4B,$R8M2,$RH" --readers-w $W3 --readers-gate mix --xslot $XC3 --no-path
echo "--- 짝 차이: 판정 입력(주) (c4) − (b″); 참고 (c4) − (b′), (c4) − V11, (c3h) − (b″)"
$PY analysis_v15/R6_8b_seed3/pair2.py "c4=$O/sk_c4_eq4.npz:b3=$O/sk_b3_eq3.npz" "c4=$O/sk_c4_eq4.npz:b2=$O/sk_b2_ii.npz" \
    "c4=$O/sk_c4_eq4.npz:V11=$O/sk_c4_eq4.npz@base" "c3h=$O/sk_c3h_eq3.npz:b3=$O/sk_b3_eq3.npz" || rc=1
# 2. nested 판독기 가중 (넷, 0.1 격자) — 기록
ev nested4 --readers "$R4B,$R8M2,$R9,$RH" --readers-gate mix --xslot $XC3
# 3. 단독 OOF BA·교체 SK (기록, 대 H9 0.6227, H3m s42 0.6164)
ev replace --cand "$RH" --mode replace --slot lora
[ $rc = 0 ] && echo "### V16H3 EVAL 끝" || echo "== V16H3 EVAL 실패 =="
