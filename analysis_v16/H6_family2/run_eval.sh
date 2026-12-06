#!/usr/bin/env bash
# v16-H6 평가 (design.md 8장, 결과 전 고정). 저장소 루트에서 실행. 1코어, 0.5GB 아래, 약 40~60분(추정). 학습이 끝난 뒤에만.
# 판정 입력(주) = E1 nested SK 이득: nested (M + V16H6) + clean3 X − nested (M) + clean3 X, R6 pair2.py 짝 차이.
#   M 기본 = 4B / H3m2 / H9 ((b″) 구성). S1이 H11을 구성원으로 넣었으면 H11=<npz:키>를 주고 돌림 → M = 4B / H3m2 / H9 / H11.
#   격자: 판독기 넷 이하 0.1, 다섯 0.2 (E1 run_e1.sh next 규칙).
# 함께 적는 것: 같은 가중 1/k 판, (M + V16H6) − (b′), 단독 OOF BA·교체 SK(기록).
# 사용: [H11=out/v15/H11/<oof>.npz:oof] bash analysis_v16/H6_family2/run_eval.sh > analysis_v16/H6_family2/logs/run_eval.log 2>&1
set -uo pipefail
cd "$(dirname "$0")/../.."
D=analysis_v16/H6_family2; L=$D/logs; O=out/v16/H6/eval; PY=".venv/bin/python -I -W ignore"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
R4B=4B=analysis_v10/oof_v10.npz:lora_logits; R8M2=H3m2=out/v15/H3/s1042/oof_mean2.npz:oof; R9=H9=out/v15/H9/ntl_lora_v15h9_oof.npz:oof
RH=V16H6=out/v16/H6/ntl_lora_v16h6_oof.npz:oof
XC3=c3=out/v15/R12/s_avg3/xenc_scores_clean_avg3.parquet
M="$R4B,$R8M2,$R9"; K=3
if [ -n "${H11:-}" ]; then M="$M,H11=$H11"; K=4; fi
st_of() { [ $1 -le 4 ] && echo 0.1 || echo 0.2; }
eqw() { .venv/bin/python -c "k=$1; print('/'.join([repr(1/k)]*(k-1) + [repr(1 - (k-1)*(1/k))]))"; }
mkdir -p $L $O; rc=0
echo "### $(date '+%F %T') V16H6 평가 시작 ($(git rev-parse --short HEAD)) | M = $M (판독기 $K개) + V16H6"
for f in analysis_v10/oof_v10.npz out/v15/H3/s1042/oof_mean2.npz out/v15/H9/ntl_lora_v15h9_oof.npz out/v16/H6/ntl_lora_v16h6_oof.npz ${XC3#c3=} ${H11:+${H11%%:*}}; do
  [ -s $f ] || { echo "### V16H6 EVAL 실패: 입력 없음 $f"; exit 1; }; done
md5sum tools/eval/ntl_eval.py analysis_v15/R6_8b_seed3/pair2.py analysis_v10/oof_v10.npz out/v15/H3/s1042/oof_mean2.npz out/v15/H9/ntl_lora_v15h9_oof.npz \
  out/v16/H6/ntl_lora_v16h6_oof.npz ${XC3#c3=} ${H11:+${H11%%:*}}
ev() { local n=$1; shift; /usr/bin/time -f "  [%e초, 최대 %MKB]" $PY tools/eval/ntl_eval.py "$@" --save $O/sk_$n.npz > $L/eval_$n.log 2>&1 || rc=1
       grep -q "^### NTL_EVAL 끝" $L/eval_$n.log || { rc=1; echo "  ※ $n 끝 표시 없음"; tail -n 5 $L/eval_$n.log | sed "s/Traceback/TRACE-BACK/g"; }
       echo "--- $n"; grep -E "^  \[판독기|^  \[nested|^  \[같은 가중|게이트 \+ Sinkhorn\(SK\): 0|단독 OOF BA" $L/eval_$n.log | head -8
       sed -n '/^== 판정 입력/,/^### NTL_EVAL 끝/p' $L/eval_$n.log; }
# 1. 판정 입력(주): nested 판독기 가중 (M + V16H6) vs (M), 둘 다 clean3 X, 게이트 입력 mix
ev nested_MH6 --readers "$M,$RH" --readers-gate mix --xslot $XC3 --readers-step $(st_of $((K + 1)))
ev nested_M   --readers "$M" --readers-gate mix --xslot $XC3 --readers-step $(st_of $K) --no-path
# 2. 같은 가중 1/k 판 (기록), (b′) 기준 (기록)
ev eq_MH6 --readers "$M,$RH" --readers-w $(eqw $((K + 1))) --readers-gate mix --xslot $XC3 --no-path
ev eq_M   --readers "$M" --readers-w $(eqw $K) --readers-gate mix --xslot $XC3 --no-path
ev b2_ii  --readers "$R4B,$R8M2" --readers-w 0.2/0.8 --readers-gate mix --xslot $XC3 --no-path
echo "--- 짝 차이: 판정 입력(주) nested (M + V16H6) − nested (M); 기록: 같은 가중, (M + V16H6) − (b′), − V11"
$PY analysis_v15/R6_8b_seed3/pair2.py "MH6=$O/sk_nested_MH6.npz:M=$O/sk_nested_M.npz" "eqMH6=$O/sk_eq_MH6.npz:eqM=$O/sk_eq_M.npz" \
    "MH6=$O/sk_nested_MH6.npz:b2=$O/sk_b2_ii.npz" "MH6=$O/sk_nested_MH6.npz:V11=$O/sk_nested_MH6.npz@base" || rc=1
# 3. 단독 OOF BA·교체 SK (기록, 실패 기준 단독 < 0.58; 대 H3m s42 0.6164, H9 0.6227)
ev replace --cand "$RH" --mode replace --slot lora
# 4. 오류 겹침 (기록): 단독 1순위가 H3m2·H9와 다른 비율
$PY -c "
import numpy as np
a=np.load('out/v16/H6/ntl_lora_v16h6_oof.npz'); y=a['y']; p=a['oof'].argmax(1)
for n,f in (('H3m2','out/v15/H3/s1042/oof_mean2.npz'),('H9','out/v15/H9/ntl_lora_v15h9_oof.npz')):
    q=np.load(f)['oof'].argmax(1); print(f'오류 겹침 V16H6 vs {n}: 1순위 다름 {(p!=q).mean():.4f} | 둘 다 틀림 {((p!=y)&(q!=y)).mean():.4f} | V16H6만 맞음 {((p==y)&(q!=y)).sum()} / {n}만 맞음 {((p!=y)&(q==y)).sum()}')
" || rc=1
[ $rc = 0 ] && echo "### V16H6 EVAL 끝" || echo "== V16H6 EVAL 실패 =="
