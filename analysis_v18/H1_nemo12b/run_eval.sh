#!/usr/bin/env bash
# v18-H1 평가 (design.md 8장, R18: 비교 기준 = v18 기준 구성). v16-H6 run_eval.sh v18 판 복사. 저장소 루트에서 실행. 1코어, 약 1시간(추정). 학습이 끝난 뒤에만.
# 판정 입력(주) = (H9 + H11 + V18H1) nested 판독기 가중 + clean3 X − v18 기준 구성(H9 0.4 + H11 0.6 고정 + clean3 X), R6 pair2.py 짝 차이.
#   기준 가중 0.4/0.6은 OOF 전체에서 고른 값이라(H7 result 1장) 이 Δ는 후보에 불리한 쪽(보수적).
# 함께 적는 것(판정에 안 씀): nested − nested(H9 + H11)(편향 없음), 같은 가중 1/3 − 1/2, 기준 가중을 w만큼 줄인 판(w 0.1·0.2·0.3), 단독 OOF BA·교체 SK, 오류 겹침.
# 사용: bash analysis_v18/H1_nemo12b/run_eval.sh > analysis_v18/H1_nemo12b/logs/run_eval.log 2>&1
set -uo pipefail
cd "$(dirname "$0")/../.."
D=analysis_v18/H1_nemo12b; L=$D/logs; O=out/v18/H1/eval; PY=".venv/bin/python -I -W ignore"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
R9=H9=out/v15/H9/ntl_lora_v15h9_oof.npz:oof; R11=H11=out/v15/H11/oof.npz:oof
RH=V18H1=out/v18/H1/ntl_lora_v18h1_oof.npz:oof
XC3=c3=out/v15/R12/s_avg3/xenc_scores_clean_avg3.parquet
M="$R9,$R11"
mkdir -p $L $O; rc=0
echo "### $(date '+%F %T') V18H1 평가 시작 ($(git rev-parse --short HEAD)) | v18 기준 = H9 0.4 + H11 0.6 + clean3 X | 후보 = nested (H9 + H11 + V18H1) + X"
for f in out/v15/H9/ntl_lora_v15h9_oof.npz out/v15/H11/oof.npz out/v18/H1/ntl_lora_v18h1_oof.npz ${XC3#c3=}; do
  [ -s $f ] || { echo "== V18H1 EVAL 실패 == 입력 없음 $f"; exit 1; }; done
md5sum tools/eval/ntl_eval.py analysis_v15/R6_8b_seed3/pair2.py out/v15/H9/ntl_lora_v15h9_oof.npz out/v15/H11/oof.npz out/v18/H1/ntl_lora_v18h1_oof.npz ${XC3#c3=}
ev() { local n=$1; shift; /usr/bin/time -f "  [%e초, 최대 %MKB]" $PY tools/eval/ntl_eval.py "$@" --save $O/sk_$n.npz > $L/eval_$n.log 2>&1 || rc=1
       grep -q "^### NTL_EVAL 끝" $L/eval_$n.log || { rc=1; echo "  ※ $n 끝 표시 없음"; tail -n 5 $L/eval_$n.log | sed "s/Traceback/TRACE-BACK/g"; }
       echo "--- $n"; grep -E "^  \[판독기|^  \[nested|^  \[같은 가중|게이트 \+ Sinkhorn\(SK\): 0|단독 OOF BA" $L/eval_$n.log | head -8
       sed -n '/^== 판정 입력/,/^### NTL_EVAL 끝/p' $L/eval_$n.log; }
# 1. 판정 입력(주): nested (H9 + H11 + V18H1) vs v18 기준 고정 0.4/0.6, 둘 다 clean3 X, 게이트 입력 mix
ev nested_MH1 --readers "$M,$RH" --readers-gate mix --xslot $XC3 --readers-step 0.1
ev v18        --readers "$M" --readers-w 0.4/0.6 --readers-gate mix --xslot $XC3 --no-path
# 2. 기록: nested (H9 + H11), 같은 가중, 기준 가중을 w만큼 줄인 판
ev nested_M --readers "$M" --readers-gate mix --xslot $XC3 --readers-step 0.1 --no-path
ev eq_MH1   --readers "$M,$RH" --readers-w 0.3333333333333333/0.3333333333333333/0.33333333333333337 --readers-gate mix --xslot $XC3 --no-path
ev eq_M     --readers "$M" --readers-w 0.5/0.5 --readers-gate mix --xslot $XC3 --no-path
for w in 0.1 0.2 0.3; do
  ww=$(.venv/bin/python -c "w=$w; a=0.4*(1-w); b=0.6*(1-w); print(f'{a!r}/{b!r}/{1-a-b!r}')")
  ev v18w$w --readers "$M,$RH" --readers-w $ww --readers-gate mix --xslot $XC3 --no-path
done
echo "--- 짝 차이: 판정 입력(주) nested (H9 + H11 + V18H1) − v18 기준; 기록: nested − nested, 같은 가중, 기준 줄인 판, − V11"
$PY analysis_v15/R6_8b_seed3/pair2.py "MH1=$O/sk_nested_MH1.npz:v18=$O/sk_v18.npz" "MH1=$O/sk_nested_MH1.npz:M=$O/sk_nested_M.npz" \
    "eqMH1=$O/sk_eq_MH1.npz:eqM=$O/sk_eq_M.npz" "w01=$O/sk_v18w0.1.npz:v18=$O/sk_v18.npz" "w02=$O/sk_v18w0.2.npz:v18=$O/sk_v18.npz" \
    "w03=$O/sk_v18w0.3.npz:v18=$O/sk_v18.npz" "MH1=$O/sk_nested_MH1.npz:V11=$O/sk_nested_MH1.npz@base" || rc=1
# 3. 단독 OOF BA·교체 SK (기록, 실패 기준 단독 < 0.6227(H9); 대 H11 0.6376)
ev replace --cand "$RH" --mode replace --slot lora
# 4. 오류 겹침 (기록): 단독 1순위가 H9·H11과 다른 비율
$PY -c "
import numpy as np
a=np.load('out/v18/H1/ntl_lora_v18h1_oof.npz'); y=a['y']; p=a['oof'].argmax(1)
for n,f in (('H9','out/v15/H9/ntl_lora_v15h9_oof.npz'),('H11','out/v15/H11/oof.npz')):
    q=np.load(f)['oof'].argmax(1); print(f'오류 겹침 V18H1 vs {n}: 1순위 다름 {(p!=q).mean():.4f} | 둘 다 틀림 {((p!=y)&(q!=y)).mean():.4f} | V18H1만 맞음 {((p==y)&(q!=y)).sum()} / {n}만 맞음 {((p!=y)&(q==y)).sum()}')
" || rc=1
# 5. (기록, 있으면) 두 Mistral 계열: nested (H9 + H11 + V16H6 + V18H1) − nested (H9 + H11 + V16H6)
if [ -s out/v16/H6/ntl_lora_v16h6_oof.npz ]; then
  R6=V16H6=out/v16/H6/ntl_lora_v16h6_oof.npz:oof
  ev nested_M6H1 --readers "$M,$R6,$RH" --readers-gate mix --xslot $XC3 --readers-step 0.1 --no-path
  ev nested_M6   --readers "$M,$R6" --readers-gate mix --xslot $XC3 --readers-step 0.1 --no-path
  $PY analysis_v15/R6_8b_seed3/pair2.py "M6H1=$O/sk_nested_M6H1.npz:M6=$O/sk_nested_M6.npz" || rc=1
else echo "--- (기록) V16H6 OOF 없음: 두 Mistral 계열 비교 건너뜀"; fi
[ $rc = 0 ] && echo "### V18H1 EVAL 끝" || echo "== V18H1 EVAL 실패 =="
