#!/usr/bin/env bash
# v15-H10 CPU 평가 (design.md 4·5장). 저장소 루트에서. DRY=1이면 가짜 커널 출력(fake_kout.py)으로 도구만 점검.
# 로그: analysis_v15/H10_family_lm/logs/eval.log (DRY: eval_dry.log). NOPROXY=1이면 대리 B 전이(iii)를 건너뜀.
set -euo pipefail
cd "$(dirname "$0")/../.."
H=analysis_v15/H10_family_lm
PY=".venv/bin/python -I -W ignore"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
if [ "${DRY:-0}" = 1 ]; then D=out/v15/H10/dry; KO=$D/kernel_out; rm -rf "$D"; $PY $H/fake_kout.py $KO; else D=out/v15/H10; KO=$D/kernel_out; fi
echo "### $(date '+%F %T') H10 평가 시작 ($(git rev-parse --short HEAD)) D=$D"
$PY $H/h10_feats.py --kout $KO --out $D
$PY $H/e1mix.py $D/cand/E1mix.npz
NE="$PY tools/eval/ntl_eval.py"
for C in $(ls $D/cand/ | grep -v proxy | grep -v E1mix | sed 's/\.npz$//'); do
  echo; echo "######## ntl_eval 더하기 $C (w 0.1,0.2,0.3 nested, 대 V11)"
  $NE --cand $C=$D/cand/$C.npz:oof --mode add --w 0.1,0.2,0.3 --take lora $( [ "$C" = FAM ] || echo --no-path ) | tee $D/eval_add_$C.txt
done
echo; echo "######## E1 판독기 앙상블(4B + H3m 0.5/0.5) 교체만"
$NE --cand E1mix=$D/cand/E1mix.npz:oof --mode replace --slot lora --save $D/sk_E1.npz | tee $D/eval_E1.txt
echo; echo "######## E1 교체 + FAM 더하기 (w2 0, 0.1, 0.2, 0.3 nested)"
$NE --cand E1mix=$D/cand/E1mix.npz:oof --mode replace --slot lora --cand2 FAM=$D/cand/FAM.npz:oof --w2 0.1,0.2,0.3 --save $D/sk_E1FAM.npz | tee $D/eval_E1FAM.txt
$PY $H/e1_delta.py $D/sk_E1.npz $D/sk_E1FAM.npz
W=$(grep -o "고른 몫 \[[^]]*\]" $D/eval_add_FAM.txt | head -1 | $PY -c "import sys,re,collections; v=[float(x) for x in re.findall(r'[0-9.]+',sys.stdin.read())]; c=collections.Counter(v); m=max(c.values()); print(min(k for k in c if c[k]==m))")
if [ "${NOPROXY:-0}" = 1 ]; then
  echo; echo "######## 대리 B 전이 건너뜀 (NOPROXY=1, S1 범위 줄임: 선별 (i)(ii)까지만; w* 참고 = $W)"
else
  echo; echo "######## 대리 B 전이 (w* = $W, OOF nested가 가장 많이 고른 몫, 같으면 작은 쪽)"
  $PY $H/h10_proxy.py --wstar $W --cand FAM --dir $D
fi
echo "### H10 평가 끝"
