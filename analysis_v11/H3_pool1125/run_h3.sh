#!/usr/bin/env bash
# 실험 11-H3 (design.md): n-gram 풀 표본을 11/25 판에서 뽑았을 때. CPU만 씁니다. 저장소 루트에서 실행합니다.
#
#   nohup bash analysis_v11/H3_pool1125/run_h3.sh > analysis_v11/H3_pool1125/logs/run_h3.log 2>&1 &
#
# 단계: 입력 폴더·md5 확인 → 작은 확인(A0 표본 재현) → A1, B0, B1 prepare + fit n5000_bal → 표본·누수 진단
#       → (누수 조건을 넘을 때만) A0·B0 fit n5000_bal_lk → 평가
# 예상: prepare 약 6~10분 + fit 약 21분, 군 셋이면 약 1.5~2시간 (누수 통제 fit이 붙으면 +45분). 최대 메모리 약 6.5GB(fit), 4코어.
# 결과: out/v11_H3/ (git 제외), 로그 analysis_v11/H3_pool1125/logs/{run_h3,h3_diag,h3_eval}.log
# 끝 표시 "### ... H3 끝", 실패 표시 "### ... H3 실패"
set -euo pipefail
cd "$(dirname "$0")/../.."
PY=${PY:-.venv/bin/python}
H=analysis_v11/H3_pool1125
LOG=$H/logs
mkdir -p "$LOG"

stamp() { echo "### $(date '+%F %T') $*"; }
trap 'stamp "H3 실패 (줄 $LINENO, 종료 코드 $?)"' ERR

stamp "H3 시작 (commit $(git rev-parse --short HEAD))"
stamp "입력 폴더와 풀 md5 확인"
md5sum data/open-pool/ntl_open_pool.parquet out/pool_new_20261125/ntl_open_pool.parquet
$PY -I -W ignore $H/h3_pool.py inputs
stamp "작은 확인: 감싼 노트북 셀로 다시 뽑은 A0 표본이 out/pool/cache_n5000과 같은가"
$PY -I -W ignore $H/h3_pool.py check

declare -A ED=([A1]=1118 [B0]=1125 [B1]=1125)
for g in A1 B0 B1; do
  stamp "군 $g prepare (판 ${ED[$g]})"
  NTL_INPUT=out/v11_H3/input_${ED[$g]} $PY -I -W ignore $H/h3_pool.py prepare $g
  stamp "군 $g fit n5000_bal"
  NTL_INPUT=out/v11_H3/input_${ED[$g]} $PY -I -W ignore $H/h3_pool.py fit $g
done

stamp "표본·누수 진단"
$PY -I -W ignore $H/h3_pool.py diag | tee $LOG/h3_diag.log
need_lk=$($PY -I -W ignore $H/h3_pool.py leak_needed)
if [ "$need_lk" = yes ]; then
  for g in A0 B0; do
    stamp "누수 조건을 넘어 군 $g fit n5000_bal_lk"
    NTL_INPUT=out/v11_H3/input_$([ $g = A0 ] && echo 1118 || echo 1125) $PY -I -W ignore $H/h3_pool.py fit_lk $g
  done
else
  stamp "누수 조건 통과: 누수 통제 fit 없음"
fi

stamp "평가"
$PY -I -W ignore $H/h3_eval.py | tee $LOG/h3_eval.log
stamp "H3 끝"
