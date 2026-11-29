#!/usr/bin/env bash
# 실험 11-H8 (design.md): 확신 높은 fold 검증 행을 가짜 라벨로 n-gram 재학습. CPU만. 저장소 루트에서 실행합니다.
#   expq cmd: bash analysis_v11/H8_pseudo_ngram/run_h8.sh   (로그 analysis_v11/H8_pseudo_ngram/logs/run_h8.log)
# 순서: selftest·가짜 라벨 확인(가벼움) → repro(재현 점검 1, fold 0 fit) → fit P1 → D1 → D2 → D3 → eval
# 예상: fit 군마다 약 23분 + repro 약 5분, 합 약 1시간 45분. 최대 메모리 약 6.5GB, 4코어.
# 산출물: out/v11/H8/ngram_oof_<군>.npz, out/v11/H8/scores.npz. 평가 출력은 logs/h8_eval.log에도.
# 끝 표시 "### H8 끝", 실패 표시 "### H8 실패"
set -euo pipefail
cd "$(dirname "$0")/../.."
PY=".venv/bin/python -I -W ignore"
H=analysis_v11/H8_pseudo_ngram
mkdir -p $H/logs out/v11/H8

stamp() { echo "=== $(date '+%F %T') $*"; }
trap 'echo "### H8 실패 (줄 $LINENO, 종료 코드 $?, $(date "+%F %T"))"' ERR

stamp "H8 시작 (commit $(git rev-parse --short HEAD))"
stamp "selftest: 가짜 행 블록 조립 확인"
$PY $H/h8_fit.py selftest
stamp "가짜 라벨 확인 (fit 없음)"
$PY $H/h8_fit.py select
stamp "repro: 재현 점검 1 (가짜 행 0개, fold 0)"
$PY $H/h8_fit.py repro
for g in P1 D1 D2 D3; do
  stamp "fit $g"
  $PY $H/h8_fit.py fit $g
done
stamp "eval"
$PY $H/h8_eval.py | tee $H/logs/h8_eval.log
echo "### H8 끝 ($(date '+%F %T'))"
