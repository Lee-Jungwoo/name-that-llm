#!/usr/bin/env bash
# 실험 11-H9 (design.md): gemini-3.7 · 3.8 공개 짝 데이터를 n-gram 풀 표본에 더하기. CPU만 씁니다. 저장소 루트에서 실행합니다.
# expq가 표준 출력·오류를 analysis_v11/H9_aug_gemini/logs/run_h9.log로 보냅니다.
#
# 단계: filter → check → repro → prepare B0 → fit B0 → prepare B1 → fit B1 → eval
# 예상: 필터 약 5분, 점검 약 7분, B0·B1 각각 prepare 약 7분 + fit 약 25분, 평가 약 5분. 합계 약 1시간 25분(추정).
# 최대 메모리 약 8.5GB(fit, 추정), 4코어. 결과: out/v11_H9/ (git 제외)
# 끝 표시 "### H9 끝", 실패 표시 "### H9 실패" (단계 시각 줄은 "### <시각> <단계>")
set -euo pipefail
cd "$(dirname "$0")/../.."
PY=".venv/bin/python -I -W ignore"
H=analysis_v11/H9_aug_gemini
LOG=$H/logs
mkdir -p "$LOG"

stamp() { echo "### $(date '+%F %T') $*"; }
trap 'echo "### H9 실패 (줄 $LINENO, 종료 코드 $?, $(date "+%F %T"))"' ERR

stamp "H9 시작 (commit $(git rev-parse --short HEAD))"
md5sum data/open-pool/ntl_open_pool.parquet data/aug_pairs/c0nn1e_gemini_37_38/generations.csv data/aug_pairs/markbarney_five_models_1k/passages.csv
stamp "필터 (설계 2장)"
$PY $H/h9_pool.py filter | tee $LOG/h9_filter.log
stamp "재현 점검 1·2 (표본, 가중치 식)"
$PY $H/h9_pool.py check
stamp "재현 점검 3 (A0 캐시 fold 0 새 fit)"
$PY $H/h9_pool.py repro
for g in B0 B1; do
  stamp "군 $g prepare"
  $PY $H/h9_pool.py prepare $g
  stamp "군 $g fit n5000_bal"
  $PY $H/h9_pool.py fit $g
done
stamp "평가 (재현 점검 4, 5~7장)"
$PY $H/h9_eval.py | tee $LOG/h9_eval.log
echo "### H9 끝 ($(date '+%F %T'))"
