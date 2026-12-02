#!/usr/bin/env bash
# 실험 14-H3 (design.md): n-gram 분기 풀 표본의 kimi-k3 행을 reasoning=high 정제 출처로 바꾸기. CPU만 씁니다. 저장소 루트에서 실행합니다.
# expq가 표준 출력·오류를 로그로 보냅니다 (check: logs/run_h3k_check.log, 본 실행: logs/run_h3k.log).
#
#   bash analysis_v14/H3_kimi_pool/run_h3k.sh check   kimi 풀 → 점검 R0·R2·R3·R4 → R5 (C0 fold 0) → 평가 selftest → 시뮬레이션 selftest
#   bash analysis_v14/H3_kimi_pool/run_h3k.sh         prepare·fit K0 → K1 → KH0 → 평가 → 시뮬레이션 (이미 있는 캐시·OOF는 건너뜀)
# 예상(추정): check 약 25분, 본 실행 약 2시간. 최대 메모리 약 8.5GB(fit), 4코어. 결과: out/v14/H3/ (git 제외)
# 끝 표시 "### H3 check 끝" / "### H3 끝", 실패 표시 "### H3 실패" (단계 시각 줄은 "### <시각> <단계>")
set -euo pipefail
cd "$(dirname "$0")/../.."
PY=".venv/bin/python -I -W ignore"
H=analysis_v14/H3_kimi_pool
LOG=$H/logs
mkdir -p "$LOG"

stamp() { echo "### $(date '+%F %T') $*"; }
trap 'echo "### H3 실패 (줄 $LINENO, 종료 코드 $?, $(date "+%F %T"))"' ERR

if [[ "${1:-}" == "check" ]]; then
  stamp "H3 check 시작 (commit $(git rev-parse --short HEAD))"
  md5sum data/open-pool/ntl_open_pool.parquet data/aug_pairs/filtered_v12/markbarney_4labels_f2_filtered.parquet \
    data/aug_pairs/filtered_v14/adisak_kimi_k3_f2_filtered.parquet
  stamp "kimi 풀 (설계 2장, D1)"
  $PY $H/h3k_pool.py kimi | tee $LOG/h3k_kimi.log
  stamp "재현 점검 R0·R2·R3·R4 (셀, 표본, 가중치 식)"
  $PY $H/h3k_pool.py check | tee $LOG/h3k_check.log
  stamp "재현 점검 R5 (C0 캐시 fold 0 새 fit)"
  $PY $H/h3k_pool.py repro | tee $LOG/h3k_repro.log
  stamp "평가 selftest (K0 = KH0 = C0, K1 = C1)"
  $PY $H/h3k_eval.py --selftest --quick | tee $LOG/h3k_eval_selftest.log
  stamp "시뮬레이션 selftest (K0 = KH0 = C0, K1 = C1)"
  $PY $H/sim_h3k.py --selftest | tee $LOG/sim_h3k_selftest.log
  echo "### H3 check 끝 ($(date '+%F %T'))"
  exit 0
fi

stamp "H3 시작 (commit $(git rev-parse --short HEAD))"
test -f out/v14/H3/kimi_pool.parquet -a -f out/v14/H3/kimi_pool_high.parquet
for g in K0 K1 KH0; do
  stamp "군 $g prepare"
  $PY $H/h3k_pool.py prepare $g
  stamp "군 $g fit n5000_bal"
  $PY $H/h3k_pool.py fit $g
done
stamp "평가 (R1·R7·R8, 5.1, D2~D5, C1·C4·C5)"
$PY $H/h3k_eval.py | tee $LOG/h3k_eval.log
stamp "시뮬레이션 (R6, G2 test 경로, C2·C3)"
$PY $H/sim_h3k.py | tee $LOG/sim_h3k.log
echo "### H3 끝 ($(date '+%F %T'))"
