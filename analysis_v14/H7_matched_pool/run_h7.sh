#!/usr/bin/env bash
# 실험 14-H7 (design.md): n-gram 풀 표본의 목표 5개 라벨을 같은 프롬프트 짝 우선으로 뽑기 (+ S5 NIM glm-5.3-flash). CPU만 씁니다. 저장소 루트에서 실행합니다.
# expq가 표준 출력·오류를 로그로 보냅니다 (check: logs/run_h7_check.log, 본 실행: logs/run_h7.log).
#
#   bash analysis_v14/H7_matched_pool/run_h7.sh check   후보·NIM (D1) → 점검 R0·R2·R3·R4·결정성 → R5 (C0 fold 0) → P0 (24회) → 평가 selftest → 시뮬레이션 selftest
#   bash analysis_v14/H7_matched_pool/run_h7.sh         P0 참 확인 → prepare·fit M0 → M1 → Q0 → 평가 → 시뮬레이션 (이미 있는 캐시·OOF는 건너뜀)
# 예상(추정): check 약 45분, 본 실행 약 2시간. 최대 메모리 약 8.5GB(fit), 4코어. 결과: out/v14/H7/ (git 제외)
# 끝 표시 "### H7 check 끝" / "### H7 끝", 실패 표시 "### H7 실패" (단계 시각 줄은 "### <시각> <단계>")
set -euo pipefail
cd "$(dirname "$0")/../.."
PY=".venv/bin/python -I -W ignore"
H=analysis_v14/H7_matched_pool
LOG=$H/logs
mkdir -p "$LOG"

stamp() { echo "### $(date '+%F %T') $*"; }
trap 'echo "### H7 실패 (줄 $LINENO, 종료 코드 $?, $(date "+%F %T"))"' ERR

if [[ "${1:-}" == "check" ]]; then
  stamp "H7 check 시작 (commit $(git rev-parse --short HEAD))"
  md5sum data/open-pool/ntl_open_pool.parquet data/aug_pairs/gen_glm-5_3-flash/nim_glm53flash_v14_clean.parquet \
    data/aug_pairs/gen_glm-5_3-flash/nim_glm53flash_v12_clean.parquet || true
  grep -F '| s5_v14_nim_eval |' out/orchestration/cpu_queue.md || echo "(cpu_queue.md에 s5_v14_nim_eval 줄 없음)"
  stamp "후보·NIM (설계 2장, D1)"
  $PY $H/h7_pool.py cand | tee $LOG/h7_cand.log
  stamp "재현 점검 R0·R2·R3·R4·결정성 (셀, 표본, 가중치 식, D1 선택 통계)"
  $PY $H/h7_pool.py check | tee $LOG/h7_check.log
  stamp "재현 점검 R5 (C0 캐시 fold 0 새 fit)"
  $PY $H/h7_pool.py repro | tee $LOG/h7_repro.log
  stamp "P0 (설계 5장: binary_transfer 4쌍 × C·Q·M × 시드 0·1)"
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 $PY $H/h7_pool.py p0 | tee $LOG/h7_p0.log
  stamp "평가 selftest (M0 = Q0 = C0, M1 = C1)"
  $PY $H/h7_eval.py --selftest --quick | tee $LOG/h7_eval_selftest.log
  stamp "시뮬레이션 selftest (M0 = Q0 = C0, M1 = C1)"
  $PY $H/sim_h7.py --selftest | tee $LOG/sim_h7_selftest.log
  echo "### H7 check 끝 ($(date '+%F %T'))"
  exit 0
fi

stamp "H7 시작 (commit $(git rev-parse --short HEAD))"
test -f out/v14/H7/cand.parquet -a -f out/v14/H7/nim_rows.parquet -a -f out/v14/H7/p0.json
if ! .venv/bin/python -I -c "import json, sys; sys.exit(0 if json.load(open('out/v14/H7/p0.json'))['p0'] is True else 3)"; then
  echo "### H7 실패 (P0 거짓) ($(date '+%F %T'))"
  exit 3
fi
echo "P0 참 (out/v14/H7/p0.json) → 본 fit 진행"
for g in M0 M1 Q0; do
  stamp "군 $g prepare"
  $PY $H/h7_pool.py prepare $g
  stamp "군 $g fit n5000_bal"
  $PY $H/h7_pool.py fit $g
done
stamp "평가 (R1·R7·R8, 6장, 사후 P0, D3~D5, C1·C4·C5)"
$PY $H/h7_eval.py | tee $LOG/h7_eval.log
stamp "시뮬레이션 (R6, G2 test 경로, C2·C3)"
$PY $H/sim_h7.py | tee $LOG/sim_h7.log
echo "### H7 끝 ($(date '+%F %T'))"
