#!/usr/bin/env bash
# 실험 14-H11 (design.md): n-gram 풀 표본에 ystsuji 정제 행(Claude Code 5종 + maniceet GLM 2종) 더하기. CPU만 씁니다. 저장소 루트에서 실행합니다.
# expq가 표준 출력·오류를 로그로 보냅니다 (check: logs/run_h11_check.log, 본 실행: logs/run_h11.log).
#
#   bash analysis_v14/H11_ystsuji_pool/run_h11.sh check   추가 행·저충실도 행 (D1) → 점검 R0·R2·R3·R4·결정성 (F2·F6) → R5 (C0 fold 0) → P0 (60회)
#                                                         → (P0-a·b 참이면) Y0 prepare → fold 0 fit → P0-c (설계 5.1) → 평가·시뮬레이션·P0-c selftest
#   bash analysis_v14/H11_ystsuji_pool/run_h11.sh         최종 P0(a·b·c) 참 확인 → prepare·fit Y0 (점검의 Y0 캐시가 있으면 prepare 건너뜀, fit은 5 fold 새로)
#                                                         → Y1 → YQ0 → 평가 → 시뮬레이션 (이미 있는 캐시·OOF는 건너뜀)
# 예상(추정): check 약 45분, 본 실행 약 2.2시간. 최대 메모리 약 9GB(fit), 4코어. 결과: out/v14/H11/ (git 제외)
# 끝 표시 "### H11 check 끝" / "### H11 끝", 실패 표시 "### H11 실패" (단계 시각 줄은 "### <시각> <단계>")
set -euo pipefail
cd "$(dirname "$0")/../.."
PY=".venv/bin/python -I -W ignore"
H=analysis_v14/H11_ystsuji_pool
LOG=$H/logs
mkdir -p "$LOG"

stamp() { echo "### $(date '+%F %T') $*"; }
trap 'echo "### H11 실패 (줄 $LINENO, 종료 코드 $?, $(date "+%F %T"))"' ERR

if [[ "${1:-}" == "check" ]]; then
  stamp "H11 check 시작 (commit $(git rev-parse --short HEAD))"
  md5sum data/open-pool/ntl_open_pool.parquet data/aug_pairs/filtered_v14/ystsuji_claude_code_f2_filtered.parquet \
    data/aug_pairs/filtered_v14/ystsuji_maniceet_glm_f2_filtered.parquet data/aug_pairs/filtered_v14/ystsuji_nlm_v5_novel_f2_filtered.parquet \
    out/v14/H7/samples/Q0_target.parquet || true
  stamp "추가 행·저충실도 행 (설계 2장·5장, D1)"
  $PY $H/h11_pool.py add | tee $LOG/h11_add.log
  stamp "재현 점검 R0·R2·R3·R4·결정성 (셀, 표본 Y·YQ F2·F6, 가중치 식, D1 프롬프트 겹침)"
  $PY $H/h11_pool.py check | tee $LOG/h11_check.log
  stamp "재현 점검 R5 (C0 캐시 fold 0 새 fit)"
  $PY $H/h11_pool.py repro | tee $LOG/h11_repro.log
  stamp "P0 (설계 5장: binary_transfer 6쌍 × C·YF2·YF6·N·R × 시드 0·1)"
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 $PY $H/h11_pool.py p0 | tee $LOG/h11_p0.log
  stamp "평가 selftest (Y0 = YQ0 = C0, Y1 = C1)"
  $PY $H/h11_eval.py --selftest --quick | tee $LOG/h11_eval_selftest.log
  stamp "시뮬레이션 selftest (Y0 = YQ0 = C0, Y1 = C1)"
  $PY $H/sim_h11.py --selftest | tee $LOG/sim_h11_selftest.log
  stamp "P0-c selftest (Y0 fold 0 = C0)"
  $PY $H/p0c_h11.py --selftest | tee $LOG/h11_p0c_selftest.log
  if .venv/bin/python -I -c "import json, sys; sys.exit(0 if json.load(open('out/v14/H11/p0.json')).get('p0_ab') is True else 1)"; then
    stamp "P0-c 입력: 군 Y0 prepare (P0-sel 판, 본 실행이 다시 씀)"
    $PY $H/h11_pool.py prepare Y0 | tee $LOG/h11_prepare_y0.log
    stamp "P0-c 입력: Y0 fold 0만 fit (설계 5.1)"
    $PY $H/h11_pool.py fold0 | tee $LOG/h11_fold0.log
    stamp "P0-c (설계 5.1: fold 0 블렌드 SK 방향 점검) → p0.json 최종 P0"
    $PY $H/p0c_h11.py | tee $LOG/h11_p0c.log
  else
    echo "P0-a·P0-b 중 거짓 → P0-c·Y0 prepare 건너뜀, 최종 P0 거짓 (out/v14/H11/p0.json)"
  fi
  echo "### H11 check 끝 ($(date '+%F %T'))"
  exit 0
fi

stamp "H11 시작 (commit $(git rev-parse --short HEAD))"
test -f out/v14/H11/add_rows.parquet -a -f out/v14/H11/lowfid_rows.parquet -a -f out/v14/H11/p0.json
if ! .venv/bin/python -I -c "import json, sys; d = json.load(open('out/v14/H11/p0.json')); sys.exit(0 if d['p0'] is True and d.get('p0c_ok') is True and d.get('fable_variant') in ('F2', 'F6') else 3)"; then
  echo "### H11 실패 (최종 P0(a·b·c) 참 아님) ($(date '+%F %T'))"
  exit 3
fi
echo "최종 P0(a·b·c) 참, fable 판 $(.venv/bin/python -I -c "import json; print(json.load(open('out/v14/H11/p0.json'))['fable_variant'])") (out/v14/H11/p0.json) → 본 fit 진행"
for g in Y0 Y1; do
  stamp "군 $g prepare"
  $PY $H/h11_pool.py prepare $g
  stamp "군 $g fit n5000_bal"
  $PY $H/h11_pool.py fit $g
done
# YQ0 (진단): 실패해도 평가·시뮬레이션은 Y0·Y1로 진행 (설계 4장, S3 스펙 4번).
# 출력은 따로 logs/h11_yq0.log에 쓰고(실패 때 Traceback이 이 로그에 섞이지 않게), 성공하면 그 내용을 여기 옮깁니다.
YQLOG=$LOG/h11_yq0.log
: > $YQLOG
yq_ok=0
stamp "군 YQ0 prepare (진단, 출력 $YQLOG)"
if $PY $H/h11_pool.py prepare YQ0 >> $YQLOG 2>&1; then
  stamp "군 YQ0 fit n5000_bal (진단, 출력 $YQLOG)"
  if $PY $H/h11_pool.py fit YQ0 >> $YQLOG 2>&1; then
    yq_ok=1
  fi
fi
if [[ $yq_ok == 1 ]]; then
  cat $YQLOG
else
  echo "(YQ0 prepare·fit 실패 또는 건너뜀 → 평가·시뮬레이션은 Y0·Y1로 진행, YQ0 줄은 '없음'. 자세한 내용 $YQLOG)"
fi
stamp "평가 (R1·R7·R8, 6장, 사후 P0, D3~D6, C1·C4·C5)"
$PY $H/h11_eval.py | tee $LOG/h11_eval.log
stamp "시뮬레이션 (R6, G2 test 경로, C2·C3)"
$PY $H/sim_h11.py | tee $LOG/sim_h11.log
echo "### H11 끝 ($(date '+%F %T'))"
