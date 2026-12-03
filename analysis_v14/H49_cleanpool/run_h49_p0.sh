#!/usr/bin/env bash
# 실험 14-H49 P0 평가 (CPU, 설계 5.2~5.4). 저장소 루트에서: bash analysis_v14/H49_cleanpool/run_h49_p0.sh
# 입력: out/v14/H49/h49_fold0_logits.npz, h49_gpu.json, h49_gpu.log, deb_curve_v14h49_H49.csv, deb_curve_v14h49_C.csv (이 PC GPU 산출물, 서버는 rsync로 받음)
#   읽기만: out/v11/H4/ntl_deb_v11h4_oof.npz, analysis_v4/oof_v4.npz, analysis_v10/oof_v10.npz, out/v12/H3/sim_runs.csv,
#           out/v14/H35/h35_fold0_logits.npz (B7 참고 V11s1, 없으면 건너뜀), data/(train.csv; common.load_oof)
# 파이썬: PY (기본 .venv/bin/python = 서버; 이 PC는 PY=/home/linux/jw/venv-ntl/bin/python. 이 PC의 B2~B4 값은 참고)
# 순서: R6 selftest (모든 H49 = C -> Δ 정확히 0) -> 본 평가. 판정 입력 줄(P0-1~4)은 R4 점검 앞에 출력됩니다.
# 로그: analysis_v14/H49_cleanpool/logs/h49_p0_selftest.log, h49_p0_eval.log. 결과 JSON: out/v14/H49/p0_eval.json (+ p0_sim_runs.csv)
# 끝 표시: "### H49 P0 평가 끝" + "### H49 NTL 대조 끝", 실패: "### H49 P0 평가 실패" / "### H49 NTL 대조 실패"
# R4는 12-04 개정에 따라 보고만(이 PC 기준 M2 0.6431), 멈추지 않음
set -euo pipefail
cd "$(dirname "$0")/../.."
PY=${PY:-.venv/bin/python}
L=analysis_v14/H49_cleanpool/logs
mkdir -p $L
echo "[$(date '+%F %T')] run_h49_p0.sh | PY $PY | git $(git rev-parse --short HEAD) | $(hostname)"
md5sum out/v14/H49/h49_fold0_logits.npz out/v14/H49/h49_gpu.json out/v11/H4/ntl_deb_v11h4_oof.npz analysis_v4/oof_v4.npz analysis_v10/oof_v10.npz out/v12/H3/sim_runs.csv || true
$PY -I -W ignore analysis_v14/H49_cleanpool/h49_p0_eval.py --selftest 2>&1 | tee $L/h49_p0_selftest.log
$PY -I -W ignore analysis_v14/H49_cleanpool/h49_p0_eval.py 2>&1 | tee $L/h49_p0_eval.log
# 12-04 개정 4번: 공용 도구(tools/eval/ntl_eval.py)와 한 번 대조
$PY -I -W ignore analysis_v14/H49_cleanpool/h49_ntl_cross.py 2>&1 | tee $L/h49_ntl_cross.log
