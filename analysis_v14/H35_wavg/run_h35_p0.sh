#!/usr/bin/env bash
# 실험 14-H35 P0 평가 (CPU, 설계 4장·5.2~5.4). 저장소 루트에서: bash analysis_v14/H35_wavg/run_h35_p0.sh
# 입력: out/v14/H35/h35_fold0_logits.npz, h35_gpu.json, h35_gpu.log, deb_curve_v14h35.csv (이 PC GPU 산출물, 서버는 rsync로 받음)
#   읽기만: out/v11/H4/ntl_deb_v11h4_oof.npz, analysis_v4/oof_v4.npz, analysis_v10/oof_v10.npz, out/v12/H3/sim_runs.csv,
#           out/v14/H30/h30_fold0_logits.npz (R1b 참고, 없으면 건너뜀), data/(train.csv; common.load_oof)
# 파이썬: PY (기본 .venv/bin/python = 서버; 이 PC는 PY=/home/linux/jw/venv-ntl/bin/python. 이 PC 값은 참고)
# 순서: T6 selftest (모든 X = C0 -> Δ 정확히 0) -> 본 평가. 판정 입력 줄(B2·B3·B4, 군 EMA·SWA의 P0-1~3)은 R4 점검 앞에 출력됩니다.
# 로그: analysis_v14/H35_wavg/logs/h35_p0_selftest.log, h35_p0_eval.log. 결과 JSON: out/v14/H35/p0_eval.json (+ p0_sim_runs.csv)
# 끝 표시: "### H35 P0 평가 끝", 실패: "### H35 P0 평가 실패"
set -euo pipefail
cd "$(dirname "$0")/../.."
PY=${PY:-.venv/bin/python}
L=analysis_v14/H35_wavg/logs
mkdir -p $L
echo "[$(date '+%F %T')] run_h35_p0.sh | PY $PY | git $(git rev-parse --short HEAD) | $(hostname)"
md5sum out/v14/H35/h35_fold0_logits.npz out/v14/H35/h35_gpu.json out/v11/H4/ntl_deb_v11h4_oof.npz analysis_v4/oof_v4.npz analysis_v10/oof_v10.npz out/v12/H3/sim_runs.csv
$PY -I -W ignore analysis_v14/H35_wavg/h35_p0_eval.py --selftest 2>&1 | tee $L/h35_p0_selftest.log
$PY -I -W ignore analysis_v14/H35_wavg/h35_p0_eval.py 2>&1 | tee $L/h35_p0_eval.log
