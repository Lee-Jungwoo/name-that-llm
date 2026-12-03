#!/usr/bin/env bash
# 실험 14-H20 P0 평가 (CPU, 설계 5장·6.2·6.3). 저장소 루트에서: bash analysis_v14/H20_lora_s2_aug/run_h20_p0.sh
# 입력: out/v14/H20/h20_fold0_logits.npz, h20_gpu.json (이 PC GPU 산출물, 서버는 rsync로 받음)
#   읽기만: out/v11/H4/ntl_deb_v11h4_oof.npz, analysis_v4/oof_v4.npz, analysis_v10/oof_v10.npz, out/v12/H3/sim_runs.csv, data/(train.csv; common.load_oof)
# 파이썬: PY (기본 .venv/bin/python = 서버; 이 PC는 PY=/home/linux/jw/venv-ntl/bin/python. 이 PC 값은 참고)
# 순서: R5 selftest (모든 H20 = H20raw = C0, b = 0 -> Δ 정확히 0) -> 본 평가. 판정 입력 줄(P0-1~4, 군 H20; H20raw 보고만)은 R4 점검 앞에 출력됩니다.
# 로그: analysis_v14/H20_lora_s2_aug/logs/h20_p0_selftest.log, h20_p0_eval.log. 결과 JSON: out/v14/H20/p0_eval.json (+ p0_sim_runs.csv)
# 끝 표시: "### H20 P0 평가 끝", 실패: "### H20 P0 평가 실패"
set -euo pipefail
cd "$(dirname "$0")/../.."
PY=${PY:-.venv/bin/python}
L=analysis_v14/H20_lora_s2_aug/logs
mkdir -p $L
echo "[$(date '+%F %T')] run_h20_p0.sh | PY $PY | git $(git rev-parse --short HEAD) | $(hostname)"
md5sum out/v14/H20/h20_fold0_logits.npz out/v14/H20/h20_gpu.json out/v11/H4/ntl_deb_v11h4_oof.npz analysis_v4/oof_v4.npz analysis_v10/oof_v10.npz out/v12/H3/sim_runs.csv
$PY -I -W ignore analysis_v14/H20_lora_s2_aug/h20_p0_eval.py --selftest 2>&1 | tee $L/h20_p0_selftest.log
$PY -I -W ignore analysis_v14/H20_lora_s2_aug/h20_p0_eval.py 2>&1 | tee $L/h20_p0_eval.log
