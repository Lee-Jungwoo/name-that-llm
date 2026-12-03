#!/usr/bin/env bash
# 실험 14-H30 P0 평가 (CPU, 설계 4.2~4.4). 저장소 루트에서: bash analysis_v14/H30_tta/run_h30_p0.sh
# 입력: out/v14/H30/h30_fold0_logits.npz, h30_adapt_fold0.json, h30_gpu.log (이 PC GPU 산출물, 서버는 rsync로 받음)
# 파이썬: PY (기본 .venv/bin/python = 서버; 이 PC는 PY=/home/linux/jw/venv-ntl/bin/python. 이 PC 값은 참고)
# 순서: T5 selftest (A = B0 -> Δ 정확히 0) -> 본 평가. 판정 입력 줄(B1~B3, P0-1~3)은 R4 점검 앞에 출력됩니다.
# 로그: analysis_v14/H30_tta/logs/h30_p0_selftest.log, h30_p0_eval.log. 결과 JSON: out/v14/H30/p0_eval.json
# 끝 표시: "### H30 P0 평가 끝", 실패: "### H30 P0 평가 실패"
set -euo pipefail
cd "$(dirname "$0")/../.."
PY=${PY:-.venv/bin/python}
L=analysis_v14/H30_tta/logs
mkdir -p $L
echo "[$(date '+%F %T')] run_h30_p0.sh | PY $PY | git $(git rev-parse --short HEAD) | $(hostname)"
md5sum out/v14/H30/h30_fold0_logits.npz out/v14/H30/h30_adapt_fold0.json out/v11/H4/ntl_deb_v11h4_oof.npz analysis_v4/oof_v4.npz analysis_v10/oof_v10.npz
$PY -I -W ignore analysis_v14/H30_tta/h30_p0_eval.py --selftest 2>&1 | tee $L/h30_p0_selftest.log
$PY -I -W ignore analysis_v14/H30_tta/h30_p0_eval.py 2>&1 | tee $L/h30_p0_eval.log
