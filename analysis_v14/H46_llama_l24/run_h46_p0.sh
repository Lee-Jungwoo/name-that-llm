#!/usr/bin/env bash
# 실험 14-H46 P0 평가 (CPU, 설계 5장·6.1·6.2·6.4). 저장소 루트에서: bash analysis_v14/H46_llama_l24/run_h46_p0.sh
# 입력: out/v14/H46/h46_fold0_logits.npz, h46_gpu.json (이 PC GPU 산출물, 서버는 rsync로 받음)
#   읽기만: out/v11/H4/ntl_deb_v11h4_oof.npz, analysis_v4/oof_v4.npz, analysis_v10/oof_v10.npz, out/v12/H3/sim_runs.csv,
#           out/v12/H6/stage2/ntl_lora_v12h6_8b_oof.npz, out/v14/H6/ntl_lora_v14h6_oof.npz (참고 분기), data/(train.csv; common.load_oof)
# 파이썬: PY (기본 .venv/bin/python = 서버; 이 PC는 PY=/home/linux/jw/venv-ntl/bin/python. 이 PC 값은 참고, 판정은 서버 값)
# 순서: selftest (R2: X = v9 4B 사본 -> Δ 정확히 0, R3: X = v4 4B -> S2 값) -> 본 평가. 판정 입력 줄(P0-1~4)은 R4 점검 앞에 출력됩니다.
# 로그: analysis_v14/H46_llama_l24/logs/h46_p0_selftest.log, h46_p0_eval.log. 결과 JSON: out/v14/H46/p0_eval.json (+ p0_sim_runs.csv)
# 끝 표시: "### H46 P0 평가 끝", 실패: "### H46 P0 평가 실패"
set -euo pipefail
cd "$(dirname "$0")/../.."
PY=${PY:-.venv/bin/python}
L=analysis_v14/H46_llama_l24/logs
mkdir -p $L
echo "[$(date '+%F %T')] run_h46_p0.sh | PY $PY | git $(git rev-parse --short HEAD) | $(hostname)"
md5sum out/v14/H46/h46_fold0_logits.npz out/v14/H46/h46_gpu.json out/v11/H4/ntl_deb_v11h4_oof.npz analysis_v4/oof_v4.npz analysis_v10/oof_v10.npz \
  out/v12/H3/sim_runs.csv out/v12/H6/stage2/ntl_lora_v12h6_8b_oof.npz out/v14/H6/ntl_lora_v14h6_oof.npz || true
$PY -I -W ignore analysis_v14/H46_llama_l24/h46_p0_eval.py --selftest 2>&1 | tee $L/h46_p0_selftest.log
grep -q '### H46 P0 selftest 끝' $L/h46_p0_selftest.log
$PY -I -W ignore analysis_v14/H46_llama_l24/h46_p0_eval.py 2>&1 | tee $L/h46_p0_eval.log
