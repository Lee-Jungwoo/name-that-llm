#!/usr/bin/env bash
# 실험 11-H2 노트북 점검 (CPU, 무거움): unit -> full. 저장소 루트에서 실행. 출력은 expq 로그(logs/verify_full.log)로.
set -euo pipefail
cd "$(dirname "$0")/../.."
D=analysis_v11/H2_centered_twins
.venv/bin/python -I -W ignore $D/verify_v11_H2.py unit
.venv/bin/python -I -W ignore $D/verify_v11_H2.py full
echo "H2_VERIFY_ALL_DONE"
