#!/usr/bin/env bash
# v18-H6c R31: 12-10 00:00 KST A를 Kaggle 대기열에서 지키는 명령 (R31_README.md 순서대로 S1이 침)
#   clean [--yes] [--only ntl-…] [--dry-run]   12-09 23:00  우리 QUEUED·RUNNING 커널 목록 → --yes면 'ntl-'만 지우고 그 expq 작업 cancel
#   probe [--dry-run]                          12-09 23:30  입력 없는 T4 탐침 ntl-r31-probe-<시각>을 expq에 냄
#   watch A [A2 …] [--minutes 20] [--dry-run]  00:00 push 뒤 상태를 보고 20분 QUEUED면 "A2를 내라" 한 줄(스스로 내지 않음)
# 자세한 설명: r31_queue.py 머리말. 로그: logs/r31_<명령>_<시각>.log
set -euo pipefail
cd "$(dirname "$0")/../.."
exec .venv/bin/python -u analysis_v18/H6_public/r31_queue.py "$@"
