#!/bin/bash
set -e
cd "$(dirname "$0")/../.."
echo "== v11 check_cell 시작 $(date)"
.venv/bin/python -I -W ignore analysis_v11/H6_gamma_nc/check_cell.py name_that_llm_v11.ipynb
echo "== v11 check_cell 끝 $(date)"
