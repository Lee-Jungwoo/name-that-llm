#!/bin/bash
# v21-H3 (a): 셀 9 pool 블록 글자 그대로, 판 20 · 22 각각 새 프로세스로 (벽시계 · 최대 RSS)
set -e
cd /home/ubuntu/develop/jungwoo/cau/26_2/name-that-llm
PY=.venv/bin/python
nice -n 10 $PY analysis_v21/H3_poolrep/pool_rep.py cell9 v20 data/open-pool-v13/ntl_open_pool.parquet
nice -n 10 $PY analysis_v21/H3_poolrep/pool_rep.py cell9 v22 out/v21/H3/pool_v22/ntl_open_pool.parquet
echo "H3 CELL9 DONE"
