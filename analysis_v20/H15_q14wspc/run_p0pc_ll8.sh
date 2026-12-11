#!/usr/bin/env bash
# 부록 B(#5 ll8v5 fp16) P0-PC: run_p0pc_h15.sh를 CARD=ll8로(STOP_H · HARD_H는 ll8 K0 (d)).
CARD=ll8 exec bash "$(dirname "$0")/run_p0pc_h15.sh"
