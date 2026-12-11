#!/usr/bin/env bash
# 부록 B(#5 ll8v5 fp16) K0-PC: run_k0pc_h15.sh를 CARD=ll8로. K0 (b′) 실패 뒤 S1이 정할 때만.
CARD=ll8 exec bash "$(dirname "$0")/run_k0pc_h15.sh"
