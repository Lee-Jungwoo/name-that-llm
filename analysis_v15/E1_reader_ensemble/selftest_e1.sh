#!/usr/bin/env bash
# v15-E1 selftest (design.md 3장 S0~S2). 저장소 루트에서 실행. 1코어, 0.3GB, 약 6분.
#   S0: 고치기 전 로그(logs/pre/)와 고친 뒤 같은 명령의 로그가 "[N초]"만 빼고 같음
#   S1: 판독기 하나(4B v9) → SK Δ 0, 고침 0 / 망침 0 (mix, first)
#   S2: 4B + H3m s42, --readers-gate first --readers-w 0.5/0.5 의 SK 예측 = --mode add --w 0.3 의 SK 예측 (2,699행),
#       격자 nested(first) = --mode add --w 0.06..0.6 nested
set -u
cd "$(dirname "$0")/../.."
D=analysis_v15/E1_reader_ensemble
L=$D/logs/selftest; P=$D/logs/post; O=out/v15/E1/selftest
mkdir -p $L $P $O
PY=".venv/bin/python -I -W ignore"
EV="$PY tools/eval/ntl_eval.py"
V9=v9=analysis_v10/oof_v10.npz:lora_logits
H3M=H3m=out/v15/H3/oof.npz:oof
XC3=c3=out/v15/R12/s_avg3/xenc_scores_clean_avg3.parquet
bad=0
strip() { sed -E 's/\[[0-9]+초\]//' "$1"; }

echo "== S0 기존 출력 불변"
$EV > $P/plain.log 2>&1
$EV --selftest > $P/selftest.log 2>&1
$EV --cand H3m=out/v15/H3/oof.npz:oof --mode add --w 0.1,0.2,0.3 --take lora > $P/add_h3m.log 2>&1
$EV --cand H3m=out/v15/H3/oof.npz:oof --mode replace --slot lora --xslot $XC3 --no-path > $P/rep_x.log 2>&1
for n in plain selftest add_h3m rep_x; do
  if diff <(strip $D/logs/pre/$n.log) <(strip $P/$n.log) > $L/s0_$n.diff; then echo "  $n: 같음"; else echo "  $n: 다름 ($(wc -l < $L/s0_$n.diff)줄)"; bad=1; fi
done

echo "== S1 판독기 하나"
for g in mix first; do
  $EV --readers $V9 --readers-gate $g --save $O/s1_$g.npz > $L/s1_$g.log 2>&1
  $PY -c "
import numpy as np, sys
z = np.load('$O/s1_$g.npz'); n = int((z['sk'] != z['sk_base']).sum()); print('  $g: SK 예측이 기준과 다른 행', n); sys.exit(n != 0)" || bad=1
  grep -E "^  SK Δ|^  작은 묶음 경로 Δ" $L/s1_$g.log | sed 's/^/   /'
done

echo "== S2 더하기와 같은 값"
$EV --readers $V9,$H3M --readers-gate first --readers-w 0.5/0.5 --no-path --save $O/s2_readers.npz > $L/s2_readers.log 2>&1
$EV --cand $H3M --mode add --w 0.3 --take lora --no-path --save $O/s2_add.npz > $L/s2_add.log 2>&1
$PY -c "
import numpy as np, sys
a, b = np.load('$O/s2_readers.npz'), np.load('$O/s2_add.npz')
n = int((a['sk'] != b['sk']).sum()); print('  w′ 0.5 ↔ w_add 0.3: SK 예측이 다른 행', n); sys.exit(n != 0)" || bad=1
grep -E "^  SK Δ" $L/s2_readers.log $L/s2_add.log | sed 's/^/   /'
grep -q "SK Δ +0.0041 \[-0.0026, +0.0111\] P(Δ>0) 0.877 | 고침 49 / 망침 38" $L/s2_readers.log && echo "  add.log 값(+0.0041, 49 / 38)과 같음" || { echo "  add.log 값과 다름"; bad=1; }
$EV --readers $V9,$H3M --readers-gate first --no-path --save $O/s2_grid.npz > $L/s2_grid.log 2>&1
$EV --cand $H3M --mode add --take lora --w 0.06,0.12,0.18,0.24,0.3,0.36,0.42,0.48,0.54,0.6 --no-path --save $O/s2_addgrid.npz > $L/s2_addgrid.log 2>&1
$PY -c "
import numpy as np, sys
a, b = np.load('$O/s2_grid.npz'), np.load('$O/s2_addgrid.npz')
n = int((a['sk'] != b['sk']).sum()); print('  격자 nested ↔ add nested: SK 예측이 다른 행', n); sys.exit(n != 0)" || bad=1
grep -E "^  SK Δ" $L/s2_grid.log $L/s2_addgrid.log | sed 's/^/   /'
grep -E "고른 몫|고른 가중\(fold" $L/s2_addgrid.log $L/s2_grid.log | sed 's/^/   /'

[ $bad = 0 ] && echo "### E1 SELFTEST 통과" || echo "### E1 SELFTEST 실패"
