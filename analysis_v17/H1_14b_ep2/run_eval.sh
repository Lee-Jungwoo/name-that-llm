#!/usr/bin/env bash
# v17-H1 평가 V1·V2 (design.md 6장, 결과 전 고정). 저장소 루트에서. tools/eval/ntl_eval.py와 기존 짝 도구만 (새 블렌드·게이트·bootstrap 없음).
#   V1 단독 OOF BA: V17H1 − H11 (argmax, 프롬프트 150개 paired bootstrap = ntl_eval Base.delta, H9 run_eval.sh E4(a)와 같은 식) — 커널 문턱 0.6376
#   V2 교체: ntl_eval --cand V17H1 --mode replace --slot lora (H11 교체 +0.0163과 나란히), V17H1 교체 − H11 교체 SK 짝 차이(pair2)
# V3·V4(주 입력 swap·E1)는 kernel/after_v17h1.sh start가 낸 expq 작업(e1_add_x·e1_rep_x·pair_swap).
set -uo pipefail
cd "$(dirname "$0")/../.."
D=analysis_v17/H1_14b_ep2; L=$D/logs; O=out/v17/H1/eval; PY=".venv/bin/python -I -W ignore"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
V17F=out/v17/H1/oof.npz; H11F=out/v15/H11/oof.npz
mkdir -p $L $O
rc=0
echo "### $(date '+%F %T') v17-H1 평가 V1·V2 시작 ($(git rev-parse --short HEAD))"
md5sum tools/eval/ntl_eval.py analysis_v15/R6_8b_seed3/pair2.py $V17F $H11F
ev() { local n=$1; shift; /usr/bin/time -f "  [%e초, 최대 %MKB]" $PY tools/eval/ntl_eval.py "$@" --save $O/sk_$n.npz > $L/ntl_eval_$n.log 2>&1 || rc=1
       grep -q "^### NTL_EVAL 끝" $L/ntl_eval_$n.log || { rc=1; echo "  ※ $n 끝 표시 없음"; tail -n 5 $L/ntl_eval_$n.log; }
       echo "--- $n ($*)"; grep -E "게이트 \+ Sinkhorn\(SK\): 0|단독 OOF BA" $L/ntl_eval_$n.log | head -6
       sed -n '/^== 판정 입력/,/^### NTL_EVAL 끝/p' $L/ntl_eval_$n.log; }
echo "--- V1 단독 OOF BA: V17H1 − H11 (argmax, 프롬프트 150개 paired bootstrap = ntl_eval Base.delta)"
$PY - "$V17F" "$H11F" <<'PYEOF' || rc=1
import sys
import numpy as np
sys.path.insert(0, "tools/eval")
import ntl_eval as E
B = E.Base(); y = B.y
def pred(p):
    z = np.load(p, allow_pickle=True)
    assert (z["y"] == y).all() and (z["ids"].astype(str) == B.ids.astype(str)).all(), p
    return z["oof"].argmax(1)
pb, pa = pred(sys.argv[1]), pred(sys.argv[2])
d, lo, hi, p = B.delta(pb, pa)
fb = [E.wba(y[t], pb[t]) for _, t in B.folds]; fa = [E.wba(y[t], pa[t]) for _, t in B.folds]
print(f"단독 BA V17H1 {E.wba(y, pb):.4f} / H11 {E.wba(y, pa):.4f} | V17H1 − H11 {d:+.4f} [{lo:+.4f}, {hi:+.4f}] P {p:.3f} | fold별 V17H1 {' '.join(f'{v:.4f}' for v in fb)} / H11 {' '.join(f'{v:.4f}' for v in fa)} | fold 이김 {sum(b > a for b, a in zip(fb, fa))}/5 | 1순위 다른 지문 {int((pa != pb).sum())} | 커널 문턱 0.6376: {E.wba(y, pb) >= 0.6376}")
PYEOF
ev V2_replace     --cand V17H1=$V17F:oof --mode replace --slot lora
ev V2_H11_replace --cand H11=$H11F:oof --mode replace --slot lora
echo "--- V2 SK 짝 차이: V17H1 교체 − H11 교체, V17H1 교체 − V11 기준"
$PY analysis_v15/R6_8b_seed3/pair2.py "V17rep=$O/sk_V2_replace.npz:H11rep=$O/sk_V2_H11_replace.npz" "V17rep=$O/sk_V2_replace.npz:V11=$O/sk_V2_replace.npz@base" || rc=1
[ $rc = 0 ] && echo "### v17-H1 EVAL 끝" || echo "### v17-H1 EVAL 실패"
