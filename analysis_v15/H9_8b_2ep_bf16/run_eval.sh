#!/usr/bin/env bash
# v15-H9 평가 (design.md 6장, 결과 전 고정). 저장소 루트에서 실행. 1코어, 0.5GB 아래, ntl_eval 한 번 약 1.5~5분.
# 평가 식은 tools/eval/ntl_eval.py만 씁니다.
#   E1 교체(판정)  E2 더하기 w 0.1/0.2/0.3  E3 S1 판독기 앙상블 모드(analysis_v15/E1_reader_ensemble/run_e1.sh next와 같은 인자, 로그·저장만 이 폴더)
#   E4 H9 − H3m: (a) 단독 OOF BA 차 + 프롬프트 150개 paired bootstrap  (b) H3m 교체 SK 대 H9 교체 SK 짝 차이(pair2.py)
# 로그: analysis_v15/H9_8b_2ep_bf16/logs/ntl_eval_*.log, 요약은 이 스크립트 로그. SK 예측: out/v15/H9/eval/sk_*.npz
set -uo pipefail
cd "$(dirname "$0")/../.."
D=analysis_v15/H9_8b_2ep_bf16; L=$D/logs; O=out/v15/H9/eval; PY=".venv/bin/python -I -W ignore"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
H9F=${H9F:-out/v15/H9/ntl_lora_v15h9_oof.npz}; H3F=out/v15/H3/oof.npz; H3M2=out/v15/H3/s1042/oof_mean2.npz
XC3=c3=out/v15/R12/s_avg3/xenc_scores_clean_avg3.parquet
mkdir -p $L $O
rc=0
echo "### $(date '+%F %T') H9 평가 시작 ($(git rev-parse --short HEAD))"
md5sum tools/eval/ntl_eval.py analysis_v15/R6_8b_seed3/pair2.py $H9F $H3F $H3M2 analysis_v10/oof_v10.npz
ev() { local n=$1; shift; /usr/bin/time -f "  [%e초, 최대 %MKB]" $PY tools/eval/ntl_eval.py "$@" --save $O/sk_$n.npz > $L/ntl_eval_$n.log 2>&1 || rc=1
       grep -q "^### NTL_EVAL 끝" $L/ntl_eval_$n.log || { rc=1; echo "  ※ $n 끝 표시 없음"; tail -n 5 $L/ntl_eval_$n.log; }
       echo "--- $n ($*)"; grep -E "게이트 \+ Sinkhorn\(SK\): 0|^  \[nested|^  \[OOF 전체|^  \[같은 가중|단독 OOF BA" $L/ntl_eval_$n.log | head -8
       sed -n '/^== 판정 입력/,/^### NTL_EVAL 끝/p' $L/ntl_eval_$n.log; }
ev E1_replace     --cand H9=$H9F:oof --mode replace --slot lora
ev E2_add         --cand H9=$H9F:oof --mode add --take lora --w 0.1,0.2,0.3
ev E3_4B_H9       --readers "4B=analysis_v10/oof_v10.npz:lora_logits,H9=$H9F:oof" --readers-gate mix
ev E3_4B_H3m2_H9  --readers "4B=analysis_v10/oof_v10.npz:lora_logits,H3m2=$H3M2:oof,H9=$H9F:oof" --readers-gate mix --readers-step 0.1
ev E3_4B_H3m2_H9_x --readers "4B=analysis_v10/oof_v10.npz:lora_logits,H3m2=$H3M2:oof,H9=$H9F:oof" --readers-gate mix --readers-step 0.1 --xslot $XC3
ev E4_H3m_replace --cand H3m=$H3F:oof --mode replace --slot lora
echo "--- E4 (a) 단독 OOF BA: H9 − H3m (argmax, 프롬프트 150개 paired bootstrap = ntl_eval Base.delta)"
$PY - "$H9F" "$H3F" <<'PYEOF' || rc=1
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
print(f"단독 BA H9 {E.wba(y, pb):.4f} / H3m {E.wba(y, pa):.4f} | H9 − H3m {d:+.4f} [{lo:+.4f}, {hi:+.4f}] P {p:.3f} | fold별 H9 {' '.join(f'{v:.4f}' for v in fb)} / H3m {' '.join(f'{v:.4f}' for v in fa)} | fold 이김 {sum(b > a for b, a in zip(fb, fa))}/5 | 1순위 다른 지문 {int((pa != pb).sum())}")
PYEOF
echo "--- E4 (b) SK 짝 차이: H9 교체 − H3m 교체, H9 교체 − V11 기준"
$PY analysis_v15/R6_8b_seed3/pair2.py "H9rep=$O/sk_E1_replace.npz:H3mrep=$O/sk_E4_H3m_replace.npz" "H9rep=$O/sk_E1_replace.npz:V11=$O/sk_E1_replace.npz@base" || rc=1
[ $rc = 0 ] && echo "### H9 EVAL 끝" || echo "### H9 EVAL 실패"
