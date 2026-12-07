#!/usr/bin/env bash
# v15-H11 평가 (design.md 6장, 결과 전 고정). 저장소 루트에서 실행. 평가 식은 tools/eval/ntl_eval.py만 씁니다(새 블렌드·게이트·bootstrap 없음).
#   V1  교체: ntl_eval --cand H11 --mode replace --slot lora (단독 OOF BA, 교체 SK Δ)
#   V2  E1 판독기 앙상블(run_e1.sh one): 4B + H3m2 + H11, 4B + H3m2 + H9 + H11, 각각 X 없음·clean3 X
#   V3  짝 차이(analysis_v16/H1_8b_l27_kaggle/h1_pair.py = pair_diff.py와 같은 식, 쌍만 인자): H11을 더한 몫
#       next_4B_H3m2_H11(_x) − ii(iv_ii),  next_4B_H3m2_H9_H11(_x) − next_4B_H3m2_H9(_x)
# 로그: $D/logs/ntl_eval_*.log, E1 로그는 analysis_v15/E1_reader_ensemble/logs/e1_<태그>.log. SK 예측: out/v15/H11/eval, out/v15/E1/sk_<태그>.npz
set -uo pipefail
cd "$(dirname "$0")/../.."
D=analysis_v15/H11_14b_lr1e4_50; L=$D/logs; O=out/v15/H11/eval; PY=".venv/bin/python -I -W ignore"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
H11F=out/v15/H11/oof.npz; H9F=out/v15/H9/ntl_lora_v15h9_oof.npz; H3M2=out/v15/H3/s1042/oof_mean2.npz; R4B=analysis_v10/oof_v10.npz
mkdir -p $L $O
rc=0
echo "### $(date '+%F %T') H11 평가 시작 ($(git rev-parse --short HEAD))"
md5sum tools/eval/ntl_eval.py analysis_v16/H1_8b_l27_kaggle/h1_pair.py analysis_v15/E1_reader_ensemble/run_e1.sh $H11F $H9F $H3M2 $R4B out/v15/E1/sk_ii.npz out/v15/E1/sk_iv_ii.npz out/v15/E1/sk_next_4B_H3m2_H9.npz out/v15/E1/sk_next_4B_H3m2_H9_x.npz
echo "--- V1 교체"
/usr/bin/time -f "  [%e초, 최대 %MKB]" $PY tools/eval/ntl_eval.py --cand H11=$H11F:oof --mode replace --slot lora --save $O/p_h11_replace.npz > $L/ntl_eval_V1_replace.log 2>&1 || rc=1
grep -q "^### NTL_EVAL 끝" $L/ntl_eval_V1_replace.log || { rc=1; echo "  ※ V1 끝 표시 없음"; tail -n 5 $L/ntl_eval_V1_replace.log; }
grep -E "게이트 \+ Sinkhorn\(SK\): 0|단독 OOF BA" $L/ntl_eval_V1_replace.log | head -6
sed -n '/^== 판정 입력/,/^### NTL_EVAL 끝/p' $L/ntl_eval_V1_replace.log
echo "--- V2 E1 판독기 앙상블"
E1=analysis_v15/E1_reader_ensemble/run_e1.sh
RD3="4B=$R4B:lora_logits,H3m2=$H3M2:oof,H11=$H11F:oof"
RD4="4B=$R4B:lora_logits,H3m2=$H3M2:oof,H9=$H9F:oof,H11=$H11F:oof"
bash $E1 one next_4B_H3m2_H11      "$RD3" - mix || rc=1
bash $E1 one next_4B_H3m2_H11_x    "$RD3" x mix || rc=1
bash $E1 one next_4B_H3m2_H9_H11   "$RD4" - mix || rc=1
bash $E1 one next_4B_H3m2_H9_H11_x "$RD4" x mix || rc=1
echo "--- V3 짝 차이 (H11을 더한 몫)"
for pr in "next_4B_H3m2_H11 ii" "next_4B_H3m2_H11_x iv_ii" "next_4B_H3m2_H9_H11 next_4B_H3m2_H9" "next_4B_H3m2_H9_H11_x next_4B_H3m2_H9_x"; do
  $PY analysis_v16/H1_8b_l27_kaggle/h1_pair.py $pr 2>&1 | grep -v '^### H1_PAIR 끝' || rc=1
done
[ $rc = 0 ] && echo "### H11 EVAL 끝" || echo "### H11 EVAL 실패 (rc $rc)"
