#!/usr/bin/env bash
# v15-E1 추가 (S1 12-06 요청): (v) 4B + H3m 다섯 시드 평균(R9b mean5), (vi) 같은 것 + clean3 X, 그리고 (b) w용 게이트 first 두 판.
# run_e1.sh의 one 모드를 부릅니다. 로그 logs/e1_<태그>.log, 요약은 이 스크립트의 로그.
set -u
cd "$(dirname "$0")/../.."
R=analysis_v15/E1_reader_ensemble/run_e1.sh
R4B=4B=analysis_v10/oof_v10.npz:lora_logits
R8M5=H3m5=out/v15/R9b/ntl_lora_v15r9b_mean5_oof.npz:oof
rc=0
for spec in "v - mix" "vi x mix" "v_first - first" "vi_first x first"; do
  set -- $spec
  bash $R one "$1" "$R4B,$R8M5" "$2" "$3" | grep -v "^### E1 \(끝\|시작\)" || true
  grep -q "^### NTL_EVAL 끝" analysis_v15/E1_reader_ensemble/logs/e1_$1.log || rc=1
done
[ $rc = 0 ] && echo "### E1R9B 끝 $(date '+%F %T')" || { echo "### E1R9B 실패 $(date '+%F %T')"; exit 1; }
