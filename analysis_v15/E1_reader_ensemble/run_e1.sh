#!/usr/bin/env bash
# v15-E1 판독기 앙상블 계산 (design.md 4장). 저장소 루트에서 실행. 1코어, 0.5GB 아래.
#
#   bash analysis_v15/E1_reader_ensemble/run_e1.sh now     # 4B + H3m 판 (i)(ii)(iii)과 각 clean3 X 판, (b) w용 게이트 first 판. 약 20~40분
#   H8=out/v15/H8/oof.npz:oof bash analysis_v15/E1_reader_ensemble/run_e1.sh next
#       # 새 판독기가 오면: 4B + H3m 두 시드 평균 + (H8·H9·H7 가운데 경로를 준 것), X 없음과 clean3 X 두 판.
#       # 판독기 넷까지 0.1 격자, 다섯이면 0.2 격자. 태그는 next_<판독기 이름들>
#   bash analysis_v15/E1_reader_ensemble/run_e1.sh one <태그> <이름=npz[:키],...> [x] [mix|first]   # 한 판만
#
# 로그: analysis_v15/E1_reader_ensemble/logs/e1_<태그>.log, 요약은 이 스크립트의 로그(expq log). SK 예측: out/v15/E1/sk_<태그>.npz
set -u
cd "$(dirname "$0")/../.."
D=analysis_v15/E1_reader_ensemble
L=$D/logs; O=out/v15/E1
mkdir -p $L $O
EV=".venv/bin/python -I -W ignore tools/eval/ntl_eval.py"

# ---- 판독기 자리 (OOF 로짓 npz, 2699 × 18, ids 포함) ----
R4B=4B=analysis_v10/oof_v10.npz:lora_logits                 # v9 4B LoRA (= 기준 lora, 첫 판독기로 둠)
R8S42=H3m=out/v15/H3/oof.npz:oof                            # 8B L18A seed 42
R8S1042=H3m1042=out/v15/H3/s1042/oof.npz:oof                # 8B L18A seed 1042
R8M2=H3m2=out/v15/H3/s1042/oof_mean2.npz:oof                # 8B L18A 두 시드 로짓 평균
H8=${H8:-}   # 14B (v15-H8, Colab) 예: out/v15/H8/oof.npz:oof
H9=${H9:-}   # 8B 2 epoch (v15-H9, Colab)
H7=${H7:-}   # 8B L27A (v15-H7, WSL)
XC3=c3=out/v15/R12/s_avg3/xenc_scores_clean_avg3.parquet   # clean 세 시드 X 표 (R12 result.md 2장)

rc=0
ev() {  # ev <태그> <판독기들> <x 또는 -> <mix|first> [그 밖 인자]
  local tag=$1 rd=$2 x=$3 g=$4; shift 4
  local xa=""; [ "$x" = x ] && xa="--xslot $XC3"
  echo "--- $tag ($(date +%H:%M:%S)) readers=$rd gate=$g ${xa}"
  /usr/bin/time -f "  [%e초, 최대 %MKB]" $EV --readers "$rd" --readers-gate $g $xa "$@" --save $O/sk_$tag.npz > $L/e1_$tag.log 2>&1 || rc=1
  grep -q "^### NTL_EVAL 끝" $L/e1_$tag.log || { rc=1; echo "  ※ 끝 표시 없음"; tail -n 5 $L/e1_$tag.log; }
  grep -E "^  \[nested|^  \[OOF 전체|^  \[같은 가중" $L/e1_$tag.log
  sed -n '/^== 판정 입력/,/^### NTL_EVAL 끝/p' $L/e1_$tag.log
}

echo "### E1 시작 $(date '+%F %T') 모드 ${1:-now}"
md5sum tools/eval/ntl_eval.py
case "${1:-now}" in
  now)
    ev i       "$R4B,$R8S42"          - mix
    ev ii      "$R4B,$R8M2"           - mix
    ev iii     "$R4B,$R8S42,$R8S1042" - mix
    ev iv_i    "$R4B,$R8S42"          x mix
    ev iv_ii   "$R4B,$R8M2"           x mix
    ev iv_iii  "$R4B,$R8S42,$R8S1042" x mix
    # H3s (b) 더하기 판의 w: --mode add --gate-feat base와 같은 식 = 게이트 first (w_add = 0.6 · w′_H3m)
    ev i_first     "$R4B,$R8S42" - first
    ev ii_first    "$R4B,$R8M2"  - first
    ev iv_i_first  "$R4B,$R8S42" x first
    ev iv_ii_first "$R4B,$R8M2"  x first
    ;;
  next)
    rd="$R4B,$R8M2"; tag=next_4B_H3m2; n=2
    for v in H8 H9 H7; do
      p=${!v}
      [ -n "$p" ] || continue
      [ -s "${p%%:*}" ] || { echo "### E1 실패: $v 경로 없음 ${p%%:*}"; exit 1; }
      rd="$rd,$v=$p"; tag="${tag}_$v"; n=$((n + 1))
    done
    [ $n -gt 2 ] || { echo "### E1 실패: next에는 H8·H9·H7 가운데 하나 이상의 경로가 필요합니다"; exit 1; }
    st=0.1; [ $n -ge 5 ] && st=0.2
    ev $tag      "$rd" - mix --readers-step $st
    ev ${tag}_x  "$rd" x mix --readers-step $st
    ;;
  one)
    ev "$2" "$3" "${4:--}" "${5:-mix}"
    ;;
  *) echo "### E1 실패: 모드 $1"; exit 1 ;;
esac
[ $rc = 0 ] && echo "### E1 끝 $(date '+%F %T')" || { echo "### E1 실패 (rc $rc) $(date '+%F %T')"; exit 1; }
