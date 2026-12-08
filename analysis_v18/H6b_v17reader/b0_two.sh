#!/usr/bin/env bash
# v18-H6b B0 두 판 (design 4.1): 공개 fold OOF(PUB) 위에 우리 판독기 H11과 V17H1을 각각 더했을 때의 SK Δ를 같은 틀로 잽니다(CPU, 1코어).
#   real    : 2026-12-10 00:00 KST 뒤에만(그 전에는 거절, 종료 3). v18-H6 b0_fetch.sh로 받기 → b0_convert.py → ntl_eval 5회 → b0_decide.py
#   standin : 대역 PUB(smoke_b0.py가 만든 out/v18/H6b/b0_standin/pub.npz, 우리 OOF로 만든 가짜)로 같은 계산 경로만 점검. 숫자는 판정에 쓰지 않음.
# PUB 파일 고르기(real): B0_SRC(기본 lightningv08 assets ntl-oof-q35-heads/oof_predictions.npz), B0_CONVERT_ARGS(예: "--key oof --labels-sorted")로 바꿀 수 있음.
set -uo pipefail
cd "$(dirname "$0")/../.."
M=${1:-real}
PY=".venv/bin/python -I -W ignore"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
D=analysis_v18/H6b_v17reader; L=$D/logs
R11=H11=out/v15/H11/oof.npz:oof; R17=V17=out/v17/H1/oof.npz:oof
XC3=c3=out/v15/R12/s_avg3/xenc_scores_clean_avg3.parquet
case "$M" in
  real)
    now=$(date +%s); open=$(date -d "2026-12-10T00:00:00+09:00" +%s)
    if [ "$now" -lt "$open" ]; then echo "거절: 12-10 00:00 KST 전입니다(사용자 결정 12-08). 받지 않음."; exit 3; fi
    O=out/v18/H6b/b0; mkdir -p $O $L
    bash analysis_v18/H6_public/b0_fetch.sh || { echo "== B0 TWO 실패: 받기 =="; exit 1; }
    SRC=${B0_SRC:-$(find out/v18/H6/b0/assets -name oof_predictions.npz | head -1)}
    [ -n "$SRC" ] && [ -f "$SRC" ] || { echo "== B0 TWO 실패: PUB 파일 없음 (out/v18/H6/b0 아래를 보고 B0_SRC로 고르세요) =="; ls -laR out/v18/H6/b0 | head -50; exit 1; }
    $PY $D/b0_convert.py --src "$SRC" --out $O/pub.npz ${B0_CONVERT_ARGS:-} || { echo "== B0 TWO 실패: 형식 (위 'npz 내용'을 보고 B0_CONVERT_ARGS로 --key·--labels-sorted 등을 주세요) =="; exit 1; }
    ;;
  standin)
    O=out/v18/H6b/b0_standin; mkdir -p $L
    [ -s $O/pub.npz ] || { echo "== B0 TWO 실패: 대역 PUB 없음 (smoke_b0.py 먼저) =="; exit 1; }
    ;;
  *) echo "인자: real | standin"; exit 1 ;;
esac
RP=PUB=$O/pub.npz:oof
rc=0
ev() { local n=$1; shift; /usr/bin/time -f "  [%e초, 최대 %MKB]" $PY tools/eval/ntl_eval.py "$@" --readers-gate mix --xslot $XC3 --no-path --save $O/sk_$n.npz > $L/b0_${M}_$n.log 2>&1 || rc=1
       grep -q "^### NTL_EVAL 끝" $L/b0_${M}_$n.log || { rc=1; echo "  ※ $n 끝 표시 없음"; tail -n 5 $L/b0_${M}_$n.log | sed "s/Traceback/TRACE-BACK/g"; }
       echo "--- $n"; grep -E "^  \[nested|^    fold [0-4]: 고른 가중|^    SK 예측이 다른|초, 최대" $L/b0_${M}_$n.log | cut -c1-220; }
echo "### $(date '+%F %T') v18-H6b B0 두 판 ($M) 시작 ($(git rev-parse --short HEAD))"
md5sum tools/eval/ntl_eval.py $O/pub.npz out/v15/H11/oof.npz out/v17/H1/oof.npz ${XC3#c3=}
ev pub --readers "$RP"
ev pub_h11 --readers "$RP,$R11"
ev pub_v17 --readers "$RP,$R17"
ev pub_h11_w10 --readers "$RP,$R11" --readers-w 0.9/0.1
ev pub_v17_w10 --readers "$RP,$R17" --readers-w 0.9/0.1
[ $rc = 0 ] && { $PY $D/b0_decide.py $O || rc=1; }
[ $rc = 0 ] && echo "### B0 TWO 끝 ($M)" || echo "== B0 TWO 실패 =="
