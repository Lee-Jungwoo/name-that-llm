#!/usr/bin/env bash
# v15-H3k: 우리가 학습한 H3m 가중치를 비공개 Kaggle 데이터셋 blkbeansoymilk/ntl-v15-h3k-weights로 올립니다 (expq cpu 작업, 저장소 루트에서).
# 내용 (design.md 2장): H3m fold 어댑터(seed 42 다섯 개, out/v15/H3/s1042/가 있으면 seed 1042 다섯 개도), fold 조각 npz,
#                       PC OOF(out/v15/H3/oof.npz → ntl_lora_v15h3m_s42_oof.npz, 두 시드 평균이 있으면 ntl_lora_v15h3m_mean2_oof.npz),
#                       PyPI 공식 bitsandbytes wheel(코드, 가중치 아님). 남이 학습한 가중치는 없습니다.
# 임시 폴더 out/v15/H3k/kds는 하드 링크라 디스크를 더 쓰지 않습니다. 커널이 끝난 뒤 지웁니다(result.md 삭제함).
set -euo pipefail
cd "$(dirname "$0")/../.."
DIR=out/v15/H3k/kds
ID=blkbeansoymilk/ntl-v15-h3k-weights
K=.venv/bin/kaggle
echo "### $(date '+%F %T') H3k 데이터셋 올리기 시작 ($(git rev-parse --short HEAD))"
rm -rf "$DIR"   # 이 작업이 만드는 임시 폴더만 지움
mkdir -p "$DIR"
n=0
for k in 0 1 2 3 4; do
  ln "out/v15/H3/run_main/ntl_lora_v15h3_fold${k}_s42.pt" "$DIR/"; ln "out/v15/H3/run_main/ntl_lora_v15h3_oof_fold${k}_s42.npz" "$DIR/"; n=$((n + 2))
done
ln out/v15/H3/oof.npz "$DIR/ntl_lora_v15h3m_s42_oof.npz"; n=$((n + 1))
if [ -f out/v15/H3/s1042/oof.npz ]; then   # H3m2 (두 시드 판)
  for k in 0 1 2 3 4; do
    ln "out/v15/H3/s1042/ntl_lora_v15h3_fold${k}_s1042.pt" "$DIR/"; ln "out/v15/H3/s1042/ntl_lora_v15h3_oof_fold${k}_s1042.npz" "$DIR/"; n=$((n + 2))
  done
  ln out/v15/H3/s1042/oof.npz "$DIR/ntl_lora_v15h3m_s1042_oof.npz"; ln out/v15/H3/s1042/oof_mean2.npz "$DIR/ntl_lora_v15h3m_mean2_oof.npz"; n=$((n + 2))
fi
ln out/v15/H3k/wheel/bitsandbytes-0.50.2-py3-none-manylinux_2_24_x86_64.whl "$DIR/"; n=$((n + 1))
cat > "$DIR/dataset-metadata.json" <<'JSON'
{
 "title": "ntl-v15-h3k-weights",
 "id": "blkbeansoymilk/ntl-v15-h3k-weights",
 "isPrivate": true,
 "licenses": [{"name": "other"}]
}
JSON
.venv/bin/python -c "import json,sys; d=json.load(open(sys.argv[1])); assert d['isPrivate'] is True and d['id']==sys.argv[2]; print('isPrivate true:', d['id'])" "$DIR/dataset-metadata.json" "$ID"
ls -la "$DIR"
[ "$(ls "$DIR" | wc -l)" = $((n + 1)) ] || { echo "== H3K DS 실패 == 파일 수가 $((n + 1))이 아님"; exit 1; }
(cd "$DIR" && md5sum *.pt *.npz *.whl) | tee out/v15/H3k/kds_md5.txt
du -shL "$DIR"
if $K datasets status $ID 2>/dev/null | grep -qi ready; then
  $K datasets version -p "$DIR" -t -m "v15-H3k $(date '+%F %T')"
else
  $K datasets create -p "$DIR" -t   # -u를 주지 않으므로 비공개
fi
st=""
for i in $(seq 1 90); do
  st=$($K datasets status $ID 2>&1 | tail -1 || true); echo "[$(date +%T)] status $st"
  echo "$st" | grep -qi ready && break; sleep 20
done
echo "$st" | grep -qi ready || { echo "== H3K DS 실패 == 데이터셋이 ready가 아님"; exit 1; }
sleep 20
$K datasets files $ID --page-size 50 | tee out/v15/H3k/kds_files.txt
m=$(grep -c "\.pt\|\.npz\|\.whl" out/v15/H3k/kds_files.txt || true)
[ "$m" = "$n" ] || { echo "== H3K DS 실패 == 올라간 파일 수 $m (기대 $n)"; exit 1; }
$K datasets metadata $ID -p out/v15/H3k/kds_meta_check >/dev/null 2>&1 && grep -o '"isPrivate": *[a-z]*' out/v15/H3k/kds_meta_check/dataset-metadata.json || echo "(메타데이터 다시 읽기 실패: 비공개 여부는 create 인자로 보장)"
echo "### H3k 데이터셋 올림: $ID ($n개 파일)"
