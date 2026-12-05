#!/usr/bin/env bash
# v15-H3s: 우리가 학습한 clean3 교차 인코더(R8 seed 42, R11 seed 142, R12 seed 242)와 그 OOF 짝 점수 표(세 시드 평균)를
# 비공개 Kaggle 데이터셋 blkbeansoymilk/ntl-v15-h3s-xenc로 올립니다 (expq cpu 작업, 저장소 루트에서). 남이 학습한 가중치는 없습니다.
# 임시 폴더 out/v15/H3s/xds는 하드 링크라 디스크를 더 쓰지 않습니다. 판정 입력이 생긴 뒤 지웁니다(result.md 삭제함).
set -euo pipefail
cd "$(dirname "$0")/../.."
DIR=out/v15/H3s/xds
ID=blkbeansoymilk/ntl-v15-h3s-xenc
K=.venv/bin/kaggle
echo "### $(date '+%F %T') H3s 교차 인코더 데이터셋 올리기 시작 ($(git rev-parse --short HEAD))"
rm -rf "$DIR"   # 이 작업이 만드는 임시 폴더만 지움
mkdir -p "$DIR"
ln out/v15/R8/weights/xenc_clean_seed42.pt "$DIR/"
ln out/v15/R11/weights/xenc_clean_seed142.pt "$DIR/"
ln out/v15/R12/weights/xenc_clean_seed242.pt "$DIR/"
ln out/v15/R12/s_avg3/xenc_scores_clean_avg3.parquet "$DIR/"
n=4
cat > "$DIR/dataset-metadata.json" <<'JSON'
{
 "title": "ntl-v15-h3s-xenc",
 "id": "blkbeansoymilk/ntl-v15-h3s-xenc",
 "isPrivate": true,
 "licenses": [{"name": "other"}]
}
JSON
.venv/bin/python -c "import json,sys; d=json.load(open(sys.argv[1])); assert d['isPrivate'] is True and d['id']==sys.argv[2]; print('isPrivate true:', d['id'])" "$DIR/dataset-metadata.json" "$ID"
ls -la "$DIR"
[ "$(ls "$DIR" | wc -l)" = $((n + 1)) ] || { echo "== H3S DS 실패 == 파일 수가 $((n + 1))이 아님"; exit 1; }
(cd "$DIR" && md5sum *.pt *.parquet) | tee out/v15/H3s/xds_md5.txt
du -shL "$DIR"
if $K datasets status $ID 2>/dev/null | grep -qi ready; then
  $K datasets version -p "$DIR" -t -m "v15-H3s $(date '+%F %T')"
else
  $K datasets create -p "$DIR" -t   # -u를 주지 않으므로 비공개
fi
st=""
for i in $(seq 1 120); do
  st=$($K datasets status $ID 2>&1 | tail -1 || true); echo "[$(date +%T)] status $st"
  echo "$st" | grep -qi ready && break; sleep 20
done
echo "$st" | grep -qi ready || { echo "== H3S DS 실패 == 데이터셋이 ready가 아님"; exit 1; }
sleep 20
$K datasets files $ID --page-size 50 | tee out/v15/H3s/xds_files.txt
m=$(grep -c "\.pt\|\.parquet" out/v15/H3s/xds_files.txt || true)
[ "$m" = "$n" ] || { echo "== H3S DS 실패 == 올라간 파일 수 $m (기대 $n)"; exit 1; }
echo "### H3s 데이터셋 올림: $ID ($n개 파일)"
