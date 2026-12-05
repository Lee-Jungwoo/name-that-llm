#!/usr/bin/env bash
# 재는 일 v15-R7: 비공개 Kaggle 데이터셋 blkbeansoymilk/ntl-v15-r7-proxy-data를 올립니다 (expq cpu 작업, 저장소 루트에서).
# 내용 (design.md 3장): r7_proxy.parquet (새 대리 행 = 공개 데이터 행), r7_h41_saved.npz (H41 2,700행의 저장 로짓 = B3k 커널 출력).
# 학습 가중치는 없습니다. 임시 폴더 out/v15/R7/kds는 판정 입력이 나온 뒤 지웁니다(result.md 삭제함).
set -euo pipefail
cd "$(dirname "$0")/../.."
DIR=out/v15/R7/kds
ID=blkbeansoymilk/ntl-v15-r7-proxy-data
K=.venv/bin/kaggle
echo "### $(date '+%F %T') R7 데이터셋 올리기 시작 ($(git rev-parse --short HEAD))"
rm -rf "$DIR"   # 이 작업이 만드는 임시 폴더만 지움
mkdir -p "$DIR"
.venv/bin/python -I analysis_v15/R7_proxy_wide/make_saved.py "$DIR"
cp out/v15/R7/proxy/r7_proxy.parquet "$DIR/r7_proxy.parquet"
cat > "$DIR/dataset-metadata.json" <<'JSON'
{
 "title": "ntl-v15-r7-proxy-data",
 "id": "blkbeansoymilk/ntl-v15-r7-proxy-data",
 "isPrivate": true,
 "licenses": [{"name": "other"}]
}
JSON
.venv/bin/python -c "import json,sys; d=json.load(open(sys.argv[1])); assert d['isPrivate'] is True and d['id']==sys.argv[2]; print('isPrivate true:', d['id'])" "$DIR/dataset-metadata.json" "$ID"
ls -la "$DIR"
[ "$(ls "$DIR" | wc -l)" = 3 ] || { echo "== R7 DS 실패 == 파일 수가 3이 아님"; exit 1; }
(cd "$DIR" && md5sum *.npz *.parquet) | tee out/v15/R7/kds_md5.txt
if $K datasets status $ID 2>/dev/null | grep -qi ready; then
  $K datasets version -p "$DIR" -t -m "v15-R7 $(date '+%F %T')"
else
  $K datasets create -p "$DIR" -t   # -u를 주지 않으므로 비공개. -t: parquet을 CSV로 바꾸지 않음
fi
st=""
for i in $(seq 1 60); do
  st=$($K datasets status $ID 2>&1 | tail -1 || true); echo "[$(date +%T)] status $st"
  echo "$st" | grep -qi ready && break; sleep 20
done
echo "$st" | grep -qi ready || { echo "== R7 DS 실패 == 데이터셋이 ready가 아님"; exit 1; }
$K datasets files $ID --page-size 50 | tee out/v15/R7/kds_files.txt
n=$(grep -c "\.npz\|\.parquet" out/v15/R7/kds_files.txt || true)
[ "$n" = 2 ] || { echo "== R7 DS 실패 == 올라간 파일 수 $n (기대 2)"; exit 1; }
echo "### R7 데이터셋 올림: $ID"
