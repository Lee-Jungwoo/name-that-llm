#!/usr/bin/env bash
# v15-H3k: 대리 행의 v15 분기 저장 로짓(make_proxy_saved.py 출력, 우리 커널 R7·B3k·H41 출력만, 가중치 없음)을
# 비공개 Kaggle 데이터셋 blkbeansoymilk/ntl-v15-h3k-proxy로 올립니다 (expq cpu 작업, 저장소 루트에서).
set -euo pipefail
cd "$(dirname "$0")/../.."
DIR=out/v15/H3k/kds_proxy
ID=blkbeansoymilk/ntl-v15-h3k-proxy
K=.venv/bin/kaggle
echo "### $(date '+%F %T') H3k 대리 데이터셋 올리기 시작 ($(git rev-parse --short HEAD))"
rm -rf "$DIR"   # 이 작업이 만드는 임시 폴더만 지움
mkdir -p "$DIR"
ln out/v15/H3k/proxy_ds/h3k_proxy_saved.npz "$DIR/"
cat > "$DIR/dataset-metadata.json" <<'JSON'
{
 "title": "ntl-v15-h3k-proxy",
 "id": "blkbeansoymilk/ntl-v15-h3k-proxy",
 "isPrivate": true,
 "licenses": [{"name": "other"}]
}
JSON
.venv/bin/python -c "import json,sys; d=json.load(open(sys.argv[1])); assert d['isPrivate'] is True and d['id']==sys.argv[2]; print('isPrivate true:', d['id'])" "$DIR/dataset-metadata.json" "$ID"
ls -la "$DIR"; md5sum "$DIR"/*.npz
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
$K datasets files $ID --page-size 50 | tee out/v15/H3k/kds_proxy_files.txt
grep -q "h3k_proxy_saved.npz" out/v15/H3k/kds_proxy_files.txt || { echo "== H3K DS 실패 == 파일이 올라가지 않음"; exit 1; }
echo "### H3k 대리 데이터셋 올림: $ID"
