#!/usr/bin/env bash
# v20-H18: out/v20/H18/ds (rows_h18_adisak.parquet 하나, 공개 데이터 글만)을 비공개 데이터셋 blkbeansoymilk/ntl-v20h18-data로 올림. fold · 공개 OOF는 ntl-v20h16-data를 붙여 씀.
set -euo pipefail
cd "$(dirname "$0")/../.."
DIR=out/v20/H18/ds; ID=blkbeansoymilk/ntl-v20h18-data; K=.venv/bin/kaggle
ls "$DIR"
[ "$(ls "$DIR" | grep -v dataset-metadata.json)" = "rows_h18_adisak.parquet" ] || { echo "unexpected files in $DIR"; exit 1; }
cat > "$DIR/dataset-metadata.json" <<JSON
{"title": "ntl-v20h18-data", "id": "$ID", "isPrivate": true, "licenses": [{"name": "CC-BY-4.0"}]}
JSON
.venv/bin/python -c "import json,sys; d=json.load(open(sys.argv[1])); assert d['isPrivate'] is True; print('isPrivate true', d['id'])" "$DIR/dataset-metadata.json"
if $K datasets status $ID 2>/dev/null | grep -qi ready; then $K datasets version -p "$DIR" -m "v20-H18 $(date '+%F %T')"; else $K datasets create -p "$DIR"; fi
for i in $(seq 1 30); do s=$($K datasets status $ID 2>&1 || true); echo "$(date +%T) $s"; echo "$s" | grep -qi ready && break; sleep 20; done
$K datasets files $ID
