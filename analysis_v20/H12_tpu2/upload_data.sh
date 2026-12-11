#!/usr/bin/env bash
# v20-H12: out/v20/H12/ds (pool_h12.parquet 155,836행 + fold_B0.csv)를 비공개 데이터셋 blkbeansoymilk/ntl-v20h12-data로 올림.
set -euo pipefail
cd "$(dirname "$0")/../.."
DIR=out/v20/H12/ds; ID=blkbeansoymilk/ntl-v20h12-data; K=.venv/bin/kaggle
cat > "$DIR/dataset-metadata.json" <<JSON
{"title": "ntl-v20h12-data", "id": "$ID", "isPrivate": true, "licenses": [{"name": "CC-BY-SA-4.0"}]}
JSON
.venv/bin/python -c "import json,sys; d=json.load(open(sys.argv[1])); assert d['isPrivate'] is True; print('isPrivate true', d['id'])" "$DIR/dataset-metadata.json"
if $K datasets status $ID 2>/dev/null | grep -qi ready; then $K datasets version -p "$DIR" -m "v20-H12 $(date '+%F %T')"; else $K datasets create -p "$DIR"; fi
for i in $(seq 1 30); do s=$($K datasets status $ID 2>&1 || true); echo "$(date +%T) $s"; echo "$s" | grep -qi ready && break; sleep 20; done
$K datasets files $ID
