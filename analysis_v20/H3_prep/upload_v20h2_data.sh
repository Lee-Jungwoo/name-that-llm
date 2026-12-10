#!/usr/bin/env bash
# v20-H3: v20-H2 P0 추가 행(rows_nq8_p0.parquet, 5,004행 = Open Pool 판 20 closest-first, rows_nq8.py 산출)을
# 비공개 Kaggle 데이터셋 blkbeansoymilk/ntl-v20h2-data로 올립니다(앞선 ntl- 데이터셋과 같은 방식: -u 없이 create = 비공개, -t).
# 올리기 전 점검: 5,004행, 18라벨 × 278, train.csv 글 키 겹침 0·완전 일치 0(train.csv 글은 밖으로 보내지 않음), isPrivate true.
set -euo pipefail
cd "$(dirname "$0")/../.."
SRC=out/v20/H2/rows_nq8_p0.parquet
DIR=out/v20/H3/v20h2ds
ID=blkbeansoymilk/ntl-v20h2-data
K=.venv/bin/kaggle
echo "### $(date '+%F %T') v20-H3 ntl-v20h2-data 올리기 시작 ($(git rev-parse --short HEAD))"
.venv/bin/python -I - "$SRC" <<'PY'
import sys, hashlib, pandas as pd
sys.path.insert(0, 'analysis_v20/H2_cellretrain')
from pool_overlap import key
d = pd.read_parquet(sys.argv[1])
tr = pd.read_csv('data/name-that-llm/train.csv')
vc = d.model.value_counts()
k_tr = set(tr.text.map(key)); t_tr = set(tr.text.astype(str))
n_key = int(d.text.map(key).isin(k_tr).sum()); n_txt = int(d.text.astype(str).isin(t_tr).sum())
n_ys = int(d.source_dataset.astype(str).str.contains('ystsuji').sum())
print('rows', len(d), 'cols', list(d.columns), 'labels', vc.size, 'per label', vc.min(), vc.max(),
      '| train key overlap', n_key, 'exact text overlap', n_txt, 'ystsuji rows', n_ys)
assert len(d) == 5004 and vc.size == 18 and vc.min() == vc.max() == 278 and n_key == 0 and n_txt == 0 and n_ys == 0
print('sha256', hashlib.sha256(open(sys.argv[1], 'rb').read()).hexdigest())
PY
rm -rf "$DIR"; mkdir -p "$DIR"
ln "$SRC" "$DIR/rows_nq8_p0.parquet"
cat > "$DIR/dataset-metadata.json" <<'JSON'
{
 "title": "ntl-v20h2-data",
 "id": "blkbeansoymilk/ntl-v20h2-data",
 "isPrivate": true,
 "licenses": [{"name": "CC-BY-SA-4.0"}]
}
JSON
.venv/bin/python -c "import json,sys; d=json.load(open(sys.argv[1])); assert d['isPrivate'] is True and d['id']==sys.argv[2]; print('isPrivate true:', d['id'])" "$DIR/dataset-metadata.json" "$ID"
ls -la "$DIR"
if $K datasets status $ID 2>/dev/null | grep -qi ready; then
  $K datasets version -p "$DIR" -t -m "v20-H3 $(date '+%F %T')"
else
  $K datasets create -p "$DIR" -t   # -u를 주지 않으므로 비공개
fi
st=""
for i in $(seq 1 60); do
  st=$($K datasets status $ID 2>&1 | tail -1 || true); echo "[$(date +%T)] status $st"
  echo "$st" | grep -qi ready && break; sleep 20
done
echo "$st" | grep -qi ready || { echo "== H3 DS 실패 == ready가 아님"; exit 1; }
sleep 15
$K datasets files $ID | tee out/v20/H3/v20h2ds_files.txt
grep -q rows_nq8_p0.parquet out/v20/H3/v20h2ds_files.txt || { echo "== H3 DS 실패 == 파일 없음"; exit 1; }
$K datasets metadata $ID -p out/v20/H3/ >/dev/null 2>&1 && cat out/v20/H3/dataset-metadata.json | head -30 || true
echo "### H3 DS 올림: $ID"
