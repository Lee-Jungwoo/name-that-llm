#!/usr/bin/env bash
# v16-H1: 비공개 Kaggle 데이터셋 blkbeansoymilk/ntl-v16h1-code를 올립니다 (design.md 2.6, GPU 시작 뒤, expq cpu, 저장소 루트에서).
# 내용: train_h1.py(이 폴더, make_h1_train.py가 만든 사본), analysis_v4/oof_v4.npz, analysis_v10/oof_v10.npz (fold·라벨·id 점검). 가중치 없음.
set -euo pipefail
cd "$(dirname "$0")/../.."
DIR=out/v16/H1/code_ds
ID=blkbeansoymilk/ntl-v16h1-code
K=.venv/bin/kaggle
echo "### $(date '+%F %T') H1 코드 데이터셋 올리기 시작 ($(git rev-parse --short HEAD))"
rm -rf "$DIR"; mkdir -p "$DIR"   # 이 작업이 만드는 임시 폴더만
cp analysis_v16/H1_8b_l27_kaggle/train_h1.py analysis_v4/oof_v4.npz analysis_v10/oof_v10.npz "$DIR/"
cat > "$DIR/dataset-metadata.json" <<'JSON'
{"title": "ntl-v16h1-code", "id": "blkbeansoymilk/ntl-v16h1-code", "isPrivate": true, "licenses": [{"name": "other"}]}
JSON
(cd "$DIR" && md5sum train_h1.py oof_v4.npz oof_v10.npz) | tee out/v16/H1/code_ds_md5.txt
if $K datasets status $ID 2>/dev/null | grep -qi ready; then
  $K datasets version -p "$DIR" -m "v16-H1 $(date '+%F %T')"
else
  $K datasets create -p "$DIR"   # -u를 주지 않으므로 비공개
fi
st=""
for i in $(seq 1 60); do
  st=$($K datasets status $ID 2>&1 | tail -1 || true); echo "[$(date +%T)] status $st"
  echo "$st" | grep -qi ready && break; sleep 20
done
echo "$st" | grep -qi ready || { echo "== H1 DS 실패 == 데이터셋이 ready가 아님"; exit 1; }
sleep 20
$K datasets files $ID --page-size 20 | tee out/v16/H1/code_ds_files.txt
[ "$(grep -c 'train_h1.py\|oof_v4.npz\|oof_v10.npz' out/v16/H1/code_ds_files.txt)" = 3 ] || { echo "== H1 DS 실패 == 파일 수"; exit 1; }
echo "### H1 코드 데이터셋 올림: $ID"
