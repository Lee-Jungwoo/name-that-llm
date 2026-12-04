#!/usr/bin/env bash
# v15-B3k: 우리가 학습한 가중치를 비공개 Kaggle 데이터셋 blkbeansoymilk/ntl-v15-b3k-weights로 올립니다 (expq cpu 작업, 저장소 루트에서).
# 내용 (design.md 2장): 8B fold 어댑터 10개(v12-H6 seed 42, v15-R3 seed 1042), H22 교차 인코더 2개(seed 42·142),
#                       8B OOF 3개(시드별, 두 시드 평균), OOF 짝 점수 표. 남의 가중치는 없습니다.
# 임시 폴더 out/v15/B3k/kds는 하드 링크라 디스크를 더 쓰지 않습니다. 커널이 끝난 뒤 지웁니다(result.md 삭제함).
set -euo pipefail
cd "$(dirname "$0")/../.."
DIR=out/v15/B3k/kds
ID=blkbeansoymilk/ntl-v15-b3k-weights
K=.venv/bin/kaggle
echo "### $(date '+%F %T') B3k 데이터셋 올리기 시작 ($(git rev-parse --short HEAD))"
rm -rf "$DIR"   # 이 작업이 만드는 임시 폴더만 지움
mkdir -p "$DIR"
FILES=()
for k in 0 1 2 3 4; do FILES+=("out/v12/H6/stage2/ntl_lora_v12h6_8b_fold$k.pt"); done
for k in 0 1 2 3 4; do FILES+=("out/v15/R3/ntl_lora_v15r3_s1042_fold$k.pt"); done
FILES+=(out/v14/H22/weights/xenc_seed42.pt out/v14/H22/weights/xenc_seed142.pt
        out/v12/H6/stage2/ntl_lora_v12h6_8b_oof.npz out/v15/R3/ntl_lora_v15r3_s1042_oof.npz out/v15/R3/ntl_lora_v15r3_savg_oof.npz
        out/v14/H22/s_avg/xenc_scores_avg.parquet)
for f in "${FILES[@]}"; do ln "$f" "$DIR/$(basename "$f")"; done
cat > "$DIR/dataset-metadata.json" <<'JSON'
{
 "title": "ntl-v15-b3k-weights",
 "id": "blkbeansoymilk/ntl-v15-b3k-weights",
 "isPrivate": true,
 "licenses": [{"name": "other"}]
}
JSON
.venv/bin/python -c "import json,sys; d=json.load(open(sys.argv[1])); assert d['isPrivate'] is True and d['id']==sys.argv[2]; print('isPrivate true:', d['id'])" "$DIR/dataset-metadata.json" "$ID"
ls -la "$DIR"
[ "$(ls "$DIR" | wc -l)" = 17 ] || { echo "파일 수가 17이 아님"; exit 1; }
(cd "$DIR" && md5sum *.pt *.npz *.parquet) | tee out/v15/B3k/kds_md5.txt
du -shL "$DIR"
if $K datasets status $ID 2>/dev/null | grep -qi ready; then
  $K datasets version -p "$DIR" -t -m "v15-B3k $(date '+%F %T')"
else
  $K datasets create -p "$DIR" -t   # -u를 주지 않으므로 비공개. -t: parquet을 CSV로 바꾸지 않음
fi
st=""
for i in $(seq 1 90); do
  st=$($K datasets status $ID 2>&1 | tail -1 || true); echo "[$(date +%T)] status $st"
  echo "$st" | grep -qi ready && break; sleep 20
done
echo "$st" | grep -qi ready || { echo "== B3K DS 실패 == 데이터셋이 ready가 아님"; exit 1; }
$K datasets files $ID --page-size 50 | tee out/v15/B3k/kds_files.txt
n=$(grep -c "\.pt\|\.npz\|\.parquet" out/v15/B3k/kds_files.txt || true)
[ "$n" = 16 ] || { echo "== B3K DS 실패 == 올라간 파일 수 $n (기대 16)"; exit 1; }
$K datasets metadata $ID -p out/v15/B3k/kds_meta_check >/dev/null 2>&1 && grep -o '"isPrivate": *[a-z]*' out/v15/B3k/kds_meta_check/dataset-metadata.json || echo "(메타데이터 다시 읽기 실패: 비공개 여부는 create 인자로 보장)"
echo "### B3k 데이터셋 올림: $ID"
