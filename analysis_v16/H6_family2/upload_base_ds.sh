#!/usr/bin/env bash
# v16-H6 (design.md 2·10.4장): Kaggle 추론용 공식 베이스 mistralai/Mistral-7B-v0.3(Mistral AI, Apache-2.0, revision caa1feb0)를
# 우리 계정 비공개 데이터셋 blkbeansoymilk/ntl-mistral-7b-v03-base로 올립니다(expq cpu 작업, 저장소 루트에서).
# - 받는 것: HF 공식 저장소의 safetensors 3개 + config·generation_config·tokenizer.json·tokenizer_config·special_tokens_map·index + README.md(모델 카드, license: apache-2.0).
#   consolidated.safetensors(중복본)·tokenizer.model*·params.json은 받지 않습니다. 파일은 고치지 않습니다(바이트 그대로).
# - 받은 뒤 safetensors sha256(HF LFS 값)과 config·tokenizer·index md5를 design.md 2.1 표와 대조합니다. 다르면 올리지 않습니다.
# - LICENSE: HF 저장소에 LICENSE 파일이 없어(모델 카드 license: apache-2.0) Apache License 2.0 원문(조건 부분, END OF TERMS AND CONDITIONS까지)을 넣고,
#   NOTICE.txt에 출처·revision·"고치지 않음"을 적습니다.
# - 남이 학습한 가중치 없음. 폴더 out/v16/H6/base_ds(약 14.5GB)는 데이터셋 ready 확인 뒤에도 남깁니다(커널 점검용; 판정 뒤 지울지 result.md에 적음).
set -euo pipefail
cd "$(dirname "$0")/../.."
DIR=out/v16/H6/base_ds
ID=blkbeansoymilk/ntl-mistral-7b-v03-base
REPO=mistralai/Mistral-7B-v0.3; REV=caa1feb0e54d415e2df31207e5f4e273e33509b1
K=.venv/bin/kaggle
echo "### $(date '+%F %T') V16H6 베이스 데이터셋 시작 ($(git rev-parse --short HEAD)) $REPO@$REV -> $ID"
df -h . | tail -1
avail=$(df --output=avail -B1G . | tail -1 | tr -d ' ')
mkdir -p "$DIR"
have=$(du -s -B1G "$DIR" | cut -f1)
[ $((avail + have)) -ge 25 ] || { echo "== V16H6 DS 실패 == 디스크 빈 곳 ${avail}GB (받은 것 ${have}GB 포함 25GB 아래)"; exit 1; }
declare -A SHA=(
  [model-00001-of-00003.safetensors]=2d7de8eb9bd554cccc999649fd5a3a28a44d09042879d6c1cedd13f59c86f7a8
  [model-00002-of-00003.safetensors]=79a5f871a0fbb7919f263d78caff0d4d3b7a1d444552db3011ada70f48fd5ee4
  [model-00003-of-00003.safetensors]=ba7ae59358f726f5f5bc5264fd8a3aec907f42e6009d7b22454007d18723616a )
declare -A MD5=(
  [config.json]=b1811e369ae5813f2ae353955b27e666 [tokenizer.json]=32d192f59838957494261e9ae868506b
  [tokenizer_config.json]=c4103b11a988818d399e4082a1bd7d5c [model.safetensors.index.json]=ac14f025bc4b3e405c40d4f90e29a9d2 )
get() {  # <파일>: 이어 받기, 3번까지
  for t in 1 2 3; do
    curl -sSfL -C - --retry 3 -o "$DIR/$1" "https://huggingface.co/$REPO/resolve/$REV/$1" && return 0
    echo "  다시 받기 $1 ($t)"; sleep 10
  done; return 1; }
for f in "${!SHA[@]}" "${!MD5[@]}" generation_config.json special_tokens_map.json README.md; do
  s=$(date +%s); get "$f" || { echo "== V16H6 DS 실패 == 받기 $f"; exit 1; }
  echo "받음 $f $(stat -c %s "$DIR/$f") bytes ($(( $(date +%s) - s ))초)"
done
for f in "${!SHA[@]}"; do
  g=$(sha256sum "$DIR/$f" | cut -c1-64)
  [ "$g" = "${SHA[$f]}" ] && echo "sha256 $f $g = design 2.1" || { echo "== V16H6 DS 실패 == $f sha256 $g != ${SHA[$f]}"; exit 1; }
done
for f in "${!MD5[@]}"; do
  g=$(md5sum "$DIR/$f" | cut -c1-32)
  [ "$g" = "${MD5[$f]}" ] && echo "md5 $f $g = design 2.1" || { echo "== V16H6 DS 실패 == $f md5 $g != ${MD5[$f]}"; exit 1; }
done
grep -q "^license: apache-2.0" "$DIR/README.md" && echo "모델 카드 license: apache-2.0" || { echo "== V16H6 DS 실패 == 모델 카드 라이선스 줄이 apache-2.0이 아님"; exit 1; }
sed '/END OF TERMS AND CONDITIONS/q' .venv/lib/python3.12/site-packages/kaggle/LICENSE > "$DIR/LICENSE"
grep -q "Version 2.0, January 2004" "$DIR/LICENSE" && tail -1 "$DIR/LICENSE" | grep -q "END OF TERMS AND CONDITIONS" || { echo "== V16H6 DS 실패 == LICENSE 원문"; exit 1; }
cat > "$DIR/NOTICE.txt" <<EOF
Mistral-7B-v0.3 (base) by Mistral AI, licensed under the Apache License, Version 2.0 (see LICENSE, and the license field of README.md).
Source: https://huggingface.co/$REPO , revision $REV .
Files are copied unmodified (safetensors sha256 and config/tokenizer md5 checked against the source before upload).
Not included: consolidated.safetensors, tokenizer.model, tokenizer.model.v3, params.json.
Re-distributed privately for offline inference of our own LoRA adapters (trained from scratch on our data). No third-party fine-tuned weights.
EOF
cat > "$DIR/dataset-metadata.json" <<JSON
{
 "title": "ntl-mistral-7b-v03-base",
 "id": "$ID",
 "isPrivate": true,
 "licenses": [{"name": "other"}]
}
JSON
.venv/bin/python -c "import json,sys; d=json.load(open(sys.argv[1])); assert d['isPrivate'] is True and d['id']==sys.argv[2]; print('isPrivate true:', d['id'])" "$DIR/dataset-metadata.json" "$ID"
ls -la "$DIR"; du -sh "$DIR"
n=$(ls "$DIR" | grep -vc dataset-metadata.json)
[ "$n" = 12 ] || { echo "== V16H6 DS 실패 == 파일 수 $n (기대 12)"; exit 1; }
(cd "$DIR" && sha256sum $(ls | grep -v dataset-metadata.json)) | tee out/v16/H6/base_ds_sha256.txt
if $K datasets status $ID 2>/dev/null | grep -qi ready; then
  $K datasets version -p "$DIR" -m "v16-H6 Mistral-7B-v0.3 base $REV $(date '+%F %T')"
else
  $K datasets create -p "$DIR"   # -u를 주지 않으므로 비공개
fi
st=""
for i in $(seq 1 180); do
  st=$($K datasets status $ID 2>&1 | tail -1 || true); echo "[$(date +%T)] status $st"
  echo "$st" | grep -qi ready && break; sleep 30
done
echo "$st" | grep -qi ready || { echo "== V16H6 DS 실패 == 데이터셋이 ready가 아님"; exit 1; }
sleep 20
$K datasets files $ID --page-size 50 | tee out/v16/H6/base_ds_files.txt
m=$(grep -cE "safetensors|\.json|README|LICENSE|NOTICE" out/v16/H6/base_ds_files.txt || true)
[ "$m" = 12 ] || { echo "== V16H6 DS 실패 == 올라간 파일 수 $m (기대 12)"; exit 1; }
echo "### V16H6 베이스 데이터셋 올림: $ID (12개 파일)"
