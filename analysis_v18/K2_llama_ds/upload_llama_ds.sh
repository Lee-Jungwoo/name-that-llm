#!/usr/bin/env bash
# 재는 일 v18-K2: meta-llama/Llama-3.1-8B 공식 base(HF revision d04e592bb4f6aa9cfee91e2e20afa771667e1d4b) 파일을
# 그대로 비공개 Kaggle 데이터셋 blkbeansoymilk/ntl-llama31-8b-base로 올립니다 (expq cpu 작업, 저장소 루트에서).
# 출처: PC /home/linux/jw/models/Llama-3.1-8B (v16-H5 s2_download.py가 받은 공식 사본) → rsync → $DIR.
# Llama 3.1 Community License 1.b: LICENSE 사본 동봉(i.A), "Built with Llama" 표기(i.B, 부제·설명·NOTICE), NOTICE 파일의 귀속 문구(iii).
# 점검: safetensors sha256 = HF LFS etag(PC .cache/huggingface/download/*.metadata), 작은 파일 git blob sha1 = HF etag, PC sha256과 같음.
# 올림이 ready로 확인되면 서버 사본 $DIR을 지웁니다(이 작업이 만든 사본만).
set -euo pipefail
cd "$(dirname "$0")/../.."
DIR=out/v18/K2_llama_ds/llama31_8b_base
A=analysis_v18/K2_llama_ds
ID=blkbeansoymilk/ntl-llama31-8b-base
K=.venv/bin/kaggle
echo "### $(date '+%F %T') K2 Llama 데이터셋 올리기 시작 ($(git rev-parse --short HEAD))"
# 1) 공식 etag 대조 (HF가 준 값, PC metadata 파일에서 옮김)
.venv/bin/python -I - "$DIR" "$A/sha256_pc.txt" "$A/sha256_server.txt" <<'PY'
import hashlib, sys, os
d, pc_path, out_path = sys.argv[1:4]
LFS = {  # HF LFS etag = sha256
 "model-00001-of-00004.safetensors": "f8b9704ab09cdeb097aa4a0a24bca96f906eec36bad63ab495bc21475058601b",
 "model-00002-of-00004.safetensors": "c28b25e7541751056ee126627e007f8d4288319733285e9f7b17b9ff6eb313f0",
 "model-00003-of-00004.safetensors": "d8e9504dd4e4a146d484c52a97584ec14dac92237c46b064934af67a85e7d383",
 "model-00004-of-00004.safetensors": "e4486f35c040f683f7d790354f66c169c109eb9fa0954a4a35d7c458a108405d",
}
GIT = {  # HF 일반 파일 etag = git blob sha1
 "LICENSE": "a7c3ca16cee30425ed6ad841a809590f2bcbf290",
 "README.md": "e70490e45ef7a6a61087776f8b109b5541f62922",
 "USE_POLICY.md": "81ebb55902285e8dd5804ccf423d17ffb2a622ee",
 "config.json": "cccf055d6f8f210387a248c91dc40e0c7a4bafab",
 "generation_config.json": "fc9506438b7b55383dc04c0816561442324846c3",
 "model.safetensors.index.json": "0fd8120f1c6acddc268ebc2583058efaf699a771",
 "special_tokens_map.json": "d8cd5076496dbe4be2320312abc10adc43097b81",
 "tokenizer.json": "f916e71031fa08f3c6ef1680a590c15b52d3cdd9",
 "tokenizer_config.json": "cb9ec25536e44d86778b10509d3e5bdca459a5cf",
}
pc = {}
for line in open(pc_path):
    h, f = line.split(); pc[f.lstrip("*")] = h
have = set(os.listdir(d)) - {"NOTICE", "dataset-metadata.json"}
assert have == set(LFS) | set(GIT), f"파일 목록이 다릅니다: {sorted(have)}"
rows, ok = [], True
for f in sorted(set(LFS) | set(GIT)):
    p = os.path.join(d, f); size = os.path.getsize(p)
    s = hashlib.sha256(); g = hashlib.sha1(b"blob %d\0" % size)
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 24), b""):
            s.update(b); g.update(b)
    sh = s.hexdigest()
    hf = (sh == LFS[f]) if f in LFS else (g.hexdigest() == GIT[f])
    same_pc = pc.get(f) == sh
    ok &= hf and same_pc
    rows.append(f"{sh}  {f}")
    print(f"{f:36s} {size:>12,d} sha256 {sh[:16]}… HF etag {'같음' if hf else '다름'} PC {'같음' if same_pc else '다름'}", flush=True)
open(out_path, "w").write("\n".join(rows) + "\n")
assert ok, "sha256/etag 대조 실패"
print("점검 통과: 13개 파일 HF 공식 etag·PC sha256과 같음")
PY
# 2) NOTICE, 메타데이터
cat > "$DIR/NOTICE" <<'TXT'
Llama 3.1 is licensed under the Llama 3.1 Community License, Copyright © Meta Platforms, Inc. All Rights Reserved.

Built with Llama

This dataset is an unmodified copy of the official Meta base model files of
meta-llama/Llama-3.1-8B (Hugging Face, revision d04e592bb4f6aa9cfee91e2e20afa771667e1d4b):
model-0000{1..4}-of-00004.safetensors, model.safetensors.index.json, config.json,
generation_config.json, tokenizer.json, tokenizer_config.json, special_tokens_map.json,
README.md, LICENSE (a copy of the Llama 3.1 Community License Agreement) and USE_POLICY.md.
No file has been changed. Use is subject to the Llama 3.1 Community License (LICENSE) and
the Llama 3.1 Acceptable Use Policy (USE_POLICY.md).
TXT
cat > "$DIR/dataset-metadata.json" <<'JSON'
{
 "title": "ntl-llama31-8b-base",
 "id": "blkbeansoymilk/ntl-llama31-8b-base",
 "subtitle": "Built with Llama - official Meta Llama-3.1-8B base, unmodified",
 "description": "Built with Llama.\n\nUnmodified copy of the official Meta base model meta-llama/Llama-3.1-8B (Hugging Face revision d04e592bb4f6aa9cfee91e2e20afa771667e1d4b), safetensors + config + tokenizer.\n\nLlama 3.1 is licensed under the Llama 3.1 Community License, Copyright © Meta Platforms, Inc. All Rights Reserved. A copy of the license is included (LICENSE), together with the Acceptable Use Policy (USE_POLICY.md) and the attribution notice (NOTICE).",
 "isPrivate": true,
 "licenses": [{"name": "other"}]
}
JSON
.venv/bin/python -c "import json,sys; d=json.load(open(sys.argv[1])); assert d['isPrivate'] is True and d['id']==sys.argv[2]; print('isPrivate true:', d['id'])" "$DIR/dataset-metadata.json" "$ID"
ls -la "$DIR"
n=14   # 공식 13개 + NOTICE
[ "$(ls "$DIR" | wc -l)" = $((n + 1)) ] || { echo "== K2 DS 실패 == 파일 수가 $((n + 1))이 아님"; exit 1; }
sha256sum "$DIR/NOTICE" | sed "s#$DIR/##" >> "$A/sha256_server.txt"
# 3) 올리기 (-u 없음 = 비공개)
if $K datasets status $ID 2>/dev/null | grep -qi ready; then
  echo "== K2 DS 실패 == $ID 가 이미 있음(덮어쓰지 않음)"; exit 1
fi
$K datasets create -p "$DIR" -t
st=""
for i in $(seq 1 180); do
  st=$($K datasets status $ID 2>&1 | tail -1 || true); echo "[$(date +%T)] status $st"
  echo "$st" | grep -qi ready && break; sleep 30
done
echo "$st" | grep -qi ready || { echo "== K2 DS 실패 == 데이터셋이 ready가 아님(서버 사본 남김)"; exit 1; }
sleep 20
$K datasets files $ID --page-size 50 | tee "$A/kaggle_files.txt"
m=$(grep -cE "safetensors|\.json|LICENSE|NOTICE|README|USE_POLICY" "$A/kaggle_files.txt" || true)
[ "$m" = "$n" ] || { echo "== K2 DS 실패 == 올라간 파일 수 $m (기대 $n, 서버 사본 남김)"; exit 1; }
$K datasets metadata $ID -p "$A/meta_check" >/dev/null 2>&1 && grep -o '"isPrivate": *[a-z]*' "$A/meta_check/dataset-metadata.json" || true
rm -rf "$A/meta_check"
# 4) 서버 사본 지움 (이 작업이 rsync로 만든 것만)
du -sh "$DIR"
rm -rf "$DIR"
echo "삭제함: $DIR"
echo "### K2 끝: $ID ($n개 파일) $(date '+%F %T')"
