#!/usr/bin/env bash
# v20-H4: 공개 native fold 가중치 5개를 받아 centered.bias(18)만 뽑아 작은 npz로 남기고 가중치는 지움.
set -uo pipefail
cd /home/ubuntu/develop/jungwoo/cau/26_2/name-that-llm
D=out/v20/H4/pubw; R=ntl-native-q8-multidepth-fivefold-0679
mkdir -p $D; df -h . | tail -1
for k in 0 1 2 3 4; do
  f=$R/fold$k/trainables.safetensors
  for t in 1 2 3; do
    [ -s "$D/$f" ] && break
    .venv/bin/kaggle datasets download lightningv08/ntl-olmo2-native24-final-inference-assets -f "$f" -p "$D" -q >/dev/null 2>&1
    z="$D/$R/fold$k/trainables.safetensors.zip"; [ -f "$z" ] && (cd "$D/$R/fold$k" && unzip -oq trainables.safetensors.zip && rm -f trainables.safetensors.zip)
  done
  echo "$(date +%T) fold$k $(stat -c %s "$D/$f" 2>/dev/null || echo MISSING) $(sha256sum "$D/$f" 2>/dev/null | cut -c1-64)"
done
.venv/bin/python analysis_v20/H4_distguard/extract_pub_bias.py   # safetensors 패키지 없이 머리를 직접 읽음(12-10 첫 판은 import 실패)
rm -rf "$D"   # bias만 남기고 가중치 지움
echo DL_DONE
