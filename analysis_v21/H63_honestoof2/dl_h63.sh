#!/bin/bash
# v21-H63 (copy of H62 dl_h62.sh): fetch OOF / meta only (no weights) from public Kaggle datasets. usage: bash analysis_v21/H62_honestoof/dl_h62.sh analysis_v21/H62_honestoof/dl_kaggle.txt
# list lines: "<slug> <path>"; resumable (skips present files); per-slug dataset-metadata.json (license) saved once.
cd "$(dirname "$0")/../.."
K=.venv/bin/kaggle; O=${O:-out/v21/H63/dl/kg}
while read -r slug p; do
  [ -z "$slug" ] && continue; d="$O/${slug//\//__}"; mkdir -p "$d/$(dirname "$p")"
  [ -s "$d/dataset-metadata.json" ] || timeout 60 nice -n 10 $K datasets metadata -d "$slug" -p "$d" >/dev/null 2>&1
  f="$d/$p"; [ -s "$f" ] && continue
  timeout 300 nice -n 10 $K datasets download -d "$slug" -f "$p" -p "$d" >/dev/null 2>&1
  b=$(basename "$p"); [ -s "$f.zip" ] && (cd "$(dirname "$f")" && unzip -o -q "$b.zip" && rm -f "$b.zip")
  [ -s "$f" ] && echo "ok $slug $p $(stat -c %s "$f")" || echo "FAIL $slug $p"
done < "$1"
