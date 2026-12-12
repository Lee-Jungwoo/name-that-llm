#!/bin/bash
# v21-H44: fetch OOF/meta-only files (no weights) from lightningv08/ntl-olmo2-native24-final-inference-assets.
# usage: bash analysis_v21/H44_mounted/dl_lv.sh <list: "path size" lines>   (resumable; skips files already present)
cd "$(dirname "$0")/../.."
K=.venv/bin/kaggle; DS=lightningv08/ntl-olmo2-native24-final-inference-assets; OUT=out/v21/H44/dl/lv
while read -r p sz; do
  d="$OUT/$(dirname "$p")"; f="$OUT/$p"; mkdir -p "$d"
  [ -s "$f" ] && continue
  nice -n 10 $K datasets download -d $DS -f "$p" -p "$OUT" >/dev/null 2>&1
  b=$(basename "$p"); [ -s "$OUT/$p.zip" ] && { (cd "$d" && unzip -o -q "$b.zip" && rm -f "$b.zip"); }
  [ -s "$f" ] && echo "ok $p $(stat -c %s "$f")/$sz" || echo "FAIL $p"
done < "$1"
