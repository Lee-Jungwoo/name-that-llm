#!/bin/bash
# v21-H54 K2 (Colab 무료 T4 1h): q38r 27B 베이스(greghavens/Qwen3.8-27B-bnb-4bit rev 26157380, Apache-2.0) LoRA 끔 중간층 pooled 특징,
# 행 = Gemini · GPT 무리(참 라벨 ∪ Cq top1, 1,395행), 층 4 · 8 · … · 60 · 63, max_len 256. vm_run_h37t.sh 꼴(받기 · sha · 두 토막) 그대로.
# 자리: /content/h54 = { in/ (SHA256SUMS: q38r_split.py q38r_reader.py feat_h54.py bundle_config.json rows_h54_gg.txt), train.csv, greghavens_shards.sha256 }.
#   서버 준비물: out/v21/H54/in/ (make_in_h54.py + 이 스크립트가 쓰는 파일 링크, SHA256SUMS). 띄우기: cd /content/h54 && bash in/vm_run_h54.sh
# 끝 표시(out/run_h54.log): '== H54 DONE …' 또는 '== H54 FAIL: <까닭>'. 결과: out/feat_gg.npz(약 0.2 GB) · out/feat_gg.json → 서버 out/v21/H54/feat/.
# 하드 55분(T0 = 이 스크립트 시작). 예상(추정): 받기 + sha 6.5분 · 토막 2.7분 · 토막 올리기 2 × 5분 · 1,395행 × ≈ 0.55 s = 13분 → 약 33분.
cd /content/h54 || exit 1; mkdir -p out; L=out/run_h54.log; T0=$(date +%s); HARD=$((T0 + 55 * 60))
left() { echo $((HARD - $(date +%s))); }
fail() { echo "== H54 FAIL: $* $(date)" >> $L; exit 1; }
echo "== H54 START $(date)" >> $L; nvidia-smi -L >> $L; df -h /content | tail -1 >> $L
export TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
python -c "import bitsandbytes" 2>/dev/null || pip install -q bitsandbytes >> out/pip.log 2>&1
python -c "import torch, transformers, bitsandbytes as b; print('env', torch.__version__, transformers.__version__, 'bnb', b.__version__)" >> $L 2>&1 || fail "env"
( cd in && sha256sum -c --quiet SHA256SUMS ) >> $L 2>&1 || fail "in sha256"
M=/content/m27; REV=26157380225e427827263c34df23018a1e28dff5; TD=$(date +%s)
if ! ( cd $M 2>/dev/null && sha256sum -c --quiet /content/h54/greghavens_shards.sha256 ) >/dev/null 2>&1; then
timeout $(( $(left) - 1500 )) python - "$M" "$REV" >> $L 2>&1 <<'PYEOF' || fail "HF download"
import sys, time
from huggingface_hub import snapshot_download
t = time.time()
p = snapshot_download('greghavens/Qwen3.8-27B-bnb-4bit', revision=sys.argv[2], local_dir=sys.argv[1], max_workers=8,
                      allow_patterns=['model-*.safetensors', 'model.safetensors.index.json', 'config.json', 'tokenizer.json', 'tokenizer_config.json',
                                      'vocab.json', 'merges.txt', 'LICENSE', 'README.md', 'chat_template.jinja', 'generation_config.json'])
print('downloaded', p, round(time.time() - t), 's')
PYEOF
( cd $M && sha256sum -c --quiet /content/h54/greghavens_shards.sha256 ) >> $L 2>&1 || fail "base shard sha256"
fi
echo "base ok rev $REV, download+sha $(( $(date +%s) - TD )) s" >> $L
TP=$(date +%s)
if [ ! -f /content/parts/part1/config.json ]; then
  rm -rf /content/parts; timeout 900 python -I in/q38r_split.py make --base $M --config in/bundle_config.json --out /content/parts >> $L 2>&1 || fail "make parts"
fi
echo "parts $(( $(date +%s) - TP )) s; $(du -sh /content/parts | cut -f1)" >> $L
TG=$(date +%s)
timeout $(( $(left) - 60 )) python -u in/feat_h54.py --halves /content/parts --code in --train train.csv --ids in/rows_h54_gg.txt --tokenizer $M \
  --out out/feat_gg.npz --bs 4 --max-len 256 > out/feat.log 2>&1 || { tail -5 out/feat.log >> $L; fail "feat (feat.log)"; }
grep -E "info|== H54 FEAT" out/feat.log >> $L
echo "== H54 DONE $(date) feat $(( ($(date +%s) - TG) / 60 )) min, total $(( ($(date +%s) - T0) / 60 )) min, $(du -h out/feat_gg.npz | cut -f1)" >> $L
