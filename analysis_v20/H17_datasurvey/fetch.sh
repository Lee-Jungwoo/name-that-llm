#!/bin/bash
# v20-H17: 후보 데이터셋의 표 파일 받기(이어받기 가능). out/v20/H17/dl/<owner>__<slug>/ 아래.
cd "$(dirname "$0")/../.."
L=out/v20/H17/fetch_list.txt; mkdir -p out/v20/H17/dl
while read ref; do
  d=out/v20/H17/dl/$(echo $ref | sed 's#/#__#'); [ -f $d/.done ] && continue; mkdir -p $d
  for t in 1 2 3; do
    timeout 600 nice -n 10 .venv/bin/kaggle datasets download $ref -p $d --unzip -q > $d/.log 2>&1 && { touch $d/.done; break; }
    grep -q 429 $d/.log && sleep 30 || break
  done
  find $d -type f \( -name "*.pt" -o -name "*.safetensors" -o -name "*.bin" -o -name "*.npy" -o -name "*.npz" -o -name "*.joblib" -o -name "*.pkl" -o -name "*.onnx" -o -name "*.gguf" -o -name "*.pth" -o -name "*.ckpt" -o -name "*.model" -o -name "*.h5" -o -name "*.whl" -o -name "*.so" \) -delete; sleep 2
done < $L
