#!/usr/bin/env bash
# v18-H8 R30 (design 11.2): build_kds.py가 만든 p3 폴더(층 20~31 + norm, 텐서 md5 대조 끝)를 우리 계정 비공개 Kaggle Model
# blkbeansoymilk/ntl-qwen38-27b-t32 / transformers / p3 로 올립니다(-q: 진행 막대 없이 오류 문구만 남김). 모델 자체는 17:16에 만듦(Id 800778).
# 올라가면 out/v18/H8/kds/p3.uploaded 를 쓰고 로컬 p3 폴더를 지웁니다. expq cpu 작업(저장소 루트).
set -uo pipefail
cd "$(dirname "$0")/../../.."
K=.venv/bin/kaggle
D=out/v18/H8/kds/p3
REF=blkbeansoymilk/ntl-qwen38-27b-t32/transformers/p3
echo "### $(date '+%F %T') p3 Model 올리기 ($(git rev-parse --short HEAD))"
[ -s $D/index_p3.json ] && [ -s $D/manifest_p3.json ] && [ "$(ls $D/p3-*.safetensors | wc -l)" = 5 ] || { echo "== H8 KDS FAIL == p3 폴더 불완전"; exit 1; }
cat $D/model-instance-metadata.json
n=$(ls $D | grep -vc -- '-metadata.json')
s=$(date +%s)
out=$($K models instances create -p $D -q 2>&1 | tr '\r' '\n' | grep -v '%|'); rc=$?
echo "$out"
echo "instances create 종료 코드 $rc ($(( $(date +%s) - s ))초)"
# 종료 코드 0이어도 서버 거절 문구("Model instance creation error: …")가 있으면 실패(12-08)
echo "$out" | grep -qi "error" && { echo "== H8 KDS FAIL == instances create 오류 문구"; exit 1; }
for i in $(seq 1 60); do
  f=$($K models instances versions files $REF/1 --page-size 100 2>&1)  # instances files는 404(12-08)
  m=$(echo "$f" | grep -cE '\.(safetensors|json|txt)\b|LICENSE')
  echo "[$(date +%T)] 올라간 파일 $m / $n"
  [ "$m" -ge "$n" ] && break
  sleep 30
done
echo "$f"
[ "$m" -ge "$n" ] || { echo "== H8 KDS FAIL == p3 파일 $m / $n"; exit 1; }
echo "$REF $(date '+%F %T') files $n" > out/v18/H8/kds/p3.uploaded
rm -rf $D
echo "p3 올림, 로컬 $D 지움 | $(df -h . | tail -1)"
echo "== H8 KDS DONE =="
