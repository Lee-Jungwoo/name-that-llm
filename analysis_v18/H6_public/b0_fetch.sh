#!/usr/bin/env bash
# v18-H6 B0 (design 6.2): 공개 판독기 OOF 파일을 받는다 — 2026-12-10 00:00 KST 뒤에만 (그 전에는 거절하고 끝냄).
# 받는 것(작은 파일만, 가중치 아님): lightningv08 assets 안 OOF 묶음 두 폴더의 예측·분할·보고 파일,
#   lucasboesen L24 LoRA 학습 커널 출력(fold별 readouts·valid_features). 모두 out/v18/H6/b0/ 아래(커밋 안 함).
# 받은 뒤: 파일 형식을 보고 train id 순서·라벨 순서를 맞춘 npz(키 oof, 우리 LABELS 순서)로 바꿔
#   tools/eval/ntl_eval.py --readers H9=…,H11=…,PUB=… (게이트 mix, --xslot clean3)로 nested(+PUB) − nested(v18)와
#   nested(H11 + PUB) − nested(PUB)를 잽니다(판정 틀은 design 6.2). 변환 코드는 형식을 본 뒤 씁니다(지금은 형식을 모름).
set -euo pipefail
cd "$(dirname "$0")/../.."
now=$(date +%s); open=$(date -d "2026-12-10T00:00:00+09:00" +%s)
if [ "$now" -lt "$open" ]; then echo "거절: 12-10 00:00 KST 전입니다(사용자 결정 12-08). 받지 않음."; exit 3; fi
K=.venv/bin/kaggle
D=out/v18/H6/b0; mkdir -p "$D/assets" "$D/lora24s7"
A=lightningv08/ntl-olmo2-native24-final-inference-assets
for f in name-that-llm-artifacts/ntl-oof-q35-heads/oof_predictions.npz name-that-llm-artifacts/ntl-oof-q35-heads/fold_plan.json \
         name-that-llm-artifacts/ntl-oof-q35-heads/nested_report.json name-that-llm-artifacts/ntl-oof-q35-heads/oof_plan.py \
         name-that-llm-artifacts/ntl-oof-q35-heads/oof_blend.py name-that-llm-artifacts/_source_metadata/ntl-oof-validation-cache.json \
         name-that-llm-artifacts/_source_metadata/ntl-oof-q35-heads.json; do
  $K datasets download -d "$A" -f "$f" -p "$D/assets" --unzip -q || echo "받기 실패: $f"
done
$K kernels output lucasboesen/name-that-llm-train-lora24-s7 -p "$D/lora24s7" || echo "받기 실패: lora24-s7 출력"
ls -la "$D/assets" "$D/lora24s7"
echo "== B0 FETCH DONE =="
