# v20-H22 design: Av734k2 (Av734b에서 27B 어댑터만 K2로) — 4번 점검에서 멈춤, GPU 0

- 날짜: 2026-12-12 16:4x KST. T1 v20-H22 (task task_f4b4620c74d0, dispatch ctx_c05ec24c7a75). 상위 S1 ctx_e33261833b1a. 근거 R67(spec_v20 덧붙임 11), S8 반성 27회 3.2.
- **결론**: 브리프 4번 "Av734b 안에 27B 칸이 없거나 바꿀 수 없으면 멈추고 결정 요청(기본값: 이 카드 닫기)"에 해당합니다. **Av734b의 27B 칸은 K2 어댑터와 구조가 달라 바꿀 수 없습니다.** 그래서 K2-fin(GPU ≤ 5h) · 데이터셋 올림 · Av734k2 빌드 · 커밋을 하지 않았습니다. GPU 0h, 제출 0.
- 순서를 바꾼 까닭: 브리프 순서(2. K2-fin → 4. 바꾸기 점검)대로 하면 바꿀 수 없는 칸을 위해 GPU 2 ~ 5h를 먼저 씁니다. 4번 점검은 CPU 코드 읽기라 먼저 했습니다.

## 1. Av734b(V51 사본)의 27B 칸 (코드 읽기, `analysis_v20/H21_av734b/kernel_Av734b/ntl-v20-h21-av734b.ipynb`)

| 항목 | Av734b 27B 칸(GSQ-27B, lightningv08) | K2 어댑터(우리, `t27b.py`) |
|---|---|---|
| 몸통 | GSQ 3비트 `gsq3-base/qwen38-27b-gsq3`(세 조각 11.8GB), `gsq_infer_model.GSQClassifier` | nischaydnk NF4 ×4 + d27b T4 경로 |
| LoRA 자리 | `lora_target_layer_indices == range(56, 64)`(8층만), r16 · α32 | 64층 전부(attention · linear attention · MLP, 496 모듈), r16 · α32 |
| 머리 | 8깊이(8 ~ 64) LayerNorm + `plain` · `centered` `Linear(40960, 18)` 두 개, 묶음 중심화 | 마지막 토큰 `score.weight` (18 × 5120) |
| 키 이름 | `backbone.*` + `norms.*` + `plain.*` + `centered.*`, "모델 학습 파라미터와 키 집합이 같아야 함" assert | PEFT `base_model.model.model.layers.*.lora_A/B.weight` + `base_model.model.score.weight` |
| 불러오기 점검 | `adapter.py` `load_final`: `COMPLETE.json` status `TRAINED_FULLTEXT_GSQ3_PUBLIC119899_OFFICIAL2_EPOCHS`, rows_seen {external 119899, official 5398}, contract_hash, source_revision `b5ce0b76…` assert | — |
| 블렌드 | `infer.py --gsq_dir … --gsq_share 0.0325`(셀 20), `gsq_stage.run`이 `plain_logits`만 씀 | — |

- 키 집합 · 층 · 머리 · 몸통 양자화가 모두 다릅니다. K2를 넣으려면 GSQ 칸을 d27b NF4 칸으로 바꾸는 새 코드가 필요합니다. 그것은 R51("같은 구조 · 같은 출력 꼴로 다시 학습한 칸만 바꿈")을 넘고, 추론 비용도 같지 않습니다(R67 (i) 불충족: GSQ 3비트 1행씩 두 GPU 대 NF4 층 나눔, 몸통 읽기 다름).
- 같은 사실이 이미 v20-H1(8c4f4c3 · d5544bc, `hypotheses_v20.md` 31행)에 A(V22)의 27B 칸으로 기록돼 있습니다: "GSQ 3비트 몸통 + LoRA 56~63층 + 8깊이 풀링 머리, K2는 NF4 + LoRA 64층 + 마지막 토큰 머리 → 구조 다름, 바꾸기 판(AK2) 없음". V51도 같은 `adapter.py`(REVISION `b5ce0b76…`)를 씁니다. 브리프와 반성 27회 3.2는 이 줄을 놓쳤습니다(추정).
- Av734b에 PEFT · NF4 27B 칸(closest-fold0 · d27b)은 없습니다(노트북에서 `closest` · `run6a` · `d27b` 0건).

## 2. 결과 전 판정 기준 (적어 두기만, 쓰이지 않음)
- LB < Av734b LB − 2 × paired SD(덧붙임 7) → K2 줄 닫음 / 같은 띠 → 기록만 / ≥ Av734b + 0.002 → 채택 후보. 커밋을 만들지 않으므로 적용되지 않습니다.

## 3. 남는 길 (S1 결정용, 기본값은 카드 닫기)
- (가) **카드 닫기(기본값)**: K2는 fold 0 묶음(Δ +0.0072)으로 기록만 남깁니다. 칸2 약 5h는 다른 카드로 갑니다.
- (나) GSQ 칸을 K2(d27b NF4)로 갈아 끼운 Av734 판: 새 칸 코드 · 추론 시간 장부(R43)가 필요하고, R47(A 위 새 블렌드 판 금지) · R51에 걸립니다. 앞선 A-slim + 27B(AS27 · D″ LB 0.727)는 음수였습니다. 권하지 않습니다.
- (다) K2 레시피를 GSQ 칸 구조(GSQ3 몸통, LoRA 56~63층, 8깊이 머리)로 다시 학습: 학습 코드 새로(GSQ 학습 경로 없음), 이번 주 쿼터로는 무리(추정).

## 4. 삭제
- 이 카드가 만든 체크포인트 · 캐시 없음. 로컬 K2 사본 없음(`out/v20/T/s2_out/`은 10.6에서 이미 지움, 어댑터는 Kaggle 커널 출력 `ntl-v20-t-s2` v1에 남음).
