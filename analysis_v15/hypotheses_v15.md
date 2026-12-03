# v15 가설 목록 (S1, 무한 실험)

기준: **v15 = v11 + LoRA test 로짓 fold 5개 평균** (v14-H41, 커널 `blkbeansoymilk/name-that-llm-v14-h41` v1, ref 59304215, **Public LB 0.615**). OOF는 v11과 같음(게이트 뒤 0.6427, SK 0.6446). 규칙은 `out/orchestration/spec_v15.md`. LB 후보 기준은 v14와 같음(G2 test 경로 Δ̄ > 0, P7 최솟값 ≥ −0.003, SK Δ ≥ +0.004·P ≥ 0.9·fold ≥ 4/5). test 경로만 바꾸는 가설은 대리 test 집합(v14-H41 4.1)으로 봅니다.

v14에서 넘어온 진행·대기 가설(v14 번호로 끝냄): H39(Kaggle, 진단), H48(Colab, Stage 1b), H49(WSL, 공개 정제 데이터 DeBERTa), H50·H51(Colab, H12 C0·H22s 다시), 대기 H47·H52·H38.

| H | 이름 | 축 | 출처 | 상태 | S2 dispatch |
|---|---|---|---|---|---|
| v15-H1 | DeBERTa H4 test 로짓도 fold 5개 평균(Stage 2 fold 모델 저장하며 재학습) | test 추론 (GPU) | v14-H41 S3 제안 | 대기 (GPU) | 스펙 spec_S2_v15_H1.md |
| v15-H2 | n-gram test 로짓도 fold SVC 5개 평균 | test 추론 (CPU) | v14-H41 같은 기제 | 진행 (CPU) | ctx_48eb3ca28708, spec_S2_v15_H2.md |

## 근거
- v15 시작(12-04): v14-H41 LB 0.615(+0.005). 대리 test ΔBA_path +0.0026(P 0.838, 고침 29/망침 22). 기준선에 딱 닿은 한 번의 값이라 잡음(H29: 경로 +0.0038 → LB −0.004)을 염두에 둔다. 같은 기제(fold 모델에 맞춘 후처리는 fold 모델 test에 써야 맞음)를 나머지 두 분기에: n-gram은 CPU라 바로(H2), DeBERTa는 재학습이 필요해 GPU 대기(H1).
