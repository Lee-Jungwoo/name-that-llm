# v21-H24 Colab 무료 T4 1h 카드 목록 (E × p 순, 12-13 04:2x)

기준 v21 = Av734p20(LB 0.734). 대리 틀 = H17 M6 / H22(B0 A 근사 OOF 2,699행 위 무리 안 결정, `measure_h22.py`). 카드 하나 ≤ 1h(스스로 멈춤 50분), 무료 T4 `ntl-` 세션만.
닫힌 길 grep(R73, `hypotheses_v21.md` H1 ~ H23): Gemini 무리 안 head(K5 · v20-H20 닫음) → 안 함. 생성형 class LM 대신 고르기(H13 · H20 FAIL) → 안 함. A 판독기 재학습(R65) → 안 함. L24 머리 다시 맞춤(H23) → 안 함.
E는 기대 LB(추정, 대리 Δ × 0.3), p는 성공 확률(추정).

| 순서 | 카드 | 내용 | E(추정) | p(추정) | E × p | 조건 · 문턱(띄우기 전 design에 숫자) | 상태 |
|---|---|---|---|---|---|---|---|
| 1 | **a** H22 짝판 base | deberta-v3-base, H22 코드(fp16 · adamw), adisak만 학습, 1 epoch 18분 | +0.003 | 0.3 | +0.0009 | design 09390bc · 고침 d6e7c2c. PASS: H17 3장 ∧ Δ ≥ +0.0149 | **도는 중 04:20 ~**(ntl-v21h24a) |
| 2 | **b** adisak → train fold 미세조정 | 카드 a 가중치에서 B0 5 fold마다 train 무리 셋 행(학습 fold)으로 짧게(1 ~ 2 epoch, 약 1,700행) 이어 학습 → 2,699행 정직 OOF 12열. adisak 글과 train 글의 차이(H13: dev 0.92 → 공식 0.80)를 줄이는 길 | +0.004 | 0.3 | +0.0012 | a의 Δ > 0일 때. PASS: H17 3장 ∧ Δ ≥ max(Δ_a + 0.003, +0.0149); OOF 누설 점검(fold 밖 행만 읽기) | 대기(a 결과 뒤 design) |
| 3 | **c** base 시드 2판 + 앙상블 | 카드 a와 같은 판 시드 1(데이터 순서 · head 초기값) → a · H22 large와 무리마다 log-softmax 평균 | +0.001 | 0.3 | +0.0003 | a 또는 H22가 묶음 이상일 때. 이득 = Δ_ens − max(단독) ≥ +0.003 | 대기 |
| 4 | **d** large T4 판 | deberta-v3-large fp16 T4 50분(시간 맞춤 ≈ 0.6 epoch) — H22 large PASS인데 PC가 막힐 때 시드 2판 | +0.001 | 0.2 | +0.0002 | H22 PASS일 때만 | 대기 |
| 5 | **e** H12 뒤 작은 P0 | v21-H12(GPT class LM, Kaggle 05:4x 끝) 결과를 보고 T4 1h로 되는 이어 판(예: GPT 무리 head 4-way에 adisak 패널 더 넓게) | ? | ? | ? | H12 결과 뒤 S1 카드와 겹치지 않게 | 대기 |

- 결과가 바뀌면(R50) 같은 시간 안에 E · p · 순서를 다시 적습니다.
