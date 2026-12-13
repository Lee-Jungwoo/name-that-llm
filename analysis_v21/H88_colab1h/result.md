# v21-H88 Colab T4 1h 카드 고르기 — 결과: **없음** (04:4x, 20분 관문)

- 세션: ntl-v21h24p(T4 16GB fp16 · bf16 없음 · RAM 12GB). H24 worker(ctx_c5e13e0d45ac)에 '세션 놓음' 보냄.
- 문턱(task, 결과 전): E × p(LB) ≥ +0.0003, T4 fp16 · 1h 안 · 입력 있음. R84 (b) 검정력 줄도 봄.
- GPU 0 · 받기 0 · 서버 CPU ≈ 0(grep만) · 제출 0.

| 후보 | E(LB, 추정) | p(추정) | E × p | 안 띄우는 까닭(R73 근거) |
|---|---|---|---|---|
| q14v5 · q8v5 · tpul24 다른 시드 1 fold | ≈ +0.001(시드 평균 단독 이득의 일부) | 0.1 | ≈ +0.0001 | **v21-H66이 '판독기 fold 더하기 · 시드 평균 · 부분 OOF 채우기' 닫음(15:4x)**. 1 fold(540행)는 2 SD ≈ 0.019(fold 0 대리) → 검정력 줄 < 0.2. 14B는 T4 fp16에 그대로 안 들어감(NF4면 1h에 1 fold 2 epoch 빠듯). LB 판으로 바로 빌드 안 됨(5 fold + 커널 시간 장부 필요) |
| A에 없는 작은 계열(≤ 4B: SmolLM2-1.7B · Phi-3.5-mini · granite-3.x-2B) LoRA 1h | +0.004(PASS 때) | ≤ 0.05 | ≤ +0.0002 | 같은 꼴 큰 판이 이미 약함: Llama-3.1-8B(v16-H5) nested +0.0007 · Mistral-7B(v16-H6) −0.0037 · 인코더 head(H24 a ~ d) · ModernBERT(R2-03) 모두 묶음. 1h(5 fold × 2,159행 × 1 epoch ≈ 0.75h 1.5B fp16 셈, 추정)면 1 epoch도 빠듯 → 단독 약함. OLMo는 A에 있음(H85 design). Qwen 작은 판은 A 계열 |
| H85 Gemma 계열 시드 · fold | — | — | — | task가 뺌(fp16 넘침 · 1h 안 들어감) |

- 판정 제안: **없음 — Colab 줄 비움**(R84 '줄을 비워 두는 것은 실패가 아니다'). 다음 Colab 카드는 H85 결과(Gemma 정직 5 fold) 뒤 PASS면 그 계열 test 추론 조각 등, S1 카드로.
- 삭제함: 없음(산출물 없음).
