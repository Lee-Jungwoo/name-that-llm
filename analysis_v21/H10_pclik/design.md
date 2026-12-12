# v21-H10 design: 열린 베이스 LM 우도 특징 P0 (PC 3060, S1 12-12 22:5x, 결과 전)

- 근거: 사용자 "가설을 팍팍 · GPU 놀리지 말 것", 오케스트레이터 "PC 칸 30분 안". H9 (f) "A에 없는 새 우도 단계"의 가장 싼 첫 탐침입니다. A에는 GLM 우도(V1)와 분류 판독기는 있지만, 열린 베이스 LM의 글 단위 우도 통계(평균 · 분산 · 엔트로피 · 순위)는 없습니다.
- 바꾸는 요소 하나: A 근사 OOF(v20-H7 L24 세 칸 B0 정직 OOF log-softmax 평균) 위에 **Qwen3-8B-Base(NF4) 우도 특징 12개**를 더함.
- 외부 가중치: `Qwen/Qwen3-8B-Base`(HF 공식, Apache 2.0, 받는 시점 main). 유료 API 0, train 글은 PC 안에서만.
- 실행: PC `analysis_v21/H10_pclik/run_pc.sh`(df < 70 % 확인 → 받기 약 16GB → `lik.py` train 2,699행, max_tok 512, bs 8, 상한 90분). 22:49:50 시작.
- 판정(`judge_h10.py`, 이 커밋에 고정): B0 5 fold. 두 판 모두 같은 head(StandardScaler + 다항 LR, C 격자 {0.01, 0.03, 0.1, 0.3, 1}을 맞춤 행 안 prompt 묶음 GroupKFold logloss로 고름): 대조 = A log-prob 18열, 후보 = A 18열 + 우도 12열. fold 밖 예측으로 BA(ntl_eval `wba`) paired Δ.
  - **P0 PASS**: Δ ≥ 2 × √(f / 2699)(f = 두 판 argmax가 다른 행 비율) **그리고** 고침 > 망침 × 1.3.
  - **닫음**: Δ ≤ 0. 그 사이는 묶음(다른 모델 우도와 함께만 다시 봄).
  - PASS면 다음: 같은 꼴을 다른 열린 가중치(GPT 무리 → gpt-oss-20b, Llama 등)로 넓히고, test 셈 시간 장부(R43) · 노트북 칸 설계.
- 참고 지표(판정 밖): 우도 12열 단독 18-way BA, 무리별(Qwen · GPT · Claude · Gemini · GLM) Δ.
- 삭제: 판정 뒤 특징 npz만 남기고, 베이스(16GB)는 다음 카드에 안 쓰면 지움(디스크 80 % 규칙).
- 자기 대조(결과 전, 22:5x): 무작위 특징 12열 → Δ −0.0119(2SD 0.0156, f 0.165, 고침 138 / 망침 170) → '닫음'. head 다시 맞춤이 무작위 열로 BA를 깎으므로, 이 판정은 보수적입니다(진짜 특징이 과적합 손실을 넘어야 PASS).
