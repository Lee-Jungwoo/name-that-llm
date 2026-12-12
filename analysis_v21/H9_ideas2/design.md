# v21-H9 design: 아이디어 (e) 노트북 안 transductive + (f) A에 없는 새 우도 단계 — 결과 전 커밋

- T1(v21-H7 세션 이어서), dispatch ctx_975660103c5f, 12-12 23:0x. 기준 v21 = Av734p20(LB 0.734). CPU ≤ 2코어(`nice -n 10`, 1코어), GPU 0, 제출 0.
- 외부 자료: `yuna5577/ntl-reference-lm-likelihood-features`(CC0-1.0, 11-27 03:15 판, 3.4MB zip, scratchpad에만 — 저장소에 안 넣음): train 2,699행 기준 LM 우도 24특징 × {Qwen3.5-2B-Base, Qwen3-4B-Base, Qwen3-8B-Base, Llama-3.1-8B, Gemma-4-12B} + Kimi-K3. 외부 가중치: 없음(특징표만).

## 0. 대회 test 구조 (data/ · 사본 노트북으로 확인)

- `test.csv` 열 = `id, text`뿐(보이는 3행). **prompt_id 없음.** train은 프롬프트 150개 × 18모델 한 번씩(149개 18행, 1개 17행, 프롬프트 안 라벨 중복 0).
- A는 test 묶음을 스스로 만듭니다: infer.py `capped_agglo`(TF-IDF, 크기 ≤ 18, thr 0.15) + `qwen_groups`(Qwen 임베딩, sim 0.70). 묶음은 twin 중심화(adapt_w 1.0)와 gauss 머리(n_exact 5 · inj · repel)에 들어갑니다. 최종 결정에 "묶음 안 라벨 중복 없음"을 거는 단계는 없습니다(GPT 넷 짝 규칙만).
- 우리 v11-H1 탐색 제출(LB 0.607 = 차이 없음)로 test 프롬프트당 지문 수는 작다고 봤습니다(추정).

## 1. 대리 (공통)

- B0 A 근사 OOF(L24 세 칸 같은 무게 `judge_h20.load_base`, BA 0.6402). 프롬프트 묶음 5 fold. 기준 결정 = argmax(그대로).
- paired Δ BA, 고침/망침, f, SD = √(f/2699), 프롬프트 bootstrap 2,000회 95 % 구간. 매개변수는 nested(나머지 네 fold로 고름).
- **P0 PASS = Δ ≥ +2 SD ∧ 구간 아래 끝 > 0.** 그리고 카드별 조건(아래). FAIL이면 닫음 제안.

## 2. 카드와 문턱 (결과 전 고정)

| 카드 | 가설 한 줄 | 바꾸는 요소 하나 | 대리 P0 | 문턱 |
|---|---|---|---|---|
| E1 가짜 라벨 residual | A의 셀 34 `pngy_residual`(무리 안 문체 LR)을 train + 확신 높은 test 행으로 다시 맞추면 오른다 | Residual.fit 입력에 가짜 행 더함 | fold k = test: 대조 = fold ≠ k로 맞춘 Residual, 후보 = 같은 것 + fold k에서 A 근사 최대 확률 ≥ 0.7 행(예측 라벨, 라벨마다 상한 fold 행 수 × 0.5/18). 둘 다 `refine` 뒤 argmax, fold k에서 잼 | 후보 − 대조 Δ ≥ +2 SD ∧ 구간 > 0 |
| E2 프롬프트 묶음 안 할당 | 같은 프롬프트 글끼리 라벨 중복 없게 고르면 오른다(작은 m에서도) | 최종 결정을 묶음 안 Hungarian으로 | **참 프롬프트 묶음(상한)**을 크기 m ∈ {2, 3, 6, 18}로 무작위로 쪼개 그 안 Hungarian(log p), 5번 평균 | **m = 3 상한 Δ ≥ +0.005**일 때만 카드 다시 엶(v11-H1 LB가 m 작다고 봄). 아니면 닫힌 그대로 |
| E3 길이 · 형식 단서 18-way | A residual 특징(길이 · 부호 · 기능어 52개)을 무리 밖까지 18-way 머리로 쓰면 오른다 | 최종 log p + w · log p_head(문체 52 + A log p 18) | nested LR(C 0.03 · 0.1 · 0.3 4 fold 안 logloss), w ∈ {0.1, 0.25, 0.5} nested | Δ ≥ +2 SD ∧ 구간 > 0 |
| F1 기준 LM 우도 단계 | A에 없는 열린 LM 우도(Gemma-4-12B ↔ gemini, Qwen3 ↔ qwen3.8-max, Llama 대조)를 더하면 오른다 | 최종 log p + w · log p_head(LM 24특징 + A log p) | 모델마다 E3과 같은 nested 머리. **대조 = 같은 머리에 A log p만(LM 특징 없음)** | (LM 판 − 대조) Δ ≥ +2 SD ∧ 구간 > 0 **그리고** 그 Δ ≥ R43 시간 값(아래) |
| F2 gpt-oss-20b ↔ GPT 무리 | GPT 형제(Luna · Sol · Terra · 5.5 · 6-astra)를 OpenAI 열린 판 우도로 가른다 | 새 우도 단계 | 특징표 없음 → 대리 못 잼. 카드만(첫 단계 = Kaggle GPU 특징 뽑기) | F1과 같은 문턱, 특징 뽑은 뒤 |

- F1의 R43 시간 값: test 4,000행 × (2×T4 fp16 공개 실측 rows/s) → Gemma-4-12B 3.71행/s = 0.30h, Qwen3-8B 6.21 = 0.18h, Llama-8B 6.57 = 0.17h(+ 올리기 약 0.05h, 추정). A는 V1이 9h 마감 안 남는 시간으로 덮개를 정하므로 이 시간만큼 V1 덮개를 깎습니다(v21-H4: 창 2.10h ↔ 덮개 0.247, 0.20 → −0.003, 0.15 → −0.009). 0.3h ≈ 덮개 −0.035 → **약 −0.003**(추정)을 넘어야 순이득.
- 닫힌 길(R73)과 다른 점은 result.md에 grep 줄로 적습니다(v11-H8 가짜 라벨 n-gram, v11-H1 할당, v12-H3 문체 GBDT, v14-H40, v15-H10 가문 LM, v19-H4 Kimi).

## 3. 시간

- CPU 1코어, 각 카드 수 분(2,699행). 받기 3.4MB.

## 4. 덧붙임 (12-12 23:2x, E2 상한 결과 뒤 · 현실 판 결과 전)

- E2 상한(참 묶음) m = 3 평균 Δ +0.0107 ≥ +0.005 → 2장 규칙대로 카드 다시 엶. 문턱은 그대로 두고, **현실 판 P0를 새로 정합니다**(결과 전):
- 현실 판: 프롬프트마다 m개(m ∈ {2, 3, 6})를 뽑아 150 × m행 가짜 test를 만들고, A infer.py와 같은 `capped_agglo`(TF-IDF sublinear · stop_words english · min_df 2 · max_df 0.05, thr 0.15, cap 18)로 묶음을 되찾은 뒤 묶음 안 Hungarian(log p). 대조 = 같은 행 argmax. 5번 반복, 반복마다 paired Δ · SD · 구간.
- **PASS = m = 3에서 5번 합친 Δ ≥ +2 SD ∧ 구간 아래 끝 > 0 ∧ 5번 중 Δ < 0인 번이 1 이하.** 묶음 되찾기 순도(묶음 안 같은 프롬프트 쌍 비율)도 적음.
- PASS여도 대리 A 근사(L24 세 칸)는 A의 gauss 단사 머리(n_exact 5)가 빠진 판이라 A 최종에서 이득은 더 작음(추정).

## 5. 덧붙임 (12-12 22:5x, 현실 판 결과 뒤 · test 크기 판 결과 전)

- 현실 판 m = 3: Δ +0.0050 [−0.0008, +0.0109], 2 SD 0.006 → FAIL(근소), m = 6 PASS +0.030. 대리 묶음 되찾기는 450행 안이라 test(약 4,000행)보다 쉬움. **test 크기 판(E2-4k)**을 결과 전에 정합니다:
- 가짜 test = train 150 프롬프트 × m행(라벨 있음, 점수 대상) + Open Pool 판(`data/open-pool`, `flag_train_prompt_regen` · `flag_near_train_prompt` 아님) 프롬프트 묶음에서 m행씩 뽑은 방해 글(합 4,000행). 방해 글의 log p는 같은 라벨 train 행의 A 근사 OOF 하나를 무작위로 빌림(점수엔 안 셈, Hungarian 경쟁만). capped_agglo(thr 0.15) → 묶음 안 Hungarian. m ∈ {2, 3}, 3번.
- **PASS = m = 3 합친 Δ ≥ +2 SD ∧ 구간 아래 끝 > 0 ∧ 라벨 행 쌍 정밀도 ≥ 0.90.** FAIL이면 E2는 "묶음 후보(잡음 안)"로 적고 LB 탐침을 권하지 않음.
