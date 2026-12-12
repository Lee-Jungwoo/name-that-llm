# v21-H28 design: 가족 대리 LM 우도 비 — 같은 회사 열린 가중치 우도를 무리 안 짝 판단에만 (결과 전 커밋)

T1 아이디어 카드(S1 12-13 05:1x, task_8f3f9fc3abfb / ctx_b37e50eb2a3d). 기준 v21 = Av734p20(LB 0.734).
대리 = B0 A 근사 OOF(`analysis_v20/H20_sibclm/judge_h20.py` `load_base`, L24 세 칸 평균, BA 0.6402, 2,699행) 위 **무리 안 결정**(H17 `measure_h17.py` `decide_all` 꼴 그대로: A argmax가 집합 S 안인 행만 `argmax_{c∈S} logA[c] + W·log p_head[c]`, W 0.5, 집합 · fold마다 바뀐 비율 > 0.25면 그 칸 건너뜀, head = StandardScaler + 다항 LR · C 격자 prompt 묶음 5-fold logloss(judge_h20 `fit_head`), 5 fold 교차 맞춤).

## 1. 가설 한 줄
같은 회사 열린 가중치의 글 우도(24 통계)는 18-way로 섞으면 득이 없지만(v21-H9 F1 전부 FAIL), **그 회사 무리 안(또는 단일 라벨 무리는 가장 헷갈리는 짝 안)** 순위만 고치는 데 쓰면 오답을 줄인다. 그리고 그 몫은 **다른 회사 모델(Llama-3.1-8B) 우도로 같은 결정을 한 대조보다 크다**(같은 회사 효과).

## 2. 바꾸는 요소 하나 (카드마다 집합 S와 특징표 하나)
외부 자료: `yuna5577/ntl-reference-lm-likelihood-features`(CC0-1.0, 11-27 판, v21-H9가 받은 사본 3.4MB, 24특징 = estopadilla features.py 정의, 384토큰, 채팅 틀 없음). 받기 0(이미 서버 scratchpad).

| 카드 | 집합 S | 같은 회사 특징 | 대조(다른 회사) |
|---|---|---|---|
| C1 `gem` | Gemini 4(3.1-pro · 3.6 · 3.7 · 3.8 flash) | Gemma-4-12B | Llama-3.1-8B |
| C2 `qwn` | {qwen3.8-max} + 짝 2(아래 규칙) | Qwen3-8B-Base (참고: Qwen3-4B · Qwen3.5-2B) | Llama-3.1-8B |
| C3 `kim` | {kimi-k3} + 짝 2(아래 규칙) | Kimi-K3 Q1 GGUF(2,394행만, 없는 행은 안 바꿈) | Llama-3.1-8B(같은 2,394행) |
| C4 `gpt` | GPT 5 | gpt-oss-20b — **표 없음** → CPU로는 못 잼. 참고로 다른 회사 표(Llama · Qwen3-8B · Gemma)로 GPT 무리 안 결정을 재어 "우도 통계가 GPT 형제를 가르는 바닥"을 봄 | — |
| C5 `all` | C1 → C2 → C3 차례로(뒤가 겹친 행을 덮음) | 위 셋 | Llama 셋 |
| (GLM) | GLM 2 | A의 V1(GLM-5.3 · Flash iq3xxs 우도)이 이미 이 일 → 카드 안 냄(v21-H2 닫힘) | — |
| (Claude) | — | 열린 가중치 없음 → 카드 없음 | — |

짝 규칙(결과 전, 단일 라벨 무리): A 근사 OOF 혼동 C(정답 × 예측)에서 j ≠ c 중 C[c,j] + C[j,c]가 큰 둘. (혼동은 head 결과와 무관한 A만의 값; 2,699행 전체를 씀 — 고르기 누수는 집합 고르기뿐, 표시함.)

## 3. 판정 (결과 전 숫자, H17과 같은 틀)
- 짝 차이 = judge_h20 `paired`(prompt 묶음 bootstrap 2,000), 2 SD = 2√(f/2699).
- **PASS(→ GPU/Kaggle 길 카드)**: Δ ≥ 2 SD ∧ 95 % 아래 끝 > 0 ∧ 고침 > 1.3 × 망침 ∧ Δ − Δ(무리 안 특징 행 뒤섞음) ≥ 2 SD ∧ **Δ > Δ(Llama 대조, 같은 S)**.
- **묶음**: 0 < Δ < 2 SD. **FAIL**: Δ ≤ 0, 또는 Δ ≤ Δ(Llama 대조)(같은 회사 효과 없음 → 가설 기각).
- 자기 대조: W = 0 → Δ ≡ 0(아니면 중단). 참고(판정 아님): W 0.25 · 1.0, head 단독 무리 안 BA vs A 무리 안 BA, R75 바뀐 행 수, H19 K1(M6 `pred_adk_rt.npy`) 고침과 겹침 수.
- C4는 CPU 판정 없음: 다른 회사 세 표의 GPT 무리 안 Δ가 모두 ≤ 0이면 gpt-oss 카드의 p를 0.05 이하로 둠(사전 규칙).

## 4. R43 장부(PASS 카드만 A에 넣을 때)
test 약 4,000행 중 S로 가는 행만 잼(Gemini 약 4/18 → 약 900행, Qwen · Kimi 짝 약 3/18 → 약 670행). 2×T4 공개 실측(yuna timing): Gemma-4-12B 3.71행/s → 약 4분 + 올리기, Qwen3-8B 6.21행/s → 약 2분, Kimi-K3 Q1 글당 약 7s → 약 78분(V1 덮개 24.6 % → 20 % 아래 → R43으로 안 냄). V1 덮개 환산: 0.1h ≈ 덮개 −1 %p ≈ LB −0.001(v21-H4 곡선 · H9 추정).

## 5. 닫힌 길(R73)과 다른 점
- v21-H9 F1(result 2db3f8c): 같은 yuna 표를 **18-way 머리**에 더함(모두 FAIL) → 여기는 무리 안 · 짝 안 순위만.
- v21-H10(Qwen3-8B 우도 12통계 18-way FAIL), v15-H10(GLM-4-9B 가문 LM, 18라벨 nested +0.0026; GLM 쌍 AUC 0.511 → 0.611) → 여기는 GLM 외 회사, A 근사 위 무리 안.
- v19-H4 Kimi-K3 원천 우도(18-way 순위 10/18) · v21-H13 gpt-5.5 ↔ kimi 태그 LM(GPU, 18-way Δ 0) → C3은 우도 통계 + 짝 안 결정(CPU).
- v21-H17 M1 ~ M6: 문체 · 토크나이저 · adisak n-gram head(같은 결정 틀) → 여기는 새 입력(LM 우도).

## 6. 자원
CPU만, 서버 `nice -n 10`, OMP/MKL 2, 추정 15분. GPU 0, 제출 0, 받기 0. 산출 `out/v21/H28/`, 로그 `analysis_v21/H28_famlik/logs/`.

## 7. 덧붙임(05:2x, C1 ~ C5 결과 본 뒤 · 아래 결과 전) — 우도 "비" 판 R1 ~ R3, 모든 표 R4
- C1 ~ C3 모두 FAIL, 같은 회사 head 단독 무리 안 BA가 Llama 대조보다 낮음. 가설 이름의 "비"(같은 회사 − 다른 회사)를 직접 재는 판을 더합니다(사후 덧붙임 표시, 문턱 3장 그대로).
- R1 `gem_r`: Gemini 4, X = [Gemma 24, Gemma − Llama 24]. R2 `qwn_r`: qwen 짝, X = [Qwen3-8B, Qwen3-8B − Llama]. R3 `kim_r`: kimi 짝(2,394행), X = [Kimi-K3, Kimi-K3 − Llama]. R4 `allref`: 집합 넷(gem · qwn · kim · gpt)마다 X = 다섯 표 + Kimi 없음(120열).
- 판정 = 3장 PASS 조건(대조 = 같은 S의 Llama 단독 Δ) + **사후 판이라 PASS여도 B1 분할(prompt 순서 시드 1) 재측정에서 Δ ≥ 2 SD일 때만 GPU 길**.
