# v21-H6 design: 우리 판독기 · class LM 넓히기 — 아이디어 T1 (결과 전 커밋)

- 날짜: 2026-12-12 23:0x KST. T1 v21-H6 (task task_5a0451b7bb16, dispatch ctx_b120a567ccbe). 상위 S1. 근거 R72(사용자 12-12 23:0x "가설을 팍팍").
- 기준(R18): v21 = Av734p20(`ntl-v20-h19-av734p20` v1, LB 0.734). A 안 GPT 형제 단계 = sanpier `ntl-classlm-gpt4` v1(어댑터 sha256 `5920b178…`, head C 0.03, 600 공식 GPT 행 head 단독 4-way BA 0.672, 스택 + head 4-way +0.035 / 18-way +0.0067 — sanpier 노트북 셀 0 글).
- 승인: CPU ≤ 2h(`nice -n 10`, ≤ 2코어), GPU 0, 제출 0, 받기 ≤ 2GB.

## 1. 읽은 것 · 닫힌 길 (R73 grep 요약)

| 길 | 닫힘 기록 | 커밋 |
|---|---|---|
| warm-start + 추가 행(판독기) | native −0.0426(추가 행 단계에서 0.6259 → 0.5667), #4 −0.0111(0.6241 → 0.5444), tpul24 −0.0745, R65 줄 닫기 | 22e772e · 9b3df0b · v20-H11 |
| 우리 학습 class LM (Gemini 넷) | H20 FAIL −0.0037, head 4-way 0.555 < A 0.69, dev BA4 0.50 포화 | 035d802 |
| sanpier 자신의 Claude 다섯 · Gemini 3.7/3.8 class LM | "did not help: the stack already separates the siblings better" (노트북 셀 0) | 공개 글 |
| Gemini 3.7/3.8 다시 하기 | reflection 3.7 금지 | — |

## 2. 새로 센 숫자 (CPU, 22:5x, 결과 전 사실)

같은 (출처, prompt_group) 안 완전 패널(무리의 모든 클래스가 같은 프롬프트에 답함). pool = Open Pool 판 20에서 `flag_kb_proxy_after_ruling`, `max_cos_train ≥ 0.3`, `max_sim_train_prompt ≥ 0.3` 뺌(sanpier 규칙). adisak = `out/v20/H18/ds/rows_h18_adisak.parquet`(reroute 표시 뺀 109,060행).

| 무리 | pool 판 20 완전 패널 | adisak 완전 패널 | 합 | sanpier가 쓴 것 |
|---|---|---|---|---|
| GPT 넷 (5.5 · 5.6 luna/sol/terra) | 8,123 | **7,831** | 15,954 | 8,690 (39 데이터셋) |
| Claude 다섯 | 4,660 | **4,389** | 9,049 | 공개 안 됨 |
| Gemini 넷 | 291 | 129 | 420 | — |
| GLM 둘 | 8,892 | 3,908 | 12,800 | — |

- sanpier 8,690 ≈ pool 8,123 + 약 570 → sanpier는 adisak(12-03 판)을 안 썼다고 봅니다(추정). 그러면 **adisak은 GPT 넷 학습 데이터를 약 1.84배로 늘리는 새 재료**입니다. 이것이 v20 다섯 FAIL과 다른 첫째 점입니다.

## 3. CPU P0: 패널 데이터 전이 대리 (이 T1이 잼, 결과 전 문턱)

- **가설 한 줄**: adisak 완전 패널을 더하면, 외부 글만으로 학습한 무리 안 판별기가 공식 train 무리 행을 더 잘 가른다(= 새 데이터가 공식 글로 전이되는 신호를 담고 있다).
- **바꾸는 요소 하나**: 학습 집합 `P`(pool 판 20 패널) → `P+A`(+ adisak 패널). 모델 · 특징 · 평가는 같음.
- 모델(대리, LM 아님): 글 앞 2,000자, TF-IDF 단어 1–2gram(min_df 3, max 200k, sublinear) ⊕ 문자 3–5gram(char_wb, min_df 5, max 200k) → LinearSVC(C 0.5, class_weight balanced). 외부 글로만 맞춤 → 공식 train 행은 한 번도 안 봄(정직).
- 학습 행: 무리마다 완전 패널 ≥ 2 클래스 묶음의 행(패널 안 클래스 균형은 class_weight로). 크기 효과와 출처 효과를 가르려고 `A만`(adisak 패널만)도 잰다.
- 평가: 공식 train 2,699행 중 그 무리 정답 행(GPT 600 · Claude 749 · Gemini 600), 무리 안 argmax, **무리 안 BA**. Δ = BA(P+A) − BA(P), prompt_id 묶음 paired bootstrap 2,000회 95% 구간, 고침 · 망침.
- 참고: A 근사 OOF(v20-H7 L24 셋, 3/2/1 무게) 무리 안 강제 BA, sanpier head 0.672(GPT).
- **교정 관문(결과 전)**: 대리 BA(P)가 GPT > Gemini이어야 함(sanpier GPT head 0.672 성공 · H20 Gemini head 0.555 실패와 같은 순서). 어기면 대리는 순위 정보가 없다고 적고 카드 확률을 대리로 고치지 않음.
- **문턱(결과 전, 무리마다)**:
  - **PASS(새 데이터 신호 있음)**: Δ ≥ +0.020 그리고 95% 구간 아래 끝 > 0 → 그 무리 class LM 카드 p를 올림(GPT: 0.25 → 0.35), GPU P0 1순위 추천.
  - **약함**: 0 < Δ < 0.020 또는 구간이 0 포함 → p 그대로(GPT 0.25).
  - **FAIL**: Δ ≤ 0 → 그 무리 카드 p를 반으로(GPT 0.25 → 0.12), Claude는 카드 안 냄.
- 시간: 무리 3 × 학습 집합 3 = 9번 맞춤, 2코어, 약 20 ~ 40분(추정). 로그 `logs/proxy.log`, 결과 `proxy.json`.

## 4. 카드 틀 (result.md)

각 카드: 가설 한 줄 · 바꾸는 요소 하나 · 기대 LB(조건부) · 확률 · E × p(추정) · 자원 · 첫 단계(P0, 문턱 숫자) · 실패 기준 · R73 줄 · 외부 자료(slug · 올린 이 · 라이선스 · 판). 카드는 E × p 순.

## 5. 외부 자료

| 무엇 | slug | 올린 이 | 라이선스 | 판 |
|---|---|---|---|---|
| pool | `crtproduction/name-that-llm-open-pool` (우리 사본 판 20, sha256 135ab360…) | crtproduction | CC BY-SA 4.0 | 판 20 |
| adisak | `adisak/name-that-llm-generated-passages-18-models` | adisak | CC BY 4.0 | 12-03 판, sha256 38013e04… |
| sanpier GPT class LM (읽기 · 기준) | `sanpier/ntl-classlm-gpt4` | sanpier | Apache 2.0 | 판 1 (12-11), 어댑터 sha256 5920b178… |
