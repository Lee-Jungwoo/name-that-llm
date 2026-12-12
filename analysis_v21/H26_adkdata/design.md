# v21-H26 design: 무리 안 n-gram head(H17 M3/K1)의 학습 자료 늘리기 — CPU 대리 (결과 전 커밋)

T1 아이디어 카드(S1 12-13 05:1x, task_8c2a9cd699a0 / ctx_2f5235ffebda). 기준 v21 = Av734p20(LB 0.734).
대리 = H17과 같은 틀: B0 A 근사 OOF(`judge_h20.load_base`, L24 세 칸 평균, BA 0.6402, 2,699행) 위 **무리 안 결정**
`argmax_{c∈F} logA[c] + W·log p_head[c]`(A argmax가 무리 F인 행만, 무리 · fold마다 바뀐 비율 > 0.25면 건너뜀).
head = H17 M3와 **같은 모형**(TF-IDF char_wb 3–5 + word 1–2, 각 20만, SGD log-loss alpha 2e-6, balanced, 15 epoch), train 0행으로 맞춤(fold 교차 없음).

## 1. 가설 한 줄
adisak(109k)만으로 맞춘 무리 안 n-gram head(M3 Δ +0.0052 묶음, Gemini 130행 결함)는 자료가 부족하다 — 다른 공개 생성 자료를 더하면(특히 train과 닮은 출처만) 무리 안 고침이 늘고 Gemini 3.7/3.8이 열린다.

## 2. 바꾸는 요소 하나 = head 학습 자료 (모형 · 결정 · W 같음)
| 판 | 학습 행 |
|---|---|
| D0 `adk` | adisak만(H17 M3 재현 = 코드 일치 탐침, Δ +0.0052 ± 0.0005여야 함) |
| D1 `strict` | `out/v20/H17/strict_new_rows.parquet` 전부(adisak 110,836 + alisheryusufov 13,091 · markbarney 12,912 · nischaydnk 4,064 · rushkiller · ghazarosbarseghyan91 · leotang09 · shakshamkarkiii · c0nn1e; train · test 키 겹침 0, 판 22 키 겹침 0) |
| D2 `pool` | D1 + Open Pool 판 22(`out/v20/T/pool22`, crtproduction, 348,023행) 정리판에서 **ystsuji codex · claude_code 뺀 판**(R52 기본) |
| D3 `pool_ys` | D2 + ystsuji 행(R52 대조: 그 출처를 넣은 판) |
| D4 `auc` | D3 합집합에서 **출처별 train 닮음 AUC**로 거른 판(아래) |

- 판 22 정리(H13 pool22_count 규칙 간이판): ① flag_kb_proxy_after_ruling · flag_train_prompt_regen · served-model 불일치 뺌 ② claude-fable-5 × abdullah1afify/ntl-generations 뺌 ③ **저장된** max_cos_train ≥ 0.3 뺌(H13은 다시 셈; 차이 기록) ④ train · test 글 키(pool_overlap.key) 겹침 · 빈 글 · 18클래스 밖 · 키 중복 · D1과 키 겹침 뺌.
- 클래스마다 행 상한 **12,000**(시간 상한; adisak 행 먼저, 나머지는 시드 0 무작위) — 모든 판 같은 규칙.
- D4 AUC: 출처(source_dataset / origin, 400행 이상)마다 최대 2,000행 vs train 2,699행, TF-IDF(word 1–2, 5만) + LR, 5-fold AUC. **AUC가 출처 AUC들의 행 가중 중앙값 이하인 출처만** 남김(adisak 포함 여부도 같은 규칙). test 글은 쓰지 않음.

## 3. 판정 (결과 전 숫자)
주 입력 = 각 판 **W 0.5**(H17 M3와 같은 결정). 짝 bootstrap = judge_h20 `paired`(prompt 묶음 2,000).
- 절대 틀(H17 3장 그대로): **PASS** = Δ ≥ 2 SD ∧ 구간 아래 > 0 ∧ 고침 > 1.3 × 망침 ∧ Δ − Δ(라벨 뒤섞은 head) ≥ 2 SD. 묶음 0 < Δ < 2 SD. FAIL Δ ≤ 0.
- **자료 이득 틀(이 가설의 판정)**: D_x 예측 vs D0 예측의 짝 차이 Δ_D0(같은 paired). **자료 이득 = Δ_D0 ≥ 2 SD(그 짝) ∧ 구간 아래 > 0**. 0 < Δ_D0 < 2 SD = 묶음. Δ_D0 ≤ 0 = 자료 이득 없음.
- 거르기 판정: D4 vs D3 짝 Δ(같은 틀) — 걸러서 나아짐 / 묶음 / 나빠짐.
- Gemini 열림: Gemini 무리에서 건너뜀 칸 ≤ 1/5 ∧ Gemini 고침 > 망침이면 "열림"(K5 다시 열 후보), 아니면 K5 닫음 그대로.
- 자기 대조: W = 0 → Δ ≡ 0(코드 점검, 아니면 중단); D0 재현이 +0.0052 ± 0.0005 밖이면 중단(코드 불일치).
- 참고(판정 아님): W 0.25 · 1.0, 무리별 고침 · 망침, head 단독 무리 안 BA.
- **LB 길 판(K1 꼴) 미리 정함**: 자료 이득을 낸 판 중 Δ_D0 가장 큰 판 하나(없으면 안 잼)를 K1 결정(adk_X head + rt head, **W 0.25**, Gemini는 열림이면 adk 켬)으로 재고, K1 W 0.25(+0.0133, 작은 묶음 +0.0115)과 짝 비교. K1 대비 Δ ≥ 2 SD ∧ 아래 > 0이면 "K1 head 바꿔 끼우기 카드", 아니면 K1 그대로.

## 4. R73 · R75 · R76
- R73: v21-H17 M3(`867212e` design, Δ +0.0052, Gemini 130행) — 여기는 같은 head에 자료만 바꿈. v21-H6(adisak head 단독 BA) · v20-H17 survey(자료 목록, 행 셈만) · v20-T K2(판 22 ystsuji 행을 27B 판독기 학습에 넣음, P0 묶음 +0.0072): 판독기 학습 자료가 아니라 CPU n-gram head 자료라 다름. v20-H20 Gemini class LM FAIL: GPU LM, 여기는 n-gram.
- R75(실행 중 무게 · 바뀐 행 수 먼저): 결정은 A 무리 열 순위만 바꿈, W 0.5, 무리 · fold 바뀐 비율 상한 0.25. 바뀐 행 수(고침 + 망침)를 판마다 먼저 적음. Av734p20 안 무게는 바꾸지 않음(LB 길은 K1 셀 하나).
- R76(외부 형식 먼저): 자료마다 slug · 올린 이 · 라이선스 · 판을 result에 표로. 형식: strict는 대회 꼴(30–300단어) 정리판, 판 22는 대회 꼴 풀(n_words 열 그대로).

## 5. 자원
CPU만, 서버 `nice -n 10`, OMP/MKL 1 ~ 2, 합 ≤ 1.5h(추정 판마다 10 ~ 15분). GPU 0, 제출 0, 받기 0(자료는 서버에 있음, df 84 %). 산출 `out/v21/H26/`, 로그 `analysis_v21/H26_adkdata/logs/`. 판 22 원문 행은 out에 다시 쓰지 않음(키 · 행 번호만).

## 6. 덧붙임(05:2x, 코드 쓰며, 결과 전)
- D4: 400행 아래 출처는 AUC를 재지 않고 **뺌**(잴 수 없음). 클래스 상한은 거른 뒤 적용.
- D1 ~ D4의 adisak 행 = `rows_h18_adisak.parquet`(109,060, M3와 같은 행)이고 strict 판에서는 adisak 출처를 뺀 나머지만 더함(adisak 클래스 최대 9,217 < 상한이라 adisak은 다 남음).
- 실행: `measure_h26.py`(design 274166c 뒤), 두 프로세스(D0 · D1 · D2 / D3 · D4), 각 스레드 1, nice 10.

## 7. 덧붙임(05:3x, S1 R3 메시지 두 통 뒤, D5 ~ D7 결과 전 — D0 ~ D4 결과도 아직 안 봄)
| 판 | 학습 행 | 바꾸는 무리 |
|---|---|---|
| D5 `kaanef` | D0 + `kaanefekeles/ntl-claude-api-generations`(Kaggle, 2026-12-06 판, CC0-1.0(R3 보고), parquet sha256 2bb0da40…2429) **new_prompt 행만**(train_prompt_replay 3,857행 뺌), train · test · adisak 키 겹침 뺌 | Claude만(나머지 무리 = D0 head 그대로) |
| D6 `ocorp` | D0 + `olegzholobov/name-that-llm-response-corpus`(로컬 `data/response-corpus`, 10-15 판, 라이선스 other · 출처별 혼합) `external_short_wide` 40–250단어 후보 24,025칸, 키 겹침 뺌 | 넷 다 |
| D7 `roww` (R3-1) | D3 행 그대로, SGD sample_weight = 행 단위 train 닮음 odds p/(1−p)(TF-IDF word 1–2 + LR, train 2,699 vs D3 무작위 20,000), [0.2, 5]로 자르고 평균 1 | 넷 다 |
- 판정: D5 · D6 · D7 각각 3장 "자료 이득 틀"(vs D0 짝), D7은 덧붙여 vs D3 짝. 문턱 그대로.
- 순서(2코어 안): 프로세스 하나가 끝나면 D5 → D6 → D7. 06:15까지 못 잰 판은 카드에 "P0 안 잼"으로 적음.
- 카드만(이번에 안 잼): R3-05 speechmap 문단 분할(GitHub, 받기 필요), R3-3 HF `hgaddipati/slop-index`(CC BY 4.0, Gemini 넷 각 1,120), R3-2 `kirderf` KB proxy 12,236행(CC0, 주최 판정 flag_kb_proxy_after_ruling 위험 → 먼저 확인).
