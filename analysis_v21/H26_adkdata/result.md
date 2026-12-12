# v21-H26 result: 무리 안 n-gram head 자료 늘리기 — 카드 6장, 첫 카드 = C1(H19 rcc 셀의 adisak head → D2 head)

판정 제안: **자료 이득 틀(vs D0)은 잰 다섯 판 모두 묶음**(D2 +0.0067 / 2 SD 0.0095, D3 +0.0063 / 0.0097, D4 +0.0030, D1 +0.0018, D5 +0.0022 / 0.0030). 다만 **판 22 정리판을 넣은 D2(ystsuji 뺌) · D3(넣음)은 절대 틀 PASS**(D2 Δ +0.0119 [+0.0022, +0.0215], 2 SD 0.0099, 고침 105 / 망침 73, 뒤섞음 −0.0081; D3 +0.0115 [+0.0022, +0.0207]). D0(M3, +0.0052)은 묶음이었으므로 head가 묶음에서 PASS로 올라섬. **ystsuji는 필요 없음**(D2 ≥ D3, R52 → D2를 씀). 출처 AUC 거르기(D4)는 D3보다 −0.0033. 판 22를 넣으면 Gemini 건너뜀이 4/5 → 0/5로 풀렸지만 Gemini 고침 34 / 망침 35라 **"Gemini 열림" 아님**(K5 닫음 그대로). 미리 적은 K1 꼴 재기는 "자료 이득 PASS 판"이 없어 **안 돌림**(design 3장).
- design `274166c`(결과 전) → 덧붙임 `0408e02`(6장 · 코드) · `696b759`(7장 D5 ~ D7, S1 R3 메시지 뒤, 결과 전). 로그 `logs/m_a_D0.log`(D0) · `m_b.log`(D3 · D4) · `m_c.log`(D5) · `m_a2.log`(D1 · D2) · `posthoc_gemoff.log`, 숫자 `out/v21/H26/res_*.json`.
- 대리: B0 A 근사 OOF(BA 0.6402, 2,699행), 결정 = H17 M3 그대로(W 0.5, MAXCH 0.25). **D0 재현 = M3 숫자와 같음**(Δ +0.0052 [−0.0033, +0.0137], 81 / 67, 뒤섞음 −0.0059, W 0.25 +0.0056 · 1.0 −0.0011) → 코드 일치 탐침 PASS. 자기 대조 W = 0 → Δ 0 OK.

## 1. 잰 것 (로그 원문 숫자, W 0.5)

| 판 | 학습 행(상한 12k/클래스) | vs A Δ [95%] | 2 SD | 고침 / 망침 | 뒤섞음 Δ | W 0.25 · 1.0 | 절대 판정 | **vs D0 Δ [95%] (2 SD), 고침/망침** | 자료 판정 |
|---|---|---|---|---|---|---|---|---|---|
| D0 adisak | 109,060 | +0.0052 [−0.0033, +0.0137] | 0.0090 | 81 / 67 | −0.0059 | +0.0056 · −0.0011 | 묶음 | — | — |
| D5 kaanef(Claude만) | adisak + kaanefekeles new_prompt 20,296 | +0.0074 [−0.0011, +0.0156] | 0.0090 | 83 / 63 | +0.0044 ※ | +0.0074 · +0.0045 | 묶음 | **+0.0022 [−0.0007, +0.0052] (0.0030), 11 / 5** | 묶음 |
| D3 pool_ys | 215,899(출처 75) | **+0.0115 [+0.0022, +0.0207]** | 0.0098 | **103 / 72** | −0.0096 | +0.0078 · +0.0104 | **PASS** | +0.0063 [−0.0030, +0.0156] (0.0097), 95 / 78 | 묶음 |
| D1 strict | 143,459(출처 9) | +0.0070 [−0.0022, +0.0167] | 0.0108 | 116 / 97 | −0.0082 | +0.0107 · −0.0026 | 묶음 | +0.0018 [−0.0052, +0.0092] (0.0085), 69 / 64 | 묶음 |
| **D2 pool(ystsuji 뺌, R52 기본)** | adisak + strict + 판 22 정리판(ystsuji 뺌), 상한 12k | **+0.0119 [+0.0022, +0.0215]** | 0.0099 | **105 / 73** | −0.0081 | +0.0067 · +0.0030 | **PASS** | +0.0067 [−0.0022, +0.0152] (0.0095), 91 / 73 | 묶음 |
| D4 auc(출처 AUC ≤ 0.9693, 14출처) | 상한 뒤 (로그 클래스 표) | +0.0081 [−0.0011, +0.0167] | 0.0096 | 95 / 73 | −0.0081 | +0.0093 · +0.0056 | 묶음 | +0.0030 [−0.0063, +0.0122] (0.0093), 83 / 75 | 묶음; **vs D3 −0.0033 [−0.0104, +0.0033] (0.0077), 49 / 58 → 걸러서 나빠짐 쪽(묶음)** |

※ D5는 Claude head만 새로 맞춤 — 뒤섞음 대조도 Claude만 뒤섞고 나머지 무리는 D0 진짜 head라 뒤섞음 Δ가 양수(대조로 약함, 기록만).

무리별 고침 / 망침 · head 단독 무리 안 BA:
| 판 | GPT | Claude | Gemini | GLM | 건너뜀(5칸 중) | head 단독 BA GPT · Claude · Gemini · GLM |
|---|---|---|---|---|---|---|
| D0 | 37 / 28 | 20 / 13 | 9 / 16 | 15 / 10 | Gemini 4 · GLM 2 | 0.5547 · 0.6273 · 0.5583 · 0.55 |
| D5 | 37 / 28 | **22 / 9** | 9 / 16 | 15 / 10 | Gemini 4 · GLM 2 | 0.5547 · **0.6674** · 0.5583 · 0.55 |
| D1 | 34 / 26 | 20 / 11 | 40 / 51 | 22 / 9 | Gemini 1 · GLM 1 | 0.5747 · 0.6354 · 0.57 · 0.5367 |
| D2 | 35 / 22 | 18 / 6 | 34 / 35 | 18 / 10 | 없음 | 0.58 · 0.662 · 0.585 · 0.5267 |
| D4 | 33 / 24 | 14 / 7 | 28 / 30 | 20 / 12 | 없음 | 0.5747 · **0.6754** · 0.5767 · 0.55 |
| D3 | **37 / 21** | 14 / 6 | 34 / 35 | 18 / 10 | **없음** | **0.5853** · 0.6554 · **0.585** · 0.5267 |

사후(판정 아님, `posthoc_gemoff.log`) — Gemini 무리 끔(K1 꼴과 같음): D0 +0.0078 [−0.0000, +0.0156] 72 / 51 · **D3 +0.0119 [+0.0052, +0.0189] 2 SD 0.0076, 69 / 37** · D5 +0.0100 [+0.0019, +0.0178] 74 / 47; D3 vs D0(둘 다 Gemini 끔) +0.0041 [−0.0026, +0.0107], 49 / 38.

읽기:
- 자료를 늘리면 **망침이 줄어드는 쪽**이 일관됨(D3 Gemini 끔: 망침 51 → 37). GPT head 단독 BA +0.031, Claude는 공식 API(kaanef)가 +0.040으로 가장 큼(R3-03 근거와 같은 쪽).
- Gemini: 12k행/클래스로 건너뜀은 사라지나 3.7 ↔ 3.8 고침 = 망침 — **자료 양이 아니라 라벨(라우팅) 순도 문제**(추정). R3-05 · slop-index 카드의 P0는 "순도" 기준이 먼저.
- **출처별 train 닮음 AUC(D4, 400행 이상 출처 64개 잰 것 일부)**: 모든 출처가 0.918 ~ 0.9997 — train과 바로 갈림(train 닮은 출처 없음). 행 가중 중앙값 0.9693 이하로 남은 14출처: adisak 0.9693 · ystsuji 0.9656 · kaanefekeles 0.9478 · drjcfmd 0.9625 · trnhip/ntl-api-gen 0.9663 · prvsiyan claude-paragraphs 0.9624 · elliotthankinson v3 0.9677 · markbarney 0.9571 · aswathvanan 0.966 · pardheev 0.967 · adisak kimi 0.9661 · zeminglii 0.9671 · rushkiller 0.9181 · nuridudak. 빠진 큰 출처: alisheryusufov 0.9965 · kilupy 0.9995 · harshitkmr 0.9856 · willrice 0.9768 · abdullah1afify 0.972. 전체 표 `logs/m_b.log`.
- **kaanefekeles는 판 22 안에 이미 있음**(정리 뒤 20,632행) → D3 Claude head가 이미 공식 API 행을 품음(D3 Claude head 단독 0.6554). C2는 그래서 "Claude head를 공식 API 출처만으로" 꼴로 고쳐 적음.
- 판 22 정리 간이판: 322,409행(H13 321,365; 차이 1,044 = 저장된 max_cos_train vs 다시 셈), ystsuji 50,103(H13 49,447).

## 2. 카드 (E × p 순)

| # | 가설 한 줄 | 바꾸는 요소 하나 | 기대 LB(조건부) | p | E × p(추정) | 자원 | 첫 단계 P0(문턱, 결과 전 design 커밋) | 실패 기준 | 외부 자료(slug · 올린 이 · 라이선스 · 판) |
|---|---|---|---|---|---|---|---|---|---|
| **C1** | H19 rcc 셀(K1)의 adisak n-gram head를 D2 head(adisak + strict + 판 22 정리판, ystsuji 뺌)로 바꾸면 무리 안 망침이 준다 | rcc 셀 head 학습 자료(adisak → D2 꼴, Gemini 끔 그대로) | +0.002(−0.002 ~ +0.006): 대리 vs D0 +0.0067(Gemini 끈 D3 사후 +0.0041)을 0.5배(추정) | 0.30 | **+0.0006** | 서버 CPU 30분(P0) · Kaggle CPU 셀 +5분(head 맞춤을 미리 해 npz로 싣기, GPU 0), 제출 1(H19 LB 뒤, R48) | **P0 CPU**: `measure_h26.py K1 D2`(head npz 있음, K1 꼴 W 0.25, rt head + D2 head) vs K1_adisak 짝. 문턱(결과 전): Δ ≥ 2 SD ∧ 아래 > 0 → 바꿔 끼우기 커널(셀 head 자료만 바꿈, R54 바뀐 비율 가드 2 ~ 15 %) | P0 Δ < 2 SD, 또는 H19 LB ≤ 0.732(그 셀 길 닫힘) | adisak(CC BY 4.0, 12-03 판) · strict 8출처(v20-H17 표: alisheryusufov CC BY 4.0 · markbarney CC-BY-SA-4.0 · nischaydnk CC0 · rushkiller CC-BY-SA · ghazarosbarseghyan91 CC BY 4.0 · leotang09 CC0 · shakshamkarkiii CC BY 4.0 · c0nn1e CC-BY-SA) · `crtproduction/name-that-llm-open-pool` 판 22(12-08, 출처별 라이선스 열) · 학습 가중치 없음 |
| C2 (R3-03) | Claude 무리 head를 공식 API 출처(adisak + kaanef, D5 꼴)로 맞추면 섞인 판 22 Claude보다 낫다 | Claude head 자료만 | +0.001(0 ~ +0.003) | 0.30 | +0.0003 | CPU 15분 | **P0 CPU 5분(head 이미 있음)**: C1 P0 안에서 Claude만 D5 head로 바꾼 판 vs D2 판 짝 Δ ≥ 2 SD ∧ 아래 > 0. (D5 vs D0 +0.0022, 2 SD 0.0030, 11 / 5 묶음; Claude 고침/망침 D5 22 / 9 vs D2 18 / 6) | Δ_D3 < 2 SD | `kaanefekeles/ntl-claude-api-generations`(kaanefekeles, CC0-1.0(R3 보고; README는 공식 API 2026-12-06 생성), 12-06 판, parquet sha256 2bb0da40…f2429), new_prompt만 |
| C3 (R3-1 / D7) | 행 단위 train 닮음 무게(D7)를 주면 D2보다 낫다(출처 단위 D4는 이미 나빠짐) | D2 자료의 행 무게(odds, [0.2, 5]) | +0.001 | 0.12 | +0.0001 | CPU 30분씩 | D4 **잼: vs D3 −0.0033(2 SD 0.0077) — 출처 AUC 거르기는 이득 없음**(모든 출처 AUC 0.92 이상이라 거르기가 양만 줄임, 추정). D7(행 무게): **안 잼**(06:15 안 못 끝남) — 문턱 design 7장 그대로(vs D3 짝 Δ ≥ 2 SD ∧ 아래 > 0) | vs D3 Δ ≤ 0 | 위와 같음 |
| C4 (R3-05 · R3-3) | Gemini 3.7 / 3.8을 라우팅 순도 높은 자료(10-08 이전 speechmap 문단 · `hgaddipati/slop-index` 같은 prompt 112×10)로 가름 | Gemini head 자료만 | +0.002(K5 열면) | 0.10 | +0.0002 | 받기 ≤ 300MB, CPU 30분 | **P0**: ① 순도 탐침 = Gemini 3.7 vs 3.8 head를 그 자료로 맞춰 train Gemini 행 3.7 / 3.8 짝 BA ≥ 0.60(D3 head 기준값 결과 전에 같이 잼), ② 무리 결정 Gemini 고침 > 1.3 × 망침 ∧ 건너뜀 ≤ 1. D3(12k행/클래스)도 34 / 35였으므로 양이 아닌 순도로만 엶 | ① < 0.60 또는 ② 실패 → K5 닫음 확정 | speechmap(xlr8harder, Apache-2.0, GitHub 12-12) · `hgaddipati/slop-index`(HF, CC BY 4.0) — 판은 받을 때 sha256 기록 |
| C5 (D6) | olegzholobov 응답 corpus 40–250단어 24k를 더함 | 자료(ocorp) | +0.0005 | 0.15 | +0.0001 | CPU 25분 | **안 잼**(시간). 문턱 design 7장(vs D0 짝) | vs D0 Δ < 2 SD | `olegzholobov/name-that-llm-response-corpus`(other · 출처별 혼합, 10-15 판, 로컬) |
| C6 (R3-2) | kirderf KB proxy exact 12,236행으로 head 자료 늘림 | 자료 | ≈ 0 | 0.05 | < +0.0001 | — | **먼저 확인만**: 판 22 `flag_kb_proxy_after_ruling` 규칙(주최 판정 뒤 KB proxy 행 제외)에 걸리면 안 씀 — D2 · D3도 그 깃발 행은 이미 뺐음 | 깃발 걸림 | `kirderf/…`(CC0, R3 보고) |

추천 첫 카드: **C1** (P0 CPU 30분, H19 LB가 나온 뒤 R48대로). C1 P0가 막히면 C2(Claude만, 가장 큰 head 단독 이득).

## 3. R73 · R75 · R76
- R73 grep: `analysis_v21/hypotheses_v21.md` H1 ~ H25, `analysis_v20/hypotheses_v20.md`(H17 survey · H13 판 22 · T K2 ystsuji). 다른 점: v21-H17 M3 = 같은 head·결정에 adisak만 → 여기는 자료만 바꿈(D0 재현으로 확인). v20-T K2는 판 22 ystsuji 행을 27B 판독기 학습에 넣음(P0 묶음 +0.0072) → 여기는 CPU n-gram head 자료. v21-H22: DeBERTa head < n-gram head(모델 쪽 닫음) → 여기는 자료 쪽. v21-H33 R2-02: adisak + 판 22로 탈어휘 4-gram LM(+0.0063 묶음) → 여기는 어휘 n-gram head 그대로 자료만.
- R75: 바뀐 행 수(고침 + 망침) = D0 148 · D5 146 · D3 175(f 0.0648). 실행 중 무게 W 0.5 고정, 무리 · fold 상한 0.25. Av734p20 안 무게는 바꾸지 않음.
- R76: 외부 자료 형식 = strict 대회 꼴 정리판(30–300단어), 판 22 대회 꼴 풀, kaanef 한 문단 40–250단어(공식 API, 요청 꼴 README에 있음).

## 4. 자원 · 삭제
- CPU: 서버 `nice -n 10`, 스레드 1 × 2 프로세스(서버 다른 세션으로 load 10 안팎이라 느림), 05:10 ~ 06:08(D0 · D3 · D4 54분, D5 8분 + D1 · D2 50분, 사후 1분), 합 약 1.9 코어시간(승인 1.5h를 약 0.4h 넘음 — 다른 세션 부하로 한 판이 15 ~ 35분 걸림). GPU 0, 제출 0.
- 받기: `kaanefekeles/ntl-claude-api-generations` claude_generations.parquet 12.3 MB + README(`out/v21/H26/ext_kaanef/`, 남김 — C2 재료). df 85 %.
- 삭제함: 없음(재개용 체크포인트 · 캐시 없음). 남김: `out/v21/H26/` pred_D*.npy · head_D*.npz(각 < 100 KB, C1 · C2 P0 재료) · res_*.json · ext_kaanef 12.3 MB. 안 잰 판: D6 · D7(카드 C5 · C3).
