# 실험 12-H12 설계: flash와 원본의 반복·꼬리 차이 피처로 학습한 LR 분기를 v11 블렌드에 섞기

작성: S2 "실험 설계 v12-H12" (dispatch ctx_0ed998b46bd9), 2026-12-01. 상위: S1 "가설 제안" (v12, ctx_c46b8714a863). 출처: 사용자 아이디어 (3)(자체 쪽으로 셈).
**실행 전에 쓴 문서입니다. 7장의 판정 기준과 3·4장의 고정값(피처 목록, C, w, 잘림 규칙)은 결과를 본 뒤 바꾸지 않습니다.**

## 1. 가설과 바꾸는 요소

- 가설: flash(작은·증류) 모델은 원본보다 **같은 표현을 되풀이**하고, 글 **뒷부분에서 다양도가 더 떨어질** 수 있습니다(추정). 글 맺음(마지막 문장)의 모양도 다를 수 있습니다(요약으로 닫기, 질문으로 닫기, 독자에게 말 걸기 등, 추정). 이 **반복·위치·맺음 피처 21개**(3.3)로 학습한 작은 LR 분기를 v11 블렌드에 w = 0.1로 섞으면, 목표 쌍 혼동이 줄고 **게이트 + Sinkhorn OOF BA**가 오릅니다.
- 바꾸는 요소는 **반복·꼬리 피처 LR 분기를 블렌드에 더하는 것 하나**입니다. 분기(n-gram v8, LoRA v9, DeBERTa H4), 분기별 온도, 블렌드 비(0.6 / 0.2 / 0.2), 회사 게이트, G2 γ(n_c), Sinkhorn(ρ 0.35)은 v11 그대로입니다.
- 사용자 아이디어 (1) 토크나이저 효율은 v12-H10에서 기각됐습니다. (2) 계열별 LM 퍼플렉시티는 v12-H8(Qwen3-4B 토큰 확률 통계, 기각)과 가까워 넣지 않습니다.
- 분기 재학습이 없고 GPU를 쓰지 않습니다. 피처는 표준 라이브러리(`re`, `zlib`) + numpy로만 계산합니다(외부 파일 없음).
- **섞는 방식은 블렌드 w로 고릅니다.** "목표 라벨에만 쓰는 게이트"는 고르지 않습니다. 이유:
  1. 목표 3쌍이 세 회사(GLM, Claude, Gemini)에 걸쳐 게이트 하나로 묶기 어렵습니다.
  2. 회사 밖 3-way 문체 게이트(v12-H7)와 회사 안 문체 잔차(v12-H11)가 이미 기각됐습니다.
  3. v12-H8·H10과 같은 틀(w 0.1)이라 숫자를 바로 비교할 수 있습니다.

## 2. 목표 쌍, 방향, 근거, 위험

- 목표 쌍 (v11 게이트 뒤 상호 오답, 쌍 AUC; `analysis_v12/pair_table/logs/pair_v10_v11.log`):

| 구분 | 쌍 | 상호 오답 | 쌍 AUC | 비고 |
|---|---|---|---|---|
| **주** | glm-5.3 · glm-5.3-flash | 70 | 0.628 | label 안에서 원본·flash가 함께 있는 유일한 쌍 |
| 부 | claude-fable-5 · glm-5.3-flash | 57 | 0.697 | |
| 부 | gemini-3.7-flash · gemini-3.8-flash | 86 | 0.691 | 둘 다 flash, '세대 차이'로만 봄 |

- 방향: **다른 방향(새 정보원: 글 안의 위치별 반복·맺음).** 이 쌍들에 아래가 모두 효과 없었습니다.

| 시도 | 종류 | 결과 |
|---|---|---|
| v11-H9, v11-H11, v12-H9 | 데이터 양·품질 | 기각 |
| v11-H4, v12-H2, v12-H5 | 백본 강화·헤드·학습 목표 | GPT 쌍만 고침 / 보류 / 기각 |
| v12-H7, v12-H11 | 전체 문체 통계량 | 3-way 정확도 0.4655 → 0.4143, nested α 0 |
| v12-H8 | LM 예측 가능성 | 게이트 + Sinkhorn +0.0000 |
| v12-H10 | 토크나이저 효율 | glm 쌍 d_P −0.0184, 피처 대부분 단어 길이 |

- 근거: glm-5.3과 glm-5.3-flash는 토크나이저가 같습니다(v12-H10, `tokenizer.json` sha256 같음). 그래서 남은 차이는 생성 행동(반복·맺음)일 수 있습니다(추정). 기존 문체 통계량 27개는 글 전체 평균(MATTR 등)이라 **위치별 변화**와 **맺음 모양**을 보지 않습니다.
- 데이터 모양 (설계 전 확인, 2026-12-01):
  - train 2,699행은 모두 **한 문단**입니다(줄바꿈 0개). 그래서 "마지막 문단"은 쓸 수 없고, **마지막 문장**과 **뒤 1/3**로 대신합니다.
  - 길이는 36~274단어(공백 기준), 230~1,900자입니다. 최댓값 근처에 몰리지 않습니다(1,800자 넘는 지문 6개). 일정 길이에서 잘린 흔적은 보이지 않습니다.
  - 끝 문자: `.` 2,677, `?` 13, `”` 6, 영문자 2, `"` 1. 문장 부호 없이 끝나는 지문은 kimi-k3 2개뿐입니다. 공개 test 3행은 모두 `.`로 끝납니다.
- 위험 (미리 적어 둠)
  - **잘림**: 지문이 잘려 있으면 '꼬리'는 모델이 아니라 자르기의 흔적입니다. → 4.1의 T0 규칙으로 먼저 재고, 넘으면 맺음 피처를 뺍니다. test는 공개 3행뿐이라, 채택 시 커널에서 숨은 test의 잘림 비율을 재서 다르면 맺음 피처 없는 판으로 바꿉니다(8장).
  - **길이**: 길이 신호는 train에만 있습니다(docs/08 5.7절). 피처는 모두 비율·차이로 만들고, 단어 수·문장 수의 절대값은 넣지 않습니다. 그래도 반복률·zlib 비·새 단어 비율은 길이와 함께 움직입니다(긴 글일수록 반복이 늘어남). → 길이와의 Spearman ρ를 보고하고, 길이를 빼낸 판(RTR)도 이득이 있어야 채택합니다(C5).
  - **MATTR과 겹침**: 반복 피처는 문체 27개의 `mattr`, `sent_len_std`와 겹칠 수 있습니다. → P0와 블렌드 모두 "문체 27개 위에 더하는 몫"(STY+RT − STY, STR − STY)으로 봅니다(C6).
  - **짧은 지문**: 1/3 구간이 12~90단어라 구간 안 반복은 대부분 0입니다. 그래서 구간 '안' 반복 대신 "뒤 구간이 앞에서 나온 것을 다시 쓰는 비율"(echo, novel)로 정의했습니다.
  - v12-H8 교훈: 쌍 AUC 점검을 통과해도 블렌드 뒤 Δ가 0이었습니다.
  - 기대 크기(추정, 판정과 무관): 게이트 + Sinkhorn Δ −0.002 ~ +0.002. v12-H10 P0에서 문체 27개만으로 glm 쌍 쌍 LR AUC가 0.5859라 문체 위로 0.01을 더하기는 쉽지 않을 것입니다(추정).

## 3. 피처 (실행 전 고정)

### 3.1 입력

- 지문: `data/name-that-llm/train.csv`의 `text`를 `analysis_v10/oof_v10.npz`의 `ids` 순서로 맞춘 것. 정규화하지 않습니다(소문자화는 아래 단어 단위에서만).

### 3.2 공통 단위

- `WORD_RE = [A-Za-z’']+`, `SENT_RE = (?<=[.!?])\s+`, `FUNC`(기능어 집합)는 `analysis_intra_org/features.py`의 것을 그대로 씁니다(문자열 상수로 복사).
- 단어열 lw = WORD_RE 매치를 소문자로 바꾼 목록, n = len(lw). (train 최솟값 36단어라 n ≥ 3을 가정하지만, 코드는 n < 3이면 해당 피처를 0으로 둡니다.)
- 문장: `SENT_RE.split(text.strip())`에서 단어가 1개 이상인 조각만, 각 문장의 소문자 단어 목록 s_1, …, s_S.
- 세 구간: a = n // 3. front = lw[:a], mid = lw[a:n−a], back = lw[n−a:].
- 내용어: lw 중 FUNC에 없고 길이 ≥ 3인 단어.
- k-gram 목록 G_k(seq) = 연속한 k개 단어 튜플 목록. 반복률 rep(seq, k) = 1 − |set(G_k)| / |G_k| (|G_k| = 0이면 0).
- 비율의 분모가 0이면 그 피처는 0입니다.

### 3.3 피처 21개 (지문마다, 이름·순서 고정)

**반복 REP (6개)**

| # | 이름 | 정의 |
|:-:|---|---|
| 1 | rep2 | rep(lw, 2): 다시 나온 단어 2-gram 비율 |
| 2 | rep3 | rep(lw, 3) |
| 3 | rep4 | rep(lw, 4) |
| 4 | rep_cw | 1 − (서로 다른 내용어 수 / 내용어 수) |
| 5 | start_rep | 문장 2..S 가운데 첫 단어가 앞 문장 중 하나의 첫 단어와 같은 문장 비율 (S < 2면 0) |
| 6 | zlib | len(zlib.compress(b, 9)) / len(b), b = text.encode("utf-8") (작을수록 반복이 많음) |

**위치별 변화 POS (6개)**

| # | 이름 | 정의 |
|:-:|---|---|
| 7 | ttr_diff | TTR(back) − TTR(front) (두 구간 길이 a로 같음, TTR = 서로 다른 단어 수 / 단어 수) |
| 8 | novel_back | back 단어 중 lw[:n−a]에 한 번도 안 나온 단어 비율 |
| 9 | novel_diff | novel_back − (mid 단어 중 front에 안 나온 단어 비율) |
| 10 | echo2_back | back의 2-gram 중 lw[:n−a]의 2-gram 집합에 있는 비율 |
| 11 | sl_corr | (문장 번호, 문장 단어 수)의 Pearson 상관 (S < 3이거나 분산 0이면 0) |
| 12 | wl_diff | back 단어 평균 글자 수 − front 단어 평균 글자 수 |

**맺음 END (9개)** — 마지막 문장 s_S 기준. "닫는 문자" = `” " ’ ' ) ]`. e = 끝 공백을 지우고 닫는 문자를 끝에서 모두 벗긴 뒤의 마지막 문자.

| # | 이름 | 정의 |
|:-:|---|---|
| 13 | last_ratio | |s_S| / (n_sent_words / S), n_sent_words = Σ|s_i| |
| 14 | end_q | e == `?` |
| 15 | end_excl | e == `!` |
| 16 | end_open | e가 `.` `?` `!` `…` 중 하나가 아님 (문장이 끊긴 채 끝남) |
| 17 | end_quote | 끝 공백을 지운 원문의 마지막 문자가 닫는 따옴표(`” " ’ '`) |
| 18 | last_echo | s_S의 내용어 중 s_1..s_{S−1}에 나온 것의 비율 (S < 2면 0) |
| 19 | bookend | s_1과 s_S 내용어 집합의 Jaccard (S < 2면 0) |
| 20 | last_conn | s_S의 첫 단어 ∈ {and, but, yet, so, still, perhaps, ultimately, thus, therefore, finally, maybe, instead} |
| 21 | last_you | s_S 안 {you, your, we, us, our} 비율 − lw 전체 안 같은 비율 |

- **단어 수, 문장 수, 문자 수의 절대값은 넣지 않습니다.** logwc = log n, lognc = log len(text)는 길이 점검·LEN 군·RTR 잔차에만 씁니다.
- 부분 묶음: REP = 1~6, POS = 7~12, END = 13~21, RT = 1~21, RT12 = 1~12(REP + POS).
- 계산 함수는 `analysis_v12/H12_rep_tail/h12feat.py`의 `rt_feats(texts) -> (X n×21 float64, names, logwc, lognc)` 하나로 둡니다. 표준 라이브러리 + numpy만 씁니다(노트북에 그대로 복사).
- 저장 `out/v12/H12/rt_feats.npz`: `ids`(oof_v10 순서), `X`(2,699 × 21), `names`, `logwc`, `lognc`, `zlib_version`(`zlib.ZLIB_RUNTIME_VERSION`).

### 3.4 문체 통계량 27개 (비교 기준, v12-H3·H7·H10과 같음)

- `analysis_intra_org/features.py`의 `feats(text)` 27개, `log1p(clip(x, 0, None))` 뒤 float32. `analysis_v12/H7_trio_stylo/h7lib.py`(import 가능)의 `load_features_module`, `stylo_from_features`, `notebook_stylo_raw`를 씁니다.
- 27개에는 `n_words`, `n_sents`(길이), `mattr`, `sent_len_std`, `question`이 들어 있습니다. 그래서 "문체만" 기준은 길이와 전체 다양도를 품습니다.

### 3.5 LR 분기와 섞기 (v12-H10과 같은 틀)

- 분기 M: fold k마다(`h1lib.load_base()["folds"]`, 프롬프트 그룹 5-fold) fold 밖 행으로 `StandardScaler` → `LogisticRegression(C=1.0, max_iter=5000)`(lbfgs, 다항 18라벨) 학습, fold k 행에 `predict_log_proba`.
- 온도: `T_M = h1lib.best_t(LR OOF log 확률, y)`, `M = h1lib.lsm(LR OOF log 확률, T_M)`.
- 섞기: `MIX = (1 − w) · BLEND + w · M`, **w = 0.1 고정**. 그다음 회사 게이트를 v11 그대로(`Blend.gate(MIX)`). 특화 LR 입력에는 M을 넣지 않습니다.
- 코드는 v12-H10의 `h10lib.py`, `h10_eval.py`, `sim_h10.py`, `run_h10.sh`를 **복사해 피처만 바꿉니다**(import 금지).

## 4. 잘림 점검과 군 (실행 전 고정)

### 4.1 T0: 잘린 지문 비율 (블렌드보다 먼저)

- "잘린 지문" = end_open(#16) = 1.
- 라벨별·전체 비율을 train 2,699행에서 재고, 공개 test 3행 값도 적습니다.
- **T0 규칙: train 전체 비율 > 2%이거나 어느 한 라벨 > 5%이면 END 9개를 모든 군에서 빼고 RT12(12개)로 진행합니다.** 이 경우 아래 군·P0의 "RT"는 RT12로 읽습니다.
- 참고로 라벨별 마지막 문자 분포(`.` `?` `!` 닫는 따옴표 기타)를 표로 적습니다.

### 4.2 군

| 군 | 점수 | 역할 |
|---|---|---|
| **BASE** | v11: gate(BLEND) | 기준 |
| **RTS** | gate(0.9·BLEND + 0.1·M), M = RT 21개 LR | **판정군** |
| RTR | 같은 MIX, M을 길이 뺀 RT로: fold k마다 fold 밖 행으로 피처마다 OLS `x_j ~ 1 + logwc + lognc`, 모든 행에서 잔차 → 같은 Scaler·LR·T | 길이 아닌 몫 (C5) |
| STY | 같은 MIX, M = 문체 27개 LR | 문체만 기준 |
| STR | 같은 MIX, M = 문체 27개 + RT 21개(48개) LR | 문체 위 몫 (C6) |
| 참고 LEN | 같은 MIX, M = logwc, lognc 2개 LR | 길이만 |
| 참고 RT12 | 같은 MIX, M = REP + POS 12개 LR | 맺음 없는 판 (8장 대체판) |
| 참고 묶음 | 같은 MIX, M = REP / POS / END 각각만 | 판정에 안 씀 |
| 참고 w 표 | RTS에서 w ∈ {0.05, 0.1, 0.2, 0.3}, nested w | 판정에 안 씀 |
| 참고 C 표 | RTS에서 C ∈ {0.1, 0.3, 1, 3} (w 0.1) | 판정에 안 씀 |

- DeBERTa: **판정 = H4**(`out/v11/H4/ntl_deb_v11h4_oof.npz`). 가드 = C0(`out/v11/H4/c0/ntl_deb_v11c0_oof.npz`), v10(`analysis_v10/oof_v10.npz`의 `deb_logits`). M은 그대로 두고 블렌드·게이트만 그 DeBERTa로 다시 계산합니다(BASE·RTS만).

## 5. 지표

### 5.1 사전 점검 P0 (블렌드 전에 먼저 봄)

- **쌍 LR AUC**: docs/08 8쌍 각각, 두 라벨 행만 써서 fold 밖으로 `StandardScaler` → 이진 `LogisticRegression(C=1.0, max_iter=5000)`, fold 행 `decision_function`을 모아 AUC(라벨 A = 1). (h10lib `pair_lr_auc`와 같음.) 입력:

| 입력 | 피처 수 | 역할 |
|---|---|---|
| LEN | 2 | 길이만 |
| STY | 27 | 문체만 |
| RT | 21 | 반복·꼬리만 |
| **STY+RT** | 48 | **P0 판정**: 문체 위 몫 |
| LEN+RT | 23 | 참고: 길이 위 몫 |
| RTR | 21 (그 쌍 학습 행으로 logwc·lognc에 OLS 잔차) | 참고 |
| STY+REP / STY+POS / STY+END | 33 / 33 / 36 | 참고: 묶음별 문체 위 몫 |

- 몫 d_P = AUC(STY+RT) − AUC(STY).
- **P0 규칙: 주 목표 glm-5.3 · glm-5.3-flash 쌍에서 d_P < +0.010이면 블렌드 결과를 보지 않고 기각합니다.** (5.2 이후는 같은 작업에서 계산하더라도 판정에 쓰지 않습니다. CPU 몇 분이라 한 번에 돌립니다.) 부 목표 2쌍의 d_P는 함께 보고합니다.
- 함께 보고(참고):
  - 주·부 목표 3쌍의 라벨별 피처 평균(21개)과 같은 프롬프트 짝 효과 크기 dz(A − B, ddof 1), |dz| 상위 5개. 가설이 맞다면 glm-5.3-flash가 glm-5.3보다 rep2~rep4·rep_cw·echo2_back이 높고 zlib·ttr_diff·novel_back이 낮을 것입니다(추정).
  - 각 피처와 logwc의 Spearman ρ(21개 모두), 각 피처와 문체 27개 사이 최대 |Spearman ρ|와 그 상대 피처(21개 모두, `mattr` 겹침 점검).
  - 18라벨 RTS LR 단독: OOF BA, 8쌍 쌍 AUC.

### 5.2 OOF (v12-H10 h10_eval.py 방식)

- **SK (주) = 게이트 + Sinkhorn OOF BA**: gate(MIX) → `sinkhorn_balance`(ρ 0.35, n_iter 10, damping 0.5, OOF 2,699행 전체, h1lib) → argmax. V11(BASE) 값 0.6446.
- M1 = 블렌드(게이트 전) BA, M2 = 게이트 뒤 BA(V11 0.6420).
- Δ: 같은 행에서 짝지은 BA 차이. 95% 구간과 P(Δ > 0)는 프롬프트 150개 단위 paired bootstrap 1,000회(rng seed 0, h10_eval.py와 같은 BOOT 생성 순서). fold 부호: fold별 BA 차이 > 0인 fold 수.
- **G2 test 경로**: `sim_h10.py`를 복사해 군만 BASE · RTS · RTR로(M은 `out/v12/H12/rt_oof.npz`, w 0.1). 시나리오 17개, 난수 규칙, Δ̄(P 6개 m18, m12, m9, m6, m3, mvar 평균 Δ의 같은 가중 평균)와 bootstrap은 그대로입니다.
- **8쌍 지표**: `pair_v10_v11.py`의 `pair_stats`(옮겨 씀)로 **게이트 뒤 점수**(gate(MIX))의 상호 오답, 두 recall, 쌍 AUC. SK 점수로도 같은 표(참고).

### 5.3 재현·정합 점검 (하나라도 어긋나면 멈추고 S2에 알림. R5만 기록)

| # | 점검 | 기대값 | 허용 |
|:-:|---|---|---|
| R1 | H4 BASE: M1 / M2 / SK | 0.6342 / 0.6420 / 0.6446 | ±0.0005 |
| R1b | v10 DeBERTa BASE: M1 / M2 / SK | 0.6320 / 0.6383 / 0.6390 | ±0.0005 |
| R3 | `rt_feats` 단위 점검: 손으로 만든 지문 4개(반복 구절, 물음표로 끝남, 닫는 따옴표로 끝남, 문장 부호 없이 끝남, 축약형 `don’t`, 문장 1개짜리 포함)에서 21개를 **따로 짠 계산**(다른 함수, 반복문으로 직접 셈)과 비교 | 같음 | ≤ 1e-12 |
| R4 | test 경로: BASE의 (시나리오, seed)별 BA = `out/v12/H10/sim_runs.csv` BASE 줄 | 같음 | ≤ 1e-9 |
| R5 | BASE 8쌍 줄 = `pair_v10_v11.log` "v11 게이트 뒤" (8쌍 합 418, 전체 오답 966) | 같음 | 정확히 (기록만) |
| R6 | 누수: 바깥 fold마다 Scaler·LR·잔차 OLS 학습 행과 예측 행의 prompt_id 교집합 | 0개 | 0 |
| R7 | 정렬: `rt_feats.npz` ids = `oof_v10.npz` ids, 2,699행 × 21 모두 유한값, 두 번 계산한 X가 같음(결정성) | 같음 | 정확히 |
| R8 | 문체: `features.feats` 27열(log1p 뒤) vs 노트북 `stylo_raw` 방식 2,699행 | 같음 | ≤ 1e-6 |

- selftest: 피처 자리에 가짜 입력(난수 21열, seed 0)을 넣고 **w = 0**으로 RTS = RTR = STY = STR = BASE를 만들어 모든 Δ(OOF, test 경로)가 정확히 0인지 봅니다.

## 6. 함께 보고할 것 (판정에 안 씀)

- T0 표(라벨별 잘림 비율, 끝 문자 분포), P0 표 전부.
- 요약 표(H4): BASE / RTS / RTR / STY / STR / LEN / RT12의 M1, M2, SK. 차이 줄 RTS − BASE, RTR − BASE, STY − BASE, STR − BASE, **STR − STY**, RT12 − BASE (SK·M2 각각 점 추정, 95% 구간, P, fold별 Δ).
- 가드 표: C0, v10에서 BASE / RTS의 M2, SK와 Δ.
- 바뀐 지문 수, 고침, 망침 (M2·SK 각각).
- 8쌍 표(BASE → RTR → RTS, 게이트 뒤와 SK). 8쌍 합과 전체 오답. 라벨별 SK recall 변화.
- 묶음 표(REP / POS / END), w 표, nested w, C 표. T_M, M의 OOF NLL.
- G2 test 경로: 시나리오별 평균 Δ(RTS − BASE, RTR − BASE), Δ̄의 bootstrap 구간, m18의 목표 3쌍 상호 오답.
- LR 계수: 21개의 |w|(18클래스 평균, fold 평균) 상위 5개.

## 7. 판정 기준 (실행 전 고정. 결과를 본 뒤 바꾸지 않음)

DeBERTa = H4. Δ는 같은 DeBERTa의 BASE 대비입니다. 문턱 근거: LoRA 시드만 바꿔도 게이트 + Sinkhorn이 −0.0015 / −0.0044 움직였습니다(v12-H4). 그래서 주 문턱을 **+0.0040**으로 둡니다(v12-H8·H10과 같음).

| # | 조건 | 기준 | 판정 |
|:-:|---|---|---|
| T0 | 잘림 비율 (4.1) | 넘으면 END 빼고 RT12로 진행 | 진행 방식만 정함 |
| P0 | 주 목표 glm-5.3 · glm-5.3-flash의 d_P = AUC(STY+RT) − AUC(STY) | ≥ +0.010 | 아니면 바로 기각 |
| **C1 (주)** | Δ_SK(RTS − BASE), P(Δ > 0), Δ > 0인 fold 수 | Δ ≥ +0.0040, P ≥ 0.90, ≥ 4/5 | 채택 조건 |
| C2 | G2 test 경로 P 6개 Δ̄(RTS − BASE) | ≥ 0 | 채택 조건 |
| C3 | G2 test 경로 P 7개(+ imb) 시나리오 평균 Δ(RTS − BASE)의 최솟값 | ≥ −0.0030 | 채택 조건 |
| C4 | 목표 3쌍 중 게이트 뒤 상호 오답이 BASE보다 줄어든 쌍 수, 그리고 glm 쌍은 늘지 않음 | ≥ 2/3, glm 쌍 ≤ 70 | 채택 조건 |
| C5 | Δ_SK(RTR − BASE) (길이 뺀 피처로도 이득) | > 0 | 채택 조건 |
| C6 | Δ_SK(STR − STY) (문체 위에 반복·꼬리가 더하는 몫) | > 0 | 채택 조건 |
| G1 | 가드: C0 DeBERTa에서 Δ_SK(RTS − BASE) | ≥ 0 | 채택 조건 |
| G2 | 가드: v10 DeBERTa에서 Δ_SK(RTS − BASE) | ≥ −0.0020 | 채택 조건 |

결론 규칙:
- **기각**: P0 거짓, **또는** Δ_SK(RTS − BASE) ≤ 0, **또는** C2의 Δ̄ < −0.0020.
- **채택**: C1~C6, G1, G2 모두 참. → 8장 후보를 만듭니다.
- **보류**: 그 밖. 숫자와 함께 S1에 올립니다.
- 피처 계산·평가가 끝나지 못하면(코드·환경 실패가 고쳐지지 않음) 판정하지 않고 `failed`로 보고합니다.
- P0 결과(목표 3쌍 쌍 LR AUC와 d_P)는 나오는 대로 S2가 S1에 한 줄 status로 보냅니다(사용자 지시 예외).

## 8. 채택되면: v12 후보 (커널 준비까지만)

1. 노트북 `name_that_llm_v12_H12.ipynb` = `name_that_llm_v11.ipynb`에 **반복·꼬리 피처 셀 하나**를 블렌드 셀 앞에 넣고, 블렌드 셀의 OOF·test 블렌드에 `0.9 · blend + 0.1 · M`을 적용하는 줄을 넣고, 셀 0 머리말 한 줄을 바꿉니다. 생성 도구 `analysis_v12/H12_rep_tail/make_v12_H12.py`(v11 `make_v11.py` 방식, 끝에 v11과 코드 셀 줄 단위 diff 출력).
   - 셀: `h12feat.rt_feats`를 그대로 복사해 train·test 피처를 계산합니다. OOF는 `cv_folds`에서 3.5절대로 M_oof와 T_M, test는 train 2,699행 전체로 Scaler·LR 학습 → M_test.
   - **test 잘림 대체 규칙**: 셀이 test의 end_open 비율을 출력하고, 그 비율이 train 비율보다 0.03 넘게 크면 RT12(12개) LR로 바꿔 M_oof·M_test를 만들고 그 사실을 출력합니다(T0 정신: test와 다르면 맺음 피처를 쓰지 않음).
   - 출력: train 피처 21개 평균(로컬 값과 비교용), train·test 잘림 비율, 쓴 피처 판(RT / RT12), M 단독 OOF BA, MIX 블렌드·게이트 뒤 OOF BA, 걸린 시간.
2. 커널 폴더 `analysis_v12/H12_rep_tail/kernel/`: `kernel-metadata.json`(id `blkbeansoymilk/name-that-llm-v12-h12`, `"is_private": true`, 나머지는 `analysis_v11/v11_final/kernel/kernel-metadata.json`과 같게), `name-that-llm-v12-h12.ipynb`(노트북 사본, 바이트까지 같음). 외부 데이터셋은 필요 없습니다.
3. 로컬 점검: 노트북 셀의 피처·LR 코드를 뽑아 돌려 `rt_feats.npz`의 X와 같은지(≤ 1e-9), RTS M2·SK가 h12_eval 값과 같은지(±0.0005), 공개 test 3행에서 셀이 오류 없이 도는지 확인합니다.
4. **커널 push·실행, 대회 제출은 하지 않습니다.** S2가 후보를 S1에 `worker_done`으로 올리고, S1이 정합니다.

## 9. 파일과 비용

| 항목 | 위치 |
|---|---|
| 설계(S2) | `analysis_v12/H12_rep_tail/design.md`, S3 스펙 `spec_S3.md` |
| 피처(S3) | `h12feat.py`(`rt_feats`), `unit_feat.py`(R3), `feat_train.py`(T0 표, R7, `rt_feats.npz` 저장) |
| 평가(S3, .venv) | `h12lib.py`(h10lib 복사 + 피처 입력만 바꿈), `h12_eval.py`(5.1·5.2 OOF, R1·R5~R8), `sim_h12.py`(test 경로, R4), `run_h12.sh` |
| 로그 | `analysis_v12/H12_rep_tail/logs/` (`unit_feat.log`, `feat_train.log`, `h12_eval.log`, `sim_h12.log`, `run_h12.log`) |
| 결과 요약 | `analysis_v12/H12_rep_tail/result.md` (S3가 숫자를 로그에서 그대로 옮김, 판정은 S2) |
| 산출물(git 제외) | `out/v12/H12/rt_feats.npz`, `rt_oof.npz`(ids, M_RTS·M_RTR·M_STY·M_STR·M_LEN·M_RT12, T), `sim_runs.csv` |

- **GPU: 쓰지 않습니다.** 인터넷도 쓰지 않습니다.
- CPU: 피처 계산 수십 초, 평가 수 분 + test 경로 약 3분, RSS 1.5GB 이하(추정, v12-H10 0.44GB).
- expq 작업: (1) `run_h12.sh selftest`, (2) `run_h12.sh` 본 평가(피처 계산 포함, est_mem_gb 1.5, est_cores 2, OMP_NUM_THREADS=2, timeout_h 1).
