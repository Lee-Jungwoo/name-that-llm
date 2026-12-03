# 실험 14-H40 설계: 타이포그래피 불변식 + Bayesian 타이포그래피 (v11 최종 확률 위 한 단계)

작성: S2 "실험 설계 v14-H40", 2026-12-03. 상위: S1 "가설 제안" (v14, ctx_e33261833b1a). 출처: v14-H39 P1 5.3 4번(공개 분해 AC 46 +0.006). 자원: CPU만, 하루 안.
**실행 전에 쓴 문서입니다. 2~7장의 고정값과 7장(판정)의 숫자·규칙은 결과를 본 뒤 바꾸지 않습니다.**
S2는 OOF 예측을 새로 계산하지 않았습니다. 미리 센 값은 train 전체 표지 출현 수(라벨 없이, 1.3절)뿐입니다.

## 1. 가설과 바꾸는 요소

- 근거: 공개 0.730 계열(R1 `lightningv08/0-730-qwen3-8-27b-pb115-54-feature-glm-vote` 셀 33)은 "train에서 그 라벨에 한 번도 안 나온 문장부호가 지문에 있으면 그 라벨을 뺀다"는 하드 규칙을 쓰고, 'Who am I?'(`romantamrazov/name-that-llm-who-am-i` v33, 0.660) 계열은 같은 신호를 Bayesian 로그 우도 보정으로 씁니다. 공개 계단 AC 46: +0.006 (0.654 → 0.660). v11에는 이 단계가 없습니다.
- 가설: v11 최종 확률 위에 타이포그래피 단계를 하나 얹으면 OOF와 G2 test 경로 BA가 오른다. **단, n-gram 분기(char TF-IDF)가 이미 이 신호를 잡고 있으면 이득이 없다** — 이것이 핵심 물음이라 P0-1(4.2)에서 분기별로 직접 잽니다.
- 바꾸는 요소는 하나: **v11 test 경로 맨 끝(게이트 → G2 → Sinkhorn 뒤, argmax 앞)의 타이포그래피 단계**. 불변식 군·Bayesian 군 중 무엇을 쓸지와 세기는 nested OOF로 고릅니다(3.3). 세 분기, 분기별 온도, 블렌드 0.6/0.2/0.2, 회사 게이트, G2 γ(n_c), Sinkhorn(ρ 0.35, 10회, 감쇠 0.5, 지문 200개 이상), 묶음 추정(`fast_clusters`, 거리 0.9)은 v11 그대로입니다.
- **위치를 Sinkhorn 뒤로 정한 이유**: 두 공개 노트북 모두 마지막 단계로 씁니다(R1은 모든 후처리 뒤, 'Who am I?'는 Sinkhorn 섞기 뒤 `_v38_before_hard`). 앞에 두면 Sinkhorn의 라벨 질량 맞추기가 보정을 다시 퍼뜨립니다(추정). 앞 위치는 진단 군 SEL_pre로만 잽니다.

### 1.1 기준

| 항목 | 값 | 출처 |
|---|---|---|
| v11 M1 / 게이트 뒤 / 게이트 + Sinkhorn(SK) OOF BA | 0.6342 / 0.6420 / 0.6446 | H24·H29·H31 R1 |
| G2 test 경로 BASE (새 난수 `h29_`, 19시나리오 × seed) | `out/v14/H29/sim_runs.csv` `ba_BASE` 682개 | H29 result |
| 입력 | `analysis_v14/H24_group_push/h24lib.py` `load_all()`의 `G`(v11 게이트 뒤), `BL`, `D`(ng·lora 로짓), DeBERTa H4 | H24 |

### 1.2 공개 노트북 규칙 옮김 (P0-0, 비용 0)

| 출처 | 이름 | 표지 (부분 문자열 `m in text`) | 규칙 | 쓰인 곳 |
|---|---|---|---|---|
| R1 셀 33 | spaced | `' — '` (띄운 em-dash) | 허용 = {claude-opus-4-6, claude-opus-5, glm-5.3, glm-5.3-flash}, 나머지 14라벨 확률 0 | 제출 실행 |
| R1 셀 33 | curly | `’` `‘` `“` `”` 중 하나 | claude-* 5개·glm-* 2개 확률 0 | 제출 실행 |
| R1 셀 33 | em | `—` (어디든) | gemini-* 4개 확률 0 | 제출 실행 |
| R1 셀 33 | 적용 방식 | — | 현재 1순위가 위반일 때만, 걸린 규칙을 모두 함께 0으로 → 재정규화 → argmax. 모두 0이 되면 1순위를 위반시킨 규칙 하나만 적용 | |
| R1 셀 8 | 감사 | 위 3개 | train 2,699행에서 위반 수를 출력(이 코드는 어떤 실행에서도 돌지 않음, H39 5.1) | 안 돎 |
| WA infer.py `GUARDS` | 5개 | `' — '`(허용 4, R1과 같음), `’`(허용 = claude·glm 아닌 11), `"`(허용 13: claude 5·gemini 4·glm 2·gpt-5.5·kimi-k3), `“`(허용 8: gemini-3.8-flash, gpt 5개, kimi-k3, qwen3.8-max), `–` en-dash(허용 7: claude-opus-5, gemini-3.1-pro-preview, glm-5.3-flash, gpt-5.6-luna·sol·terra, kimi-k3) | 1순위가 허용 밖이면 허용 밖 라벨 −1e9. 주석: "38k matched pool에서 위반 0" | **`--post 0`이라 0.660 실행에서는 꺼짐** |
| WA infer.py V31 | Bayesian | 37개: `' — '`, `—`, `–`, `’`, `‘`, `“`, `”`, `«`, `»`, `"`, `;`, `:`, `(`, `)`, `[`, `]`, `**`, `` ` ``, `…`, `•`, `\n`, `\n\n`, `e.g.`, `i.e.`, `However,`, `Overall,`, `In conclusion`, `Therefore,`, `Moreover,`, `\t`, `' - '`, `' = '`, `'\n- '`, `'\n1.'`, `###`, ```` ``` ````, `'> '` | 있음/없음 0/1. 계층 Beta-Bernoulli: 전역률 (Σx+2)/(N+4), 라벨률 (hits + κ·전역률)/(n_k + κ), κ 24, [0.01, 0.99]로 자름. 표지 가중 fw = 라벨률과 전역률 차의 RMS / 양수 중앙값, [0.25, 2]. 증거 = 가중 Bernoulli 로그 우도비, 라벨 평균 빼기, 1.5·증거/Σfw, [−0.30, 0.30]로 자름. 게이트 = 확신 (0.60 − 1·2순위 차)/0.60 × 길이 √(단어 수/80) [0.40, 1] × 표지 수 √((개수+1)/4) [0.45, 1]. **logits += 게이트 × 증거** (Sinkhorn 섞기 뒤 로그 점수에) | 0.660 제출 실행 |

- 1.2의 숫자와 목록은 S2가 노트북 코드(`out/v14/H39/pull/…/*.ipynb`)에서 옮긴 것입니다. S3는 코드에서 다시 옮겨 이 표와 같은지 확인합니다(R5).

### 1.3 미리 센 값 (train 전체, 라벨 없이 행 수)

`' — '` 86, `—` 1,052, `–` 11, `’` 567, `‘` 0, `“` 93, `”` 93, `"` 109, `'` 835, `…` 0, `•` 0. → 굽은 따옴표·em-dash는 지지가 충분하고, `…`·`•`·`‘`는 train에 없어 어떤 라벨도 뺄 근거가 없습니다(지지 조건 3.1).

## 2. 표지 집합

- **M_R1** (3): spaced `' — '`, curly(`’‘“”` 중 하나, 합친 표지 하나), em `—`.
- **M_G5** (5): WA `GUARDS`의 `' — '`, `’`, `"`, `“`, `–`.
- **M_ALL** (40): WA Bayesian 37개 + curly(합친 표지) + straight apostrophe `'` + 붙인 em-dash(정규식 `\S—|—\S`, 앞이나 뒤가 공백이 아닌 `—`).
- 표지 판정은 모두 원문 그대로(정규화 없음)의 부분 문자열(붙인 em-dash만 정규식). 텍스트는 `fillna('')`.

## 3. 단계와 선택 (실험 전 고정)

### 3.1 표 (누수 금지)
- fold f용 표 T_f: **fold ≠ f 행만으로** 센 c_f(m, k)(표지 m이 있는 라벨 k 행 수), n_f(k)(라벨 k 행 수), N_f.
- 행 i에는 **그 점수 출처 행 src_i의 fold**의 표를 씁니다(G2 시뮬레이션의 dup·iid에서 src ≠ 행). 표지도 TEXT[src_i]에서 셉니다.
- 금지 칸: forbidden_f(m, k) ⇔ c_f(m, k) = 0 **그리고** 기대 수 E = r_f(m)·n_f(k) ≥ e_min, r_f(m) = Σ_k c_f(m, k) / N_f. (e_min 0은 "그 표지가 학습 fold에 한 번이라도 있으면 0인 칸 모두 금지" = 공개 규칙과 같은 방식.)
- 안쪽 선택용 표 T_{f,g}: fold ∉ {f, g} 행만으로 센 표, fold g 행에 적용.
- 커널용 표 T_full: train 2,699행 전체(커널 안에서 train.csv로 셈, 공개 노트북과 같음).

### 3.2 후보 (순서 = 동률일 때 우선순위, 보수적인 것 먼저)
입력은 **v11 최종 로그 확률 lp**(SK 경로: `sinkhorn_balance(G)`, G2 경로: `h24lib.path_lp(G, cl)`). 출력 lp′ → argmax.

| 군 | 식 | 후보 |
|---|---|---|
| ZERO | lp′ = lp | 1 |
| **INV** (하드 불변식) | F_i = ∪_{m ∈ M, m이 행 i에 있음} {k : forbidden(m, k)}. F_i가 18라벨 전부면 바꾸지 않음. 아니면 lp′[i, F_i] = lp[i, F_i] + log ε (ε = 0이면 −1e9), 행마다 logsumexp 재정규화 | 표지 M ∈ (M_R1, M_G5, M_ALL) × e_min ∈ (5, 0) × ε ∈ (0.01, 0) = 12. 순서: M_R1 → M_G5 → M_ALL, 그 안에서 e_min 5 → 0, ε 0.01 → 0 |
| **BAY_WA** ('Who am I?' 그대로) | 1.2 V31 식을 그대로 옮김(표 = 학습 fold 행, 표지 = 37개). lp′ = lp + λ·게이트·증거. λ 1 = 원본 | λ ∈ (0.5, 1, 2, 4) = 4 |
| **BAY_L** (라플라스 Bernoulli NB) | p_f(m | k) = (c_f(m, k) + 1)/(n_f(k) + 2), 증거_ik = Σ_{m ∈ M_ALL} [x_im log p + (1 − x_im) log(1 − p)], 라벨 평균 빼기. lp′ = lp + λ·증거 (게이트 없음) | λ ∈ (0.01, 0.03, 0.1, 0.3, 1) = 5 |

- 전체 후보 22개. 순서: ZERO → INV 12 → BAY_WA 4 → BAY_L 5.
- 참고 군(선택 안 함): **INV_R1fix** = R1 규칙 3개를 R1의 라벨 집합 그대로(전체 train에서 정한 것이라 OOF에 쓰면 누수, 참고로만), **WA1** = BAY_WA λ 1(fold 표, 선택 없이 원본).

### 3.3 nested 선택 (바깥 5 fold = `analysis_v4/oof_v4.npz` fold)
- 바깥 fold f마다: 안쪽 fold g ∈ {0..4} \ {f} 각각에 T_{f,g}로 후보 c를 적용한 **SK 경로** 예측을 만들고, 안쪽 4 fold 행을 이어 붙인 BA_in(c)를 냅니다(SK lp는 2,699행 전체로 한 번 계산; Sinkhorn은 라벨을 쓰지 않아 누수 아님).
- **선택 규칙**: BA_in(c) − BA_in(ZERO) **> 0**인 후보 중 가장 큰 것(동률이면 3.2 순서 앞). 없으면 ZERO. → c_f. fold f 행에는 T_f로 c_f를 적용합니다.
- 군별 선택: **SEL**(22개 전체, **판정군**), **INV**(ZERO + INV 12), **BAY**(ZERO + BAY_WA 4 + BAY_L 5) — 같은 규칙.
- 커널용 c_full: 5 fold OOF 전체(fold f 행은 T_f)로 같은 규칙. 판정에 안 씁니다.
- 기록: fold별 후보 22개의 BA_in, Δ_in, 고른 값, c_full, 그리고 c_full의 금지 칸 표(T_full 기준).

## 4. P0 (CPU, 한 실행)

### 4.1 P0-0 표 (1.2 규칙 + 2장 표지)
- `out/v14/H40/p00_counts.csv`: 표지 40개(M_ALL) × 18라벨 출현 행 수(train 전체), 라벨별 n_k, 표지별 합계, **0인 칸 수**, e_min 5 조건을 넘는 0인 칸 수. fold별 표 T_0..T_4의 0인 칸 수와 **fold마다 달라지는 0인 칸 수**(어떤 fold에서는 0, 다른 fold에서는 > 0).
- 1.2 규칙 감사: R1 3규칙·GUARDS 5개를 train 전체에 적용한 위반 행 수(그 표지가 있는데 라벨이 금지 집합인 행; R1 셀 8 `_audit`과 같은 정의 + GUARDS).
- 표지 비율 비교(4.4)를 같은 표에 붙입니다.

### 4.2 P0-1 분기별 위반 (n-gram이 이미 잡는가)
- 규칙 INV(M_R1, e_min 0, fold 표)와 INV(M_ALL, e_min 5, fold 표) 두 가지로 "걸린 행"(F_i가 비지 않음)을 정하고, 걸린 행에서 아래 점수 각각에 대해:
  - **위반 수**: argmax ∈ F_i인 행 수, 그중 참 라벨도 F_i에 있는 행(오탐: 규칙이 틀린 행) 수.
  - **금지 질량**: softmax 확률의 F_i 합 평균.
  - 점수: n-gram(`D["ng"]` 분기 온도 적용 log-softmax), LoRA, DeBERTa H4, 블렌드 BL, 게이트 뒤 G, SK.
- n-gram 벡터라이저 설정 확인: v10 n-gram(v8) 코드에서 analyzer, ngram_range, lowercase, strip_accents, token_pattern, max_features를 적고, `' — '`, `—`, `’`, `“`, `"`, `–`이 전처리 뒤 살아남는지(어휘에 그 문자를 포함한 n-gram이 있는지 — 적합된 벡터라이저가 없으면 같은 설정으로 train 전체에 맞춰 확인).
- 읽는 법(판정 아님): n-gram 위반 수와 금지 질량이 0에 가깝고 SK 위반이 0에 가까우면 "이미 잡음"(추정).

### 4.3 SK 표 (묶음 없음, 2,699행)
- 군: BASE, SEL, INV, BAY, SEL_pre(SEL과 같은 c_f를 게이트 뒤 G에 적용 → Sinkhorn → argmax), INV_R1fix, WA1.
- 군 − BASE: Δ 점 추정, 95% 구간, P(Δ > 0), fold별 Δ, Δ > 0 fold 수, 바뀜/고침/망침 (프롬프트 150개 paired bootstrap 1,000회 seed 0, `analysis_v14/H31_d4p_push/h31_eval.py`의 `paired`와 같은 함수).
- **건드리는 행**: INV 계열은 걸린 행 비율과 argmax가 바뀐 행 비율, BAY 계열은 argmax가 바뀐 행 비율과 |λ·게이트·증거| 평균·최대.
- **오탐률**: SEL·INV가 INV 계열을 쓴 fold에서 걸린 행 중 참 라벨 ∈ F_i 비율(표지별로도).
- 라벨별 recall Δ(SEL − BASE), 바뀐 행의 (정답, BASE → SEL) 상위 10.

### 4.4 표지 비율: train vs 대리 test (라벨 없는 test 본문은 셀 수 없음)
- **숨은 test 본문은 볼 수 없습니다**: 로컬 `data/name-that-llm/test.csv`는 3행이고, 숨은 test는 제출 채점 때만 돌며 그 로그를 받지 못합니다(H34 9장과 같은 사정). 그래서 S1 스펙의 "test 표지 비율"을 아래 대리 두 개로 바꿉니다(S2 결정).
  - **대리 test**: `out/v14/H41/proxy/h41_proxy.parquet` (2,700행, 라벨당 150, train·고정 풀과 프롬프트가 겹치지 않는 공개 풀 행, H41 4.1).
  - **풀**: `data/open-pool/ntl_open_pool.parquet` (231,036행, `model` 열).
- 표지 40개마다: 행 비율 train / 대리 / 풀(전체·라벨별).
- **핵심 표지 비율 r_core**: M_G5 ∪ M_R1 표지 중 하나라도 있는 행 비율 — train, 대리, 풀.
- **바깥 오탐률**: c_full이 INV 계열이면 그것으로(BAY면 INV(M_R1, e_min 0)과 INV(M_ALL, e_min 5)로) T_full 금지 칸을 대리·풀 행에 적용해, 걸린 행 비율과 그중 참 라벨이 금지인 행 비율(= train 0 칸이 다른 데이터에서 깨지는 비율). 표지·라벨별 상위 10.
- (참고, 있으면) H41 커널 실제 대리 로짓(`h41_proxy_logits.npz`, H41 S3가 받은 위치는 H41 result.md로 확인)이 S3 실행 때 있으면, H41 `p0b.py`의 V11 대리 경로 lp에 c_full(T_full)을 적용해 대리 BA Δ, 고침/망침을 적습니다. 없으면 "없음"으로 적고 넘어갑니다. 판정에 쓰지 않습니다.

### 4.5 G2 test 경로 시뮬레이션 (주)
- `analysis_v14/H29_small_push/sim_h29.py`를 **복사해** `sim_h40.py`로 만들고 군만 바꿉니다. 시나리오 19개, 새 난수 `default_rng([crc32("h29_" + 이름), seed])`, seed 0~39(m18·merge_m18_f0.3은 R 1) = H29와 같은 표본(682개).
- 경로: G[src] → G2(추정 묶음) → 200행 이상이면 Sinkhorn → **타이포그래피 단계**(행 i: c_{fold(src_i)}, 표 T_{fold(src_i)}, 표지는 TEXT[src_i]) → argmax. SEL_pre는 단계를 G[src]에 먼저 적용한 뒤 G2 → Sinkhorn.
- 군: 4.3과 같은 7개.
- 그룹 값(H29 sim과 같은 방식): **P6**(m18, m12, m9, m6, m3, mvar) Δ̄와 bootstrap(프롬프트 가중치 1,000회, seed 0) P(Δ̄ > 0)·2.5/97.5, **P7**(P6 + imb) 시나리오 평균 Δ 최솟값, H 6개 최솟값, 시나리오별 평균 Δ [반복 최소, 최대]·고침·망침.

## 5. 재현·정합 점검 (R1·R2·R3·R4·R6 중 하나라도 어긋나면 S3가 멈추고 S2에 알림)

| # | 점검 | 기대 | 허용 |
|:-:|---|---|---|
| R1 | v11 M1 / 게이트 뒤 / SK | 0.6342 / 0.6420 / 0.6446 | ±0.0005 |
| R2 | selftest: 모든 fold c = ZERO이면 모든 군 예측 = BASE (SK·G2 경로 682표본, SEL_pre 포함); INV ε 1이면 lp′ = lp; BAY λ 0이면 lp′ = lp | 바뀐 지문 0 | 정확히 (lp ≤ 1e-12) |
| R3 | G2 시뮬레이션 BASE (시나리오, seed)별 BA = `out/v14/H29/sim_runs.csv` `ba_BASE` 682개 | 같음 | ≤ 1e-9 |
| R4 | 누수: fold f 행의 y를 섞어(seed 100 + f) 다시 계산해도 T_f, T_{f,g}(g ≠ f), 고른 c_f가 같음 (SEL·INV·BAY, 5 fold) | 같음 | 정확히 |
| R5 | 1.2 규칙 옮김: 노트북 코드에서 다시 뽑은 R1 3규칙·GUARDS 5개·V31 표지 37개·상수(κ 24, 0.01/0.99, 0.25/2, 1.5, 0.30, 0.60, 80, 0.40, 4, 0.45) = 1.2 표 | 같음 | 다르면 기록하고 노트북 값을 씀(멈추지 않음) |
| R6 | BAY_WA 구현: 노트북 V31 블록을 함수로 그대로 옮긴 참조 구현(`exec`)과 h40lib BAY_WA(λ 1)의 lp′가 같음 (T_full, OOF SK lp 2,699행) | 같음 | ≤ 1e-9 |
| R7 | 1.3 미리 센 값(train 전체 표지 행 수 11개)이 P0-0 표와 같음 | 같음 | 정확히 |

## 6. 커널 준비 (이번 작업은 셀 파일과 점검까지)

- **셀 파일** `analysis_v14/H40_typo/typo_cell.py`: v11 노트북 Sinkhorn 셀 뒤·argmax 앞에 넣을 코드. 커널 안에서 train.csv로 T_full을 세고 c_full 단계를 적용. `CFG["typo40"]` = c_full(군·표지·e_min·ε 또는 λ), `"off"`면 그대로. 로그 줄: test 행 수, 걸린 행 수, argmax가 바뀐 행 수, 표지별 test 출현 수(점수에 영향 없음; 숨은 test 로그는 못 보지만 나중을 위해).
- **셀 점검** `check_cell.py`: 셀 파일을 exec해 m18(2,699행)과 m6·mvar seed 0에서 c_full을 T_full로 모든 행에 적용한 예측이 sim 코드의 같은 계산과 같음(바뀐 지문 0), 작은 test(0·1·2·3·5행)와 3행 smoke(`data/name-that-llm/test.csv`)에서 죽지 않음.
- 노트북 `name_that_llm_v14_H40.ipynb`·커널 push·실행·제출은 **하지 않습니다**. 채택이나 LB 확인 후보가 되면 S2가 S1에 올리고, S1이 정하면 별도 지시로 합니다(H29 LB 확인과 같은 절차).

## 7. 판정 (실행 전 고정, S1 공통 LB 후보 기준 그대로)

| # | 조건 (SEL − BASE) | 기준 |
|:-:|---|---|
| **C1** | SK Δ, P(Δ > 0), Δ > 0 fold | Δ **≥ +0.004**, P **≥ 0.90**, fold **≥ 4/5** |
| **C2 (주)** | G2 경로 P6 Δ̄ | **> 0** (P(Δ̄ > 0)는 함께 보고) |
| **C3** | G2 경로 P7 시나리오 평균 Δ 최솟값 | **≥ −0.003** |

결론 규칙:
- **채택(LB 후보)**: C1·C2·C3 모두 참. → S1에 worker_done으로 후보(c_full, 셀 파일) 보고.
- **보류 + S1 LB 확인 ask**: C1 거짓이지만 아래 넷이 모두 참.
  1. C2·C3 참.
  2. SK Δ ≥ 0, SK 망침 **≤ 3**(2,699행) 그리고 망침 ≤ 고침/3.
  3. 대리 test 핵심 표지 비율 r_core(대리) **≥** r_core(train) (4.4; 숨은 test 비율 대신).
  4. c_full이 INV 계열이면 대리 test 바깥 오탐률 **≤ 0.10** (BAY 계열이면 이 항목은 참으로 봄).
  → 후처리라 OOF로 끝까지 못 가리는 경우(H29와 같은 처리). S1에 `ask`로 LB 확인 여부를 묻습니다.
- **기각**: C2 거짓(Δ̄ ≤ 0), **또는** SK Δ < 0, **또는** SK 망침 > 고침. (nested가 다섯 fold 모두 ZERO를 고르면 SEL = BASE, Δ̄ = 0이라 기각 — "이미 잡혀 있거나 몫 없음".)
- **보류**: 그 밖.
- 함께 보고(판정 안 함): INV·BAY·SEL_pre·INV_R1fix·WA1의 같은 표, P0-1 분기별 위반, 오탐률, 표지 비율, 대리 로짓 참고값.
- 코드·환경 실패로 숫자를 못 내면 판정하지 않고 `failed`로 보고합니다.

## 8. 파일과 비용

| 항목 | 위치 |
|---|---|
| 설계·S3 스펙 (S2) | `analysis_v14/H40_typo/design.md`, `spec_S3.md` |
| 라이브러리 (S3) | `h40lib.py` (표지, 표 T_f·T_{f,g}·T_full, 단계 INV·BAY_WA·BAY_L, nested 선택; `h24lib`·`h31_eval.paired`는 import·복사만) |
| P0 (S3) | `h40_p0.py` → `out/v14/H40/p00_counts.csv`, `p0.json`, `sel.json`, `rates.csv`, `logs/h40_p0.log` |
| G2 test 경로 (S3) | `sim_h40.py` (sim_h29.py 복사) → `out/v14/H40/sim_runs.csv`, `sim_res.json`, `logs/sim_h40.log` |
| 셀 (S3) | `typo_cell.py`, `check_cell.py` → `logs/check_cell.log` |
| 실행 | `run_h40.sh` (단계 `selftest` = R1·R2·R3·R4·R6·R7, `all` = p0 → sim → check_cell) |
| 결과 | `analysis_v14/H40_typo/result.md` (숫자는 로그에서 그대로, 판정은 S2) |

- 파이썬 `.venv/bin/python`. 패키지 설치 없음. GPU 없음. 다른 가설 파일은 import·복사만 하고 고치지 않습니다.
- 비용(추정): SK nested는 후보 22 × 바깥 5 × 안쪽 4, 행 단위라 수 분. G2 시뮬레이션 682표본 × 군 7(SEL_pre만 경로 한 번 더) → 20~40분. 풀 231k행 표지 세기 수 분, 메모리 2~4GB. expq: est_mem_gb 4, est_cores 2, timeout_h 3. 산출물 수 MB.
