# 실험 14-H34 설계: 큰 추정 묶음(n_c ≥ k_big)에서만 묶음 안 부드러운 할당 (H29와 나눠 맡기)

작성: S2 "실험 설계 v14-H34", 2026-12-03. 상위: S1 "가설 제안" (v14, ctx_e33261833b1a). 출처: 자체(H24 V1 관찰). 자원: CPU만.
**실행 전에 쓴 문서입니다. 3~5장의 고정값, 6장(P0), 7장(판정)의 숫자와 규칙은 결과를 본 뒤 바꾸지 않습니다.**
S2는 할당 뒤 값을 하나도 새로 계산하지 않았습니다. 1장의 숫자는 이미 있는 로그(H24 result, EXPERIMENTS 11-H1, H29 result)에서 옮겼습니다.

## 1. 가설과 바꾸는 요소

- 근거(이미 있는 값):
  - H24 참고 대조 V1(v11 BASE 최종 점수 뒤 묶음마다 Hungarian, 정원 ⌈n/18⌉, 모든 묶음): m18 G2 경로 **+0.0982**(P 1.000, 고침 387 / 망침 122), m6 +0.0064, m3 +0.0010 (H24 result 1장).
  - 11-H1(v10 기준, 모든 묶음): V1 m12 +0.0464, mvar +0.0596, 그러나 merge_m9_f0.3 −0.0131, merge_m9_f0.5 −0.0371, iid −0.1556. 부드러운 V5(상한 Sinkhorn)는 merge_m9_f0.3 +0.0041, merge_m9_f0.5 −0.0007로 덜 다침. 탐색 제출 V3(크기 6~18, 거리 ≤ 0.8) Public LB 0.607(v10 0.608).
  - H29(작은 묶음 n_i ≤ 9 스칼라 밀어내기): G2 경로 Δ̄ +0.0038, ALLK(크기 제한 없음)는 P7 최솟값 −0.0015 — 크기 조건이 큰 묶음을 지켰음.
- 가설: test 묶음은 대부분 작다고 추정하지만, **추정 크기 n_c ≥ k_big인 묶음에서만** 묶음 안 할당을 켜면, 큰 묶음이 있을 때 이득을 얻고 없을 때는 손해가 없다. 할당은 **부드러운 판**(묶음 안 상한 Sinkhorn, 라벨당 질량 ≤ ⌈n_c/18⌉, 온도 τ)으로 해서 "큰 묶음이 사실 두 프롬프트가 섞인 것"일 때 피해를 줄인다. 비교로 딱딱한 판(Hungarian)도 잰다.
- 바꾸는 요소는 **v11 test 후처리 맨 끝(G2 → Sinkhorn 뒤, argmax 앞)의 묶음 안 할당 한 단계**입니다. 세 분기, 분기별 온도, 블렌드 0.6 / 0.2 / 0.2, 회사 게이트, G2 γ(n_c), Sinkhorn(ρ 0.35, 10회, 감쇠 0.5, 지문 200개 이상), 묶음 추정(`fast_clusters`, 거리 0.9)은 v11 그대로입니다.
- 이전 시도와 다른 점: 11-H1은 모든 묶음(크기 2 이상)에 켰고 크기 조건과 τ가 없었습니다. H29는 작은 묶음(≤ 9)만, 게이트 뒤·G2 앞 스칼라 보정입니다. H34는 k_big ∈ {12, 15, 18}이라 **H29와 겹치는 지문이 없습니다**(n ≤ 9 대 n ≥ 12).
- 주 지표: 묶음 정보가 없는 SK(게이트 → Sinkhorn)는 이 단계로 변하지 않습니다(묶음 크기 1). 그래서 SK 문턱 대신 **G2 test 경로 시뮬레이션**이 주 지표입니다(H29와 같은 처리, 7장).
- 기대(추정): docs/11대로 test 묶음이 작으면 test에서 켜지는 묶음이 거의 없어 LB 이득은 0에 가깝습니다. 이 가설의 몫은 "큰 묶음이 있을 때를 손해 없이 대비"입니다.

## 2. 기준

| 항목 | 값 | 출처 |
|---|---|---|
| v11 M1 / 게이트 뒤 / 게이트 + Sinkhorn(SK) OOF BA | 0.6342 / 0.6420 / 0.6446 | H24·H29 result R1 |
| G2 test 경로 BASE·H29 SEL (새 난수 `h29_`, 시나리오·seed별) | `out/v14/H29/sim_runs.csv` `ba_BASE`, `ba_SEL` (682개) | H29 result 2장 |
| G2 test 경로 BASE (옛 난수) | `out/v12/H12/sim_runs.csv` `ba_BASE` (302개) | H29 R3 |
| H29 SEL fold별 (k, a) | k9 a3 / k9 a3 / k9 a1.5 / k9 a2.5 / k9 a3 (`out/v14/H29/sel_d0.json` `picks.SEL`) | H29 result 6장 |

## 3. 할당과 선택 (실험 전 고정)

### 3.1 식
표본의 게이트 뒤 점수 G(행 × 18, `h24lib.load_all()`의 `G`)와 추정 묶음 cl(표본 text로 `fast_clusters(…, 0.9)`, merge 시나리오는 merge 적용 뒤)이 있을 때:
1. L = `h24lib.path_lp(G, cl)` (G2 중심화 → 지문 200개 이상이면 Sinkhorn). **BASE 예측 = argmax L.**
2. 묶음 c의 크기 n_c(merge 뒤). **n_c ≥ k_big인 묶음만** 할당합니다. 나머지 지문은 argmax L 그대로.
3. 부드러운 판 (SOFT, 후보 (k_big, τ)): cap_c = ⌈n_c / 18⌉, Q_c = `capped_sinkhorn(L_c / τ, cap_c, 50)` (`analysis_v11/H1_assign/assign_cell.py` 함수 그대로: 행 정규화와 "열 합이 cap을 넘는 열만 cap으로 줄이기"를 50회 번갈아), 예측 = argmax Q_c.
4. 딱딱한 판 (HARD, 후보 k_big): 예측 = `hungarian_capped(L_c, cap_c)` (같은 파일, 11-H1 V1과 같은 함수).
- 확인: SOFT(k_big 2, τ 1) = 11-H1 V5(`variant_pred("V5", L, G, cl, texts)`), HARD(k_big 2) = 11-H1 V1이어야 합니다(R5).
- fold별 매개변수: 지문 i에는 그 점수 출처 src_i의 fold f의 (k_big, τ)_f를 씁니다. 할당은 묶음 단위라, **서로 다른 매개변수마다 표본 전체에 할당을 한 번씩 계산하고, 지문 i는 자기 fold 매개변수로 계산한 예측을 가져갑니다.** 할당은 라벨을 쓰지 않으므로 다른 fold 지문이 같은 묶음에 있어도 누수가 아닙니다(R4).

### 3.2 후보 (순서 = 동률일 때 우선순위, 보수적인 것 먼저)
- **SOFT 군 (판정군 SEL)**: ZERO(할당 없음 = BASE) + k_big ∈ **{12, 15, 18}** × τ ∈ **{0.5, 1, 2}** → 10개. 순서: ZERO, 그다음 τ 큰 것 먼저(2 → 1 → 0.5), 같은 τ에서 k_big 큰 것 먼저(18 → 15 → 12).
- **HARD 군**: ZERO + k_big ∈ {18, 15, 12} (이 순서) → 4개.
- **SOFT_ALL 군(진단)**: ZERO + (k_big 2, τ) τ ∈ {2, 1, 0.5} → 4개 (크기 조건 없음, 11-H1 V5 계열).
- (τ < 1은 Hungarian 쪽으로, τ > 1은 BASE 쪽으로 부드러워집니다. τ 격자는 V5(τ 1)를 가운데에 둡니다.)

### 3.3 nested 선택 (바깥 5 fold = `analysis_v4/oof_v4.npz` fold, 프롬프트 30개씩)
- 바깥 fold f마다, 학습 표본(3.4) 각각에 후보 c를 적용한 test 경로 예측을 만들고 **fold ≠ f 지문만** 모아 학습 시나리오 s별 BA_s(c)(그 시나리오 표본 10개의 해당 지문을 이어 붙인 BA)를 냅니다. Δ_s(c) = BA_s(c) − BA_s(ZERO).
- **선택 규칙(제약 있는 평균 최대)**: 가능한 후보 = min_s Δ_s(c) **≥ −0.002**인 후보(ZERO는 늘 가능). 그중 **mean_s Δ_s(c)가 가장 큰 후보**(동률이면 3.2 순서 앞). → (k_big, τ)_f.
  - 이유: m18·m12의 큰 이득이 평균을 지배해 묶음 틀림 시나리오 손해를 덮지 않게, 판정 C3·C4(7장)를 선택 단계에 미리 반영합니다. −0.002는 판정 문턱(−0.003·0)보다 조금 엄격하게 둔 값입니다.
- HARD·SOFT_ALL 군도 같은 규칙으로 고릅니다. 진단 SEL_nc는 SOFT 후보에서 **제약 없이** mean_s Δ_s 최대를 고릅니다(제약의 몫).
- 커널용 (k_big, τ)_full: fold 제한 없이 같은 규칙. 판정에 안 씁니다.
- 기록: fold별 후보 J 표(후보마다 학습 시나리오별 Δ_s, mean, min, 가능 여부), 고른 값, (k_big, τ)_full.

### 3.4 표본
- 만드는 법(`sub_m`, `plain`, `with_merge`, `with_dup`, imb, iid)은 `analysis_v14/H29_small_push/sim_h29.py`(= sim_h24.py)와 같습니다. 학습 표본의 merge는 `with_merge(rows, PROMPT, rng, f)` 방식(`h24lib.Sampler.with_merge`)입니다.
- **학습(선택) 표본**: 시나리오 11개 **m18, m12, m9, m6, m3, m2, mvar, merge_m9_f0.1, merge_m6_f0.3, merge_m9_f0.3, merge_m12_f0.3**, seed 0~9 (m18은 결정적이라 1개) → 101표본. 난수 `default_rng([crc32("tr34_" + 이름), seed + 1000·draw])`. **draw 0이 본 선택**, draw 1·2는 선택 잡음 측정용.
- **평가 표본**: **H29와 같은 새 난수** `default_rng([crc32("h29_" + 이름), seed])`, seed 0~39 (R 40; m18·merge_m18_f0.3은 R 1). H29와 같은 시나리오는 표본이 같아 H29와 짝지어 비교됩니다(R8). 새 시나리오 3개(5.1)는 같은 규칙의 새 이름이라 새 표본입니다.

## 4. 군 (실험 전 고정)

경로: 점수 → (H29 보정, 해당 군만) → G2 → Sinkhorn(200 이상) → (할당, 해당 군만) → argmax.

| 군 | 할당 | 역할 |
|---|---|---|
| **BASE** | 없음 (v11) | 기준 |
| **SEL** | SOFT, nested (k_big, τ)_f, draw 0 | **판정군** |
| HARD | Hungarian, nested k_big_f | 비교: 딱딱한 판 |
| SOFT_ALL | SOFT k_big 2, nested τ_f | 진단: 크기 조건의 몫 |
| V1 | HARD k_big 2 (= H24 V1, 11-H1 V1) | 참고 |
| SEL_nc | SOFT, 제약 없는 선택 | 진단: 선택 제약의 몫 |
| SEL_d1 / SEL_d2 | draw 1 / 2로 고른 SOFT | 선택 잡음 |
| SEL_or / BASE_or | SEL과 같은 (k_big, τ)_f / 할당 없음, 묶음 = 참 prompt_id(merge 없음)로 G2·n_c·할당 | 진단: 묶음 추정 오차 몫 |
| **H29** | H29 보정(fold별 k9, a = 2장 값) → G2 → Sinkhorn, 할당 없음 | H29 단독 (R8: H29 csv `ba_SEL`과 같아야 함) |
| **H29+SEL** | H29 보정 → G2 → Sinkhorn → SEL과 **같은** (k_big, τ)_f 할당 (다시 고르지 않음) | H29와 합친 판 |

## 5. 지표

### 5.1 G2 test 경로 시뮬레이션 (주)
- `analysis_v14/H29_small_push/sim_h29.py`를 **복사해** 군을 4장으로 바꿉니다. 시나리오 = H29의 19개 + **새 3개**: `merge_m6_f0.1`, `merge_m12_f0.1`, `merge_m12_f0.3` (`with_merge(plain(sub_m(rng, m)), rng, f)`). 합친 묶음 크기가 6+6 = 12, 9+9 = 18, 12+12 = 24라 k_big 12·15·18 각각을 시험합니다.
- 시나리오 그룹:

| 그룹 | 시나리오 | 쓰임 |
|---|---|---|
| P (7) | m18, m12, m9, m6, m3, mvar, imb | P6 = 앞 6개(Δ̄), P7 = 7개 |
| H (6, H29와 같음) | m2, merge_m18_f0.3, merge_m9_f0.1, dup_f0.25, merge_m6_f0.3, merge_m3_f0.3 | 판정 |
| **W (묶음 틀림, 7)** | merge_m6_f0.1, merge_m9_f0.1, merge_m12_f0.1, merge_m6_f0.3, merge_m9_f0.3, merge_m12_f0.3, merge_m18_f0.3 | **W0.3** = f0.3 네 개, W0.1 = f0.1 세 개 |
| 판정 전체 (17) | P ∪ H ∪ W | C4 |
| S (스트레스, 5) | m1, merge_m9_f0.5, dup_f1.0, dup_m6_f0.5, iid | 판정 안 함 (iid = 묶음 안 라벨 중복, 할당 전제 위반) |

- 시나리오별: 평균 BA, 평균 Δ(군 − 짝) [반복 최소, 최대] Δ>0 반복 비율, 반복 평균 바뀐 지문·고침·망침, **켜진 지문 비율**(n_c ≥ k_big_fold인 지문 / 전체), **켜진 묶음 중 참 프롬프트가 둘 이상 섞인 묶음 비율**. m18·merge_m18_f0.3은 프롬프트 150개 paired bootstrap 1,000회 구간(참고).
- 그룹 값 (H29 sim과 같은 방식): **P6 Δ̄**와 bootstrap(프롬프트 가중치 1,000회, seed 0) → P(Δ̄ > 0), 2.5/97.5 백분위수. **P7 최솟값**, **H 6개 최솟값**, **W0.3 최솟값**, W0.1 최솟값, **판정 전체 17개 최솟값**.
- 짝: SEL·HARD·SOFT_ALL·V1·SEL_nc·SEL_d1·SEL_d2·H29·H29+SEL − BASE, SEL_or − BASE_or, **H29+SEL − H29**, SEL − HARD, SEL − SOFT_ALL.
- 바뀐 지문 쌍별(정답, BASE → SEL) 상위 10개: m12·mvar·merge_m9_f0.3·merge_m12_f0.3 반복 합. 라벨별 recall Δ(SEL − BASE): 같은 네 시나리오 반복 평균.

### 5.2 옛 표본 (참고, 판정 안 함)
- 옛 난수(`crc32(이름)`, seed 0~19, 원래 17시나리오)로 같은 군. R3(BASE 302개) 확인과 m12·mvar·merge_m9_f0.3 SEL − BASE 비교.

### 5.3 m 18 OOF (참고)
- 2,699행, 묶음 197개. SEL·HARD − BASE Δ [95% 구간] P(Δ>0), fold별 Δ, 고침/망침 (5.1 m18 값과 같아야 함).

## 6. P0 (CPU, ≤ 1시간)

내는 것: 3.3 nested 선택(draw 0) → 평가 표본 **P6(m18, m12, m9, m6, m3, mvar) + W0.3(merge_m6_f0.3, merge_m9_f0.3, merge_m12_f0.3, merge_m18_f0.3)**에서 BASE·SEL·HARD. P6 Δ̄(bootstrap 없이 평균만)와 W0.3 시나리오별 평균 Δ.

| # | 조건 (SEL − BASE) |
|:-:|---|
| P0-a | W0.3 네 시나리오 평균 Δ의 최솟값 **< −0.003** |
| P0-b | P6 Δ̄ **≤ 0** |

- **P0-a 또는 P0-b가 참이면 중단하고 기각**합니다. 다섯 fold 모두 ZERO를 고르면 Δ̄ = 0이라 P0-b가 참(기각: 안전한 설정을 못 찾음)입니다.
- 로그 끝에 `P0 통과` 또는 `P0 거짓`. 통과하면 같은 작업에서 5.1 전체로 넘어갑니다.

## 7. 판정 (P0 통과 뒤, 실행 전 고정)

test 후처리라 SK 문턱 대신 아래를 씁니다(H29와 같은 처리).

| # | 조건 (SEL − BASE) | 기준 |
|:-:|---|---|
| **C2 (주)** | G2 경로 P6 Δ̄, P(Δ̄ > 0) | Δ̄ **> 0**, P **≥ 0.90** |
| **C3** | P7 시나리오 평균 Δ 최솟값 | **≥ −0.003** |
| **C4** | 판정 전체 17개(P ∪ H ∪ W) 시나리오 평균 Δ 최솟값 | **≥ 0** (원값 > −0.00005, 즉 넷째 자리 반올림 0 이상) |

결론 규칙:
- **채택(LB 후보)**: P0 통과, C2·C3·C4 모두 참.
- **기각**: P0 거짓, **또는** C2 Δ̄ ≤ 0, **또는** P(Δ̄ > 0) < 0.70, **또는** W0.3 최솟값 < −0.003.
- **보류**: 그 밖.
- **H29와 합친 판** (판정과 별도로 같은 표로 보고): H29+SEL − BASE와 **H29+SEL − H29**의 C2·C3·C4 값. LB 후보 구성은 이렇게 미리 정합니다: SEL이 채택이고 H29+SEL − H29도 C2·C3·C4가 모두 참이면 "H29+H34", H29+SEL − H29가 하나라도 거짓이면 "v11+H34 단독". 어느 것을 LB로 볼지(H29 LB 결과 포함)는 S1이 정합니다.
- 함께 보고(판정 안 함): HARD·SOFT_ALL·V1·SEL_nc·SEL_d1·SEL_d2·SEL_or(− BASE_or)의 같은 표, SEL draw 0·1·2의 Δ̄·W0.3 최솟값 범위, 5.2·5.3, 켜진 지문 비율.
- 코드·환경 실패로 숫자를 못 내면 판정하지 않고 `failed`로 보고합니다.

## 8. 재현·정합 점검 (하나라도 어긋나면 S3가 멈추고 S2에 알림)

| # | 점검 | 기대 | 허용 |
|:-:|---|---|---|
| R1 | v11 M1 / 게이트 뒤 / SK | 0.6342 / 0.6420 / 0.6446 | ±0.0005 |
| R2 | selftest: 모든 후보를 ZERO로 두면 할당 군(SEL·HARD·SOFT_ALL·SEL_nc·SEL_d1·SEL_d2) = BASE, SEL_or = BASE_or, H29+SEL = H29 (바뀐 지문 0; P0·sim 둘 다) | 0 | 정확히 |
| R3 | 옛 난수 모드 BASE (시나리오, seed)별 BA = `out/v12/H12/sim_runs.csv` `ba_BASE` 302개 | 같음 | ≤ 1e-9 |
| R4 | nested 누수: fold f 지문 y를 무작위로 섞어(seed 100 + f) 다시 골라도 (k_big, τ)_f가 같음 (SEL·HARD·SOFT_ALL·SEL_nc, 5 fold) | 같음 | 정확히 |
| R5 | m18 표본에서 SOFT(2, τ 1) 예측 = 11-H1 `variant_pred("V5", L, G, cl, texts)`, HARD(2) = `variant_pred("V1", …)` | 같음 | 바뀐 지문 0 |
| R6 | 순서 무관: m18 표본 행 순서를 섞어(seed 0) 계산한 SEL 예측을 되돌린 값 = 원래 값 | 같음 | 정확히 |
| R7 | 크기 제한: 모든 평가 표본에서 SEL이 바꾼 지문은 모두 n_c ≥ k_big_{fold(i)} | 참 | 어긋난 지문 0 |
| R8 | H29와 같은 19시나리오에서 BASE·H29 군의 (시나리오, seed)별 BA = `out/v14/H29/sim_runs.csv` `ba_BASE`·`ba_SEL` 682개 | 같음 | ≤ 1e-9 |

## 9. 커널 준비 (이번 작업에서는 셀 파일과 점검까지만)

- **할당 셀 파일** `analysis_v14/H34_big_soft/assign34_cell.py`: 노트북 셀 32(Sinkhorn) 뒤에 넣을 코드. `hungarian_capped`·`capped_sinkhorn`(11-H1 함수 복사), 3.1 할당 함수, `CFG`의 `assign34_k`·`assign34_tau`·`assign34_mode`("soft"/"off").
  - **묶음 크기 분포 로그 줄(점수에 영향 없음)**: test 추정 묶음 수, 크기 구간별 묶음 수와 지문 수(1, 2~3, 4~6, 7~9, 10~11, 12~14, 15~17, 18, 19 이상), n_c ≥ 12·15·18인 지문 수, 할당이 바꾼 지문 수를 출력합니다. `assign34_mode="off"`여도 분포 줄은 출력합니다.
  - 주의(추정): 숨은 test는 제출 때만 돌고 그 로그는 우리가 보지 못합니다. 로컬·공개 test는 3행이라 분포를 알 수 없습니다. 그래서 이 줄은 나중에 볼 수 있는 경로가 생길 때를 위한 것이고, 이번 판정에는 쓰지 않습니다.
- **셀 점검** `check34_cell.py`: 셀 파일을 exec해 m18(2,699행)과 merge_m12_f0.3·mvar seed 0에서 (k_big, τ)_full을 모든 지문에 적용한 예측이 sim 코드 예측과 같음(바뀐 지문 0), 작은 test(0·1·2·3·5행)에서 죽지 않음, 분포 줄 출력 확인.
- 노트북 `name_that_llm_v14_H34.ipynb`·`kernel/` 폴더·커널 push·실행·제출은 **하지 않습니다**. 채택되면 S2가 worker_done으로 후보를 올리고, S1이 정하면 별도 스펙으로 합니다(H29 LB 확인과 같은 절차).

## 10. 파일과 비용

| 항목 | 위치 |
|---|---|
| 설계·S3 스펙 (S2) | `analysis_v14/H34_big_soft/design.md`, `spec_S3.md` |
| 라이브러리 (S3) | `h34lib.py` (3.1 할당, 후보, 학습 표본, nested 선택; `h24lib`·`h29lib`·11-H1 `assign_cell`·`common`은 import만) |
| 선택·P0 (S3) | `h34_p0.py` → `out/v14/H34/sel_d{0,1,2}.json`, `h34_p0.json`, `logs/h34_p0.log` |
| G2 test 경로 (S3) | `sim_h34.py` (sim_h29.py 복사) → `out/v14/H34/sim_runs.csv`, `sim_res.json`, `logs/sim_h34.log` |
| 셀 (S3) | `assign34_cell.py`, `check34_cell.py` → `logs/check34_cell.log` |
| 실행 | `run_h34.sh` (단계 `selftest` = R2·R3, `all` = p0 → P0 통과일 때만 sim(새) → sim `--oldseed` → check34_cell) |
| 결과 | `analysis_v14/H34_big_soft/result.md` (숫자는 로그에서 그대로, 판정은 S2) |

- 파이썬 `.venv/bin/python`. 패키지 설치 없음. GPU 없음. H24·H29·11-H1 파일은 import·복사만 하고 고치지 않습니다.
- 비용(추정): BASE 경로 L은 표본마다 한 번(할당 후보와 무관)이라 선택이 가볍습니다. 학습 표본 101개 × draw 3, 평가 22시나리오 × R 40 × 군 12개(H29 보정 경로 한 번 더) → 20~40분. expq: est_mem_gb 3, est_cores 2, timeout_h 3. 산출물 수 MB.
