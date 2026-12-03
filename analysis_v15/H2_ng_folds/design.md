# 실험 설계 v15-H2: n-gram test 점수도 fold SVC 5개 평균으로

S2 "실험 설계 v15-H2" (dispatch ctx_48eb3ca28708), 2026-12-04. 상위 S1 ctx_e33261833b1a.
출처: v14-H41(LoRA test 로짓 full → fold 5개 평균, Public LB 0.610 → 0.615). 같은 기제를 n-gram 분기에 적용합니다.

## 1. 가설

v15는 n-gram test 점수를 train 전체 + 풀 표본으로 맞춘 SVC 1개(`full`)에서 가져옵니다. 온도(n-gram 0.2)·블렌드·게이트·G2·Sinkhorn은 fold SVC의 OOF에 맞춘 값입니다. test 점수도 그 fold SVC 5개의 평균으로 바꾸면 보정이 맞는 쪽이라 LB가 오른다는 가설입니다.

- 바꾸는 요소 하나: **n-gram 분기 test 점수 출처** (새 설정 `CFG["ngram_test"]`: `"full"` → `"folds"`).
- 그대로: LoRA(v15, `lora_test="folds"`), DeBERTa H4(full), 블렌드 0.6/0.2/0.2, 온도, 회사 게이트, G2 γ(n_c), Sinkhorn ρ 0.35. OOF는 한 자리도 바뀌지 않습니다.
- 기준: v15 = 커널 `blkbeansoymilk/name-that-llm-v14-h41` v1 (ref 59304215), **Public LB 0.615**, 게이트 뒤 OOF 0.6427, SK 0.6446.

## 2. P0-0 조사 결과 (비용 0, 이 설계에서 끝냄)

근거: `name_that_llm_v14_H41.ipynb` 셀 8·14·16, 커널 로그 `out/v14/H41/kernel_out/name-that-llm-v14-h41.log`, `analysis_v8/verify_v8.py`·`analysis_v8/logs/verify_ngram_local.log`.

### 2.1 fold SVC와 full SVC가 쓰는 데이터

| 항목 | fold SVC 5개 | full SVC |
|---|---|---|
| 풀 표본 | `ng_pool = sample_pool(5000)` **한 번**(seed 0) 뽑은 88,107행. 모든 fit이 같은 `X_pool`·`w_pool`을 씀 | 같은 88,107행 |
| TF-IDF 어휘 | 풀 표본에만 맞춤(한 번). train·test는 transform만 | 같음 |
| train 행 (가중치 12) | fold의 학습 쪽 약 2,160행 | 2,699행 전부 |
| 문체 블록 표준화 통계 | 그 fold 학습 쪽 train 행 | train 전체 |
| 쓰임 | OOF만 만들고 버림 | test 점수 (`ng_test`) |
| 온도 0.2·블렌드·게이트를 맞춘 대상 | 이 모델들의 OOF | 맞춘 적 없음 |

- fold마다 풀 표본은 **같습니다**(코드 확인). fold SVC끼리, 그리고 full과 다른 것은 train 행 약 540개(가중치 12)와 문체 통계뿐입니다.
- 가중치 합으로 보면 풀 88,107 : train 25,920(fold) / 32,388(full)입니다. 학습 데이터 대부분이 같아 점수가 크게 달라지지 않을 것으로 봅니다(추정). LoRA(Stage 2 데이터 전부가 train)보다 차이가 작을 것입니다(추정).
- LinearSVC는 선형이라 fold 5개 점수 평균은 가중치를 평균한 모델 1개와 거의 같습니다(문체 통계만 fold마다 조금 다름). "앙상블 효과"는 작고, 남는 것은 "OOF를 만든 모델과 같은 종류"라는 점입니다(추정).
- fold SVC 5개는 OOF 때문에 이미 맞춥니다. **추가 학습 비용은 없습니다**(fold마다 test 행 `decision_function` 한 번).

### 2.2 대리 test 행과 풀 표본

- 대리 집합(`out/v14/H41/proxy/h41_proxy.parquet`, 2,700행, 라벨 18 × 150, 프롬프트 978개)은 고정 풀 `data/open-pool/ntl_open_pool.parquet`에 없는 id이고, 정규화 본문 sha1이 고정 풀·train에 없는 행입니다(`analysis_v14/H41_test_folds/make_proxy.py`, H41 design 4.1).
- 커널 풀은 231,036행(로그 `Open Pool: 231,036개 지문`), 서버 고정 풀도 231,036행(parquet 메타)입니다. 풀 표본은 이 풀에서 뽑으므로 대리 행은 **구성상 풀 표본에 없습니다**. S3이 실행 안에서 id와 sha1로 직접 확인합니다(R0-2).
- 한계: 대리 행은 풀 계열 출처입니다. n-gram의 풀 부분(두 판에서 같음)이 점수를 주로 정하는 분포라, train 행 차이의 효과가 대회 test보다 작게 보일 수 있습니다(추정). 그래서 train 분포 모사(P0-c)를 참고로 함께 잽니다.

### 2.3 서버 CPU에서 되는가

- 됩니다. `analysis_v8/verify_v8.py ngram`이 같은 셀을 로컬 CPU로 돌렸습니다: 총 32.5분, 최대 메모리 8.2GB(벡터화 + SVC 6번).
- 로컬과 커널은 환경이 달라 값이 조금 다릅니다. 로컬 n-gram OOF BA 0.5012, 커널 0.5016. 두 OOF의 1순위 일치 0.9963, 상관 0.999993, 최대 절대 차이 0.0205(`out/pool/ngram_oof_n5000_bal.npz` vs `out/v14/H41/kernel_out/oof_v10.npz`, 이 설계에서 계산).
- 그래서 P0는 **두 판 모두 로컬에서 맞춘 SVC**로 비교합니다(같은 환경). 커널 값과의 차이는 따로 적습니다.
- 로컬 fold 분할은 커널과 다르므로 커널이 저장한 fold(`ntl_lora_v9_oof.npz` 키 `fold`)를 씁니다(`h41lib.load_base`와 같음). LinearSVC에 `random_state`가 없어 fit 순서가 시드를 정합니다. 셀 14(검증 셀)를 먼저 그대로 실행합니다(`verify_v8.py`와 같은 순서).

## 3. 이 가설의 지표가 OOF로 안 되는 이유

test 점수 출처는 OOF에 들어가지 않습니다. 게이트 + Sinkhorn OOF와 G2 test 경로(Δ̄, P7)는 구성상 v15와 똑같습니다(Δ = 0). v14 규칙 'G2 test 경로 Δ̄ > 0, P7 ≥ −0.003'은 적용할 수 없습니다. H41처럼 **대리 test 집합**으로 두 판의 차이를 봅니다.

## 4. P0 (서버 CPU, 커널 없이)

### 4.1 P0-a: n-gram 점수 만들기 (expq cpu, 무거운 작업)

노트북 셀 8·10·14·16을 로컬에서 그대로 실행합니다(커널 fold로 바꿈). test는 공개 3행, 대리는 2,700행입니다. 저장할 점수:

| 키 | 정의 | 행 |
|---|---|---|
| `ng_full` | train 전체 + 풀 표본 SVC 1개 (v15 방식) | 대리 2,700, test 3 |
| `ng_folds` [5, N, 18] | fold SVC 5개 각각 | 대리 2,700, test 3 |
| `ng_full_c0` | full SVC를 같은 데이터로 **한 번 더** 맞춘 것 (같은 조건 재실행 대조 C0) | 대리 2,700, test 3 |
| `oof_ng` | 로컬 n-gram OOF | train 2,699 |

- 산출물 `out/v15/H2/p0/h2_ng_local.npz`. 풀 표본 id 목록과 sha1 겹침 수도 로그에 남깁니다.
- 비용: 벡터화 약 5분 + SVC 7번(fold 5, full 2) ≈ 35~45분, 최대 메모리 약 8.5GB (추정, 2.3 실측에서). expq `cpu`, `est_mem_gb` 9.5, 혼자 돕니다.

### 4.2 P0-a 점검 (R0, 하나라도 틀리면 S2에 escalation)

| 점검 | 기준 |
|---|---|
| R0-1 풀 공유 | 풀 표본 88,107행, 라벨별 수가 커널 로그와 같음(`[5000, …, 3541, …, 4566, …]`). fit 7번이 같은 `X_pool`을 씀(코드) |
| R0-2 대리 누수 없음 | 대리 id ∩ 풀 표본 id = 0, 대리 정규화 sha1 ∩ (풀 표본 ∪ train) sha1 = 0. 겹치면 그 행을 빼고 수를 적음. 뺀 뒤 대리 행 ≥ 1,000 |
| R0-3 로컬 재현 | 로컬 n-gram OOF BA가 0.5012 ± 0.002. 커널 OOF와 1순위 일치 ≥ 0.99. 대리 `ng_full`(로컬)과 커널 `ng`(`h41_proxy_logits.npz`)의 1순위 일치 ≥ 0.98 (값·상관·최대 차이 기록) |
| R0-4 경로 재현 | 커널 `ng` + `lora_folds.mean(0)` + `deb`로 돌린 대리 경로 끝 BA가 H41 P0-b의 H41 판 0.5707과 같음(소수 넷째 자리) |

### 4.3 P0-b: 대리 test 경로 비교 (CPU, 가벼움)

H41 `p0b.py` 방식 그대로입니다. 노트북 셀 24·26·30·32를 exec합니다(`h41lib.run_path`). OOF는 커널 OOF, 온도는 셀이 OOF로 다시 고른 값(0.2·1·1 확인), 게이트는 train OOF 전체로 맞춤, G2는 대리 본문 군집, Sinkhorn 적용. LoRA = `lora_folds.mean(0)`, DeBERTa = `deb`(둘 다 `out/v14/H41/kernel_out/h41_proxy_logits.npz`). n-gram만 바꿉니다.

| 판 | n-gram 대리 점수 | 뜻 |
|---|---|---|
| **V15** | 로컬 `ng_full` | 기준 |
| **H2** | 로컬 `ng_folds.mean(0)` | 가설 |
| C0 | 로컬 `ng_full_c0` | 같은 조건 재실행 (SVC 재적합 잡음) |
| K | 커널 `ng` | 환경 차이 (= H41 P0-b의 H41 판) |
| F0~F4 | 로컬 `ng_folds[k]` | fold 모델 하나씩 (참고) |

| 지표 | 정의 | 쓰임 |
|---|---|---|
| D_path | 경로 끝(블렌드 → 게이트 → G2 → Sinkhorn) 1순위가 H2와 V15에서 다른 대리 행 비율 | **정보 문턱** |
| D_path(C0) | C0와 V15의 같은 값 | **잡음 문턱** |
| ΔBA_path | 대리 BA(있는 라벨의 recall 평균) H2 − V15. 프롬프트(`prompt_key`) 단위 paired bootstrap 2,000회, 95% 구간, P(Δ > 0) | **제출 조건** |
| 고침 / 망침 | 1순위가 바뀐 행 중 H2만 맞음 / V15만 맞음 / 둘 다 틀림 | 함께 적음 |
| 단계별 | n-gram 단독, 블렌드, 게이트, G2, 끝의 D와 BA | 서술 |
| n-gram 단독 | `ng_full` vs `ng_folds.mean(0)`: 점수 상관(펼친 Pearson, 행별 Spearman 평균), **1순위 불일치율 D_ng**, 대리 BA. fold 하나 vs fold 평균, fold 둘씩, full vs fold 하나의 1순위 일치 | 요청 항목 |
| 보정 | n-gram 단독(T = 0.2): 평균 엔트로피, 평균 최대 확률, NLL, 평균 점수 노름. fold 하나 / fold 평균 / full을 OOF와 비교 | 기제(보정 어긋남)가 있는지 서술 |
| 환경 | K − V15의 D_path·ΔBA_path | 로컬·커널 차이 크기 |
| 3행 | 공개 test 3행: n-gram 단독 1순위 변화 수, 경로 끝 1순위 변화 수(V15 → H2) | 요청 항목 |
| 라벨·출처 | 경로 끝 예측 라벨 수 최소·최대, 출처별 D·BA | 서술 |

### 4.4 P0-c: train 분포 모사 (참고, **판정에 쓰지 않음**)

대리 집합이 풀 계열이라 넣는 보조 측정입니다. train 2,699행에서 fold k를 test로 봅니다.

- A ("가진 train 전부로 맞춘 1개" 역할): fold k를 뺀 4개 fold로 맞춘 SVC = 표준 OOF 점수(로컬 `oof_ng`).
- B ("fold 평균" 역할): 그 4개 fold 중 하나씩 더 뺀 SVC 4개(각 3개 fold로 학습)의 fold k 점수 평균.
- 5 × 4 = 20번 fit, 약 80~100분, 최대 8.5GB(추정). expq `cpu` 따로 한 건.
- 평가: `analysis_v11/H4_deb_stage1_ep2/h4_eval.py`의 블렌드·게이트·Sinkhorn에 `oof_ng`만 A/B로 바꿔 넣습니다(LoRA·DeBERTa OOF는 커널 OOF, 온도 0.2·1·1 고정). 블렌드, 게이트 뒤, 게이트 + SK의 D·BA·Δ(프롬프트 단위 bootstrap), 고침/망침.
- 읽을 때 주의: B의 모델은 A보다 train이 25% 적습니다(1,620 vs 2,160행). 실제(2,160 vs 2,699, 20% 적음)보다 B에 불리합니다. 게이트는 판마다 다시 맞춥니다. 그래서 부호가 음수여도 기각 근거로 쓰지 않고, D의 크기(대회 분포에서 얼마나 바뀌는가)를 주로 봅니다.
- P0-c는 제출 조건을 막지 않습니다. P0-b가 끝나면 S3은 P0-c를 큐에 넣고 다음 단계로 갑니다.

## 5. P1 커널과 제출

- 노트북 `name_that_llm_v15_H2.ipynb` = `name_that_llm_v14_H41.ipynb`(고치지 않음) + 머리말 한 줄 + `CFG["ngram_test"]="folds"` + 셀 16 변경. 그 밖은 글자 그대로. 생성 스크립트가 기준 노트북과의 코드 줄 단위 비교를 출력합니다.
  - 셀 16: fold 루프에서 그 fold SVC의 test 점수를 함께 계산해 모읍니다. `ngram_test="folds"`이면 `ng_test = 평균`, `"full"`이면 지금과 같음. 로그에 `n-gram 테스트 점수: fold SVC 5개 평균`을 찍습니다. OOF 계산 순서와 값은 그대로여야 합니다.
  - full SVC도 지금처럼 맞춥니다(채점 재실행 포함, 분기 없음). `h2_test_logits.npz`(키 `ng_full`, `ng_folds`, `ids`)에 저장합니다.
  - 대리 행(커밋 실행에서만, H41 조건 그대로): n-gram의 `ng_full`·`ng_folds`만 `h2_proxy_logits.npz`에 저장합니다. **LoRA·DeBERTa 대리 로짓은 다시 계산하지 않습니다**(H41 커널 출력에 있고 모델이 같음. Kaggle GPU 약 26분 절약).
- 비공개 커널 `blkbeansoymilk/name-that-llm-v15-h2`. 메타데이터는 `analysis_v14/H41_test_folds/kernel/kernel-metadata.json` 바탕(id·title·code_file만 바꿈, `"is_private": true`).
- 시간 추정: v11 커밋 실행 32.0분과 비슷(추정). expq `timeout_h` 8 (Kaggle GPU 대기 포함).
- **Kaggle GPU 커널과 제출은 S1이 정합니다.** P0가 6.1을 지나면 S2가 S1에 숫자를 붙여 올리고, 승인 뒤에 커널·제출을 냅니다.

### 5.1 제출 전 점검 (커널 출력으로, 하나라도 틀리면 제출하지 않고 S2에 escalation)

| 점검 | 기준 |
|---|---|
| R1 | 커널 로그 OOF가 v15 커널 로그와 같음: n-gram 0.5016, LoRA 0.6072, DeBERTa 0.5972, 블렌드 0.6342, 게이트 0.6427, Sinkhorn ρ 0.35 0.6446. 저장 OOF `ng_logits`와 v15 커널 `oof_v10.npz`의 1순위가 모두 같음(최대 절대 차이 기록) |
| R2 | 로그에 `n-gram 테스트 점수: fold SVC 5개 평균`. 블렌드에 들어간 `ng_test` = `ng_folds.mean(0)` (최대 차이 ≤ 1e-9). 로그에 `테스트 로짓: fold 모델 5개 평균`(LoRA, v15 그대로) |
| R3 | 커널 대리 `ng_full`과 v15 커널 대리 `ng`(`h41_proxy_logits.npz`)의 1순위 일치 ≥ 0.999 (최대 절대 차이 기록). 3행 LoRA·DeBERTa test 로짓이 v15 커널과 최대 절대 차이 ≤ 0.05 |
| R4 | 노트북 코드 차이가 머리말·`ngram_test`·셀 16(과 대리 저장 건너뛰기)뿐 |
| R5 | `submission.parquet` 3행, 형식 맞음. v15 제출 파일과 다른 행 수 기록 |
| R6 | **커널 환경 재확인**: 커널 대리 점수(`h2_proxy_logits.npz`)로 4.3을 다시 계산. 커널 판 ΔBA_path > 0 |

## 6. 판정 기준 (실험 전 고정)

### 6.1 제출 조건 (P0-b 로컬 값, 위에서 아래로 처음 맞는 줄)

| 차례 | 조건 | 처리 | 판정 |
|---|---|---|---|
| 1 | R0 실패, 또는 대리 행 < 1,000 | S2에 escalation | — |
| 2 | **정보 문턱**: D_path < 1.0% (27행 미만) | 제출 후보로 올리지 않음 | **보류 (LB로 가릴 수 없는 크기)** |
| 3 | **잡음 문턱**: D_path(C0) > 0.5 × D_path | 제출 후보로 올리지 않음 | **보류 (재적합 잡음과 구분 안 됨)** |
| 4 | ΔBA_path ≤ 0 또는 P(Δ > 0) < 0.60 | 제출 후보로 올리지 않음 | **기각 (대리 test에서 이득 없음)** |
| 5 | 그 밖 (D_path ≥ 1.0%, ΔBA_path > 0, P(Δ > 0) ≥ 0.60) | LB 1회 후보. S1 승인 뒤 커널 → R1~R6 → 제출 | 6.2로 |

- R6이 거짓(커널 환경에서 ΔBA_path ≤ 0)이면 제출하지 않고 **보류 (환경에 따라 부호가 바뀜)** 입니다.
- 문턱의 근거:
  - 1.0%는 H41과 같은 값입니다. H41은 D_path 3.0%, 고침 29 / 망침 22(바뀐 행의 9%가 순이득)였습니다. 같은 비율이면 D_path 1.0%의 순이득은 +0.001로, 공개 LB 한 눈금입니다. 그보다 작으면 LB가 정보를 주지 않습니다.
  - P 0.60: S1 예시(P ≥ 0.5)보다 조금 높게 둡니다. Δ > 0과 P ≥ 0.5는 거의 같은 조건이라 따로 뜻이 있도록 했습니다.
  - 잡음 문턱: 같은 데이터로 SVC를 다시 맞추기만 해도 바뀌는 행이 가설 효과의 절반을 넘으면 효과를 읽을 수 없습니다.

### 6.2 LB 판정 (Public LB, 소수 셋째 자리, 기준 v15 0.615)

| Public LB | 판정 |
|---|---|
| ≥ 0.617 | **채택 후보** — v16 기준 후보로 S1이 결정 |
| 0.615 ~ 0.616 | **보류** — 해 없음, 이득 근거 없음. 기준은 v15 그대로 |
| ≤ 0.614 | **기각** |

- 공개 LB 잡음이 큽니다(H29: G2 경로 Δ̄ +0.0038 → LB −0.004, v13-H1: SK +0.0033 → LB −0.005). 기준 0.615도 한 번의 값입니다.
- n-gram은 블렌드 몫이 0.2라 H41(몫 0.6, D_path 3.0%)보다 바뀌는 행이 적을 것입니다(추정). 그래서 채택 문턱을 H41의 +0.005가 아니라 +0.002로 두되, **대리 test 조건(6.1의 5번)과 R6을 함께 지난 경우에만** LB를 봅니다. +0.002는 잡음 안에서도 나올 수 있는 값이므로 "채택 후보"는 약한 근거이고, 새 기준으로 삼을지는 S1이 정합니다.
- 0.614 이하라도 "full이 낫다"는 결론은 내지 않고 "잡음 범위 또는 나쁨"으로만 적습니다.
- 결과를 본 뒤 기준을 바꾸지 않습니다. P0-c, 보정 표, 환경 차이는 판정에 쓰지 않고 함께 적습니다.

### 6.3 사전 기대 (추정)

- D_ng는 몇 %, D_path는 1% 안팎이거나 그 아래일 것으로 봅니다. 6.1의 2번(보류)으로 끝날 가능성이 가장 큽니다.
- 그 경우에도 얻는 것: n-gram 분기의 full·fold 차이 크기, 보정 차이, 그리고 "세 분기 모두 fold 평균" 판(v15-H1 DeBERTa와 묶음)을 한 번에 LB로 볼 때 n-gram을 넣을지에 대한 근거입니다.

## 7. 비용·산출물

- CPU: P0-a 약 40분(8.5GB, expq 혼자), P0-b 수 분, P0-c 약 80~100분(8.5GB, expq 혼자). 모두 추정.
- Kaggle: 6.1의 5번일 때만 GPU 커널 1회(약 35분, 추정) + 제출 1회. S1 승인 뒤.
- 코드 `analysis_v15/H2_ng_folds/`, 노트북 `name_that_llm_v15_H2.ipynb`, 산출물 `out/v15/H2/` (`p0/`, `p0c/`, `kernel_out/`).
- 디스크: 수십 MB. 삭제 후보는 result.md에 적습니다.

## 8. 하지 않는 것

- DeBERTa fold 평균: v15-H1(GPU 재학습)입니다.
- n-gram 온도 다시 맞추기: fold 평균 점수의 OOF가 없어 맞출 수 없습니다. 온도 0.2 그대로.
- 풀 표본·가중치·SVC 설정 변경: 요소 하나만 바꿉니다.
- fold SVC 수 늘리기(시드·bagging): 다른 가설입니다.
