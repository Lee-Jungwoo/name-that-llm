# H8 실험 설계: 확신 높은 test 예측을 가짜 라벨로 붙여 n-gram을 다시 학습 (출처: 자체)

작성: S2 "실험 설계 H8" (dispatch ctx_5327e0866a6b), 2026-11-30. 이 문서의 판정 기준은 실험 전에 정했습니다. 결과가 나온 뒤 바꾸지 않습니다.

## 1. 가설

test 프롬프트는 train에 없습니다. v10 최종(게이트 뒤) 예측 중 확신이 높은 test 지문에 그 예측을 가짜 라벨로 붙여 **n-gram 분기의 학습 데이터에 더하고** n-gram을 다시 학습하면, n-gram이 test 주제·표기에 맞춰져 v10 블렌드 + 게이트 뒤 BA가 오릅니다.

바꾸는 요소는 하나입니다: **n-gram 학습 데이터에 가짜 라벨 행을 더한다.** LoRA·DeBERTa 로짓, 블렌드 가중치(lora 0.6 / deb 0.2 / ng 0.2), 게이트 α(gpt 0.75 / gemini 0.25 / claude 0.5 / glm 1.0), 게이트 LR 설정(C 1.0), 중심화(거리 0.9, 강도 0.5), Sinkhorn(ρ 0.35, 10회, damping 0.5)은 v10 그대로입니다. n-gram 온도와 게이트 LR은 v10 커널처럼 새 n-gram OOF로 다시 맞춥니다.

## 2. 미리 확인한 사실 (설계에 쓴 숫자)

| 항목 | 값 | 출처 |
|---|---|---|
| v10 게이트 뒤 OOF BA (커널 n-gram) | 0.6387 | `analysis_hard_pairs/logs/ngram_source_balance_eval.log` |
| 같은 경로, n-gram만 로컬 `n5000_bal` | 0.6390 (n-gram 단독 0.5012). 커널 n-gram과 argmax 다른 지문 10개 | 같은 로그 |
| v10 test 경로 OOF BA (BASE M3) | 0.6586 | `analysis_v11/H1_assign/logs/check_cell.log` |
| n-gram 재학습 시드 잡음 (게이트 뒤 BA) | 0.0017 (풀 표본 시드 0 ↔ 1) | `analysis_v11/H3_pool1125/result.md` |
| n-gram OOF fit 1회 | 22~23분(fold당 4.4~4.5분), 최대 메모리 5.9~6.4GB, 4코어 | `analysis_v11/H3_pool1125/logs/run_h3_r2.log` |
| v10 TF-IDF 어휘 | 풀 표본으로만 맞춤. train·test는 `transform`만 함(노트북 셀 16) | `name_that_llm_v10.ipynb` |
| v8 제출 커널 n-gram 구간 | 28.5분 (전체 33.9분) | v10 노트북 5장 |

가짜 라벨 예비 확인 (S2, `analysis_v11/H8_pseudo_ngram/logs/pl_precheck.log`). conf = v10 게이트 뒤 점수를 softmax로 다시 정규화한 1순위 확률. 상한 0.5 = 예측 라벨마다 최대 floor(0.5 × 그 fold 행 수 / 18)개(fold 하나 약 540행이면 15개), conf 높은 순. n-gram 재학습 결과는 보지 않았습니다.

| τ | 상한 | 가짜 행 (비율) | 가짜 라벨 정확도 | 덮인 라벨 | fold별 행 수 | 같은 프롬프트 안 같은 예측 라벨 중복 행 |
|---|---|---|---|---|---|---|
| 0.5 | 없음 | 1,627 (0.603) | 0.798 | 17 | 308~345 | 230 |
| 0.7 | 없음 | 973 (0.361) | 0.909 | 16 | 176~210 | 54 |
| **0.7** | **0.5** | **805 (0.298)** | **0.925** | **16** | **150~170** | **29** |
| 0.9 | 0.5 | 453 (0.168) | 0.971 | 14 | 82~99 | 6 |

- τ 0.7·상한 0.5에서 glm-5.3, glm-5.3-flash는 가짜 행 0개, claude-fable-5는 1개입니다. 약한 셋은 이 방법으로 직접 배우지 못합니다.
- 가짜 행은 프롬프트당 평균 5.37개(최대 10개)입니다.

설계 판단:
- **위험 4 (같은 프롬프트 주제 끌림).** 한 프롬프트에는 모델마다 지문이 하나씩 있습니다. 그 프롬프트의 지문 몇 개에 가짜 라벨을 붙여 학습하면, n-gram이 그 주제 단어를 가짜 라벨 쪽에 묶어 **같은 프롬프트의 다른 지문을 그 라벨 쪽으로 끌** 수 있습니다. v10 노트북 2장의 "일반 KFold가 오히려 크게 낮다"와 같은 원리입니다(추정). fold 단위 모사는 프롬프트를 통째로 검증에 두므로 이 위험을 test와 같은 모양으로 재현합니다. 진단 3.5절에서 따로 잽니다.
- **보수성.** fold 하나는 약 540행이라 가짜 행이 fold당 약 160행입니다. test(약 4,000행)에서는 같은 규칙으로 약 1,200행(추정)입니다. train 가중치 합(12 × 2,159 ≈ 25,900) 대비 가짜 행 가중치 합이 test에서 약 7배 큽니다. 그래서 OOF 모사는 "test 분포에 맞춰지는" 전역 효과를 **작게** 잽니다(보수적). 반면 프롬프트 하나 안의 끌림(위험 4)은 프롬프트당 가짜 행 수가 비슷하므로 비슷한 크기로 잽니다(추정).

## 3. 방법

### 3.1 OOF 모사 (fold k의 검증 행을 "test"로 봄)

입력: `analysis_v10/oof_v10.npz`(ng_logits, lora_logits, deb_logits, y), `analysis_v4/oof_v4.npz`(fold, prompt_id), 풀 캐시 `out/pool/cache_n5000/`(읽기만), 기준선 OOF `out/pool/ngram_oof_n5000_bal.npz`(읽기만).

1. **가짜 라벨 출처**: v10 게이트 뒤 점수 G0 = `gated(z["ng_logits"])`의 out (`ngram_source_balance_eval.py`의 `gated()`와 같은 계산, `pl_precheck.py`와 같음). G0의 행 b는 fold 밖 모델(LoRA·DeBERTa·n-gram OOF, fold 밖 게이트 LR)의 예측이라 fold k 정답을 보지 않습니다. 온도 3개는 OOF 전체 NLL로 고른 값이라 fold k 정답을 스칼라 3개만큼 봅니다(작은 누수, 기록만).
2. **고르기**: fold k의 검증 행 b 중 conf = max softmax(G0[b]) ≥ τ인 행. 예측 라벨 ŷ = argmax G0. 예측 라벨마다 conf 높은 순으로 최대 floor(cap × len(b) / 18)개만 남깁니다(같은 conf면 행 번호 순, `np.argsort(-conf, kind="stable")`).
3. **재학습**: fold k의 n-gram을 (train fold 밖 행 a, 가중치 12) + (풀 표본 88,107행, 라벨 균형 가중치) + (가짜 행 S_k, 라벨 ŷ, 가중치 w_pl)로 학습합니다. 가짜 행의 특성은 캐시의 X_train[S_k], S_train[S_k]입니다(어휘는 풀로만 맞췄으므로 test 행과 같은 처리). **문체 표준화 통계는 v10처럼 fold 밖 train 행 a로만** 구합니다(가짜 행은 넣지 않음). LinearSVC C 0.1. 나머지는 `analysis_pool/pool_oof.py`의 `fit`(`n5000_bal`)과 같습니다.
4. 재학습한 모델로 fold k 검증 행 b 전체(가짜 행 포함)를 예측해 새 n-gram OOF를 만듭니다.
5. **블렌드·게이트**: 새 n-gram OOF를 `gated()`에 넣습니다. n-gram 온도를 새 OOF에서 다시 고르고, 게이트 LR을 fold 밖으로 다시 학습합니다. LoRA·DeBERTa는 그대로입니다.

test(커널)에서도 같은 연산입니다(6장): 가짜 라벨은 test의 게이트 뒤 점수(중심화·Sinkhorn 전)에서, 상한은 floor(cap × test 행 수 / 18), 재학습은 train 전체 + 풀 + test 가짜 행입니다. 온도·게이트 LR은 3.1절의 가짜 라벨 OOF로 맞춥니다.

### 3.2 군 (미리 정함)

| 군 | τ | 상한 cap | w_pl | 라벨 | 역할 |
|---|---|---|---|---|---|
| BASE | - | - | - | - | 기존 `out/pool/ngram_oof_n5000_bal.npz` (다시 학습하지 않음) |
| **P1** | **0.7** | **0.5** | **4** (진짜 train 12의 1/3) | **ŷ (가짜)** | **판정 대상** |
| D1 | 0.9 | 0.5 | 4 | ŷ | 진단: 더 엄격한 τ |
| D2 | 0.7 | 0.5 | 12 | ŷ | 진단: 진짜 train과 같은 가중치 |
| D3 | 0.7 | 0.5 | 4 | **y (정답)** | 진단: P1과 같은 행에 정답을 붙인 상한선. 가짜 라벨 오답의 해와 "같은 프롬프트 행을 학습에 넣는 것" 자체의 효과를 가릅니다. 정답을 쓰므로 판정·후보에 쓰지 않습니다 |

진단 군은 판정에 쓰지 않습니다. P1이 기각인데 진단 군이 좋아도 판정은 기각입니다. 결과를 본 뒤 τ·w_pl·cap을 다시 고르지 않습니다.

### 3.3 재현 점검 (숫자를 내기 전에 통과해야 함)

1. 새 fit 코드에서 가짜 행 0개로 **fold 0만** 학습(약 5분): fold 0 검증 행의 점수가 `n5000_bal`과 최대 절대 차이 ≤ 1e-6, argmax 다른 행 0개. (LinearSVC의 liblinear 난수가 전역 난수 상태를 쓰므로, `pool_oof.py`의 `notebook_defs()`와 fold 순서를 그대로 지킵니다.)
2. `gated(n5000_bal)` 게이트 뒤 BA 0.6390, `gated(z["ng_logits"])` 0.6387 (소수 넷째 자리).
3. P1의 가짜 행 수 805개, 가짜 라벨 정확도 0.925, fold별 행 수 `[167, 170, 162, 156, 150]` (`pl_precheck.log`와 같음).
4. BASE M3 = 0.6586 (소수 넷째 자리).

1번이 어긋나면 큰 fit을 돌리지 않고 S2에게 묻습니다(그때는 새 코드로 BASE를 다시 학습해 같은 코드끼리 비교하는 안을 S2가 정합니다). 2~4번이 어긋나면 결과를 내지 않고 S2에게 묻습니다.

### 3.4 지표

| 코드 | 지표 | 정의 |
|---|---|---|
| M0 | n-gram 단독 BA | 새 n-gram OOF의 argmax OOF BA. BASE 0.5012 |
| Mb | 블렌드 BA | 게이트 전 블렌드의 argmax OOF BA |
| **M2** | **게이트 뒤 OOF BA** | 3.1절 5번 결과의 argmax. BASE 0.6390 |
| M3 | test 경로 OOF BA (참고) | M2 점수에 v10 test 후처리(`analysis_v11/H1_assign/common.py`의 `base_lp`: `topic_clusters`(2,699 지문, 거리 0.9)로 크기 2~18 중심화 0.5 → Sinkhorn ρ 0.35, 10회, damping 0.5)를 건 뒤 argmax. BASE 0.6586 |

- 차이 Δ = 군 − BASE. 프롬프트 150개 단위 paired bootstrap 1,000회(seed 0, `ngram_source_balance_eval.py`의 `boot()`와 같은 방식): 점 추정, 95% 구간, P(Δ > 0). M0, M2, M3 모두.
- fold별 Δ(M2): fold마다 그 fold 행의 게이트 뒤 BA 차이. 양수인 fold 수(Δ = 0은 양수 아님).
- 참고로 v10 커널 n-gram 기준(0.6387) 대비 Δ도 한 줄 적습니다.

### 3.5 진단 (판정에 쓰지 않음)

| 이름 | 내용 |
|---|---|
| 가짜 라벨 품질 | fold별 가짜 행 수, 가짜 라벨 정확도, 예측 라벨별 행 수, 덮인 라벨 수 |
| 가짜 행 / 나머지 | fold별로 검증 행을 가짜 행 S_k와 나머지 R_k로 나눠 게이트 뒤 정확도(BASE → 군)를 따로 |
| 주제 끌림 | 나머지 R_k 중 게이트 뒤 예측이 **같은 프롬프트 가짜 행의 라벨 중 하나**인 비율(BASE → 군). 늘면 위험 4의 증거 |
| 바뀐 지문 | 게이트 뒤 예측이 바뀐 지문 수, 고침/망침 |
| 라벨별 recall | 게이트 뒤, \|변화\| ≥ 0.01. 약한 셋(claude-fable-5 · glm-5.3 · glm-5.3-flash) 평균 recall 변화 |
| n-gram 온도 | 새 OOF에서 고른 T_ng (BASE와 비교) |
| fit | 군마다 fit 시간, liblinear 반복 수, 최대 메모리 |

## 5. 판정 기준 (실험 전에 고정)

판정 대상은 **P1, 지표 M2**(게이트 뒤 OOF BA, BASE = `n5000_bal` 0.6390 대비)입니다. P는 bootstrap P(Δ > 0)입니다.

| 판정 | 조건 |
|---|---|
| **채택** | P1 M2 Δ ≥ +0.003, 그리고 P ≥ 0.90, 그리고 fold 5개 중 4개 이상에서 fold별 Δ > 0 |
| **기각** | P1 M2 Δ ≤ 0, 또는 P < 0.70 |
| **보류** | 그 밖의 경우 |

- +0.003은 n-gram 재학습 시드 잡음 0.0017(H3)보다 큽니다. H7과 같은 문턱입니다.
- n-gram 단독 BA(M0)와 가짜 라벨 정확도(fold별), M3 Δ는 보고만 합니다(판정 밖).
- 이 평가는 test보다 가짜 행이 적어 보수적입니다(2장). 보류일 때 "test에서는 더 클 수 있다"는 추정만으로 채택으로 올리지 않습니다.

## 6. 후보 (단계 B, 채택일 때만)

- 노트북 `name_that_llm_v11_H8.ipynb`: v10 노트북 + 아래만 바꿉니다. 생성은 `analysis_v11/H8_pseudo_ngram/make_v11_H8.py`로 합니다(v10 노트북은 고치지 않음).
  - CFG 키: `use_pseudo_ngram=True`, `pl_tau=0.7`, `pl_cap=0.5`, `pl_weight=4.0`.
  - 셀 16(n-gram): `use_pseudo_ngram`이면 마지막의 `del X_pool, ng_pool, S_pool, w_pool`을 하지 않거나, 풀 행렬을 `WORK_DIR`에 저장해 두었다가 다시 읽습니다(메모리: 풀 행렬 nnz 약 191M, float32 약 1.5GB, 추정). 꺼져 있으면 v10과 같습니다.
  - 셀 26(게이트) 뒤 새 셀: (1) OOF 가짜 라벨: 게이트 뒤 OOF(`gated_oof`)로 fold k마다 3.1절 2번 규칙으로 고르고, `fit_svc`에 가짜 행을 더하는 경로로 fold k를 다시 학습해 `oof_ng_pl`을 만듭니다. (2) test 가짜 라벨: 게이트 뒤 test 점수(`gated_test`, 중심화·Sinkhorn 전)로 같은 규칙(상한 floor(0.5 × test 행 수 / 18))으로 고르고, train 전체 + 풀 + test 가짜 행으로 한 번 학습해 `ng_test_pl`을 만듭니다. (3) `oof_ng, ng_test = oof_ng_pl, ng_test_pl`로 바꾸고 셀 24·26의 온도·블렌드·게이트 계산을 다시 돌립니다(같은 함수, 고정 가중치·α). 그 뒤 중심화·Sinkhorn은 v10과 같습니다. 가짜 행 수, OOF 가짜 라벨 정확도, 새 n-gram OOF BA, 새 게이트 뒤 OOF BA를 찍습니다.
  - test 지문이 아주 적을 때(공개 test 3행): 가짜 행이 0개면 test 재학습은 v10 `ng_test`와 같은 모델이 되므로 건너뛰어도 됩니다(S3가 정하고 로그에 적음).
  - 저장 파일 이름은 `oof_v11_H8.npz`로 바꿉니다.
- 노트북 셀 점검(`check_cell.py`, H1·H6 방식): 로컬 캐시와 OOF를 넣어 새 셀의 OOF 경로가 `h8` 평가의 P1과 같은 게이트 뒤 예측을 내는지 확인합니다. fit이 들어가므로 expq `cpu`로 돌립니다(약 25분).
- 비공개 Kaggle 커널 폴더 `analysis_v11/H8_pseudo_ngram/kernel/`: `kernel-metadata.json`은 `analysis_v10/kernel/`과 같고(`"is_private": true`, T4, 인터넷 없음), v10 가중치 데이터셋을 그대로 씁니다. **커널 실행·push·제출은 하지 않습니다.** 제출은 S1이 정합니다.
- **커널 시간**: 늘어나는 것은 n-gram fit 6회(가짜 라벨 OOF 5 fold + test용 전체 1회)입니다. 이 서버에서 fold당 약 4.5분이므로 약 27분, Kaggle CPU에서 약 25~40분(추정)입니다. v10 커널 약 33분 → 약 60~75분(추정). Kaggle 9시간 제한 안에 넉넉히 듭니다. (브리프의 "fit 1회, 10~20분"은 test용 fit만 센 값입니다. 온도·게이트 LR을 새 n-gram OOF로 맞추려면 OOF 5 fold도 다시 학습해야 합니다.) 메모리는 풀 행렬을 남겨 두는 만큼(약 1.5~2.5GB, 추정) 늘어납니다. Kaggle RAM 약 30GB 안입니다(추정).

## 7. 비용과 실행

| 작업 | 크기 | 실행 |
|---|---|---|
| 재현 점검 1 (fold 0 fit) | 약 5분, 최대 6.5GB, 4코어 | expq `cpu` (본 작업 안 첫 단계) |
| P1, D1, D2, D3 OOF fit | 군마다 약 23분, 합 약 1.5시간, 최대 6.5GB, 4코어 | expq `cpu` (한 작업 안에서 차례로) |
| 평가 (gated, bootstrap, M3, 진단) | 수 분, 3GB 이하 | 같은 작업의 마지막 단계 |
| (채택 시) 노트북 생성 + 셀 점검 | 약 30분 | expq `cpu` |

- 합계 약 1시간 45분(추정). expq `est_mem_gb` 7(H3 실측 최대 6.4GB + 가짜 행 수백 개), `est_cores` 4, `timeout_h` 4.
- GPU 학습은 없습니다. 기존 파일(`analysis_pool/`, `analysis_corpus/`, `analysis_hard_pairs/`, `analysis_v10/`, `analysis_v4/`, `analysis_v11/`의 다른 가설 폴더, `out/pool/`, `data/`, `name_that_llm_v10.ipynb`)은 읽기만 합니다.

## 8. 파일

- 코드: `analysis_v11/H8_pseudo_ngram/` (S3가 씀). 예비 확인 `pl_precheck.py`와 이 문서는 S2 파일입니다.
- 로그: `analysis_v11/H8_pseudo_ngram/logs/`. 산출물(npz): `out/v11/H8/` (git 제외).
- 결과 요약: `analysis_v11/H8_pseudo_ngram/result.md` (S3). 판정은 `EXPERIMENTS.md` "실험 11-H8" (S2).

**보충 (2026-11-30, 결과를 보기 전, S3 질문 msg_68abbff6d66e에 대한 S2 답):** 3.3절 4번의 0.6586은 v10 커널 n-gram 경로(`gated(z["ng_logits"])` + `base_lp`)의 값입니다. 같은 후처리에 n-gram만 `n5000_bal`로 넣으면 M3 0.6579입니다(S3 실측, 같은 197묶음). 그래서 점검 4는 커널 경로 M3 = 0.6586으로 확인하고, M3 Δ의 BASE는 M2와 같은 `n5000_bal` 경로 0.6579를 씁니다. 커널 경로 기준 M3 Δ도 참고로 한 줄 적습니다. M3는 판정 밖이므로 5장 판정 기준은 바뀌지 않습니다.
