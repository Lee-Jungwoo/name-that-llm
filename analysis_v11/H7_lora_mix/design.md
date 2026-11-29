# H7 실험 설계: 표본 풀 LoRA(v4)와 풀 전체 LoRA(v9)를 LoRA 분기 안에서 섞기 (출처: 리포트 §5.2, §7 Mark Barney)

작성: S2 "실험 설계 H7" (dispatch ctx_22a87367c46d), 2026-11-30. 이 문서의 판정 기준은 실험 전에 정했습니다. 결과가 나온 뒤 바꾸지 않습니다.

## 1. 가설

리포트(출처 리포트 §5.2 TIP, §7)는 같은 구조라도 One-pass(표본 풀) 모델과 Full-pool 모델을 블렌딩하면 검증 이득이 크다고 합니다. 우리에게는 둘이 다 있습니다.

| LoRA | Stage 1 | 쓴 버전 | 단독 OOF BA |
|---|---|---|---|
| v4 | 풀 라벨당 2,500개 표본(45,000행) | v4~v8 | 0.5631 |
| v9 | 풀 전체 230,950행, 라벨 균형 가중치 | v9, v10 | 0.6072 |

**v10의 LoRA 분기를 v9 단독에서 v9 + v4 섞음으로 바꾸면** v10 블렌드 + 회사 게이트 뒤 OOF BA가 오릅니다.

바꾸는 요소는 하나입니다: **LoRA 분기 안에 v4 LoRA를 섞는다.** 블렌드 가중치(lora 0.6 / deb 0.2 / ng 0.2), 게이트 α(gpt 0.75 / gemini 0.25 / claude 0.5 / glm 1.0), 게이트 LR 설정(C 1.0), 중심화(거리 0.9, 강도 0.5), Sinkhorn(ρ 0.35, 10회, damping 0.5)은 v10 그대로입니다.

## 2. 미리 확인한 사실 (설계에 쓴 숫자)

| 항목 | 값 | 출처 |
|---|---|---|
| v4 LoRA OOF = v8 커널 LoRA OOF | `analysis_v4/oof_v4.npz`의 `lora_oof`와 `analysis_v8/oof_v8.npz`의 `lora_logits` 최대 차이 0 | S1 예비 확인 (2026-11-30) |
| fold·y | 두 OOF 모두 v10과 같은 fold(StratifiedGroupKFold, prompt_id, seed 42)·같은 행 순서. y가 `oof_v10.npz`와 같음 | S1 예비 확인 |
| 1순위가 갈리는 지문 (v4 vs v9) | 30.2% | S1 예비 확인 |
| LoRA 안에서만 섞은 BA (log_softmax, 온도 없음) | w 0 → 0.6072, 0.1 → 0.6120, **0.2 → 0.6135**, 0.3 → 0.6101, 0.5 → 0.5994 | S1 예비 확인. 같은 OOF에서 본 값이라 낙관적 |
| v10 게이트 뒤 OOF BA (BASE M2) | 0.6387 | `analysis_hard_pairs/logs/ngram_source_balance_eval.log` |
| v10 test 경로 OOF BA (BASE M3) | 0.6586 | `analysis_v11/H1_assign/logs/check_cell.log` |
| 분기 단독 이득이 블렌드에서 줄어든 예 | v10 DeBERTa: 단독 +0.071 → 블렌드 +0.016 → 게이트 뒤 +0.015 | EXPERIMENTS 실험 10 |
| Kaggle 데이터셋 | `blkbeansoymilk/ntl-lora-weights-v4-echo-cv`에 `ntl_lora_fold0~4.pt`, `ntl_lora_full.pt`가 있음. v9 데이터셋 파일 이름은 `ntl_lora_v9_*.pt`라 이름이 겹치지 않음 | S2가 `kaggle datasets files`로 확인 (2026-11-30) |

설계 판단:
- w 0.2는 LoRA 단독 BA로 같은 OOF에서 고른 값입니다. 게이트 뒤 BA로 고른 값은 아니지만 낙관적입니다. 그래서 판정군 C1(w 0.2 고정)에 더해, fold 밖에서 w를 고르는 N1이 양수여야 채택합니다(4장).
- 블렌드·게이트 뒤 이득은 LoRA 단독 이득(+0.006, 낙관적)보다 작을 것입니다(추정). 채택 문턱 +0.003은 그 절반입니다.

## 3. 방법

### 3.1 섞는 방법 (실험 전에 고정)
입력: S9 = `oof_v10.npz`의 `lora_logits`(v9), S4 = `oof_v8.npz`의 `lora_logits`(v4). 온도 격자 `GRID = (0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1, 1.5, 2, 3)`, `best_t`·`lsm`은 `ngram_source_balance_eval.py`와 같습니다(전체 OOF NLL 최소, v10 노트북 셀 24의 `best_temperature`와 같음).

1. T9 = best_t(S9), T4 = best_t(S4). L9 = lsm(S9, T9), L4 = lsm(S4, T4).
2. **M_w = (1 − w) · L9 + w · L4** (온도 보정한 log 확률의 가중합).
3. M_w를 v10의 LoRA 로짓 자리(`lora_logits`)에 그대로 넣습니다. 그 뒤는 v10과 같습니다: LoRA 온도를 M_w에서 다시 고르고(T_lora = best_t(M_w)), L_lora = lsm(M_w, T_lora)를 블렌드(0.2/0.6/0.2)와 회사 게이트 LR 입력에 씁니다.
4. 게이트 LR은 섞은 L_lora로 다시 학습합니다(fold 밖 행으로 학습해 그 fold에 적용. `ngram_source_balance_eval.py`의 `gated()`와 같음. 입력 분기는 v10처럼 ng, lora, deb 셋).

test에서도 같은 연산입니다: test의 L9·L4는 OOF에서 고른 T9·T4로 만들고, 같은 w로 섞고, OOF에서 고른 T_lora를 씁니다. 게이트 LR은 train 전체 OOF로 학습해 test에 적용합니다(v10 셀 26과 같음).

### 3.2 군 (미리 정함)
| 군 | w | 역할 |
|---|---|---|
| BASE | 0 (v9만) | v10 |
| **C1** | **0.2 고정** | **판정 대상** |
| **N1** | fold k마다 fold k 밖 행(나머지 4개 fold)에서 W = {0, 0.1, 0.2, 0.3, 0.4, 0.5} 중 M_w의 LoRA 단독 argmax BA가 가장 높은 w_k (같으면 작은 w). fold k 행은 w_k로 섞음 | 판정 보조 (w 선택의 낙관성 점검) |

N1 세부: T9·T4는 전체 OOF 값(3.1절 1번)을 씁니다. fold별 w_k로 섞은 2,699행 M에서 T_lora를 한 번 고르고, 그 뒤는 3.1절 3~4번과 같습니다. 고른 w_k 다섯 개를 로그에 찍습니다.

진단 (판정에 쓰지 않음):
| 이름 | 내용 |
|---|---|
| D-w | w ∈ {0.1, 0.3, 0.5, 1.0}을 C1과 같은 방법으로 |
| D-raw | S1 예비 확인과 같은 방법: 온도 없이 M = 0.8 · log_softmax(S9) + 0.2 · log_softmax(S4) |
| D-gate2 | C1의 블렌드는 그대로 두고, 게이트 LR 입력에 섞은 L_lora 대신 L9와 L4를 따로 넣음(입력 분기 넷: ng, v9, v4, deb) |

### 3.3 지표
| 코드 | 지표 | 정의 |
|---|---|---|
| M1 | LoRA 분기 단독 BA | L_lora(섞은 뒤 온도 재보정)의 argmax OOF BA. BASE는 0.6072 |
| Mb | 블렌드 BA | 게이트 전 블렌드의 argmax OOF BA. BASE는 v10 0.6320 근처 |
| **M2** | **게이트 뒤 OOF BA** | 3.1절 결과의 argmax. BASE 0.6387 |
| M3 | test 경로 OOF BA | M2 점수에 v10 test 후처리(H1 `common.py`의 `base_lp`: `topic_clusters`(2,699 지문, 거리 0.9)로 크기 2~18 중심화 0.5 → 2,699행 Sinkhorn ρ 0.35, 10회, damping 0.5)를 건 뒤 argmax. BASE 0.6586 |
| Msim | test 경로 m 시나리오 | 4장 후보 조건에 씀. 3.4절 |

- 차이 Δ = 군 − BASE. 프롬프트 150개 단위 paired bootstrap 1,000회(seed 0, `ngram_source_balance_eval.py`의 `boot()`와 같은 방식): 점 추정, 95% 구간, P(Δ > 0).
- fold별 Δ: fold마다 그 fold 행의 M2 BA 차이. 양수인 fold 수(Δ = 0은 양수 아님).
- 게이트 뒤 예측이 바뀐 지문 수와 그중 고침/망침 수, 라벨별 recall 변화(|변화| ≥ 0.01), 회사 안 정확도(게이트 뒤, 회사 넷).

### 3.4 test 경로 m 시나리오 (H1·H6 시뮬레이션 틀)
H1 `sim.py`의 시나리오 규칙을 같은 코드로 옮겨 씁니다(H6 `sim_h6.py`와 같은 방식. 난수 `default_rng([crc32(이름), seed])`, seed 0~19, m18은 R = 1). 시나리오마다 남긴 지문 text로 군집을 다시 만듭니다(거리 0.9).
- 시나리오: P 6개(m18, m12, m9, m6, m3, mvar) + imb. 참고로 m2.
- 입력 점수: BASE와 C1의 게이트 뒤 점수 G(2,699행 전체 OOF로 만든 것)를 표본 행만 잘라 씀.
- 후처리 두 가지:
  - **T-v10**: 중심화 γ 0.5 고정(v10) → Sinkhorn(지문 200개 이상) → argmax. **후보 조건에 씀.**
  - T-G2: H6에서 채택된 γ(n_c) = 0.5 + 0.5·(n_c − 2)/16 (`analysis_v11/H6_gamma_nc/gamma_cell.py`의 `G2`) → Sinkhorn → argmax. 참고만(H6과 함께 쓸 때를 보려는 것).
- 칸: 시나리오마다 평균 Δ [반복 최소, 최대] Δ>0 반복 비율. P 평균 Δ̄ = P 6개 시나리오 평균 Δ의 같은 가중 평균.

### 3.5 재현 점검 (숫자를 내기 전에 통과해야 함)
1. `oof_v4.npz`의 `lora_oof`와 `oof_v8.npz`의 `lora_logits` 최대 절대 차이 0. y, fold 순서가 `oof_v10.npz`·`oof_v4.npz`와 같음.
2. LoRA 단독 BA: v9 0.6072, v4 0.5631 (소수 넷째 자리).
3. BASE M2 = 0.6387, BASE M3 = 0.6586 (소수 넷째 자리).
4. w = 0: 다시 고른 T_lora가 1이고, 게이트 뒤 점수가 BASE와 같음(최대 절대 차이 ≤ 1e-9).
5. D-raw의 LoRA 단독 BA(argmax)가 S1 예비값 0.6135와 같음(소수 넷째 자리).
6. m 시나리오의 BASE(T-v10) 평균 BA가 H1 `analysis_v11/H1_assign/logs/sim.log` BASE 열과 소수 넷째 자리까지 같음(m18 0.6586, m12 0.6598, m9 0.6598, m6 0.6551, m3 0.6454, mvar 0.6550, imb 0.6562, m2 0.6418).

1~4번이나 6번이 어긋나면 결과를 내지 않고 S2에 묻습니다. 5번만 어긋나면 멈추지 말고 로그에 적고 보고합니다(S1의 계산 방법 차이일 수 있음).

**보충 (2026-11-30, 결과를 보기 전, S3 질문 msg_d497c350e31a에 대한 S2 답):** 4번은 "≤ 1e-9"로는 통과할 수 없습니다. OOF 로짓이 float32라 lsm(M_0, 1)과 L9가 최대 4.8e-7 다르고, 게이트 LR(lbfgs, tol 1e-4)이 이를 게이트 뒤 점수 최대 0.0487까지 키우기 때문입니다(S3 보고). 그래서 4번 기준을 **"w = 0에서 다시 고른 T_lora = 1이고, 게이트 뒤 argmax가 BASE와 다른 지문 0개"**로 바꿉니다. BASE는 v10 경로 그대로(v10 G와 비트까지 같음) 계산합니다. 점수 차이와 M3 차이(S3 보고: 다른 지문 1개, BA 0.6586 대 0.6583)는 로그에 적고, w = 0 군을 섞기 경로로 계산한 M2·M3도 진단 줄로 찍습니다(게이트 LR 최적화 잡음 크기, 판정에 쓰지 않음). 이 점검은 코드 동등성 점검이고, 4장·5장 판정 기준은 바꾸지 않습니다.

## 4. 판정 기준 (실험 전에 고정)

판정 대상은 **C1, 지표 M2**(게이트 뒤 OOF BA)입니다. Δ는 BASE 대비, P는 bootstrap P(Δ > 0)입니다.

| 판정 | 조건 |
|---|---|
| **채택** | C1 M2 Δ ≥ +0.003, 그리고 P ≥ 0.90, 그리고 fold 5개 중 4개 이상에서 fold별 Δ > 0, 그리고 **N1 M2 Δ > 0** (점 추정) |
| **기각** | C1 M2 Δ ≤ 0, 또는 P < 0.70 |
| **보류** | 그 밖의 경우 (예: C1은 채택 문턱을 넘었지만 N1 Δ ≤ 0) |

진단 군(D-w, D-raw, D-gate2)은 판정에 쓰지 않습니다. C1이 기각인데 다른 w가 좋아도 판정은 기각입니다.

## 5. v11 후보 조건 (채택일 때만)

채택이어도 아래를 모두 만족해야 v11 후보(노트북·커널)를 만듭니다. 하나라도 못 미치면 "채택(후보 없음)"으로 S1에 보고합니다.
1. M3 Δ ≥ 0 (점 추정).
2. 3.4절 T-v10에서 C1의 P 평균 Δ̄ ≥ 0.
3. 3.4절 T-v10에서 C1의 imb 평균 Δ ≥ −0.003.

## 6. 후보 (단계 B, 채택 + 5장 통과일 때만)

- 노트북 `name_that_llm_v11_H7.ipynb`: v10 노트북 + 아래만 바꿈. 생성은 `analysis_v11/H7_lora_mix/make_v11_H7.py`로 합니다(v10 노트북은 고치지 않음).
  - CFG 키: `use_lora_mix=True`, `lora_mix_w=0.2`, `lora_mix_fold_files=["ntl_lora_fold{k}.pt"]`(k 0~4), `lora_mix_full_file="ntl_lora_full.pt"`.
  - 셀 19 뒤에 새 셀: v4 LoRA 추론. `build_classifier`로 모델을 다시 만들고, v4 fold 가중치 5개로 각 fold 검증 지문의 OOF를, `ntl_lora_full.pt`로 test 로짓을 계산합니다(v8의 `lora_test="full"`과 같음. fold 모델의 test 추론은 하지 않음). v4 가중치는 `lora_pool_mode`가 없는(= "sample") 체크포인트라 v10 `load_lora`의 모드 assert에 걸립니다. 그래서 새 셀에 v4 전용 로더를 둡니다(echo_input True 확인, `"sample"` 모드 확인, `unexpected_keys` 없음 확인). 그 뒤 3.1절 1~2번으로 `lora_oof`, `lora_test`를 M_w로 바꿉니다. v4 OOF·test 로짓을 따로 저장하고, v4 OOF BA를 찍습니다(기대 0.5631).
  - 셀 24·26은 그대로(LoRA 온도 재보정, 블렌드, 게이트가 섞은 LoRA로 돎). 저장 파일 이름은 `oof_v11_H7.npz`로 바꿉니다.
- 노트북 셀 점검(`check_cell.py`, H1 방식): 로컬 OOF(v9 = `oof_v10.npz`, v4 = `oof_v8.npz`)를 넣어 노트북의 섞기·블렌드·게이트 셀이 `h7_eval.py`의 C1과 같은 게이트 뒤 예측을 내는지(완전히 같음) 확인합니다.
- 비공개 Kaggle 커널 폴더 `analysis_v11/H7_lora_mix/kernel/`: `kernel-metadata.json`은 `analysis_v10/kernel/`과 같고(`"is_private": true`, T4, 인터넷 없음), `dataset_sources`에 `blkbeansoymilk/ntl-lora-weights-v4-echo-cv`를 더합니다. **커널 실행·push·제출은 하지 않습니다.** 제출은 S1이 정합니다.
- 커널 시간: v10 커널 33.0분. 늘어나는 것은 Qwen 모델 다시 올리기(약 1~2분, 추정), train 2,699행 + test 약 4,000행 추론(v10 LoRA 추론은 fold 5개 × (검증 + test) + full test로 약 26,700행. 그 약 1/4, +5~10분, 추정). 합계 약 40~45분(추정). T4 메모리는 v10과 같습니다(모델 하나씩 올림).
- 이 후보는 v10 위에 만듭니다(H6 G2는 넣지 않음). 둘을 함께 쓸지는 S1이 정합니다. 3.4절 T-G2 줄이 그 판단 자료입니다.
- 커널을 돌린 뒤 볼 것(S1이 돌릴 때): 커널 로그의 v4 OOF BA ≈ 0.5631, 게이트 뒤 OOF BA가 C1 M2와 ±0.002 안(fp16 추론 차이, 추정).

## 7. 비용과 실행

| 작업 | 크기 | 실행 |
|---|---|---|
| 평가 (BASE, C1, N1, 진단, bootstrap, m 시나리오 T-v10·T-G2) | CPU 1~2코어, 3GB 이하(추정), 15분 이하(추정. H6 시뮬레이션 3분, 게이트 LR 군마다 수 초) | expq `cpu` |
| (채택·후보 조건 통과 시) 노트북 생성 + 셀 점검 | 수 분 | expq `cpu` |
| (S1이 정하면) Kaggle 커널 추론 | T4 약 40~45분(추정) | expq `kaggle_kernel` (S1 결정) |

GPU 학습은 없습니다. 기존 파일(`analysis_v10/`, `analysis_v8/`, `analysis_v4/`, `analysis_hard_pairs/`, `analysis_v11/`의 다른 가설 폴더, `data/`, `name_that_llm_v10.ipynb`)은 읽기만 합니다.

## 8. 파일

- 코드: `analysis_v11/H7_lora_mix/` (S3가 씀). 로그: `analysis_v11/H7_lora_mix/logs/`. 결과 요약: `analysis_v11/H7_lora_mix/result.md`.
- 산출물: `out/v11/H7/` (커밋하지 않음).
- 실험 기록: `EXPERIMENTS.md` "실험 11-H7" (S2가 판정 뒤 씀).
