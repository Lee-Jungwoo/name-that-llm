# H10 실험 설계: 동결 DeBERTa Stage 1 피처 위 LR 분기 추가 (출처: 리포트 §3.2 Twin 1, §2 Branch B)

작성: S2 "실험 설계 H10" (dispatch ctx_6245ca646215, 상위 S1 ctx_844812c0a723), 2026-11-30. **실행 전에 쓴 문서입니다. 4장·5장의 판정 기준은 결과를 본 뒤 바꾸지 않습니다.**

## 1. 가설

리포트(출처 리포트 §3.2 Twin 1, §2 Branch B)에 따르면 고득점 파이프라인(`nlm-v27`)은 미세조정 분기 말고 분기를 하나 더 씁니다. 동결한 백본의 평균 풀링 은닉 벡터 위에 학습한 선형 분류기(Raw Feature LR)입니다. 리포트에는 숫자 근거가 없습니다.

**v10 DeBERTa Stage 1 체크포인트(풀 230,950행만 학습, train은 보지 않음)를 동결합니다. 마지막 층 평균 풀링 벡터(1024차원) 위에 fold별 LR을 학습하고, 이 LR을 네 번째 분기로 섞으면** v10 블렌드 + 회사 게이트 뒤 OOF BA가 오릅니다.

바꾸는 요소는 하나뿐입니다. **블렌드에 동결 피처 LR 분기(이하 fr)를 더합니다.** 그대로 두는 것은 다음과 같습니다.
- 기존 세 분기의 가중치 비율(ng 0.2 / lora 0.6 / deb 0.2)
- 분기별 온도
- 게이트 α(gpt 0.75 / gemini 0.25 / claude 0.5 / glm 1.0), 게이트 LR(C 1.0)과 그 입력(ng·lora·deb 셋)
- 중심화(거리 0.9, 강도 0.5), Sinkhorn(ρ 0.35, 10회, damping 0.5)

## 2. 미리 확인한 사실 (설계에 쓴 숫자)

| 항목 | 값 | 출처 |
|---|---|---|
| Stage 1만 쓴 DeBERTa(분류 헤드 포함)의 train BA | 0.5572 | `analysis_hard_pairs/logs/deb_stage1_train_logits.log` |
| 같은 계산 시간 (CPU 4스레드, train 2,699행, bs 16, max_len 512) | 86.9분 | 같은 로그 |
| v10 분기 단독 OOF BA (argmax) | ng 0.5016, lora 0.6072, deb 0.5765 | S2가 `oof_v10.npz`로 계산 (2026-11-30) |
| Stage 1 헤드와 v10 deb(Stage 2 뒤) 1순위 불일치율 | 19.3% | S2가 계산 (위 로그의 npz와 `oof_v10.npz`) |
| v10 게이트 뒤 OOF BA (BASE M2) | 0.6387 | `analysis_hard_pairs/logs/ngram_source_balance_eval.log` |
| v10 test 경로 OOF BA (BASE M3) | 0.6586 | `analysis_v11/H1_assign/logs/check_cell.log` |
| 분기 단독 이득이 블렌드에서 사라진 예 | H7 LoRA 단독 +0.0063 → 게이트 뒤 −0.0037 | `analysis_v11/H7_lora_mix/result.md` |
| Stage 1 가중치의 Kaggle 데이터셋 | **없음.** `ntl-deberta-v10-fullpool`에는 `ntl_deb_v10_full.pt`, `ntl_deb_v10_oof.npz`, `ntl_deb_base/`만 있음 | S2가 `kaggle datasets files`로 확인 (2026-11-30) |
| `out/v10/ntl_deb_v10_stage1.pt` | 868,196,041바이트. 키 `state`, `cfg`(deb_pooling "mean", deb_max_len 512), `labels` | 파일과 S1 스크립트 |

설계 판단:
- 기존 deb 분기와 Stage 1 헤드의 1순위는 19.3%에서만 갈립니다. fr 분기는 같은 백본 표현을 씁니다. 그래서 기존 블렌드와 같은 지문을 맞히고 이득이 사라질 위험이 큽니다(추정). 단독 BA와 함께 **1순위 불일치율과 "블렌드가 틀리고 fr이 맞힌" 지문 수**를 보고합니다(3.4절).
- LR은 train 2,699행(대회 분포)으로 fold마다 다시 학습합니다. 그래서 Stage 1 헤드(풀 분포)보다 대회 분포에 맞을 수 있습니다(추정). 이 효과는 진단 D-head(Stage 1 헤드 로짓을 그대로 넷째 분기로 씀)와 비교해 봅니다.
- 기대 크기(추정, 판정과 무관): fr 단독 BA 0.55~0.60, 게이트 뒤 Δ −0.003~+0.004.

## 3. 방법

### 3.1 피처 추출 (CPU, 한 번만)

`analysis_hard_pairs/deb_stage1_train_logits.py`(S1)를 참고해 `analysis_v11/H10_deb_feat_lr/extract_feats.py`를 새로 씁니다. 원본은 고치지 않습니다.
- 가중치는 `out/v10/ntl_deb_v10_stage1.pt`, 설정·토크나이저는 `out/v10/ntl_deb_base`를 씁니다. 모델은 `DebertaClassifier`(평균 풀링 → Dropout → Linear)이고, 원본과 같이 float32와 eval 모드로 돌립니다.
- 입력은 `data/name-that-llm/train.csv` 2,699행입니다. 토큰화는 truncation max_len 512이고, 길이 순으로 정렬해 bs 16으로 처리합니다(원본과 같음).
- 백본은 `output_hidden_states=True`로 한 번만 통과시킵니다. mask 평균 풀링으로 다음을 저장합니다.
  - `feat` [2699, 1024]: `last_hidden_state`의 평균 풀링입니다. 분류 헤드의 입력과 같은 벡터입니다. **판정에 쓰는 피처입니다.**
  - `feat_layers` [2699, 5, 1024] (float16): 은닉 상태 깊이 8, 12, 16, 20, 24(`hidden_states[k]`, 0은 임베딩)의 평균 풀링입니다. 진단 D-layer에만 씁니다.
  - `head_logits` [2699, 18]: `head(feat)`입니다(dropout 없음). 재현 점검과 D-head에 씁니다.
  - `ids`, `tok_len`
- 파이썬은 `out/v11/H4/smoke/venv/bin/python`(torch 2.15 CPU, transformers 5.24)을 씁니다. 공유 `.venv`에는 torch가 없습니다. `torch.set_num_threads(4)`.
- 산출물은 `out/v11/H10/feats_stage1_train.npz`입니다.

### 3.2 fr 분기 LR (fold 밖 학습)

fold는 `analysis_v4/oof_v4.npz`의 `fold`입니다(v10과 같은 StratifiedGroupKFold, prompt_id, seed 42). y·행 순서는 `oof_v10.npz`와 같은지 확인합니다.

fold k마다 다음을 합니다.
1. 학습 행 A_k = fold ≠ k, 적용 행 B_k = fold == k.
2. 표준화: `StandardScaler`를 A_k로만 맞추고 A_k·B_k에 적용합니다.
3. LR: `LogisticRegression(C, max_iter=5000)`을 씁니다(lbfgs, 다항, 표본 가중치 없음, 풀 행 없음).
4. **C는 fold 안 nested로 고릅니다.** 격자는 `C_GRID = (0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0)`입니다. A_k 안의 fold 4개로 한 fold씩 빼고 학습해 내부 OOF를 만듭니다. 표준화는 내부 학습 행으로만 맞춥니다. 내부 OOF 평균 NLL(정답 log 확률의 음수 평균)이 가장 작은 C_k를 고르고, 같으면 작은 C를 고릅니다. 그 C_k로 A_k 전체에 다시 학습해 B_k에 `predict_log_proba`를 적용합니다.
5. 고른 C_k 다섯 개와 fold별 내부 NLL 표를 로그에 찍습니다.

결과는 2,699행 OOF 로그 확률 S_fr입니다. 온도는 v10과 같이 T_fr = best_t(S_fr)로 고릅니다. GRID `(0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1, 1.5, 2, 3)`에서 전체 OOF NLL이 가장 작은 값입니다. L_fr = lsm(S_fr, T_fr)입니다.

함수 하나 `fit_fr(X, y, fold, c_grid)`로 둡니다. 단계 B 노트북 셀이 같은 코드를 쓰게 하려는 것입니다.

### 3.3 블렌드와 군 (미리 정함)

L_ng, L_lora, L_deb는 v10과 같습니다(`ngram_source_balance_eval.py`의 `gated()`, 분기마다 best_t).

**blend_w = (1 − w) · (0.2·L_ng + 0.6·L_lora + 0.2·L_deb) + w · L_fr**

회사 게이트는 v10 그대로입니다. 1순위 회사 판단과 질량 보존은 blend_w로 하고, 게이트 LR 입력은 ng·lora·deb 셋이며 fold 밖에서 학습합니다. fr은 게이트 입력에 넣지 않습니다(요소 하나 원칙).

| 군 | 내용 | 역할 |
|---|---|---|
| BASE | w = 0 (v10) | 기준 |
| **C1** | **w = 0.2 고정**, C는 nested(3.2절) | **판정 대상** |
| **N1** | fold k마다 fold k 밖 행에서 W = {0, 0.05, 0.1, 0.15, 0.2, 0.3} 중 **게이트 전 blend_w의 argmax BA**가 가장 높은 w_k를 고릅니다(같으면 작은 w). fold k 행은 w_k로 섞습니다. L_fr과 온도는 C1과 같습니다. 고른 w_k 다섯 개를 찍습니다 | 판정 보조 (w 선택의 낙관성 점검) |

w 0.2를 고른 까닭: fr은 기존 deb와 같은 백본을 쓰고 단독 세기도 deb와 비슷할 것입니다(추정). 그래서 deb와 같은 가중치를 줍니다. 기존 세 분기는 0.8배로 줄어 ng 0.16 / lora 0.48 / deb 0.16이 됩니다.

진단 군은 판정에 쓰지 않습니다.

| 이름 | 내용 |
|---|---|
| D-w | w ∈ {0.05, 0.1, 0.15, 0.3}, 나머지는 C1과 같음 |
| D-C | C를 격자 값 하나로 고정(7개 모두), w 0.2. M1·M2만 |
| D-head | L_fr 대신 Stage 1 헤드 로짓(`head_logits`, 온도 best_t)을 넷째 분기로, w 0.2. LR 재학습의 몫을 보려는 것 |
| D-layer | `feat` 대신 깊이 8, 12, 16, 20 피처 하나씩(nested C, w 0.2). 그리고 다섯 깊이 평균(1024차원)도 봄. M1·M2만 |
| D-gate4 | C1 블렌드는 그대로 두고 게이트 LR 입력에 fr을 더함(ng·lora·deb·fr 넷) |

### 3.4 지표

| 코드 | 지표 | 정의 |
|---|---|---|
| M1 | fr 분기 단독 BA | L_fr의 argmax OOF BA |
| Mb | 블렌드 BA | 게이트 전 blend_w의 argmax OOF BA (BASE는 v10 0.6320 근처) |
| **M2** | **게이트 뒤 OOF BA** | 3.3절 결과의 argmax. BASE 0.6387 |
| M3 | test 경로 OOF BA | M2 점수에 v10 test 후처리(H1 `common.py`의 `base_lp`: `topic_clusters`(거리 0.9)로 크기 2~18 중심화 0.5 → 2,699행 Sinkhorn ρ 0.35, 10회, damping 0.5)를 건 뒤의 argmax. BASE 0.6586. **참고(판정 밖)** |
| Msim | test 경로 m 시나리오 | 5장 후보 조건에 씁니다. H7 설계 3.4절과 같은 틀(아래) |

**차이 Δ = 군 − BASE.** 프롬프트 150개 단위 paired bootstrap 1,000회(seed 0, `ngram_source_balance_eval.py`의 `boot()`와 같은 방식)로 점 추정, 95% 구간, P(Δ > 0)를 냅니다.
- fold별 Δ는 fold마다 그 fold 행의 M2 BA 차이입니다. 양수 fold 수를 셉니다(Δ = 0은 양수가 아님).
- 게이트 뒤 예측이 바뀐 지문 수, 그중 고침/망침 수, 라벨별 recall 변화(|변화| ≥ 0.01), 회사 안 정확도(게이트 뒤, 회사 넷)를 냅니다.

**지문 겹침 지표 (C1의 fr 분기, 필수 보고):**

| 코드 | 정의 |
|---|---|
| F1 | 1순위 불일치율: argmax(L_fr) ≠ argmax(·)인 지문 비율. 비교 대상 다섯: BASE 블렌드(게이트 전), BASE 게이트 뒤, L_deb, L_lora, Stage 1 헤드 |
| F2 | BASE 게이트 뒤가 틀리고 fr이 맞힌 지문 수. 그중 C1 게이트 뒤가 맞힌 수 |
| F3 | BASE 게이트 뒤가 맞히고 fr이 틀린 지문 수. 그중 C1 게이트 뒤가 틀린 수 |
| F4 | F2와 같은 수를 L_deb, L_lora, Stage 1 헤드로도 셈(비교용) |
| F5 | 정답 라벨 log 확률(온도 보정 뒤)의 지문 간 Spearman 상관: fr과 ng, lora, deb, Stage 1 헤드 각각 |

**m 시나리오 (H7 설계 3.4절과 같은 틀):** H7 `h7_eval.py`의 시나리오 코드를 옮겨 씁니다. 원본은 H1 `sim.py`이고 난수는 `default_rng([crc32(이름), seed])`, seed 0~19이며 m18은 R = 1입니다.
- 시나리오: P 6개(m18, m12, m9, m6, m3, mvar) + imb, 참고로 m2.
- 입력 점수: BASE와 C1(그리고 N1)의 게이트 뒤 점수.
- 후처리: **T-v10**(γ 0.5 → Sinkhorn → argmax, 후보 조건에 씀), T-G2(H6 `gamma_cell.py`의 G2, 참고).
- 칸마다 평균 Δ, [반복 최소, 최대], Δ>0 반복 비율을 냅니다. P 평균 Δ̄는 P 6개 시나리오 평균 Δ의 평균(H7과 같은 가중)입니다.

### 3.5 재현 점검 (숫자를 내기 전에 통과해야 함)

**추출 단계 (extract_feats.py 끝에서):**
- E1. `head_logits`와 S1 산출물 `analysis_hard_pairs/out/deb_stage1_train_logits.npz`의 `logits`가 맞아야 합니다. argmax가 다른 지문 0개, 최대 절대 차이 ≤ 1e-3, BA 0.5572(소수 넷째 자리).
- E2. `feat_layers`의 깊이 24와 `feat`의 최대 절대 차이 ≤ 1e-2입니다(float16 저장 오차).
- E3. `ids`가 train.csv 순서이고 `oof_v10.npz`의 `ids`와 같아야 합니다.

E1~E3 가운데 하나라도 어긋나면 `### H10 추출 실패: 재현 점검`을 찍고 종료 코드 2로 멈춥니다. 피처 파일은 남겨 둡니다.

**평가 단계 (h10_eval.py 처음에서):**
1. y와 fold 순서가 `oof_v10.npz`·`oof_v4.npz`와 같고, 피처 `ids`가 `oof_v10.npz` `ids`와 같아야 합니다.
2. BASE M2 0.6387, BASE M3 0.6586입니다(소수 넷째 자리).
3. w = 0을 섞기 경로로 계산하면 blend_w가 BASE 블렌드와 비트까지 같고, 게이트 뒤 argmax가 BASE와 다른 지문이 0개여야 합니다.
4. m 시나리오 BASE(T-v10) 평균 BA가 H1 `analysis_v11/H1_assign/logs/sim.log` BASE 열과 소수 넷째 자리까지 같아야 합니다(m18 0.6586, m12 0.6598, m9 0.6598, m6 0.6551, m3 0.6454, mvar 0.6550, imb 0.6562, m2 0.6418).

1~4가 어긋나면 결과를 내지 않고 S2에 묻습니다(`### H10 평가 실패: 재현 점검`, 종료 코드 2).

## 4. 판정 기준 (실험 전에 고정)

판정 대상은 **C1, 지표 M2**(게이트 뒤 OOF BA)입니다. Δ는 BASE 대비이고, P는 bootstrap P(Δ > 0)입니다.

| 판정 | 조건 |
|---|---|
| **채택** | C1 M2 Δ ≥ +0.003, **그리고** P ≥ 0.90, **그리고** fold 5개 중 4개 이상에서 fold별 Δ > 0, **그리고** N1 M2 Δ > 0 (점 추정) |
| **기각** | C1 M2 Δ ≤ 0, **또는** P < 0.70 |
| **보류** | 그 밖의 경우 (예: C1이 채택 문턱을 넘었지만 N1 Δ ≤ 0, 또는 0 < Δ < +0.003이고 P ≥ 0.70) |

- 진단 군(D-w, D-C, D-head, D-layer, D-gate4)은 판정에 쓰지 않습니다. C1이 기각인데 진단 군이 좋아도 판정은 기각입니다. 좋은 진단 군은 다음 가설 후보로만 S1에 적어 올립니다.
- M3(test 경로) Δ는 참고로 적습니다.
- **해석 메모 (2026-11-30, 결과를 보기 전, S1 참고 msg_8779a9883702):** H4 C0(같은 설정으로 Stage 2만 다시 학습)의 게이트 뒤 Δ는 −0.0041 [−0.0078, −0.0004]였습니다. 신경망을 다시 학습하면 이 정도 잡음이 생깁니다. H10은 백본을 다시 학습하지 않습니다. 고정된 피처 위에 lbfgs LR만 맞추므로, 같은 입력이면 결과가 거의 같습니다(추정). 그래서 대조군은 두지 않습니다. 판정할 때 이 잡음 크기를 함께 적습니다. 기준은 바꾸지 않습니다.

## 5. v11 후보 조건 (채택일 때만)

채택이어도 아래를 모두 만족해야 v11 후보(노트북·커널)를 만듭니다. 하나라도 못 미치면 "채택(후보 없음)"으로 S1에 보고합니다.
1. M3 Δ ≥ 0 (점 추정).
2. T-v10에서 C1의 P 평균 Δ̄ ≥ 0.
3. T-v10에서 C1의 imb 평균 Δ ≥ −0.003.

## 6. 후보 (단계 B, 채택하고 5장을 통과할 때만)

- **Kaggle 데이터셋:** 비공개 데이터셋 `blkbeansoymilk/ntl-deberta-v10-stage1`을 새로 만듭니다. 파일은 `ntl_deb_v10_stage1.pt` 하나(868MB)입니다. 새로 만드는 것이라 기존 데이터셋은 건드리지 않습니다. `kaggle datasets create`는 기본이 비공개입니다. `--public`은 쓰지 않습니다.
- **노트북 `name_that_llm_v11_H10.ipynb`:** v10 노트북에 아래만 바꿉니다. `analysis_v11/H10_deb_feat_lr/make_v11_H10.py`로 만들고, v10 노트북은 고치지 않습니다.
  - CFG 키: `use_deb_feat_lr=True`, `deb_feat_w=0.2`, `deb_feat_c_grid=[0.001, …, 1.0]`, `deb_feat_stage1_file="ntl_deb_v10_stage1.pt"`.
  - DeBERTa 셀 뒤에 새 셀을 둡니다. Stage 1 모델을 올리고(T4 fp16 autocast, 평균 풀링, max_len 512), train 2,699행과 test의 `feat`를 커널 안에서 계산합니다. LR은 train 피처로만 학습합니다. OOF는 `fit_fr`(3.2절과 같은 코드)로 만듭니다. test는 train 전체로 C를 다시 고르고(5-fold 내부 NLL, 같은 격자) train 전체에 학습해 적용합니다(표준화도 train 전체로). T_fr은 OOF에서 고릅니다. fr OOF BA와 고른 C를 찍습니다.
  - 블렌드 셀은 3.3절 식으로 바꿉니다. 게이트는 그대로 두고(입력 셋), 저장 파일 이름은 `oof_v11_H10.npz`로 바꿉니다.
- **노트북 셀 점검(`check_cell.py`, H1·H7 방식):** 로컬 피처와 `oof_v10.npz`를 넣어, 노트북의 LR·블렌드·게이트 셀이 `h10_eval.py` C1과 같은 게이트 뒤 예측을 내는지(완전히 같음) 확인합니다.
- **비공개 Kaggle 커널 폴더 `analysis_v11/H10_deb_feat_lr/kernel/`:** `kernel-metadata.json`은 `analysis_v10/kernel/`과 같고(`"is_private": true`, T4, 인터넷 없음), `dataset_sources`에 `blkbeansoymilk/ntl-deberta-v10-stage1`을 더합니다. **커널 실행·push·제출은 하지 않습니다.** 제출은 S1이 정합니다.
- **커널 시간:** v10 커널은 33.0분입니다. 더해지는 것은 Stage 1 모델 올리기(약 1분)와 train 2,699 + test 약 4,000행 DeBERTa-large 추론(T4 fp16, +5~10분, 추정)입니다. 합계 약 40~45분(추정)입니다. 모델은 하나씩 올립니다.
- **커널을 돌린 뒤 볼 것(S1이 돌릴 때):** fr OOF BA가 C1 M1과 ±0.005 안이고, 게이트 뒤 OOF BA가 C1 M2와 ±0.003 안이어야 합니다(fp16 피처 차이, 추정).
- 이 후보는 v10 위에 만듭니다. H6 G2는 넣지 않습니다. 함께 쓸지는 S1이 정합니다(T-G2 줄이 판단 자료).

## 7. 비용과 실행

| 작업 | 크기 | 실행 |
|---|---|---|
| 피처 추출 | CPU 4코어, 메모리 약 4~5GB(추정. 모델 fp32 1.7GB + 은닉 상태 25층), 약 90분(S1 실측 86.9분 + 은닉 상태 저장) | expq `cpu`, **무거움**(4코어), timeout 3시간 |
| 평가 (BASE, C1, N1, 진단, bootstrap, m 시나리오) | CPU 2~4코어, 4GB 이하(추정). LR 학습: nested 5 × 4 × 7 = 140회 + 진단. 30분 이하(추정) | expq `cpu` |
| (채택하고 후보 조건을 통과할 때) 데이터셋 업로드, 노트북 생성, 셀 점검 | 수 분 + 업로드 | 직접 / expq `cpu` |
| (S1이 정하면) Kaggle 커널 추론 | T4 약 40~45분(추정) | expq `kaggle_kernel` (S1 결정) |

GPU 학습은 하지 않습니다. Kaggle GPU는 대기가 길어서 피처 추출을 그쪽으로 옮기지 않습니다. 기존 파일(`out/v10/`, `analysis_v10/`, `analysis_v4/`, `analysis_hard_pairs/`, `analysis_v11/`의 다른 가설 폴더, `data/`, `name_that_llm_v10.ipynb`)은 읽기만 합니다.

## 8. 파일

- 코드: `analysis_v11/H10_deb_feat_lr/`(S3가 씀). 로그: `analysis_v11/H10_deb_feat_lr/logs/`. 결과 요약: `analysis_v11/H10_deb_feat_lr/result.md`.
- 산출물: `out/v11/H10/`(커밋하지 않음).
- 실험 기록: `EXPERIMENTS.md` "실험 11-H10"(S2가 판정 뒤 씀).
- 다음 가설 후보(이 실험 범위 밖): Twin 2(프롬프트 중심화 피처 LR, 리포트 §3.2)를 쓸 수 있습니다. 다만 H2·H6 교훈대로 묶음에 기대는 쪽은 test에서 지렛대가 작습니다(추정).
