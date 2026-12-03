# 실험 14-H23 설계: 주제 적대 학습(gradient reversal) DeBERTa로 H4 분기 교체

작성: S2 "실험 설계 v14-H23" (dispatch ctx_9bca75e96d7a), 2026-12-03. 상위: S1 "가설 제안" (v14, ctx_e33261833b1a). 출처: 자체(새 아키텍처 — 학습 목적).
**실행 전에 쓴 문서입니다. 2~4장의 고정값과 5·7장의 판정 기준은 결과를 본 뒤 바꾸지 않습니다.**

## 1. 가설과 바꾸는 요소

- 가설: v11 DeBERTa(H4)는 풀에서 "어떤 모델이 어떤 주제 묶음에 많이 답했는지"(주제 ↔ 라벨 얽힘)를 배울 수 있습니다. train·test는 프롬프트마다 18개 모델이 모두 답한 구조라(train 150프롬프트 × 18, 설계 전 확인: 프롬프트당 17~18행) 이 신호는 train·test에서 잡음입니다. DeBERTa Stage 1b에 **주제 군집을 맞히는 보조 헤드를 gradient reversal(GRL)로 붙여** 표현에서 주제 정보를 빼면, 처음 보는 프롬프트에서 라벨 신호만 남아 분기가 좋아지고, 블렌드의 DeBERTa 자리(w 0.2)를 **교체**하면 v11이 오릅니다.
- 바꾸는 요소는 **Stage 1b 학습 목적 하나**입니다(라벨 CE → 라벨 CE + GRL 주제 CE). 데이터(H4와 같은 230,950행), 시작 가중치(v10 Stage 1), lr·일정·배치 순서(seed 43)·정밀도·Stage 2·블렌드(0.6/0.2/0.2)·게이트·G2·Sinkhorn은 v11 그대로입니다.
- **추가가 아니라 교체입니다.** 약한 18라벨 분기 추가(v14 H1·H2·H4·H8·H15·H18 여섯 번 실패)와 다릅니다.
- 이전 시도와 다른 점: v12-H9(DeBERTa Stage 1b 풀 행 바꾸기), v14-H3·H7·H11(n-gram 풀 행)은 데이터를 바꿨습니다. H23은 데이터를 v11 그대로 두고 학습 목적만 바꿉니다. v12-H5(짝 순위 손실)는 Stage 2 목적이었고, H23은 주제 얽힘이 생기는 Stage 1b에 붙입니다.

### 1.1 Stage 1b에만 붙이는 이유 (1안)

| 판 | 학습 | T4 한 대 시간 | 비고 |
|---|---|---|---|
| Stage 1(사전학습 → 풀 1 epoch)부터 GRL | v10 Stage 1 + Stage 1b를 둘 다 다시 | 약 9.5~10시간 (v10 Stage 1 283분 + H4 Stage 1b 283분, H9 Stage 1b 317.7분) | H4와 같은 총 2 epoch로 맞추려면 둘 다 필요. 비쌈 |
| **Stage 1b(이어서 1 epoch)에만 GRL — 1안** | v10 Stage 1 가중치에서 1 epoch, H4와 같은 설정 + GRL | 약 5시간(T4 한 대), **약 3시간(Kaggle T4 2대 DDP, 추정)** | **H4가 바로 λ = 0 대조군**(같은 시작·데이터·순서·lr). 요소 하나만 다름 |
| Stage 2에만 GRL | train 2,699행 | 수십 분 | train은 프롬프트마다 18라벨 균형이라 주제 ↔ 라벨 얽힘이 없음 → 뺄 지름길이 없음. 쓰지 않음 |

- 그래서 **1안(Stage 1b + GRL)**으로 합니다. 비교 대상 H4가 같은 Stage 1b의 λ = 0 판이라 효과를 학습 목적 하나로 볼 수 있습니다.

### 1.2 위험 (미리 적어 둠)

- 주제와 라벨이 실제로 얽혀 있지 않거나, H4가 그 얽힘을 쓰지 않으면 효과가 없습니다 → P0a(CPU)로 먼저 봅니다.
- λ가 크면 라벨 신호까지 지웁니다(문체가 주제와 섞인 라벨일수록). λ는 작은 값 하나로 고정합니다(0.1). 결과 뒤 λ 고르기 금지.
- 주제 군집이 문체(=라벨)를 담으면 GRL이 라벨 신호를 지웁니다. 군집을 **라벨을 보지 않은 사전학습 문장 인코더**로, **묶음 평균**(여러 모델 답의 평균)으로 만들고, train에서 군집이 모델과 얼마나 엮이는지(A0-b) 기록합니다.
- Stage 2 재실행 잡음(SK ±0.004, fold별 단독 BA ±0.013: V11 fold 0 0.6019 vs C0h5 0.6148)이 P0b(fold 0 하나)보다 클 수 있습니다. P0b는 거르기만 하고, 판정은 5 fold + H23r + C0h5로 합니다.
- Stage 1b 자체의 재실행 잡음은 재지 않습니다(H9와 같음).
- 기대 크기(추정, 판정과 무관): DeBERTa 단독 −0.01 ~ +0.01, SK −0.004 ~ +0.004.

## 2. 주제 군집 (CPU, 실험 전 고정)

| 항목 | 값 |
|---|---|
| 인코더 | `sentence-transformers/all-MiniLM-L6-v2` (HF, transformers `AutoModel`, 마스크 평균 풀링 → L2 정규화). 풀·train을 학습하지 않은 공개 사전학습 모델. 실행 때 HF commit hash를 로그에 적음 |
| 입력 | 지문 앞 **128토큰**(truncation), 배치 64, fp32 CPU, torch 스레드 4 |
| 파이썬 | `out/v11/H4/smoke/venv/bin/python` (torch 2.15.0+cpu, transformers 5.24.1, 설계 전 확인: 2스레드 33행/초) |
| 풀 행 | **H4 Stage 1b와 같은 230,950행** (`deb_stage1_pool()`과 같은 규칙: 11/18 풀에서 `prompt_group` 끝 id가 train prompt_id인 86행 제거). 풀 `id`로 묶음 |
| 풀 묶음 | `prompt_canon`이 같은 행. **`prompt_canon == ""`(5,926행, 프롬프트 모름)은 행마다 따로 묶음.** 설계 전 확인: 묶음 41,994개 |
| 묶음 벡터 | 묶음 행을 `id` 순 정렬, 8행 넘으면 `default_rng(0)`로 8행 비복원 추출(묶음을 `prompt_canon` 순으로 돌며). 그 행들 임베딩 평균 → L2 정규화. 설계 전 확인: 임베딩할 풀 행 139,312개(약 45~60분, 추정) |
| train 묶음 | `prompt_id` (150개). 18행(17행) 전부 평균 → 18라벨 균형이라 라벨 중립. train 2,699행 임베딩은 따로 저장(A0 점검용) |
| 군집 | `sklearn.cluster.KMeans(n_clusters=64, n_init=4, random_state=0)`를 **풀 묶음 벡터**에 fit. train 프롬프트는 가장 가까운 중심(유클리드, 정규화 벡터)에 배정 |
| **K** | **64 고정** (학습 헤드 목표). 결과 뒤 바꾸지 않음 |
| 탐침용 큰 군집 K8 | 64개 중심을 `KMeans(8, n_init=10, random_state=0)`로 묶은 상위 군집. train 150프롬프트로 프롬프트 그룹 교차검증이 되도록 하는 탐침 전용 목표(라벨 안 봄) |
| 행 군집 | 행의 군집 = 그 묶음의 군집 |
| 저장 | `out/v14/H23/topic/`: `pool_topic.parquet`(id, bundle, c64, c8), `train_topic.csv`(id, prompt_id, c64, c8), `centroids64.npy`, `centroids8.npy`, `train_emb_minilm.npy`, `bundle_vec.npy`, `topic_manifest.json`(인코더 hash, 행·묶음 수, md5) |

### 2.1 군집 점검 (기록만, A0)

- A0-a 군집 크기: 풀 행·묶음 수 최소/중앙/최대, train 프롬프트가 들어간 c64 수·c8 분포.
- A0-b **문체 새는 정도**: train 2,699행을 **행 하나씩** 가장 가까운 중심에 배정한 c64_row에 대해 (1) 자기 프롬프트 c64와 같은 비율(주제 일관성), (2) NMI(c64_row, model) vs NMI(c64_row, prompt_id). (2)의 앞 값이 작을수록 군집이 주제만 담습니다.
- A0-c 풀 얽힘: NMI(c64, 라벨), 라벨별로 가장 큰 c64 몫.

## 3. P0a (CPU, 싸게 먼저, GPU 없이 중단 가능)

### 3.1 지표

- **A1 (주제 탐침, S1 지정)**: H4 DeBERTa **OOF 로짓**(`out/v11/H4/ntl_deb_v11h4_oof.npz` `oof`, 2,699 × 18)으로 train 행의 K8 상위 군집을 맞히는 선형 탐침.
  - 입력: 행마다 로짓에서 행 평균을 뺀 뒤 표준화(학습 fold 평균·표준편차).
  - 모델: `LogisticRegression(C=1.0, max_iter=5000)` (다항, sklearn 기본 lbfgs).
  - 교차검증: `GroupKFold(5)`, 그룹 = `prompt_id`(150개). 같은 프롬프트 행은 학습·평가에 같이 들어가지 않습니다.
  - **우연 수준** = max(① 같은 분할에서 학습 fold 최빈 K8을 답으로 쓴 정확도, ② 프롬프트 → K8 대응을 150프롬프트 사이에서 섞은 순열 200회(`default_rng(0)`)의 같은 탐침 정확도 평균).
  - train은 프롬프트마다 18라벨이 균형이라 **정답 라벨은 주제를 알려 주지 않습니다.** 그래서 로짓이 주제를 맞히면 그 몫은 라벨이 아니라 주제가 로짓에 섞인 몫입니다.
- **A2 (전제, 풀 얽힘)**: 풀에서 주제 → 라벨 예측력. 풀 230,950행, `GroupKFold(5)`(그룹 = 묶음). 학습 fold에서 군집별 라벨 수(+1 평활)로 p(l | c64), 평가 행 예측 = argmax_l p(l | c) / p(l) (라벨 균형 BA용). 18라벨 BA. 우연 수준 1/18 = 0.0556.
- 참고(판정 안 함):
  - A1 같은 탐침을 (a) 프롬프트 평균 로짓(프롬프트마다 18행 평균, 150행)으로, (b) H4 Stage 1b train 로짓(`out/v14/H8/emb/train_logits.npy`), (c) H4 Stage 1b train 임베딩 1024차원(`train_emb.npy`, 내용이 들어 있어 높을 것으로 예상), (d) K64 목표로.
  - **A3 지름길 통계 T**: train 행 i의 군집 c(i)에 대해 u_c = log q(·|c) − 평균(풀 라벨 분포, +1 평활). T = 행 평균 corr(로짓_i − 행 평균, u_c(i)) (18라벨 위 피어슨). 귀무: 프롬프트 → c64 대응을 섞은 순열 1,000회(`default_rng(0)`). T, 귀무 평균·표준편차, z, 한쪽 p. H4 OOF 로짓과 H4 Stage 1b train 로짓 둘 다.

### 3.2 P0a 판정 (실험 전 고정)

| # | 조건 | 거짓이면 |
|:-:|---|---|
| **P0a-1** | A1 탐침 정확도 ≥ 1.5 × 우연 수준 | **GPU 없이 중단(기각)** — "로짓에 주제 정보가 거의 없음" |
| **P0a-2** | A2 풀 주제 → 라벨 BA ≥ 1.5 / 18 = 0.0833 | **GPU 없이 중단(기각)** — "풀에서 주제와 라벨이 얽혀 있지 않음" |

- 둘 다 참일 때만 P0b(GPU)로 갑니다. S2가 판정하고 S3에 진행을 알립니다.

## 4. 학습 (GPU, Stage 1b + GRL)

### 4.1 Stage 1b (H4와 같은 설정 + GRL 헤드)

| 항목 | 값 | H4 |
|---|---|---|
| 시작 가중치 | `out/v10/ntl_deb_v10_stage1.pt` (md5 `5bd3cb4c0fcaeeb13d4a0e556e40e2a9`, 읽기만) | 같음 |
| 데이터 | H4 Stage 1b 풀 **230,950행** + 행마다 `c64` (2장, 풀 `id`로 붙임. 빠진 행 0이어야 함) | 같은 행 |
| 라벨 손실 | CE, label smoothing 0.05, 라벨 균형 가중치(최소 0.545 / 최대 3.623) | 같음 |
| **주제 헤드** | 라벨 헤드와 **같은 풀링 벡터 z**(마스크 평균, dropout 전) → **GRL(λ)** → `Linear(1024→256) → GELU → Dropout(0.1) → Linear(256→64)` | 없음 |
| **주제 손실** | CE(c64), 가중치·smoothing 없음, 행 평균. 전체 손실 = 라벨 손실 + 주제 손실. 주제 헤드는 기울기를 그대로, 인코더는 **−λ ×** 기울기를 받음 | 없음 |
| **λ 일정** | 스텝 < 721(warmup): **0**. 721 → 7,218(절반): 0에서 **0.1**까지 선형. 그 뒤 **0.1** 고정. λ_max = 0.1 고정 | (λ = 0) |
| 주제 헤드 학습률 | 라벨 헤드와 같은 무리(본체 × 20 = 2e-4, 같은 warmup + cosine, weight decay 0.01) | — |
| epoch / 스텝 | 1 / **14,435** (실효 배치 16) | 같음 |
| 학습률·일정 | 본체 1e-5, 헤드 × 20, warmup 5% (721스텝) + cosine, 새 AdamW, 새 GradScaler | 같음 |
| 배치 순서 | `make_batches(..., seed = 43)`. 16행 묶음 순서가 H4와 같아야 함 | 같음 |
| 정밀도 | fp16 autocast + GradScaler, max_len 512, mean pooling, gradient checkpointing(메모리가 넉넉하면 끄는 것은 허용: 수치가 같음) | 같음 |
| 검증 곡선 | train 2,699행, **6점**으로 줄임(기록만, 시간 절약). 0스텝은 꼭 잼 | 30점 |
| 필수 점검 | **0스텝 검증 = 손실 1.1683 ± 0.003, BA 0.5572 ± 0.003** (H4와 같아야 함). 다르면 멈춤 | |
| 기록 | 288스텝마다: 라벨 손실, 주제 손실, 주제 헤드 학습 정확도(최근 288스텝), λ, fp16 overflow, 건너뛴 갱신 | |
| 저장 | `ntl_deb_v14h23_stage1.pt`(fp16, **주제 헤드 빼고** H4 형식 그대로 → Stage 2가 H4 코드로 읽음), `ntl_deb_v14h23_topichead.pt`(주제 헤드만) | |

- **DDP(Kaggle T4 2대)**: 한 최적화 스텝의 16행(H4의 마이크로 배치 8 × 누적 2와 같은 행)을 두 GPU에 8행씩 나눠 기울기 평균. 손실 정규화가 H4와 같아야 합니다(마이크로 배치 가중 평균 ÷ 2 = 두 rank 평균). GPU 한 대 판과 수치가 반올림만큼만 달라야 합니다. S3이 CPU smoke로 "DDP 2 rank 한 스텝 기울기 = 한 프로세스 누적 2 기울기"(작은 DeBERTa, 상대 차이 < 1e-4)를 확인합니다.

### 4.2 Stage 2 (H4와 같음, GRL 없음)

- fp16으로 저장한 `ntl_deb_v14h23_stage1.pt`에서 시작. 2 epoch, 본체 lr 1e-5, 헤드 × 20, warmup 10% + cosine, 실효 배치 16, label smoothing 0.05, 가중치 없음, 배치 seed 42. fold = `analysis_v4/oof_v4.npz`의 `fold`.
- 한 GPU로 해도 됩니다(fold 하나 약 7분).

### 4.3 비교 대상

| 이름 | Stage 1b | Stage 2 | OOF | 쓰는 곳 |
|---|---|---|---|---|
| **V11** | H4 (λ = 0) | v11 실행분 | `out/v11/H4/ntl_deb_v11h4_oof.npz` | 기준 |
| **C0h5** | H4 | Stage 2 재실행 (v12-H5) | `out/v12/H5/ntl_deb_v12h5c0_oof.npz` | V11 쪽 Stage 2 잡음 |
| **H23** | **H4 + GRL (4.1)** | v11과 같음 | `out/v14/H23/ntl_deb_v14h23_oof.npz` | **판정** |
| **H23r** | H23 Stage 1b | Stage 2 fold 5개만 다시 | `out/v14/H23/ntl_deb_v14h23r_oof.npz` | H23 쪽 Stage 2 잡음 |

## 5. P0b (fold 0, GPU ≤ 4시간)

### 5.1 실행

- Kaggle 비공개 커널(T4 2대, `machine_shape` NvidiaTeslaT4, 인터넷 없음), expq `kaggle_kernel`(timeout_h 8).
  1. smoke 커널(≤ 20분): 0스텝 검증 점검, 200스텝 시간·메모리 → Stage 1b 예상 시간.
  2. **smoke로 본 Stage 1b 예상 + 나머지가 4시간(smoke 포함)을 넘으면 본 커널을 내지 말고 S2에 알립니다.** (S2가 S1에 GPU 시간을 묻습니다. 스텝을 줄여 맞추지 않습니다 — H4와 1 epoch를 맞추는 것이 이 비교의 전제.)
  3. 본 커널: Stage 1b + GRL 전체 → Stage 2 **fold 0만** → 추출(아래).
- 추출(본 커널 끝에서):
  - H23 Stage 1b 모델(Stage 2 전)의 train 2,699행 로짓·임베딩 z(H8 `train_logits.npy`·`train_emb.npy`와 같은 정의).
  - 풀 탐침 표본 20,000행(P0a 단계에서 `default_rng(0)`로 230,950행에서 뽑아 `out/v14/H23/topic/probe_ids.npy`로 저장)의 임베딩 z와 주제 헤드 예측.
  - fold 0 OOF 로짓 540행.
- 입력 데이터셋(비공개): v10 Stage 1 가중치, `pool_topic.parquet`, `probe_ids.npy`. DeBERTa 구조는 `blkbeansoymilk/ntl-deberta-v11h4`의 `ntl_deb_base/`, 풀은 `blkbeansoymilk/ntl-open-pool-20261118`.
- 받을 것: `out/v14/H23/p0b/` (Stage 1b 가중치 약 0.87GB, 주제 헤드, 로짓·임베딩, 곡선, 로그). 받기 전에 `df`로 남은 공간 확인(설계 때 27GB).

### 5.2 P0b 지표 (fold 0 = `oof_v4.npz` fold 0, 540행)

- **B1 단독 BA**: H23 fold 0 OOF argmax BA vs **V11 fold 0 DeBERTa 단독 BA**(같은 파일에서 다시 계산, 기대 0.6019). 참고로 C0h5 fold 0(0.6148)도 적음.
- **B2 교체 블렌드 SK fold 0 Δ**: 하이브리드 OOF = V11 DeBERTa OOF에서 fold 0 행만 H23 로짓으로 바꾼 것. 이것으로 h4_eval 경로(분기별 온도, 블렌드 0.6/0.2/0.2, 회사 게이트 fold 밖 LR, Sinkhorn ρ 0.35 2,699행 전체)를 그대로 돌리고, **fold 0 540행에서만** SK BA를 V11과 비교. (fold 0 행의 게이트는 fold 1~4의 H4 로짓으로 학습되므로 H23 쪽에 불리한 근사입니다. 미리 적어 둡니다.)
- **B3 고침/망침**: fold 0에서 V11 SK 오답 → 하이브리드 SK 정답(고침), V11 SK 정답 → 하이브리드 SK 오답(망침).
- **B4 주제 탐침 (기제, 내려가야 함)**: H23 Stage 1b vs H4 Stage 1b(H8 산출물)에서
  - (a) A1 탐침(K8, 프롬프트 그룹 5 fold)을 Stage 1b train 로짓으로,
  - (b) 풀 탐침 표본 20,000행 임베딩 z로 c64를 맞히는 탐침(`LogisticRegression(C=1.0)`, 표준화, `GroupKFold(5)` 그룹 = 묶음),
  - (c) A3 지름길 통계 T(Stage 1b train 로짓),
  - (d) H23 주제 헤드 정확도(표본 20,000행).

### 5.3 P0b 판정 (실험 전 고정, S1 지정 규칙)

| # | 조건 | 거짓이면 |
|:-:|---|---|
| **P0b-1** | B1: H23 fold 0 단독 BA ≥ V11 fold 0 단독 BA | 중단(기각) |
| **P0b-2** | B2: 교체 블렌드 SK fold 0 Δ > 0 | 중단(기각) |
| **P0b-3** | B3: 고침 > 망침 | 중단(기각) |

- 셋 다 참이면 S2가 S1에 5 fold 본 학습 GPU를 ask합니다(아래 6.1, 약 1.5시간).
- B4는 판정에 안 씁니다. (a)·(b)가 H4보다 내려가지 않았으면 "기제 미작동"으로 적습니다.

## 6. 본 평가 (5 fold, P0b 참 + S1 승인 뒤)

### 6.1 학습

- P0b의 H23 Stage 1b 가중치에서 Stage 2 **fold 1~4 + 전체 모델**(H23 OOF 완성), 그리고 **H23r**(fold 0~4 다시, 전체 모델 없음). Kaggle T4(한 대로 충분), 약 1.2~1.5시간(추정: H9 Stage 2 5 fold + 전체 약 38분, 재실행 5 fold 약 33분).
- H23 fold 0은 P0b 것을 그대로 씁니다(같은 설정).

### 6.2 지표

- **SK = 게이트 뒤 + Sinkhorn OOF BA**(주). v11 블렌드(DeBERTa OOF만 교체) → 회사 게이트 → Sinkhorn(ρ 0.35, 2,699행) → argmax. V11 0.6446.
- M0 DeBERTa 단독, M1 블렌드, M2 게이트 뒤, M3, nested(h4_eval 정의).
- Δ: 같은 행 짝 BA 차이. 95% 구간과 P(Δ > 0)는 프롬프트 150개 단위 paired bootstrap 1,000회(rng seed 0, h4_eval `BOOT`). fold 부호: fold별 Δ > 0인 fold 수.
- **G2 test 경로**: v12-H9 `sim_h9.py`를 복사해 군을 V11 / C0h5 / H23 / H23r로. Δ̄ = P 6개(m18, m12, m9, m6, m3, mvar) 평균 Δ의 평균, P7 = P 6개 + imb 시나리오 평균 Δ의 최솟값.
- 8쌍 표(`pair_stats`), 라벨별 게이트 뒤 recall, 바뀐 지문·고침·망침.
- 주제 탐침: B4 (a)·(c)를 H23 OOF 로짓으로도(A1과 같은 계산, H4 OOF 대비).
- **D4P와 함께 쓴 판(보고만)**: `analysis_v14/H19_pair_wide/h19lib.py`의 C4(D4P 4쌍 고정, nested T, β 0.5)를 BASE 게이트 출력만 H23 교체판으로 바꿔 import로 계산. SK, 그리고 가능하면 G2 test 경로. V11 + D4P(SK 0.6468 근처, nested +0.0022) 대비 Δ.

### 6.3 재현·정합 점검 (어긋나면 멈추고 S2에 알림)

| # | 점검 | 기대값 | 허용 |
|:-:|---|---|---|
| R1 | V11: M0 / M1 / M2 / SK | 0.5972 / 0.6342 / 0.6420 / 0.6446 | ±0.0005 |
| R2 | C0h5: M0 / M2 / SK | 0.6039 / 0.6431 / 0.6446 | ±0.0005 |
| R3 | test 경로 V11의 (시나리오, seed)별 BA = `out/v12/H3/sim_runs.csv` BASE 줄 | 같음 | ≤ 1e-9 |
| R4 | 풀 군집: 230,950행 모두 c64 있음, 묶음 41,994, 같은 입력으로 다시 만들면 같은 군집(md5) | 같음 | 정확히 |
| R5 | 학습 로그: 행 230,950, 가중치 최소 0.545 / 최대 3.623, 스텝 14,435, warmup 721, 배치 seed 43, fold 분할 커널과 같음, **0스텝 1.1683 / 0.5572(±0.003)**, λ가 721에서 0, 7,218에서 0.1 | 같음 | 어긋나면 멈춤 |
| R6 | B2 하이브리드에서 fold 0 행을 V11 로짓으로 되돌리면 Δ = 0 | 0 | 정확히 |
| R7 | P0a 탐침: 라벨 원핫(18차원)으로 같은 탐침을 하면 우연 수준 근처(train 라벨 균형 확인) | ≤ 1.2 × 우연 | 기록 |

- selftest(실행 전, CPU): H23 = H23r = V11 OOF로 평가·시뮬레이션 경로를 돌려 Δ가 정확히 0.

## 7. 판정 기준 (실행 전 고정. 결과를 본 뒤 바꾸지 않음)

문턱 근거: Stage 2 재실행만으로 SK가 0.0037 움직였습니다(v10 Stage 1: 0.6390 / 0.6353 / 0.6353). LoRA 시드로도 −0.0015 / −0.0044(v12-H4). 그래서 +0.0040입니다.

| # | 조건 | 기준 | 판정 |
|:-:|---|---|---|
| P0 | P0a-1, P0a-2, P0b-1~3 | 모두 참 | 아니면 그 자리에서 기각 |
| **C1 (주)** | Δ_SK(H23 − V11), P(Δ > 0), Δ > 0인 fold 수 | Δ ≥ **+0.0040**, P ≥ 0.90, ≥ 4/5 | 채택 조건 |
| **C2** | G2 test 경로 P 6개 Δ̄(H23 − V11) | **> 0** | 채택 조건 |
| **C3** | G2 test 경로 P 7개 시나리오 평균 Δ(H23 − V11)의 최솟값 | **≥ −0.0030** | 채택 조건 |
| C4 | Δ_SK(H23 − C0h5) | ≥ +0.0040 | 채택 조건 (V11 실현 운 대조) |
| C5 | Δ_SK(H23r − V11) | > 0 | 채택 조건 (H23 쪽 Stage 2 운 대조) |

결론 규칙:
- **기각**: P0 거짓, **또는** Δ_SK(H23 − V11) ≤ 0, **또는** Δ_SK(H23 − C0h5) ≤ 0, **또는** C2의 Δ̄ < −0.0020.
- **채택(LB 확인 후보)**: C1~C5 모두 참 → 8장 준비 뒤 S1에 `worker_done`으로 올립니다. (v14 규칙: G2 Δ̄ > 0, P7 최솟값 ≥ −0.003일 때만 LB 후보.)
- **보류**: 그 밖. 숫자와 함께 S1에 올립니다.
- 학습·평가가 끝나지 못하면(코드·환경 실패가 고쳐지지 않음) 판정하지 않고 `failed`로 보고합니다. H23r이 없으면 C5를 볼 수 없으므로 최대 보류.
- 주제 탐침(B4)·D4P 판·목표 쌍 상호 오답은 보고만 합니다.

## 8. 채택되면 (S2가 따로 지시할 때만)

1. 후보 노트북 `name_that_llm_v14_H23.ipynb` = `name_that_llm_v11.ipynb`에서 **DeBERTa 가중치·OOF 파일만** H23 것으로(`ntl_deb_v14h23_full.pt`, `ntl_deb_v14h23_oof.npz`, `ntl_deb_base/`). 학습용 노트북은 `name_that_llm_v14_H23_train.ipynb`로 이름을 나눕니다.
2. 비공개 데이터셋 `blkbeansoymilk/ntl-deberta-v14h23`, 커널 폴더 `analysis_v14/H23_topic_grl/kernel/`(`"is_private": true`).
3. 로컬 점검: 커널이 읽을 OOF로 SK가 평가와 같은지(±0.0005).
4. **커널 실행·대회 제출은 하지 않습니다.** S1이 정합니다.

## 9. 파일과 비용

| 항목 | 위치 |
|---|---|
| 설계(S2) | `analysis_v14/H23_topic_grl/design.md`, S3 스펙 `spec_S3.md` |
| 주제 군집(S3, CPU) | `topic_build.py` → `out/v14/H23/topic/` |
| P0a(S3, CPU) | `p0a_eval.py` → `logs/p0a_eval.log` |
| 학습(S3, GPU) | `make_v14_H23.py`(H4 노트북 → `name_that_llm_v14_H23_train.ipynb`), DDP 학습 스크립트, `kernel_p0b/`, `kernel_main/`, `smoke_cpu.py` |
| P0b 평가(S3, CPU) | `p0b_eval.py` → `logs/p0b_eval.log` |
| 본 평가(S3, CPU) | `h23_eval.py`(h9_eval 복사), `sim_h23.py`(sim_h9 복사), `run_h23.sh` |
| 결과 | `analysis_v14/H23_topic_grl/result.md` (숫자는 로그에서 그대로, 판정은 S2) |
| 산출물(git 제외) | `out/v14/H23/` |

- expq 작업(추정): (1) 군집 est_mem_gb 5, est_cores 4(무거움, 혼자 돎), timeout_h 3. (2) P0a est_mem_gb 4, est_cores 2, timeout_h 1. (3) Kaggle 입력 데이터셋 업로드(약 0.9GB). (4) smoke 커널 timeout_h 4, 본 P0b 커널 timeout_h 8. (5) P0b 평가 est_mem_gb 4, est_cores 2, timeout_h 1. (6) 본 학습 커널 timeout_h 8. (7) 본 평가 est_mem_gb 4, est_cores 2, timeout_h 3.
- GPU: P0b Kaggle ≤ 4시간(S1 승인, smoke 포함). 본 학습 약 1.5시간(P0b 참 뒤 S1에 ask).
- 디스크: 받는 산출물 약 1~2GB(Stage 1b 가중치 0.87GB, 전체 모델 0.87GB). 판정 뒤 S3가 삭제 후보와 크기를 result.md에 적습니다.
