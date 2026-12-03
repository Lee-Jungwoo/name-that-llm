# 실험 14-H27 설계: 풀 행 중요도 가중(train 닮음)으로 DeBERTa Stage 1b, H4 분기 교체

작성: S2 "실험 설계 v14-H27" (dispatch ctx_9caf3fcf2e4e), 2026-12-03. 상위: S1 "가설 제안" (v14, ctx_e33261833b1a). 출처: 자체(새 데이터 쓰는 법).
**실행 전에 쓴 문서입니다. 2~4장의 고정값과 3.4·5.3·7장의 판정 기준은 결과를 본 뒤 바꾸지 않습니다.**

## 1. 가설과 바꾸는 요소

- 가설: 풀 행은 train·test와 다른 생성 과정(여러 공개 출처, 다른 설정)에서 왔습니다. 행을 넣고 빼지 않고, **train 지문과 문체·형식이 닮은 정도로 풀 행에 연속 가중치**(밀도비 p(train|x)/p(pool|x), 라벨 안에서 평균 1)를 주면, DeBERTa Stage 1b가 test 분포에 맞춰지고, 블렌드의 DeBERTa 자리(w 0.2)를 **교체**하면 v11이 오릅니다.
- 바꾸는 요소는 **Stage 1b 손실의 행 가중치 하나**입니다(H4: 라벨 균형 가중치 → H27: 라벨 균형 가중치 × 중요도 가중치 w). 데이터 행(H4와 같은 230,950행), 시작 가중치(v10 Stage 1), lr·일정·배치 순서(seed 43)·정밀도, Stage 2, 블렌드 0.6/0.2/0.2, 게이트, G2, Sinkhorn은 v11 그대로입니다.
- 라벨마다 받는 전체 가중치는 H4와 같습니다(라벨 안 평균 1). 바뀌는 것은 **한 라벨 안에서 어떤 행이 그 몫을 많이 받느냐**뿐입니다.
- **추가가 아니라 교체입니다.**
- 앞 시도와 다른 점: v12-H9(DeBERTa Stage 1b 정제 풀 + 새 행), v14-H3·H7·H11(n-gram 풀 행), H12(LoRA Stage 1 정제 풀)는 모두 행을 빼거나 더했습니다. H27은 행 집합을 그대로 두고 가중만 바꿉니다(H7 교훈: 풀을 줄이면 프롬프트 수가 줄어 전이가 떨어짐).

### 1.1 근거

| 근거 | 숫자 | 출처 |
|---|---|---|
| 풀 라벨이 train과 문체로 갈림 | 27개 문체 LR drift AUC: Open Pool v17 kimi-k3 0.8150, gemini-3.7 / 3.8 0.7680 / 0.7570 | docs/09 139·140행 |
| 같은 라벨 안에서도 train에 가까운 행이 더 좋은 학습 행 | markbarney kimi-k3(high) drift 0.6694 → gpt-5.5·kimi 전이 AUC 상승; F6_stylo 필터가 drift를 0.05~0.17 낮추고 전이 AUC를 올림 | docs/09, docs/10 72·176행 |
| 공개 데이터 쪽 보고(우리 재현 아님) | Open Pool v18 자체 대조 `typography-matched sampling` BA +0.0263, 그리고 "Stage 1 행 가중치에 stylo_p_train" 제안 | docs/10 176행 |
| 행 빼기는 실패 | v12-H9 SK −0.0056, v14-H7 M−C −0.0068 | hypotheses_v12/v14 |

### 1.2 가중을 문체로만 만드는 이유 (실행 전 고정)

- 도메인 분류기의 피처는 **문체 통계 27개**(`analysis_intra_org/features.py`, v12-H3·H7·H12와 같은 정의, log1p(clip(x, 0)))만 씁니다. 손으로 만든 피처라 풀을 학습하지 않았고, 230,950행 모두 계산할 수 있습니다(설계 전 측정: 행당 12.5ms, 4프로세스 약 15분).
- MiniLM(H23 `out/v14/H23/topic/`)은 **기록만** 합니다(3.5 R-a). 이유:
  1. H23 임베딩은 풀 139,230행(묶음당 ≤ 8행)뿐이라 나머지 91,720행을 더 임베딩해야 합니다(약 45분, H23 실측 35행/초). P0a 1시간 예산을 넘습니다.
  2. MiniLM은 주제를 담습니다(H23 A0-b: 같은 프롬프트 c64 일치 0.731). 가중이 train 150프롬프트의 **주제**를 따라가면, OOF(train 프롬프트로 평가)에서만 좋아지고 test(새 프롬프트)로는 안 옮겨집니다(v13-H1과 같은 OOF↔LB 어긋남 위험). H23 교훈도 "근거는 주제가 아니라 형식·문체"입니다.
- 풀 열 `style_score`, `match_weight`(풀 제공자가 만든 값, 학습 내용 모름)는 가중에 쓰지 않고 상관만 기록합니다.

### 1.3 위험 (미리 적어 둠)

- 문체 27개가 이미 DeBERTa가 보는 신호라 가중이 효과 없을 수 있습니다(추정).
- 가중이 극단이면 유효 표본이 줄고 일부 행을 외웁니다 → 3.3 자르기·완화 규칙.
- 도메인 분류기가 train 쪽 **라벨 구성**(train 라벨 균형, 풀 불균형)을 배우지 않게 풀 쪽을 라벨 균형으로 맞춰 학습합니다(3.2).
- Stage 2 재실행 잡음(SK ±0.004, fold 0 단독 BA V11 0.6019 vs C0h5 0.6148)이 fold 0 하나보다 클 수 있습니다. P0b는 거르기만 하고 판정은 5 fold + H27r + C0h5로 합니다.
- Stage 1b 자체의 재실행 잡음은 재지 않습니다(H9·H23과 같음).
- 기대 크기(추정, 판정과 무관): DeBERTa 단독 −0.01 ~ +0.01, SK −0.004 ~ +0.004.

## 2. 데이터와 행 (실행 전 고정)

| 항목 | 값 |
|---|---|
| 풀 행 | **H4 Stage 1b와 같은 230,950행** (`deb_stage1_pool()` 규칙: 11/18 풀 md5 `10d1c13b5a9f9a8c3c2cf64a1d4508b8`에서 `prompt_group` 끝 id가 train prompt_id인 86행 제거). 행 순서·`id`는 `out/v14/H23/topic/pool_topic.parquet`(230,950행, 읽기만)과 같아야 함 |
| 풀 묶음(CV 그룹) | `pool_topic.parquet`의 `bundle`(41,973개, `prompt_canon` 빈 행은 행마다 따로) |
| train | `data/name-that-llm/train.csv` 2,699행, 그룹 `prompt_id` 150개, fold = `analysis_v4/oof_v4.npz`의 `fold`(Stage 2·OOF와 같은 분할) |
| 피처 X | 문체 27개(1.2), `features.FEATURES` 순서, log1p(clip(x, 0)), float64 |

## 3. P0a (CPU, ≤ 1시간, GPU 없이 중단 가능)

### 3.1 도메인 분류기 D

- `StandardScaler` → `LogisticRegression(C=1.0, max_iter=5000, lbfgs)`, 목표 = train(1) / 풀(0).
- 학습 가중치: train 행 각 1/2,699, 풀 행 각 1/(18 × n_label(풀)) → 두 쪽 합이 같고, 풀 쪽은 라벨마다 합이 같습니다(train은 이미 라벨 균형). 그래서 D는 라벨 구성 차이가 아니라 같은 라벨 분포 아래의 문체 차이를 배웁니다.
  - (2026-12-03 보충, 본 P0a 실행 전, S3 질문에 답함) 위 값은 **비**만 정합니다. fit마다 학습 행의 가중치 평균이 1이 되게 sw × n / Σsw로 다시 맞춥니다(sklearn 목적 C·Σ s_i·loss_i에서 C = 1이 보통 뜻이 되게). 합 2 그대로 쓰면 C = 1이 표본 2개 분량의 정규화라 D가 거의 학습되지 않습니다. A1 AUC는 학습 행 가중치의 비만 쓰므로 영향 없습니다.
- **5-fold 교차적합**: train 행은 `oof_v4` fold, 풀 행은 묶음 단위 fold(묶음 id를 `default_rng(0).permutation`한 순위 mod 5). fold k 모델 = fold k 밖 train·풀로 학습 → fold k의 train·풀 행 예측 p.

### 3.2 지표

- **A1 전체 AUC**: 교차적합 p로 train vs 풀 ROC AUC, 3.1의 학습 가중치를 `sample_weight`로(라벨 균형 AUC). 가중치 없는 AUC도 기록.
- **A2 라벨별 AUC**: 라벨 l의 train 행(약 150) vs 풀 행(가중치 없음). 18개와 최소/중앙/최대.
- **A3 가중치와 ESS**: 3.3 규칙으로 만든 w의 라벨별 ESS/N = (Σw)² / (n Σw²), 전체 ESS/N(230,950행 모두), 고른 α.
- **A4 대리 효과(cross-fit, 판정에 씀)**: 가중이 풀 학습 모델의 train 전이를 돕는지 싸게 봅니다.
  - 풀 표본: 라벨마다 3,000행(`default_rng(0)`, 230,950행 순서에서 비복원) = 54,000행.
  - 피처: `TfidfVectorizer(analyzer="word", ngram_range=(1, 2), min_df=3, max_features=200_000, sublinear_tf=True)`를 **풀 표본 지문에만** fit.
  - 모델: `SGDClassifier(loss="log_loss", alpha=2e-6, max_iter=20, tol=None, random_state=0)`(18라벨 OvR).
  - fold k(oof_v4)마다 **fold k train 행을 뺀** D_k(train fold k 밖 + 풀 전체로 학습, 3.1 가중치)로 풀 표본의 p → 3.3 규칙(**전체에서 고른 α 그대로**, 표본 안에서 라벨 평균 1로 다시 정규화) → 가중 w_k.
    - 비가중판: sample_weight 1. 가중판: sample_weight w_k. 둘 다 같은 TF-IDF·같은 표본.
    - fold k train 행 예측 → 2,699행 OOF argmax.
  - **Δ_proxy = BA(가중판) − BA(비가중판)**, 프롬프트 150개 paired bootstrap 1,000회(rng seed 0) 95% 구간·P(Δ > 0), fold별 Δ.
- 기록만(판정에 안 씀):
  - R-a MiniLM: H23의 풀 139,230행(`pool_emb_minilm_rows.npy`·`_rowidx.npy`) + train 2,699행(`train_emb_minilm.npy`)에서 같은 3.1 CV로 AUC — 문체만 / MiniLM만 / 문체 + MiniLM. (MiniLM이 크게 더하면 "주제 아니면 형식 정보가 더 있음"으로 적고, 다음 가설 후보로만 남깁니다.)
  - R-b Spearman(w, ·): `style_score`, `match_weight`, `n_words`, `max_sim_train_prompt`, `max_cos_train`.
  - R-c 몫: `source_dataset`별 행 몫 vs 가중치 몫(올라간·내려간 상위 10), H23 `c8` 주제 군집별 행 몫 vs 가중치 몫(주제 쏠림 점검), `gen_reasoning`별 몫(kimi-k3 등).
  - R-d D의 표준화 계수 27개(전체 fit), 라벨별 w 분위수(1·10·50·90·99%), 최대값.
  - R-e 대리 모델 라벨별 recall 변화(가중판 − 비가중판).

### 3.3 가중치 규칙 (실행 전 고정)

1. 교차적합 p(3.1)로 r = p / (1 − p). (p는 [1e-6, 1 − 1e-6]로 자름.)
2. 라벨 l 안에서 r̃ = r / mean_l(r).
3. 완화 지수 α ∈ {1, 0.75, 0.5, 0.25}: u = r̃^α → u = u / mean_l(u) → u = min(u, 10) → w = u / mean_l(u).
4. **α = 그 순서에서 처음으로 "18라벨 모두 ESS/N ≥ 0.30"을 만족하는 값.** 넷 다 못 맞추면 P0a-2 거짓.
5. 최종 Stage 1b 행 가중치 = H4 라벨 균형 가중치(최소 0.545 / 최대 3.623) × w. 전체 평균은 1입니다(점검 R5).
6. 저장: `out/v14/H27/pool_weights.parquet`(`id`, `lab`, `p`, `w`, 행 순서 = pool_topic.parquet), md5를 `out/v14/H27/p0a.json`에.

### 3.4 P0a 판정 (실험 전 고정)

| # | 조건 | 거짓이면 |
|:-:|---|---|
| **P0a-1** | A1 전체 AUC(라벨 균형) **≥ 0.60** | 중단: "풀이 이미 train과 같음" (기각, GPU 안 씀) |
| **P0a-2** | 3.3의 α가 정해짐(18라벨 모두 ESS/N ≥ 0.30) **그리고** 전체 ESS/N **< 0.95** | 중단: 가중이 너무 극단이거나 거의 균일 (기각) |
| **P0a-3** | A4 Δ_proxy **> 0** | 중단: 가중이 풀 학습 모델의 train 전이를 돕지 않음 (기각) |

- 셋 다 참이면 S2가 S1에 GPU(5장 P0b + 6장 본 학습)를 ask합니다.

## 4. 학습 설정 (GPU)

### 4.1 Stage 1b (H4와 같고 행 가중치만 다름)

| 항목 | H27 | H4 (V11) |
|---|---|---|
| 시작 가중치 | `out/v10/ntl_deb_v10_stage1.pt` (md5 `5bd3cb4c0fcaeeb13d4a0e556e40e2a9`, 읽기만) | 같음 |
| 데이터 | H4 Stage 1b 풀 **230,950행** | 같은 행 |
| 손실 | CE, label smoothing 0.05, **행 가중치 = 라벨 균형 × w (3.3)**, H4 노트북의 가중 경로 그대로: `(per_row * weights[batch]).mean()` | 라벨 균형 가중치 |
| epoch / 스텝 | 1 / **14,435** (실효 배치 16) | 같음 |
| 학습률·일정 | 본체 1e-5, 헤드 × 20, warmup 5% (721스텝) + cosine, 새 AdamW (wd 0.01), 새 GradScaler, grad clip 1.0 | 같음 |
| 배치 순서 | `make_batches(..., seed = 43)` (길이 기준, 가중치와 무관). 16행 묶음 순서가 H4와 같아야 함 | 같음 |
| 정밀도 | fp16 autocast + GradScaler, max_len 512, mean pooling | 같음 |
| 검증 곡선 | train 2,699행 **6점**(기록만). 0스텝은 꼭 잼 | 30점 |
| 필수 점검 | **0스텝 검증 = 손실 1.1683 ± 0.003, BA 0.5572 ± 0.003** | |
| 저장 | `ntl_deb_v14h27_stage1.pt` (fp16, H4 형식) | |

- **DDP(Kaggle T4 2대)**: `analysis_v14/H23_topic_grl/h23_train.py`의 DDP 경로(CPU smoke 통과)를 복사해 GRL을 빼고(λ ≡ 0, 주제 헤드 없음) 행 가중치를 넣습니다. 한 스텝 16행을 두 rank에 8행씩, 손실 정규화가 H4와 같아야 합니다.
- **w ≡ 1이면 H4와 같은 손실**이어야 합니다(smoke 점검 S-b).

### 4.2 Stage 2 (H4와 같음)

- `ntl_deb_v14h27_stage1.pt`에서 시작. 2 epoch, 본체 lr 1e-5, 헤드 × 20, warmup 10% + cosine, 실효 배치 16, label smoothing 0.05, **가중치 없음**, 배치 seed 42, fold = `oof_v4.npz`의 `fold`. 한 GPU.

### 4.3 비교 대상

| 이름 | Stage 1b | Stage 2 | OOF | 쓰는 곳 |
|---|---|---|---|---|
| **V11** | H4 (같은 시드 43, 비가중 = **C0의 Stage 1b**) | v11 실행분 | `out/v11/H4/ntl_deb_v11h4_oof.npz` | 기준 |
| **C0h5** | H4 | Stage 2 재실행 (v12-H5) | `out/v12/H5/ntl_deb_v12h5c0_oof.npz` | 같은 시드 비가중 대조의 두 번째 Stage 2 실현 |
| **H27** | **H4 + 행 가중치 w** | v11과 같음 | `out/v14/H27/ntl_deb_v14h27_oof.npz` | **판정** |
| **H27r** | H27 Stage 1b | Stage 2 fold 5개만 다시 | `out/v14/H27/ntl_deb_v14h27r_oof.npz` | H27 쪽 Stage 2 잡음 |

- S1이 요구한 "같은 시드 비가중 Stage 1b(C0)"는 **H4 Stage 1b 자체**입니다(같은 시작·데이터·seed 43·스텝·lr, 가중치만 없음). 그 Stage 2 실현이 이미 둘(V11, C0h5) 있으므로 C0용 GPU는 새로 쓰지 않습니다.

## 5. P0b (fold 0, Kaggle GPU ≤ 4시간, smoke 포함, S1 승인 뒤)

### 5.1 실행

- Kaggle 비공개 커널(T4 2대, 인터넷 없음), expq `kaggle_kernel`(timeout_h 8).
  1. smoke 커널(≤ 20분): 0스텝 검증 점검, 200스텝 시간·메모리 → Stage 1b 예상 시간.
  2. **smoke로 본 예상 합계(smoke 포함)가 4시간을 넘으면 본 커널을 내지 말고 S2에 알립니다.** 스텝을 줄여 맞추지 않습니다.
  3. 본 커널: Stage 1b(가중) 전체 → Stage 2 **fold 0만** → `ntl_deb_v14h27_oof_partial.npz`(fold 0 540행), Stage 1b 가중치, 곡선.
- 입력 데이터셋(비공개, 예 `blkbeansoymilk/ntl-v14h27-in`): v10 Stage 1 가중치, `pool_weights.parquet`. DeBERTa 구조 `blkbeansoymilk/ntl-deberta-v11h4`의 `ntl_deb_base/`, 풀 `blkbeansoymilk/ntl-open-pool-20261118`.
- 받을 것: `out/v14/H27/p0b/` (Stage 1b 가중치 약 0.87GB 포함). 받기 전에 `df -h .` (설계 때 남은 공간 25GB).

### 5.2 P0b 지표 (fold 0 = `oof_v4` fold 0, 540행)

- **B1 단독 BA**(기록): H27 fold 0 argmax BA vs V11 fold 0(기대 0.6019), C0h5 fold 0(0.6148).
- **B2 교체 블렌드 SK fold 0 Δ**: 하이브리드 OOF = V11 DeBERTa OOF에서 fold 0 행만 H27 로짓으로 바꾼 것 → h4_eval 경로(분기별 온도, 블렌드 0.6/0.2/0.2, 회사 게이트 fold 밖 LR, Sinkhorn ρ 0.35, 2,699행 전체) → **fold 0 540행** SK BA를 V11과 비교. (fold 0 행의 게이트는 fold 1~4의 H4 로짓으로 학습되므로 H27 쪽에 불리한 근사입니다.) 참고로 같은 방식의 C0h5 하이브리드 fold 0 Δ도 적습니다(잡음 감).
- **B3 고침/망침**: fold 0에서 V11 SK 오답 → 하이브리드 정답(고침), V11 SK 정답 → 하이브리드 오답(망침).
- 기록: Stage 1b 곡선 6점(H4 곡선 같은 스텝과 차이), 학습 손실, fp16 overflow, 건너뛴 갱신, 시간.

### 5.3 P0b 판정 (실험 전 고정, S1 지정)

| # | 조건 | 거짓이면 |
|:-:|---|---|
| **P0b-1** | B2: 교체 블렌드 SK fold 0 Δ(H27 − V11) **> 0** | 중단(기각) |
| **P0b-2** | B3: 고침 **>** 망침 | 중단(기각) |

- 둘 다 참이면 6장 본 학습으로 갑니다(S1이 P0b와 함께 미리 승인한 경우 바로, 아니면 S2가 S1에 ask).

## 6. 본 평가 (5 fold)

### 6.1 학습

- P0b의 H27 Stage 1b 가중치에서 Stage 2 **fold 1~4 + 전체 모델**, 그리고 **H27r**(fold 0~4 다시, 전체 모델 없음). Kaggle T4(한 대로 충분), 약 1.2~1.5시간(추정: H9 Stage 2 5 fold + 전체 약 38분, 재실행 약 33분). H27 fold 0은 P0b 것을 그대로 씁니다.

### 6.2 지표

- **SK = 게이트 뒤 + Sinkhorn OOF BA**(주). v11 블렌드(DeBERTa OOF만 교체) → 회사 게이트 → Sinkhorn(ρ 0.35, 2,699행) → argmax. V11 0.6446.
- M0 DeBERTa 단독, M1 블렌드, M2 게이트 뒤, M3, nested(h4_eval 정의).
- Δ: 같은 행 짝 BA 차이. 95% 구간과 P(Δ > 0)는 프롬프트 150개 paired bootstrap 1,000회(rng seed 0, h4_eval `BOOT`). fold 부호: fold별 Δ > 0인 fold 수.
- **G2 test 경로**: v12-H9 `sim_h9.py`를 복사해 군을 V11 / C0h5 / H27 / H27r로. Δ̄ = P 6개(m18, m12, m9, m6, m3, mvar) 평균 Δ의 평균, P7 = P 6개 + imb 시나리오 평균 Δ의 최솟값.
- 보고만: 8쌍 표(`pair_stats`), 라벨별 게이트 뒤·단독 recall, 바뀐 지문·고침·망침, 가중치가 크게 바뀐 라벨(R-d) recall 변화.

### 6.3 재현·정합 점검 (어긋나면 멈추고 S2에 알림)

| # | 점검 | 기대값 | 허용 |
|:-:|---|---|---|
| R1 | V11: M0 / M1 / M2 / SK | 0.5972 / 0.6342 / 0.6420 / 0.6446 | ±0.0005 |
| R2 | C0h5: M0 / M2 / SK | 0.6039 / 0.6431 / 0.6446 | ±0.0005 |
| R3 | test 경로 V11의 (시나리오, seed)별 BA = `out/v12/H3/sim_runs.csv` BASE 줄 | 같음 | ≤ 1e-9 |
| R4 | 풀 행: 230,950행, `id` 순서 = `pool_topic.parquet`, 라벨별 행 수 = H4 | 같음 | 정확히 |
| R5 | 학습 로그: 행 230,950, 라벨 균형 가중치 0.545 / 3.623, 최종 행 가중치 평균 1 ± 1e-6·최소·최대(p0a.json과 같음), 가중치 파일 md5, 스텝 14,435, warmup 721, seed 43, fold 분할 = 커널, **0스텝 1.1683 / 0.5572(±0.003)** | 같음 | 어긋나면 멈춤 |
| R6 | B2 하이브리드에서 fold 0 행을 V11 로짓으로 되돌리면 Δ = 0 | 0 | 정확히 |
| R7 | P0a: D 교차적합에서 fold별 학습·예측 train prompt_id 교집합 0, 풀 묶음 교집합 0 | 0 | 정확히 |

- smoke(CPU, 실행 전): S-a 작은 DeBERTa로 학습 경로가 돔, **S-b w ≡ 1이면 H4 코드와 손실·기울기 같음(최대 차이 0)**, S-c DDP 2 rank(gloo) 한 스텝 기울기 = 한 프로세스 누적 2(상대 차이 < 1e-4), S-d 저장한 Stage 1b를 H4 Stage 2 코드가 읽음.
- selftest(평가 전, CPU): H27 = H27r = V11 OOF로 평가·시뮬레이션 경로를 돌려 Δ가 정확히 0.

## 7. 판정 기준 (실행 전 고정. 결과를 본 뒤 바꾸지 않음)

문턱 근거: Stage 2 재실행만으로 SK가 0.0037 움직였습니다(v10 Stage 1: 0.6390 / 0.6353 / 0.6353). 그래서 +0.0040입니다.

| # | 조건 | 기준 | 판정 |
|:-:|---|---|---|
| P0 | P0a-1~3, P0b-1~2 | 모두 참 | 아니면 그 자리에서 기각 |
| **C1 (주)** | Δ_SK(H27 − V11), P(Δ > 0), Δ > 0인 fold 수 | Δ ≥ **+0.0040**, P ≥ 0.90, ≥ 4/5 | 채택 조건 |
| **C2** | G2 test 경로 P 6개 Δ̄(H27 − V11) | **> 0** | 채택 조건 |
| **C3** | G2 test 경로 P 7개 시나리오 평균 Δ(H27 − V11)의 최솟값 | **≥ −0.0030** | 채택 조건 |
| C4 | Δ_SK(H27 − C0h5) | ≥ +0.0040 | 채택 조건 (같은 시드 비가중 대조의 다른 실현) |
| C5 | Δ_SK(H27r − V11) | > 0 | 채택 조건 (H27 쪽 Stage 2 운) |

결론 규칙:
- **기각**: P0 거짓, **또는** Δ_SK(H27 − V11) ≤ 0, **또는** Δ_SK(H27 − C0h5) ≤ 0, **또는** C2의 Δ̄ < −0.0020.
- **채택(LB 확인 후보)**: C1~C5 모두 참 → 8장 준비 뒤 S1에 `worker_done`으로 올립니다.
- **보류**: 그 밖. 숫자와 함께 S1에 올립니다.
- 학습·평가가 끝나지 못하면(코드·환경 실패가 고쳐지지 않음) 판정하지 않고 `failed`로 보고합니다. H27r이 없으면 C5를 볼 수 없으므로 최대 보류.

## 8. 채택되면 (S2가 따로 지시할 때만)

1. 후보 노트북 `name_that_llm_v14_H27.ipynb` = `name_that_llm_v11.ipynb`에서 **DeBERTa 가중치·OOF 파일만** H27 것으로(`ntl_deb_v14h27_full.pt`, `ntl_deb_v14h27_oof.npz`, `ntl_deb_base/`). 학습용 노트북은 `name_that_llm_v14_H27_train.ipynb`.
2. 비공개 데이터셋 `blkbeansoymilk/ntl-deberta-v14h27`, 커널 폴더 `analysis_v14/H27_pool_iw/kernel/`(`"is_private": true`).
3. 로컬 점검: 커널이 읽을 OOF로 SK가 평가와 같은지(±0.0005).
4. **커널 실행·대회 제출은 하지 않습니다.** S1이 정합니다.

## 9. 파일과 비용

| 항목 | 위치 |
|---|---|
| 설계(S2) | `analysis_v14/H27_pool_iw/design.md`, S3 스펙 `spec_S3.md` |
| P0a(S3, CPU) | `p0a_iw.py` → `logs/p0a_iw.log`, `out/v14/H27/p0a.json`, `out/v14/H27/pool_weights.parquet`, 문체 캐시 `out/v14/H27/stylo27_{pool,train}.npy` |
| 학습(S3, GPU) | `make_v14_H27.py`(H4 노트북 → `name_that_llm_v14_H27_train.ipynb`), `h27_train.py`(h23_train 복사), `kernel_smoke/`, `kernel_p0b/`, `kernel_main/`, `smoke_cpu.py` |
| P0b 평가 | `p0b_eval.py` → `logs/p0b_eval.log` |
| 본 평가 | `h27_eval.py`(h9_eval 복사), `sim_h27.py`(sim_h9 복사), `run_h27.sh` |
| 결과 | `analysis_v14/H27_pool_iw/result.md` (숫자는 로그에서 그대로, 판정은 S2) |
| 산출물(git 제외) | `out/v14/H27/` |

- expq 작업(추정): (1) P0a est_mem_gb 5, est_cores 4(무거움, 혼자 돎), timeout_h 2. (2) Kaggle 입력 데이터셋 업로드(약 0.9GB). (3) smoke 커널 timeout_h 4, 본 P0b 커널 timeout_h 8. (4) P0b 평가 est_mem_gb 4, est_cores 2, timeout_h 1. (5) 본 학습 커널 timeout_h 8. (6) 본 평가 est_mem_gb 4, est_cores 2, timeout_h 3.
- GPU: P0b Kaggle ≤ 4시간(smoke 포함, Stage 1b DDP 약 3시간 추정). 본 학습 약 1.5시간. **P0a 참 뒤 S1에 둘을 함께 ask**(P0b 참일 때만 본 학습).
- 디스크: 받는 산출물 약 2GB(Stage 1b 가중치 0.87GB, 전체 모델 0.87GB). 판정 뒤 S3가 삭제 후보와 크기를 result.md에 적습니다.
