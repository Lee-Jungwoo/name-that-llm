# 실험 14-H21 설계: 같은 프롬프트 묶음 안 상대 비교 집합 모델(set transformer)

작성: S2 "실험 설계 v14-H21" (dispatch ctx_bcc33a72dee9), 2026-12-03. 상위: S1 "가설 제안" (v14, ctx_e33261833b1a). 출처: 자체(새 아키텍처 + 풀 묶음 데이터). 자원: CPU만.
**실행 전에 쓴 문서입니다. 2~5장의 고정값과 7장의 판정 기준은 결과를 본 뒤 바꾸지 않습니다.**

## 1. 가설과 바꾸는 요소

- 가설: v11은 지문마다 따로 18라벨 점수를 냅니다. 묶음 구조는 후처리(G2 중심화 γ(n_c), Sinkhorn)로만 씁니다. 같은 프롬프트 묶음의 **다른 지문을 함께 보고** 라벨을 내는 집합 모델(묶음 안 self-attention)을 풀 묶음으로 학습해 v11에 섞으면, 독립 점수 + 후처리보다 낫습니다.
- 바꾸는 요소는 **집합 모델 점수 M_SET을 블렌드에 더하는 것** 하나입니다. 세 분기, 분기별 온도, 블렌드 비(0.6 / 0.2 / 0.2), 회사 게이트, G2 γ(n_c), Sinkhorn(ρ 0.35)은 v11 그대로입니다.
- 11-H2(Centered Twins)와 다른 점: 11-H2는 묶음 평균을 뺀 피처로 **독립** 분류기를 학습했습니다(n-gram 단독 +0.043, 게이트 뒤 +0.0011). H21은 묶음 평균 빼기(IND 대조군에도 넣음) **위에** 묶음 안 상호작용(attention)이 더하는 몫을 봅니다. 그래서 대조군 IND는 "같은 피처 + 같은 중심화 + attention만 끔"입니다.
- 11-H1 교훈: 할당 이득은 m에 달려 있습니다(m18 +0.109, m3 −0.0003). test의 m은 작다고 봅니다(추정, 11-H1 탐색 제출 LB 0.607). 그래서 P0와 판정 모두 m별로 봅니다.

## 2. 데이터 (고정)

### 2.1 풀 묶음

| 항목 | 값 |
|---|---|
| 원천 | `analysis_corpus/common.py`의 `load_pool(columns=("id", "text", "model", "prompt_canon", "match_weight"))` (라벨 18개, train과 정규화 텍스트가 같은 지문 제외. 설계 전 확인: 231,036행, 제외 0행) |
| 누수 점검 | `data/open-pool/ntl_open_pool.parquet`의 `flag_near_train_prompt`, `flag_train_prompt_regen`이 모두 False (설계 전 확인: 둘 다 0행) |
| 묶음 | `prompt_canon`이 같은 행. **서로 다른 라벨이 3개 이상인 묶음만** (설계 전 확인: 17,401개) |
| 묶음 안 중복 | (묶음, 라벨)마다 지문 하나만: `rng = default_rng(0)`, 묶음을 `prompt_canon` 순, 라벨을 LABELS 순으로 돌며 그 칸의 행(풀 `id` 순 정렬) 중 하나를 균등 추출. 설계 전 확인: 149,548칸 |
| 검증 분할 | `zlib.crc32(prompt_canon.encode()) % 5 == 0`이면 VAL_P(설계 전 확인: 3,406묶음), 나머지 TRAIN_P |
| n-gram 교차 분할 | `zlib.crc32(prompt_canon.encode()) % 2`로 반 A(0)·반 B(1) (2.3) |
| 저장 | `out/v14/H21/data/pool_set.parquet`: `id, model, y, prompt_canon, split(TRAIN_P/VAL_P), half(A/B), text_sha1` |

라벨별 칸 수는 가장 적은 gemini-3.7-flash 1,269, 가장 많은 claude-sonnet-5 11,491입니다(설계 전 확인). 학습 손실에 라벨 균형 가중치를 줍니다(3.3).

### 2.2 지문 피처 s (35개, 풀을 보지 않음)

- 문체 27개: `analysis_corpus/common.py`의 `stylo_feats`(노트북 정의 그대로, `STYLO_NAMES` 순서). 모두 0 이상인지 assert한 뒤 `log1p`.
- 구조 8개 (새로 정의, 목록·문단 같은 "상대 피처" 후보). 줄 = `text.split("\n")`에서 공백만인 줄을 뺀 것:
  1. `log1p(줄 수)`
  2. `log1p(문단 수)`: `re.split(r"\n\s*\n", text.strip())`의 빈 아닌 조각 수
  3. 글머리 줄 비율: `^\s*[-*•]\s` 줄 / 줄 수
  4. 번호 줄 비율: `^\s*\d+[.)]\s` 줄 / 줄 수
  5. `log1p(제목 줄 수)`: `^#{1,6}\s`
  6. `log1p(굵게 수)`: `text.count("**") // 2`
  7. `log1p(줄당 단어 수 평균)`: 단어는 `[A-Za-z’']+`
  8. 콜론으로 끝나는 줄 비율: `:\s*$`
- 표준화: TRAIN_P 칸의 평균·표준편차로 z-점수(표준편차 0이면 1). train·test·VAL_P에도 같은 값으로.

### 2.3 풀 교차 n-gram 점수 f (18개, 풀을 보지 않음)

- v11 n-gram 분기의 피처·분류기 정의를 노트북 `name_that_llm_v11.ipynb`에서 그대로 읽어 씁니다(VIEWS 4개 TF-IDF + 문체 블록 `stylo_alpha` 0.2, `LinearSVC(C=0.1)`, 풀 라벨 균형 가중치 `ngram_pool_balance`). **train 행은 넣지 않습니다**(train 가중치 12 없음).
- 모델 A = 반 A 칸만으로 학습(어휘도 반 A로 fit), 모델 B = 반 B 칸만으로 학습.
- 점수: 반 B 칸 ← 모델 A, 반 A 칸 ← 모델 B (묶음 단위 교차라 한 묶음은 한 모델이 점수를 냄). **train 2,699행·공개 test 3행 ← 모델 A.** (반 A·B 크기가 같아 풀 점수와 train 점수의 학습량이 같습니다.)
- 온도: `T_ng = best_t(풀 전체 교차 점수, y)` (h1lib `best_t` 격자). `f = lsm(점수, T_ng)`.
- 기록(판정 안 함): 풀 교차 BA, train BA(모델 A, 참고로 모델 B도), v8 n-gram OOF BA와의 비교, train에서 f argmax와 v8 n-gram argmax의 일치율.

### 2.4 train·test의 묶음

- train(OOF 판정): `fast_clusters(train 2,699 text, 0.9)` (H1 `common.py`, 노트북 `topic_clusters`와 같은 분할, 197묶음). prompt_id는 쓰지 않습니다.
- test 경로 시뮬레이션: 시나리오 표본마다 그 지문들로 `fast_clusters(…, 0.9)`를 다시 만듦(sim_h1se.py와 같음, merge 적용 뒤의 묶음).
- 묶음 크기 제한 없음(1이면 자기만 봄, 18 넘는 합쳐진 묶음도 그대로).

## 3. 모델 (고정)

### 3.1 입력

지문 i, 묶음 B(i 포함)에서 `u_i = [f_i, f_i − mean_B f, s_i, s_i − mean_B s]` (18 + 18 + 35 + 35 = 106차원). 묶음 크기 1이면 뺀 부분은 0.

### 3.2 구조 (torch, CPU)

| 군 | 구조 | 역할 |
|---|---|---|
| **SET** | `h = Linear(106→128)(u)` → 블록 2개 [`h += Drop(MHA(LN(h)))` (4 heads, 묶음 안만 보도록 key padding mask) ; `h += Drop(FFN(LN(h)))` (128→256 GELU →128)] → `LN` → `Linear(128→18)` | **판정군** |
| **IND** | SET과 같고 **attention 부분층만 뺌** (FFN·LN·입력 106차원 그대로, 같은 학습 절차) | P0 대조군(같은 피처 + 중심화, 상호작용 없음) |
| IND0 | IND와 같고 입력을 `[f_i, s_i]` 53차원으로(중심화 없음) | 참고(중심화 몫) |

- Dropout 0.1, 위치 정보 없음(순서 무관). 파라미터 수를 로그에 적습니다.

### 3.3 학습

- 데이터: TRAIN_P 묶음. epoch마다 묶음마다 `m ~ 균등{2, …, 그 묶음 라벨 수}`, 라벨 m개를 무작위로 골라 그 칸만 씀. 그리고 묶음의 15%를 다른 무작위 묶음과 합침(test 군집 합침 대비, 합친 묶음에는 같은 라벨이 둘 있을 수 있음).
- 손실: 지문별 18라벨 cross entropy, 라벨 가중치 `w_k ∝ 1 / (TRAIN_P에서 라벨 k 칸 수)`, 칸 평균이 1이 되게 정규화.
- AdamW lr 1e-3, weight decay 0.01, 배치 32묶음, epoch ≤ 30, VAL_P 손실로 early stopping(patience 4, 가장 좋은 epoch 가중치).
- VAL_P 평가 묶음: 묶음마다 `m ~ 균등{2, …, 라벨 수}`를 `default_rng(0)`로 한 번 뽑아 고정, 합침 없음.
- 시드 0, 1, 2로 군마다 3개 학습. 군의 점수 = 3개 모델 로짓 평균 → `T_arm = best_t(VAL_P 평균 로짓, y)` → `M_arm = lsm(평균 로짓, T_arm)`. 시드 하나짜리 점수도 저장(잡음 측정).
- `torch.manual_seed(seed)`, `torch.set_num_threads(4)`, `torch.use_deterministic_algorithms(True)`.
- 기록: epoch별 TRAIN·VAL 손실, 고른 epoch, VAL_P 지문 BA(argmax), VAL_P에서 m 18(라벨 ≥ 12 묶음 전부)·6·3로 다시 뽑은 묶음의 BA(SET, IND, IND0, f argmax).

## 4. 섞기와 군 (고정)

- `MIX = (1 − w) · BLEND + w · M_arm`, **w = 0.2 고정** → 회사 게이트 v11 그대로(게이트의 회사별 특화 LR 입력에는 M을 넣지 않음).
  - w 0.2 이유: 집합 모델은 상대 정보를 보는 별도 계통이라 v11 n-gram 몫(0.2)과 같은 크기로 둡니다. 약한 분기에 쓰던 0.1(v12-H8·H12, v14-H1)보다 크게 잡았습니다. 결과를 본 뒤 바꾸지 않습니다.
- M_arm은 묶음에 따라 달라집니다. OOF 판정은 2.4의 train 197묶음, 시나리오는 표본마다 다시 만든 묶음으로 계산합니다. 집합 모델은 train 라벨을 보지 않으므로 fold와 무관합니다.
- 게이트를 표본 행에만 쓰는 함수 `gate_rows(blend_lp_sub, src)`(h1lib `Blend.gate` 복사, 특화 LR 출력 `spec[src]` 사용)를 둡니다. R6로 전체 행에서 `Blend.gate`와 같은지 봅니다.

| 군 | 점수 | 역할 |
|---|---|---|
| **BASE** | v11 gate(BLEND) | 기준 |
| **SET** | gate(0.8 · BLEND + 0.2 · M_SET) | **판정군** |
| IND | gate(0.8 · BLEND + 0.2 · M_IND) | 대조(C4) |
| IND0 | gate(0.8 · BLEND + 0.2 · M_IND0) | 참고 |
| 참고 w 표 | SET에서 w ∈ {0.1, 0.2, 0.3, 0.5}, nested w(4개 fold SK로 고름) | 판정 안 함 |
| 참고 시드 | SET 시드 하나짜리 3개 각각의 SK Δ | 잡음 측정, 판정 안 함 |

- DeBERTa: 판정 = H4(`out/v11/H4/ntl_deb_v11h4_oof.npz`). 가드 = C0(`out/v11/H4/c0/ntl_deb_v11c0_oof.npz`): BASE·SET만 다시 계산.

## 5. 지표

### 5.1 P0 (CPU, fold 0만, 본 평가 전에)

- 행: `analysis_v4/oof_v4.npz`의 fold 0 (540행, 프롬프트 30개).
- 시나리오: m18(fold 0 전체, R = 1), m6, m3(fold 0 프롬프트마다 m개, R = 20, 난수 `default_rng([crc32("p0_m6"), seed])`처럼 이름별). 표본마다 그 행들로 `fast_clusters(…, 0.9)`.
- (a) **집합 모델 단독**: 표본마다 M_SET, M_IND, M_IND0(그 표본 묶음으로 계산)의 argmax BA. Δa(m) = BA(SET) − BA(IND)의 반복 평균.
- (b) **v11 + 집합 모델**: 표본마다 경로 = 군 점수 → `center_by_cluster_gamma(…, G2)` → Sinkhorn(표본 크기와 상관없이 항상, ρ 0.35, 10회, 0.5) → argmax. SET − BASE의 BA Δ, 바뀐 지문 수, 고침(BASE 틀림 → SET 맞음), 망침(BASE 맞음 → SET 틀림)의 반복 평균. IND·IND0도 같은 표(참고).

| # | 조건 (실험 전 고정) | 거짓이면 |
|:-:|---|---|
| **P0-1** | (Δa(18) + Δa(6) + Δa(3)) / 3 > 0 | 본 평가 없이 **기각**(상호작용 없음) |
| **P0-2** | Σ_m 평균 고침(SET) > Σ_m 평균 망침(SET), m ∈ {18, 6, 3} | 본 평가 없이 **기각** |

- 함께 기록(판정 안 함): VAL_P의 SET − IND(3.3), m별 Δa와 BA, (b)의 IND·IND0.

### 5.2 OOF (주)

- **SK = 게이트 + Sinkhorn OOF BA**: gate(MIX) → `sinkhorn_balance`(ρ 0.35, 10회, damping 0.5, 2,699행 전체) → argmax. v11 BASE 0.6446.
- M1 블렌드(게이트 전) BA, M2 게이트 뒤 BA(v11 0.6420).
- Δ: 같은 행 짝 BA 차이. 95% 구간과 P(Δ > 0)는 프롬프트 150개 단위 paired bootstrap 1,000회(rng seed 0, h1se_eval.py와 같은 BOOT 생성 순서). fold 부호: fold별 BA 차이 > 0인 fold 수.
- 차이 줄: SET − BASE(주), IND − BASE, IND0 − BASE, **SET − IND**(C4).
- 8쌍 표(`pair_stats`, 게이트 뒤·SK), 8쌍 상호 오답 합·전체 오답, 라벨별 SK recall 변화, 바뀐 지문·고침·망침.

### 5.3 G2 test 경로

- `analysis_v14/H1_style_emb/sim_h1se.py`를 **복사해** 군을 BASE · SET · IND로 바꿉니다. 표본마다 `M = set_predict(arm, F[src], cl)` (merge 적용 뒤 묶음 cl), `G_arm = gate_rows((1 − w) · B[src] + w · M, src)`, 그다음 `center_by_cluster_gamma(G2)` → 지문 200개 이상이면 Sinkhorn → argmax. BASE는 sim_h1se.py와 같은 값이어야 합니다(R4).
- 시나리오 17개, 난수 규칙, Δ̄(P 6개 m18·m12·m9·m6·m3·mvar 평균 Δ의 평균), P 7개(+ imb) 평균 Δ의 최솟값, bootstrap, m18 목표 4쌍 상호 오답은 그대로입니다.

### 5.4 재현·정합 점검 (하나라도 어긋나면 멈추고 S2에 알림)

| # | 점검 | 기대값 | 허용 |
|:-:|---|---|---|
| R1 | H4 BASE M1 / M2 / SK | 0.6342 / 0.6420 / 0.6446 | ±0.0005 |
| R2 | 풀 묶음: 플래그 두 개 True 0행, train 정규화 텍스트와 같은 행 0, 묶음 17,401, 칸 149,548, VAL_P 3,406, `pool_set.parquet`을 다시 만들어 같음 | 같음 | 정확히 |
| R3 | n-gram 교차: 모델 A 학습 id ∩ (반 B id ∪ train id) = ∅, 모델 B도 같게. 어휘 fit 행도 같은 조건 | 공집합 | 정확히 |
| R4 | test 경로 BASE의 (시나리오, seed)별 BA = `out/v12/H12/sim_runs.csv` BASE 줄 | 같음 | ≤ 1e-9 |
| R5 | 순서 무관: train 197묶음 안에서 행 순서를 섞어(seed 0) `set_predict` → 되돌린 값과 원래 값 | 같음 | 최대 절대 차이 ≤ 1e-5 |
| R6 | `gate_rows(B, ALL)` = `Blend.gate(B)` | 같음 | 정확히 0 |
| R7 | `set_predict`를 두 번 불러 같은 값, 저장 가중치를 다시 읽어 같은 값 | 같음 | 정확히 0 |
| R8 | 정렬: 피처 행 순서 = `oof_v10.npz` ids, 모든 값 유한 | 같음 | 정확히 |

- selftest: **w = 0**으로 모든 Δ(OOF, test 경로, P0 (b))가 정확히 0인지 봅니다.

## 6. 함께 보고할 것 (판정에 안 씀)

- 2.3 n-gram 교차 점수 BA들, 3.3 학습 곡선과 VAL_P 표, 모델 파라미터 수, 학습 시간.
- P0 표 전부(m별 a·b, SET·IND·IND0).
- 요약 표: BASE / SET / IND / IND0의 M1, M2, SK, fold별 SK. 차이 줄의 점 추정, 95% 구간, P, fold별 Δ.
- 가드 표(C0), w 표와 nested w, 시드 하나짜리 3개의 SK Δ 범위.
- 8쌍 표(BASE → IND → SET), 라벨별 recall 변화.
- G2 test 경로: 시나리오별 평균 Δ(SET − BASE, IND − BASE), Δ̄ bootstrap 구간, m18 목표 4쌍 상호 오답.
- 판정 뒤 삭제 후보와 크기(12-03 디스크 규칙).

## 7. 판정 기준 (실행 전 고정. 결과를 본 뒤 바꾸지 않음)

Δ는 같은 DeBERTa(H4)의 BASE 대비입니다. 문턱 근거: LoRA 시드만 바꿔도 게이트 + Sinkhorn이 −0.0015 / −0.0044 움직였습니다(v12-H4). 집합 모델 잡음은 시드 3개 평균으로 줄이고, 시드별 범위를 함께 적습니다.

| # | 조건 | 기준 | 판정 |
|:-:|---|---|---|
| P0 | 5.1 P0-1, P0-2 | 모두 참 | 아니면 바로 기각 |
| **C1 (주)** | Δ_SK(SET − BASE), P(Δ > 0), Δ > 0인 fold 수 | Δ ≥ +0.0040, P ≥ 0.90, ≥ 4/5 | 채택 조건 |
| **C2** | G2 test 경로 P 6개 Δ̄(SET − BASE) | > 0 | 채택 조건 |
| **C3** | G2 test 경로 P 7개 시나리오 평균 Δ(SET − BASE)의 최솟값 | ≥ −0.0030 | 채택 조건 |
| C4 | Δ_SK(SET − IND) (점 추정) | > 0 | 채택 조건 (상호작용 몫) |
| G1 | 가드: C0 DeBERTa에서 Δ_SK(SET − BASE) | ≥ 0 | 채택 조건 |

결론 규칙:
- **기각**: P0 거짓, **또는** Δ_SK(SET − BASE) ≤ 0, **또는** C2의 Δ̄ < −0.0020.
- **채택(LB 후보)**: C1, C2, C3, C4, G1 모두 참 → 8장 준비 뒤 S1에 올립니다.
- **보류**: 그 밖. C1~C3이 참이고 C4만 거짓이면 "이득이 상호작용이 아니라 중심화에서 옴"으로 적고, IND 숫자와 함께 S1에 올립니다.
- 데이터·학습·평가가 끝나지 못하면(코드·환경 실패가 고쳐지지 않음) 판정하지 않고 `failed`로 보고합니다.
- 목표 4쌍 상호 오답 변화는 보고만 합니다(재실행 잡음 ±2~3).

## 8. 채택되면 (S2가 따로 지시할 때만)

- 노트북 `name_that_llm_v14_H21.ipynb` = v11 노트북 + 셀 하나(풀 반 A로 n-gram 모델 A 학습 → train·test f, 문체·구조 s, 집합 모델 가중치로 test 묶음(노트북 `topic_clusters` 거리 0.9)에 M_SET, OOF는 train 197묶음) + 블렌드 셀에 `0.8 · blend + 0.2 · M` 한 줄. 집합 모델 가중치·표준화 값·T는 비공개 Kaggle 데이터셋으로.
- 커널 push·실행, 대회 제출은 하지 않습니다. S2가 S1에 `worker_done`으로 후보를 올리고 S1이 정합니다.

## 9. 파일과 비용

| 항목 | 위치 |
|---|---|
| 설계(S2) | `analysis_v14/H21_set_model/design.md`, S3 스펙 `spec_S3.md` |
| 데이터(S3, .venv) | `h21_data.py` → `out/v14/H21/data/` (`pool_set.parquet`, `feat_s.npz`: 풀·train·test s 35개와 표준화 값) (R2) |
| n-gram 교차(S3, .venv) | `h21_ngram.py` → `out/v14/H21/data/feat_f.npz` (풀 교차 점수, train·test 모델 A 점수, T_ng) (R3) |
| 집합 모델(S3, torch venv) | `h21lib.py`(모델, `set_predict`, `gate_rows`), `h21_train.py` → `out/v14/H21/models/` (가중치, T, 학습 로그) |
| P0(S3, torch venv) | `p0_eval.py` → `logs/p0_eval.log` |
| 평가(S3, torch venv) | `h21_eval.py`(5.2, R1·R5~R8, selftest), `sim_h21.py`(5.3, R4), `run_h21.sh` |
| 결과 | `analysis_v14/H21_set_model/result.md` (숫자는 로그에서 그대로, 판정은 S2) |

- 파이썬: 데이터·n-gram은 `.venv`, 집합 모델·P0·평가·시뮬레이션은 `out/v11/H4/smoke/venv/bin/python`(torch 2.15.0+cpu, sklearn 1.9.1, pandas 3.1.1, 설계 전 확인). 패키지를 설치하지 않습니다.
- **GPU 쓰지 않습니다.** 사전학습 인코더 임베딩은 쓰지 않습니다(H1 실측 CPU 4.3행/초라 풀 묶음 15만 칸에 약 10시간. 대신 n-gram 교차 점수 + 문체·구조 피처).
- expq 작업(추정): (1) 데이터 est_mem_gb 4, est_cores 1, timeout_h 1. (2) n-gram 교차 est_mem_gb 10(무거움, 혼자 돎), est_cores 1, timeout_h 6. (3) 집합 모델 학습 est_mem_gb 4, est_cores 4, timeout_h 6. (4) P0 est_mem_gb 3, est_cores 1, timeout_h 1. (5) selftest + 평가 + 시뮬레이션 est_mem_gb 4, est_cores 2, timeout_h 4.
- 산출물은 1GB 아래로 예상합니다(추정).
