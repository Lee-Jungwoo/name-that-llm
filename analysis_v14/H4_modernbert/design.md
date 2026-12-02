# 실험 14-H4 설계: 영어 웹 사전학습 현대 인코더 ModernBERT-large를 네 번째 분기로 더하기

작성: S2 "실험 설계 v14-H4" (dispatch ctx_afee30958222, 상위 S1 ctx_e33261833b1a), 2026-12-02. 출처: 자체 + v14-H2 S2 제안(새 아키텍처).
**실행 전에 쓴 문서입니다. 3.4절(P0)과 6장(판정)의 기준은 결과를 본 뒤 바꾸지 않습니다.**
틀은 `analysis_v14/H2_canine/design.md`(v14-H2)와 같습니다. 같은 표본 풀, 같은 fold 0, 같은 P0 기준 숫자를 쓰고, P0-5 하나를 더합니다.

## 1. 가설과 바꾸는 요소

- 가설: v14-H2(CANINE-C)는 P0에서 기각됐습니다(fold 0 단독 BA 0.3593). 다국어 위키백과 사전학습이라 영어 문체 표현이 약했던 것으로 봅니다(추정). **영어 웹·코드 2T 토큰으로 사전학습한 현대 인코더 ModernBERT-large**(`answerdotai/ModernBERT-large`, 2024-12, Apache 2.0)를 Open Pool로 미세조정해 네 번째 분기로 섞으면, DeBERTa-v3-large와 사전학습 데이터 시기·토크나이저·구조가 달라 기존 분기와 오차가 덜 겹칩니다. 그래서 게이트 + Sinkhorn(SK) OOF BA와 G2 test 경로가 오릅니다.
- 바꾸는 요소는 **ModernBERT-large 분기 하나를 블렌드에 더하는 것**입니다. 아래는 v11 그대로 둡니다.
  - n-gram(v8), 4B LoRA(v9), DeBERTa(H4), 분기별 온도(OOF NLL 최소).
  - 회사 게이트(α, C, 특화 LR 입력은 세 분기 ng·4B·deb 그대로), Sinkhorn(ρ 0.35), test 후처리 G2 γ(n_c).
- 블렌드 몫은 실험 전에 고정합니다: **ModernBERT w = 0.15, 기존 몫은 비례로 0.85배** → ng 0.17 / 4B 0.51 / deb 0.17 / MB 0.15.

### 백본 (실험 전 고정)

| 항목 | ModernBERT-large (고름) | DeBERTa-v3-large (지금 분기) |
|---|---|---|
| 사전학습 데이터 | 영어 웹·코드·과학 글 2T 토큰, 2024년 | 160GB 말뭉치(위키·책·웹), 2021년 |
| 토크나이저 | OLMo 기반 BPE, 어휘 50,368 | SentencePiece, 어휘 128k |
| 구조 | 28층, 은닉 1,024, GeGLU 2,624, RoPE, 국소(128) / 전역 주의 3층마다 1번, pre-norm, bias 없음 | 24층, 은닉 1,024, 상대 위치 분리 주의 |
| 크기 | 395M | 435M (임베딩 131M 포함) |
| 사전학습 목표 | MLM 30% | RTD(ELECTRA 방식) |

- `out/v14/H4/s2_tok/config.json`(S2가 받음)으로 확인했습니다: `model_type` modernbert, hidden 1,024, 층 28, intermediate 2,624, 어휘 50,368, `global_attn_every_n_layers` 3, `local_attention` 128.
- **지문 길이 (S2 계산, ModernBERT 토크나이저)**: train 2,699행 평균 149.6토큰(특수 토큰 제외), 중앙값 133, 99% 321, 최대 394. Open Pool 표본 2만 행 평균 147.3, 99% 323, 최대 402. 510 넘는 행 0.0%. 그래서 **max_len 512**(DeBERTa와 같음)로 자르는 행이 없습니다. 로그: `analysis_v14/H4_modernbert/logs/s2_tok_len.log`.
- 같은 인코더 계열인 DeBERTa H4와 신호가 겹칠 위험이 있습니다. 그래서 **DeBERTa와의 1순위 불일치율을 P0-5 기준**으로 둡니다.

### 대체 백본 (실험 전 고정, 하나만)
- ModernBERT-large가 T4에서 막히면 **`answerdotai/ModernBERT-base`**(149M, 22층, 은닉 768, Apache 2.0, 같은 사전학습 데이터·토크나이저)로 바꿉니다. 다른 설정과 P0 기준은 그대로입니다.
- 바꾸는 조건(3.3절 탐침에서만 판단, 이 밖에는 바꾸지 않음):
  1. 마이크로 배치 4 × 4 + gradient checkpointing에서도 OOM, 또는
  2. fp16 탐침에서 손실 NaN/inf가 나와 fp32로 바꿨는데, fp32 예상 P0 Stage 1 시간이 2.0시간을 넘음.
- 이유: 같은 사전학습 데이터·토크나이저라 가설("최신 영어 웹 인코더")은 그대로이고, 연산이 약 1/3입니다. 바꾸면 S3가 그 사실과 탐침 숫자를 보고하고, S2가 이 절 아래에 기록합니다. base도 막히면 학습하지 않고 `failed`로 보고합니다.

## 2. 목표 쌍, 근거, 위험

- 목표 쌍(v11 SK 상호 오답, `analysis_v12/H6_qwen8b_lora/result.md` 1장): gemini-3.7·3.8 87, glm-5.3·flash 70, fable-5·glm-5.3-flash 54, fable-5·glm-5.3 59.
- 방향: 다른 방향(새 아키텍처: 최신 웹 데이터 인코더). 최신 LLM 출력 문체가 2024년 웹 사전학습 말뭉치에 더 들어 있을 수 있습니다(추정). v14-H2는 서브워드를 버렸지만 영어 표현이 약했습니다. 이번에는 영어 표현이 강하면서 DeBERTa와 다른 데이터·토크나이저를 씁니다.
- **위험**: 같은 인코더라 DeBERTa H4와 오답이 겹칠 수 있습니다(P0-5). v12-H6 교훈대로 단독이 강해도 블렌드 뒤에는 "아무 네 번째 분기"(D15)와 같을 수 있습니다(C4).
- 기대 크기(추정, 판정과 무관): SK Δ −0.003 ~ +0.005.

### 기준 숫자 (S2가 계산, 판정 전 고정)

계산: `h1lib.Blend` V11 SK 재현(0.6446) 위에서 분기 로짓 argmax로 셈. fold 0은 540행, V11 SK 오답 200개. 코드 `analysis_v14/H4_modernbert/s2_p0_ref.py`, 로그 `logs/s2_p0_ref.log`.

| 분기 (fold 0) | 단독 BA | 불일치 vs v9 4B | vs n-gram | **vs DeBERTa H4** | V11 SK 오답 200개 중 정답 |
|---|---|---|---|---|---|
| **v4 4B** (라벨당 2,500 표본 Stage 1) | **0.5426** | **0.3167** | 0.5056 | **0.4278** | **40** |
| v12-H6 8B (같은 표본) | 0.5630 | 0.3463 | 0.4611 | 0.4370 | 40 |
| v9 4B | 0.5870 | — | 0.4796 | 0.3667 | 22 |
| DeBERTa H4 | 0.6019 | 0.3667 | 0.5056 | — | 44 |
| n-gram v8 | 0.4796 | 0.4796 | — | 0.5056 | 35 |
| CANINE-C P0 (v14-H2, 기각) | 0.3593 | 0.5796 | 0.6093 | 0.6111 | 36 |

- 8B 줄은 `out/v12/H6/stage2/ntl_lora_v12h6_8b_oof.npz`. 전체 2,699행으로는 v4 4B 0.4068, 8B 0.4042입니다.
- **P0-5 기준 = v4 4B의 fold 0 불일치율 vs DeBERTa H4 = 0.4278.** 같은 표본 풀로 학습한 v4 4B만큼은 DeBERTa와 달라야 한다는 뜻입니다. 같은 인코더인데 이 값을 넘으면 "DeBERTa와 다른 신호"의 근거가 됩니다.

## 3. P0 (싼 점검, Colab T4 최대 3시간, S1 승인)

### 3.1 무엇을 하나
- Stage 1: **라벨당 2,500개 표본 풀**(v14-H2·v4·v12-H6과 같은 표본 규칙: `deb_pool_mode="sample"`, `deb_pool_per_label=2500`, seed 42, match_weight 비례 비복원 추출, train 프롬프트 id 행 제외 → 44,984행), **1 epoch**.
- Stage 2: **fold 0만**, 2 epoch. fold는 `analysis_v4/oof_v4.npz` `fold`(Kaggle 분할).
- 산출: `out/v14/H4/p0/ntl_mbert_v14h4p0_oof_fold0.npz`(키 `oof` [540 × 18], `idx`(2,699행 기준 위치), `ids`, `y`), `probe.json`, Stage 1 곡선, 시간 기록. v14-H2 P0와 같은 파일 형식입니다.

### 3.2 학습 설정 (P0와 본 학습 같음. 표본 풀/풀 전체만 다름)

DeBERTa 셀(`name_that_llm_v11_H4.ipynb` 셀 21·22)을 그대로 쓰고 백본만 바꿉니다. v14-H2 노트북 생성기(`analysis_v14/H2_canine/make_v14_H2.py`)의 fold 부분 실행·탐침·시간 멈춤·H2s 시드 오프셋·끝 표시 부분을 **복사**해 씁니다(원본은 고치지 않음).

| 항목 | 값 | DeBERTa(v10/H4)와 비교 |
|---|---|---|
| 백본 | `answerdotai/ModernBERT-large` (AutoModel, AutoTokenizer). `attn_implementation="sdpa"`(T4에 flash-attn 없음), `reference_compile=False`(torch.compile 끔). config assert: `model_type == "modernbert"`, `hidden_size == 1024`, `num_hidden_layers == 28` | DeBERTa-v3-large |
| 입력 | 지문 그대로(echo 없음), `max_length=512`, truncation, 토크나이저 기본 특수 토큰([CLS] … [SEP]) | 같음 |
| 풀링 | 마지막 층 `last_hidden_state` **평균 풀링(패딩 제외)** → dropout → Linear(1,024 → 18). ModernBERT 자체 분류 헤드는 쓰지 않음 | 같은 방식 |
| 손실 | CE, label smoothing 0.05. Stage 1 라벨 균형 가중치(`deb_pool_balance=True`, 표본 풀이면 모두 약 1) | 같음 |
| 최적화 | AdamW wd 0.01, **본체 lr Stage 1 3e-5 / Stage 2 2e-5**, 헤드 × 20, warmup 10% + cosine, grad clip 1.0 | DeBERTa large 2e-5 / 1e-5. ModernBERT 논문 미세조정 탐색에서 최적 lr이 DeBERTa보다 높은 쪽이라 한 칸 올림(추정) |
| 배치 | 실효 16. 마이크로 배치는 탐침으로 고름(3.3절) | 8 × 2 |
| 정밀도 | T4 fp16 autocast + GradScaler (`deb_amp="auto"`). 3.3절 규칙으로 fp32 대체 | 같음 |
| 배치 순서 seed | Stage 1 `seed + epoch` (42), Stage 2 `seed + epoch` | 같음 |
| 동적 패딩 | 배치 안 최대 길이, **8의 배수로 올림** | 같음 |
| 파일 tag | 이름 `ntl_mbert_<tag>_*`, 곡선 `mbert_curve_<tag>.csv`. P0 `v14h4p0`, 본 학습 `v14h4`, Stage 2 시드 반복 `v14h4s` | |

### 3.3 실행 전 고정 규칙 (P0 노트북 시작 때)
- **탐침 (마이크로 배치 고르기)**: 512토큰으로 채운 마이크로 배치로 순전파·역전파 3번. 아래 순서로 처음 통과하는 것을 고릅니다. 통과 = OOM 없음, 최대 메모리 ≤ 14.0GiB.
  1. 16 × 1, gradient checkpointing 끔
  2. 8 × 2, 끔
  3. 8 × 2, 켬
  4. 4 × 4, 켬
  - 넷 다 실패하면 1장 "대체 백본" 조건 1입니다.
- 그다음 실제 배치 30스텝(앞 5스텝 제외)으로 s/스텝을 잽니다. 결과는 `out/v14/H4/p0/probe.json`.
- **fp16 점검**: 탐침 30스텝 중 손실 NaN/inf가 하나라도 있으면 `deb_amp="fp32"`로 바꿔 탐침을 다시 합니다. fp32에서도 나오면 멈추고 S2에 알립니다.
- **시간 멈춤**: 예상 P0 Stage 1 시간(s/스텝 × 2,812)이 **2.0시간**을 넘으면(= s/스텝 > 2.56) 시작하지 않습니다. fp16이면 멈추고 S2에 알리고, fp32로 바꾼 경우면 대체 백본 조건 2로 ModernBERT-base 탐침을 같은 VM에서 이어 합니다. Stage 1 예산 `deb_stage1_budget_h=2.3`, Stage 2 예산 0.5.
- Stage 1 곡선: Stage 1 스텝의 10%마다 **fold 0의 540행**으로 검증 손실·BA(10점). 기록만 하고 선택에 쓰지 않습니다. 마지막 가중치를 씁니다.

### 3.4 P0 판단 (실행 전 고정)

| # | 조건 | 기준 (모두 참이면 통과) | 근거 |
|:-:|---|---|---|
| P0-1 | 단독 fold 0 BA | ≥ **0.4926** | v4 4B fold 0 0.5426 − 0.05 (v14-H2와 같음) |
| P0-2 | fold 0 1순위 불일치율 vs v9 4B | ≥ **0.3167** | v4 4B fold 0 값 (v14-H2와 같음) |
| P0-3 | fold 0 V11 SK 오답 200개 중 단독 정답 수 | ≥ **40** | v4·8B fold 0 값 (v14-H2와 같음) |
| P0-4 | fold 0 1순위 불일치율 vs n-gram | ≥ **0.40** | v14-H2와 같음 |
| **P0-5** | fold 0 1순위 불일치율 vs DeBERTa H4 | ≥ **0.4278** | v4 4B fold 0 값 (2장 표). 같은 인코더 계열 중복 위험 |

- **하나라도 거짓이면 중단하고 기각**(P0 거짓)으로 판정합니다. 본 학습은 하지 않습니다.
- P0 통과면 S2가 본 학습 GPU 시간(4.2절, 탐침 실측으로 다시 계산)을 S1에 `ask`로 올립니다.
- 함께 보고(판정 안 함): 정답 클래스 log 확률 Spearman(vs v9 4B, DeBERTa, ng), 목표 4쌍의 fold 0 단독 쌍 AUC, s/스텝, Stage 1·2 곡선 10점, GPU 메모리 최대, 시간.

## 4. 본 학습 (P0 통과 뒤, S1 승인 받고)

### 4.1 학습 (v14-H2 설계 4.1절과 같은 틀)
- **H4**: Stage 1 = **Open Pool 전체**(`deb_pool_mode="full"`, 230,950행, 라벨 균형 가중치, 1 epoch, 14,435스텝), Stage 2 = fold 5개 + 전체, 2 epoch. OOF·test 로짓 `out/v14/H4/ntl_mbert_v14h4_oof.npz`(키 `oof` [2,699 × 18], `test`, `y`, `fold`, `ids`, `test_ids`).
- **H4s (잡음 대조)**: 같은 Stage 1 가중치에서 Stage 2만 fold 5개를 다시(배치 순서 seed 오프셋 +100, 전체 학습 없음). `ntl_mbert_v14h4s_oof.npz`.
- 풀 전체인 이유: DeBERTa v10에서 Stage 1을 풀 전체로 늘린 효과가 단독 +0.071이었습니다(EXPERIMENTS 실험 10).
- fold·전체 가중치를 `out/v14/H4/`에 저장합니다(`deb_save_folds=True`).

### 4.2 GPU 시간 추정 (S2 계산, 추정)
- DeBERTa-v3-large(gradient checkpointing, 8 × 2)는 1.52초/스텝이었습니다(v11-H4 Stage 1b 14,435스텝 약 6.1시간). ModernBERT-large는 비임베딩 파라미터가 비슷하고(약 343M vs 304M) 층이 4개 더 많지만, 분리 주의가 없고 국소 주의 층이 2/3입니다. 그래서 **1.0 ~ 1.6초/스텝**으로 봅니다(T4 fp16, sdpa, 추정).

| 단계 | 스텝 | 예상 시간 |
|---|---|---|
| P0 Stage 1 (44,984행) | 2,812 | 0.8 ~ 1.25시간 |
| P0 Stage 2 fold 0 (2,159행 × 2) | 270 | 약 0.1시간 |
| P0 준비(모델 받기 약 1.6GB, 탐침, 곡선 20점, 예측) | | 약 0.3시간 |
| **P0 합계** | | **약 1.2 ~ 1.7시간** (한도 3시간) |
| 본 학습 Stage 1 (230,950행) | 14,435 | 4.0 ~ 6.4시간 |
| 본 학습 Stage 2 fold 5개 + 전체 + H4s fold 5개 | 약 3,040 | 0.85 ~ 1.35시간 |
| **본 학습 합계(준비 포함)** | | **약 5.2 ~ 8.1시간** |

- 본 학습은 Colab VM 한 개(8시간)를 넘을 수 있습니다. 그래서 자리는 P0 실측 뒤 정합니다: (가) Colab 두 VM 체인(Stage 1 체크포인트를 서버로 받아 이어 함, H4·H9 도구 방식), 또는 (나) Kaggle 커널(expq `kaggle_kernel`, 세션 12시간, 주간 한도 확인). S3가 P0 보고에 실측 s/스텝으로 다시 계산한 시간을 넣고, S2가 그 숫자와 자리 제안으로 S1에 ask합니다.

### 4.3 Kaggle 추론 커널 시간 추정 (채택 때)
- 추론(순전파만, 평균 약 150토큰, 배치 32, fp16): 약 40 ~ 80행/초(추정. 학습 1.0 ~ 1.6초/16행에서 역전파 몫을 빼서 셈).
- fold 가중치 5개로 OOF 2,699행 재계산 + full로 test(v12-H6 설계 추정 약 4,000행) ≈ 6,700행 → 약 1.5 ~ 3분. 가중치 읽기 6번(fp16 저장 약 0.8GB씩) 약 2 ~ 4분.
- **v11 커널 32.0분 + ModernBERT 약 5 ~ 10분 ≈ 약 37 ~ 42분**(추정). 제한 9시간 안에 충분합니다.
- Kaggle 이미지의 transformers에 ModernBERT(4.48 이상)가 있는지 커널 준비 때 확인합니다. 없으면 wheel을 데이터셋으로 넣습니다.

## 5. 평가 (CPU, expq)

### 5.1 군

분기 로짓: ng = `analysis_v10/oof_v10.npz` `ng_logits`, 4B = `lora_logits`(v9), deb = `out/v11/H4/ntl_deb_v11h4_oof.npz`.

| 군 | 블렌드 (ng / 4B / deb / 추가) | 추가 분기 | 역할 |
|---|---|---|---|
| **V11** | 0.2 / 0.6 / 0.2 / — | 없음 | 기준 |
| **H4** | 0.17 / 0.51 / 0.17 / 0.15 | ModernBERT (`ntl_mbert_v14h4_oof.npz`) | **판정군** |
| **H4s** | 0.17 / 0.51 / 0.17 / 0.15 | ModernBERT Stage 2 시드 반복 | 학습 잡음 대조 |
| **D15** | 0.17 / 0.51 / 0.17 / 0.15 | v4 4B (`analysis_v4/oof_v4.npz` `lora_oof`) | "아무 네 번째 분기" 대조 |

- 블렌드 log 확률 = 0.85 · `V11.blend(W_BASE)` + 0.15 · lsm(z_add / T_add). T_add는 추가 분기마다 `best_t`(OOF NLL 최소).
- 게이트 특화 LR 입력은 네 군 모두 V11의 세 분기입니다.
- 구현: `analysis_v14/H2_canine/h2_eval.py`, `sim_h2.py`, `run_h2.sh`(selftest 통과, `logs/h2_selftest.log`)를 `analysis_v14/H4_modernbert/`에 **복사**해 군 이름·파일만 바꿉니다. `h1lib.py`는 import만 합니다.

### 5.2 지표
- **SK (주)** = 게이트 뒤 + Sinkhorn OOF BA(ρ 0.35, 10회, damping 0.5, 2,699행) → argmax. V11 0.6446.
- Δ: 같은 행 짝 BA 차이, 프롬프트 150개 단위 paired bootstrap 1,000회(seed 0), fold별 Δ > 0인 fold 수.
- **G2 test 경로**: sim_h2.py 방식 그대로(시나리오 17개, P 6개 m18·m12·m9·m6·m3·mvar 평균 Δ의 가중 평균 Δ̄, P 7개(+ imb) 시나리오 평균 Δ의 최솟값).
- 8쌍 지표(게이트 뒤, SK), ModernBERT 단독 BA, 오차 겹침은 7장 보고용.

### 5.3 재현 점검 (어긋나면 멈추고 S2에 알림)
| # | 점검 | 기대값 | 허용 |
|:-:|---|---|---|
| R1 | V11: 4B 단독 / M1 / M2 / SK | 0.6072 / 0.6342 / 0.6420 / 0.6446 | ±0.0005 |
| R2 | H4 경로에서 w = 0 | V11과 M2·SK argmax 다른 지문 0개 | 0 |
| R3 | test 경로 V11 (시나리오, seed)별 BA = `out/v12/H3/sim_runs.csv` BASE 줄 | 같음 | ≤ 1e-9 |
| R4 | D15 추가 분기 단독 BA | 0.5631 | ±0.0005 |
| R5 | P0 기준 숫자 재계산 (v4 4B fold 0) | 0.5426 / 0.3167 / 0.5056 / 40 / **0.4278** | 같음 |

- R1~R5는 학습 전에 **selftest**(H4 자리에 v9 4B 로짓 사본)로 먼저 돌립니다.

### 5.4 학습 점검 (어긋나면 S3가 멈추고 S2에 알림)
| # | 점검 | 기대 |
|:-:|---|---|
| T1 | 분할이 Kaggle 커널 분할과 같음 | True (Colab scikit-learn 1.6.1) |
| T2 | config: model_type / hidden / 층 | modernbert / 1024 / 28 (대체 백본이면 768 / 22) |
| T3 | Stage 1 행 수 | P0 44,984(라벨별 약 2,500, v14-H2 표본과 같음), 본 학습 230,950 |
| T4 | Stage 1 스텝 수, 비정상 손실로 건너뜀, 예산 미완료 | 행 ÷ 16 올림 / 1% 미만 / 없음 |
| T5 | 512토큰 넘어 잘린 지문 비율 (train, 풀) | 각각 0.1% 미만 (S2 계산 0.0%) |
| T6 | OOF 파일 `fold`·`y`·`ids` | `oof_v10`·`oof_v4`와 같음 |
| T7 | 어텐션 구현 / compile | sdpa / 끔 (로그에 출력) |

## 6. 판정 기준 (실행 전 고정. 결과를 본 뒤 바꾸지 않음)

모든 Δ는 같은 행 짝 SK 차이입니다.

| # | 조건 | 기준 | 판정 |
|:-:|---|---|---|
| P0 | 3.4절 P0-1 ~ P0-5 | 모두 참 | 거짓이면 **기각**(본 학습 안 함) |
| **C1 (주)** | Δ_SK(H4 − V11), P(Δ > 0), Δ > 0인 fold 수 | Δ ≥ **+0.004**, P ≥ **0.90**, fold ≥ **4/5** | 채택 조건 |
| C2 | G2 test 경로 P 6개 Δ̄(H4 − V11) | **> 0** | 채택 조건 |
| C3 | G2 test 경로 P 7개 시나리오 평균 Δ(H4 − V11)의 최솟값 | **≥ −0.003** | 채택 조건 |
| C4 | Δ_SK(H4 − D15) | **> 0** | 채택 조건 |
| C5 | Δ_SK(H4s − V11) | **> 0** | 채택 조건 (학습 시드 잡음) |

결론 규칙:
- **채택**: C1 ~ C5 모두 참. → LB 확인 후보로 S1에 올립니다(8장). C2·C3가 참이므로 v14 LB 확인 규칙(G2 Δ̄ > 0, P7 최솟값 ≥ −0.003)을 만족합니다.
- **기각**: P0 거짓, **또는** Δ_SK(H4 − V11) ≤ 0, **또는** P(Δ > 0) < 0.70, **또는** Δ_SK(H4 − D15) ≤ 0, **또는** C2의 Δ̄ < −0.0020.
- **보류**: 그 밖.
- 학습을 마치지 못하면(코드·환경 실패가 고쳐지지 않음, 3.3절 멈춤과 대체 백본도 막힘 포함) 판정하지 않고 `failed`로 보고합니다.

## 7. 함께 보고할 것 (판정에 안 씀)
- 요약 표: V11 / H4 / H4s / D15의 추가 분기 단독, M1, M2, SK. 차이 줄 H4 − V11, H4s − V11, D15 − V11, H4 − D15 (점 추정, 95% 구간, P, fold별 Δ).
- ModernBERT 단독 OOF BA와 fold별 BA, H4 vs H4s 단독 차이, DeBERTa H4 단독(0.5972)과의 비교.
- 오차 겹침(전체 2,699행): 1순위 불일치율 vs v9 4B·DeBERTa·ng, 정답 클래스 log 확률 Spearman, V11 SK 오답 959개 중 단독 정답 수, SK 최종 예측이 V11과 다른 수(고침/망침).
- 8쌍 표(V11 → D15 → H4), 경로 두 개(게이트 뒤, SK). 목표 4쌍 상호 오답.
- G2 시나리오별 Δ(H4, H4s, D15 − V11).
- 참고(판정 안 함): w ∈ {0, 0.05, 0.1, 0.15, 0.2, 0.3}별 SK, fold-nested w.
- 학습: 탐침 표, 곡선, s/스텝, 시간, GPU 메모리.

## 8. 채택되면: LB 후보 (커널 준비까지만)
- 가중치 데이터셋(비공개) `out/v14/H4/kaggle_ds/`: ModernBERT fold 5개 + 전체 가중치(fp16 저장), config·토크나이저 파일(오프라인).
- 노트북 `name_that_llm_v14_H4_kernel.ipynb` = `name_that_llm_v11.ipynb` + ModernBERT 셀(fold 가중치로 OOF 재계산, full로 test, ids·fold assert, 파일이 없으면 멈춤) + 블렌드 0.17 / 0.51 / 0.17 / 0.15. 게이트 입력은 v11 세 분기. 생성 도구가 v11과의 코드 diff를 출력합니다.
- 커널 폴더 `analysis_v14/H4_modernbert/kernel/`(`"is_private": true`). 로컬 점검: 커널 OOF로 6장 SK와 같은 값(± 0.0010).
- **데이터셋 업로드, 커널 push·실행, 대회 제출은 하지 않습니다.** S2가 `worker_done`으로 올리고 S1이 정합니다.

## 9. 파일
| 항목 | 위치 |
|---|---|
| 설계·S3 스펙·S2 기준 계산 (S2) | `analysis_v14/H4_modernbert/design.md`, `spec_S3.md`, `s2_p0_ref.py`, `s2_tok_len.py`, `logs/s2_p0_ref.log`, `logs/s2_tok_len.log` |
| 학습 노트북 | `name_that_llm_v14_H4.ipynb` (생성 도구 `analysis_v14/H4_modernbert/make_v14_H4.py`, `name_that_llm_v11_H4.ipynb` DeBERTa 셀과의 diff 출력) |
| 평가 | `analysis_v14/H4_modernbert/` (`p0_eval.py`, `h4_eval.py`, `sim_h4.py`, `run_h4.sh`, `logs/`) |
| 결과 요약 | `analysis_v14/H4_modernbert/result.md` (S3가 로그에서 옮김. 판정은 S2) |
| 산출물 (git 제외) | `out/v14/H4/` (`p0/`, 본 학습 가중치·OOF, `sim_runs*.csv`) |
