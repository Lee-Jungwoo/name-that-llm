# 실험 14-H14 설계: v9 LoRA Stage 2에 같은 프롬프트 짝 대조 보조 손실

작성: S2 "실험 설계 v14-H14" (dispatch ctx_63b3b7ef1a9b), 2026-12-03. 상위: S1 "가설 제안" (v14, ctx_e33261833b1a). 출처: 자체 + S5 v14 짝 데이터 (새 아키텍처 = 학습 목적).
**실행 전에 쓴 문서입니다. 3장의 손실·배치 규칙, 5장의 P0, 7장의 판정 기준은 결과를 본 뒤 바꾸지 않습니다.**

## 0. v12-H5와 무엇이 다른가 (S1 요구, 먼저 적음)

v12-H5는 DeBERTa Stage 2에 같은 프롬프트 짝 순위 손실(λ 0.5) + KL을 더했고, SK −0.0022로 기각됐습니다(`analysis_v12/H5_pair_rank/result.md`). 실패 원인으로 본 것과, 이번 설계가 그 원인을 어떻게 비켜 가는지, 그 차이가 P0에서 어떤 숫자로 보여야 하는지를 표로 고정합니다.

| # | v12-H5 (기각) | v14-H14 (이번) | 왜 결과가 달라질 수 있나 | P0에서 보여야 할 숫자 (5장) |
|:-:|---|---|---|---|
| D1 | **짝 = train 같은 프롬프트 짝**(fold당 958개, 2 epoch에 2.25번씩 봄). C0 모델이 학습 짝을 이미 **0.926** 맞힘 → 손실이 학습 짝만 더 벌림(기전 점검 OOF 짝 정확도 0.7863 → 0.7880) | **짝 = S5 matched_v14 바깥 짝**(train에 없는 프롬프트 약 1.8만 개). 한 실행에서 프롬프트를 약 한 번씩만 봄 | 외울 짝이 없어 손실이 포화되지 않음. 모델이 "프롬프트를 알아보는" 지름길 대신 일반 규칙을 배워야 함 | 학습 시작 때 사각 묶음 정확도(보고, ≈ 1/3 ~ 0.6 기대) / **P0-1 고정 fold 0 train 행의 코사인 간격 Δ < 0** |
| D2 | **로짓 순위**(두 라벨 점수 차 s = (z_i − z_j)(x_a) − (z_i − z_j)(x_b))만 다룸 → 머리의 8쌍 방향만 바뀜 | **표현 대조**(머리 입력 특징 자체, 18라벨이 함께 씀). 같은 모델·다른 프롬프트를 당기고 같은 프롬프트·다른 모델을 밀어냄 | v14-H1에서 문체 임베딩이 내용에 끌림(같은 프롬프트 코사인 0.9261 > 같은 모델 0.9121). 그 간격을 직접 줄이는 처방 | **P0-1** 간격 감소, **P0-4** 목표 4쌍 쌍 AUC 평균 Δ ≥ +0.010 (v12-H5 DeBERTa 단독은 C0 대비 평균 +0.001) |
| D3 | 짝 배치에 **KL(p_ref ‖ p)** 규제, DeBERTa 단독 BA **−0.0248** vs C0 | KL 없음. CE 흐름은 C0와 같은 배치·같은 크기. 대조 항은 머리를 거치지 않음 | 분류 머리를 직접 당기지 않아 18라벨 판단이 덜 흔들림(추정) | **P0-3** LoRA 단독 18라벨 BA Δ ≥ −0.005 |
| D4 | 블렌드 몫 0.2 분기(DeBERTa) | 블렌드 몫 **0.6** 분기(LoRA v9) | 같은 단독 변화가 블렌드 뒤에 3배 무게로 들어감 | **P0-5** fold 0 SK(LoRA fold 0만 바꿈) 고침 > 망침 (vs C0, 두 시드 합) |
| D5 | 8쌍(GPT·kimi 포함, 짝 1,198) | 어려운 4쌍만(fable·glm-5.3, fable·flash, glm-5.3·flash, gemini-3.7·3.8). 짝 프롬프트 약 1.8만(3자 짝 4,838 포함) | 기대 이득이 없는 쉬운 쌍에 손실을 쓰지 않음 | P0-2 목표 4쌍 안 정확도 Δ ≥ +0.020 |

- 설득력 판단(S2): D1과 D2가 v12-H5 실패 원인(포화된 학습 짝, 로짓 순위)을 직접 바꿉니다. P0는 Kaggle T4 약 2.5시간으로 쌉니다. 그래서 접기를 제안하지 않고 P0까지 진행합니다.
- 반대 근거(미리 적음): v14-H13(같은 3자 짝으로 학습한 3라벨 LoRA 전문가)은 3라벨 안 정확도 0.4031로 기각됐습니다. 같은 짝을 "분류 데이터"로 쓰면 v9 풀 학습 이상이 없었다는 뜻일 수 있습니다(추정). 이번에는 분류가 아니라 표현 규제로만 씁니다.

## 1. 가설과 바꾸는 요소

- 가설: v9 Qwen3-4B LoRA는 글 하나씩 CE로만 배워 내용(프롬프트)과 모델 문체를 섞어 배웁니다. Stage 2에 **"같은 프롬프트·다른 모델" 표현을 밀어내고 "같은 모델·다른 프롬프트" 표현을 당기는 보조 대조 손실**을 더하면, 특징이 내용 대신 문체를 보게 되어 어려운 쌍 오답이 줄고 SK가 오릅니다.
- 바꾸는 요소는 **Stage 2 학습 목적(보조 대조 손실) 하나**입니다.
- 그대로: v9 Stage 1 가중치(`ntl_lora_v9_stage1.pt`, md5 `8dc7e64718c355674cf5af37126e1fa7`, 읽기만), Stage 2 데이터(train만), Stage 2 설정(2 epoch, lr 5e-5, 마이크로 배치 4 × 누적 2, warmup 5% + cosine, label smoothing 0.05, 헤드 lr × 5, fp16 + GradScaler, clip 1.0), fold(`analysis_v4/oof_v4.npz`), n-gram v8, DeBERTa H4, 분기별 온도, 블렌드 0.6/0.2/0.2, 회사 게이트, G2 γ(n_c), Sinkhorn.
- 짝 행은 **보조 손실 묶음에만** 씁니다. 짝 행에 CE를 걸지 않습니다(CE를 걸면 데이터를 더하는 두 번째 요소가 됨 = v14-H20 쪽).
- H7 교훈(풀을 줄이지 않음): Stage 1 풀·train은 건드리지 않습니다.

## 2. 근거 (설계 전 직접 계산, `analysis_v14/H14_pair_supcon/s2_ref.py`)

fold 0(540행 = 프롬프트 30개 × 18라벨). V11 = v9 seed 42 LoRA, S43·S44 = v12-H4 Stage 2 시드 반복(Kaggle T4, 같은 노트북 계통).

| LoRA | 단독 BA fold 0 | 목표 4쌍 안 정확도(240판단) | 목표 4쌍 쌍 AUC 평균 | V11 SK 오답 200개 중 LoRA 단독 정답 | fold 0 SK(LoRA fold 0만 교체) BA / 고침 / 망침 (vs V11) |
|---|:-:|:-:|:-:|:-:|:-:|
| V11 (s42) | 0.5870 | 0.5917 | 0.6322 | 22 | 0.6296 / – / – |
| S43 | 0.5759 | 0.5875 | 0.6272 | 21 | 0.6185 / 4 / 10 |
| S44 | 0.5704 | 0.5833 | 0.6244 | 20 | 0.6222 / 4 / 8 |

쌍별(V11, 쌍 안 정확도 / 쌍 AUC, 각 60행): fable·glm-5.3 0.667 / 0.691, fable·flash 0.600 / 0.696, glm-5.3·flash 0.567 / 0.608, gemini-3.7·3.8 0.533 / 0.534.

- 시드만 바꿔도 fold 0 단독 BA가 0.0166, 쌍 안 정확도 0.0084, 쌍 AUC 0.0078 움직입니다. fold 0 SK는 0.011 움직입니다. **그래서 P0는 같은 시드끼리(H14_s − C0_s) 짝지어 두 시드(42, 43)로 잽니다.**
- S1 예시 "v11 SK 오답 중 정답 ≥ 40"은 새 분기 추가용 지표입니다. LoRA는 블렌드 몫 0.6이라 V11 SK와 오답이 거의 겹칩니다(시드 3개 20~22). 바꿔 넣는 이번 가설에는 맞지 않아 **보고만** 하고, 대신 P0-5(fold 0 SK 고침 > 망침, 같은 시드 C0 대비)를 문으로 씁니다.

## 3. 학습 설정 (GPU, 실행 전 고정)

### 3.1 짝 데이터 (`data/aug_pairs/matched_v14/`, 읽기만)

| 묶음 종류 | 파일 | 라벨 A · B | 프롬프트 수 (거르기 전) |
|---|---|---|--:|
| FG | `triples_fable_glm53_flash_v14.parquet` | claude-fable-5 · glm-5.3 | 4,838 |
| FF | 같은 파일 | claude-fable-5 · glm-5.3-flash | 4,838 |
| GF | `pair_glm53_flash_matched_clean.parquet` | glm-5.3 · glm-5.3-flash | 7,053 |
| GM | `pair_gemini37_38_matched_clean.parquet` | gemini-3.7-flash · gemini-3.8-flash | 6,166 |

- 거르기(S3, 학습 전, `h14_data.py`): (1) 정규화 텍스트(`analysis_corpus/common.py` `norm`)가 train 2,699행과 같은 행, (2) `flag_near_train_prompt` 또는 `flag_train_prompt_regen`이 참인 행(열이 있는 파일), (3) 빈 텍스트, (4) 같은 프롬프트에 두 라벨이 다 남지 않은 프롬프트. 뺀 수를 종류별로 적습니다. **어느 종류든 5%를 넘게 빠지면 멈추고 S2에 ask**합니다.
- **보류 프롬프트(평가용)**: `prompt_canon` 기준으로 triples 300개, GF 300개, GM 300개를 `np.random.default_rng(14014)`로 뽑습니다. 이 프롬프트(와 같은 `prompt_canon`을 가진 다른 파일의 행)는 학습 묶음에서 뺍니다. 평가 집합 E-ext = 보류 프롬프트의 행.
- 저장: `out/v14/H14/pairs/pairs_train.parquet`, `pairs_heldout.parquet`(열 `kind`, `prompt_canon`, `model`, `text`, `source_dataset`, text sha1) + `manifest.json`(md5, 종류별 수). Kaggle 비공개 데이터셋 `blkbeansoymilk/ntl-v14h14-pairs`로 올립니다(약 40MB 추정).

### 3.2 사각 묶음(마이크로 배치)과 손실

- **사각 묶음 하나 = 지문 4개**: 종류 t를 고르고, t의 학습 프롬프트 두 개 p1 ≠ p2를 골라 [(p1, A), (p1, B), (p2, A), (p2, B)]. 마이크로 배치 크기가 CE(4)와 같아 VRAM이 v9와 같습니다.
- 특징 f(x) = StyleClassifier가 머리에 넣는 값 그대로: 깊이 [2, 4, 6, 9, 12, 15, 18] 평균 풀링 → 깊이별 LayerNorm → 이어 붙임(dropout 전). 투영 머리는 두지 않습니다(분류에 쓰는 특징 자체를 바꾸려는 것이므로).
- 손실(지도 대조, 묶음 안):
  - u = f / ‖f‖, c_ab = u_a · u_b.
  - 앵커 a마다 양성 = 같은 라벨·다른 프롬프트 지문 1개, 후보 = 나머지 3개(같은 프롬프트·다른 라벨 1개 + 둘 다 다른 1개 + 양성).
  - L_con = 4개 앵커 평균 −log( exp(c_a,pos / τ) / Σ_{o ≠ a} exp(c_a,o / τ) ).
  - τ = **0.1**.
- 전체: 한 번의 가중치 갱신 = **CE 마이크로 배치 2개(C0와 같음) + 사각 묶음 2개**.
  - CE 쪽은 지금처럼 loss / 2로 backward합니다.
  - 사각 묶음은 λ_t · L_con / 2로 backward합니다.
  - λ_t = **0.5** · min(1, step / (0.1 · n_steps)). 처음 10% 스텝 동안 0에서 올립니다.
  - clip 1.0은 합친 gradient에 겁니다.
  - 갱신 수(fold 540, full 676), 학습률 일정, CE 배치 순서(`make_batches(seed = lora_stage2_seed + epoch)`)는 C0와 같습니다.
- 사각 묶음 순서: `rng = np.random.default_rng(14000 + lora_stage2_seed)`. 갱신마다 종류를 4개 중 균등하게 고르고, 종류마다 학습 프롬프트를 섞은 목록에서 앞에서부터 두 개씩 꺼냅니다(다 쓰면 다시 섞음). fold 하나에 사각 묶음 1,080개 = 종류당 약 540 프롬프트(종류별 학습 프롬프트 4천여 개보다 적음 → 거의 한 번씩).
- λ 0.5, τ 0.1, 10% 램프, 갱신당 2묶음은 실험 전 고정입니다. 다른 값은 돌리지 않습니다.
- 기록: 50스텝마다 CE·L_con 이동 평균, 학습 사각 묶음 정확도(앵커의 최고 코사인 후보가 양성인 비율, 우연 1/3), fp16 overflow 수, 시간.

### 3.3 군

| 군 | 내용 | 역할 |
|---|---|---|
| **V11** | v9 LoRA OOF (`analysis_v10/oof_v10.npz` `lora_logits`) | 기준 (읽기만) |
| **C0_s** | v9 Stage 1 → Stage 2 CE만, seed s (= v12-H4 코드, λ = 0) | 같은 조건 대조 (재현) |
| **H14_s** | v9 Stage 1 → Stage 2 CE + λ·L_con, seed s | 판정군 |
| (참고) S43, S44 | v12-H4 OOF (`out/v12/H4/s43/`, `s44/`) | 알려진 시드 잡음 |

- P0: fold 0만, s ∈ {42, 43} → C0_42, C0_43, H14_42, H14_43 (4번 학습).
- 본 단계(P0 통과 + S1 승인 뒤): fold 1~4에 C0_42, H14_42, H14_43, 그리고 H14_42 full(train 전체 676스텝) + test 로짓. fold 0은 P0 실행분을 씁니다(같은 커널 코드·같은 플랫폼).

### 3.4 노트북과 커널

- 생성 도구 `analysis_v14/H14_pair_supcon/make_v14_H14.py`: `name_that_llm_v12_H4.ipynb`(v9 + `lora_stage2_seed`, `lora_file_tag`)에서 시작합니다. 끝에 v12-H4 노트북과의 코드 셀 줄 단위 diff를 출력합니다. 바꾸는 것(모두 더하기만, 기본값이면 v12-H4와 같은 동작):
  1. CFG 새 키: `lora_pair_con`(기본 False), `lora_pair_lambda` 0.5, `lora_pair_tau` 0.1, `lora_pair_warmup` 0.1, `lora_pair_per_update` 2, `lora_pair_file`, `lora_pair_seed_base` 14000, `lora_run_folds`(예 [0]), `lora_skip_full`(P0는 True), `lora_dump_feats`(True면 fold 검증 행과 E-ext의 특징을 float16으로 저장).
  2. `StyleClassifier.forward(..., return_feats=False)`: True면 (로짓, 특징)을 돌려줍니다. False 경로는 지금과 같습니다.
  3. `train_stage`에 사각 묶음 흐름(3.2)을 더합니다. `lora_pair_con=False`이면 코드 경로가 v12-H4와 같아야 합니다(점검 T5).
- 커널: `analysis_v14/H14_pair_supcon/kernel_p0/`(id `blkbeansoymilk/ntl-v14h14-p0`, `"is_private": true`, T4, 인터넷 없음). 데이터: `blkbeansoymilk/ntl-lora-weights-v9-fullpool`(Stage 1 가중치), `blkbeansoymilk/ntl-v14h14-pairs`, 대회 데이터, 모델 `qwen-lm/qwen-3/Transformers/4b-base/1`. `analysis_v12/H4_lora_seed_avg/kernel_train/kernel-metadata.json`을 본뜹니다.
- P0 커널 한 번 = 준비 → Stage 1 fold 0 BA 점검 → (Stage 1 모델로 E-ext 사각 정확도·코사인 기록) → C0_42 → H14_42 → C0_43 → H14_43. 각 학습 뒤 fold 0 로짓, fold 0 특징, E-ext 특징·로짓을 저장합니다. 단계마다 부분 파일을 저장해 이어 할 수 있게 합니다.

### 3.5 학습 점검 (어긋나면 S3가 멈추고 S2에 알림)

| # | 점검 | 기대 |
|:-:|---|---|
| T1 | StratifiedGroupKFold = Kaggle 커널 분할, fold 0 = 540행 | True |
| T2 | Stage 1 md5 / Stage 1만 fold 0 BA | `8dc7e647…` / 0.5611 ± 0.003 |
| T3 | Stage 2 fold 0: 540스텝, 건너뜀 0회, 사각 묶음 1,080개(H14) | 같음 |
| T4 | 첫 epoch CE 배치 순서 해시: C0_s = H14_s (같은 시드끼리 같음) | 같음 |
| T5 | (CPU smoke, 작은 Qwen3) `lora_pair_con=False`일 때 v12-H4 노트북과 로짓이 같음, `True`일 때 L_con 단위 점검(네 특징이 같으면 앵커마다 손실 log 3, 손으로 만든 예와 1e-6 안) | 같음 |
| T6 | 재현: C0_42 fold 0 LoRA BA가 V11 0.5870 ± 0.02, C0_43이 S43 0.5759 ± 0.02 | 안 |
| T7 | 누수: 학습·보류 짝 행이 train 정규화 텍스트와 0개 겹침, 학습 묶음에 보류 `prompt_canon` 0개 | 0 |
| T8 | 속도: H14 fold 0 시간 ≤ C0 × 2.5 | 안 (넘으면 기록, 본 단계 시간 다시 계산) |

### 3.6 GPU 시간 (Kaggle T4, v12-H4 실측 fold 15.6 ~ 15.8분, full 19.6분)

| 단계 | 시간 (추정) |
|---|---|
| 준비(모델 불러오기·토크나이즈, Stage 1 fold 0 점검, E-ext 기록) | 약 0.4h |
| C0_42, C0_43 fold 0 | 약 0.55h |
| H14_42, H14_43 fold 0 (C0의 약 2배) | 약 1.1h |
| 특징·로짓 저장 (fold 0 540행 + E-ext 약 2,100행, 5번) | 약 0.25h |
| **P0 합계** | **약 2.3h** (S1 승인 한도 6h. 커널 안 시간 예산 5.5h에서 멈춤) |
| 본 단계 (P0 통과 뒤 S1 ask): 커널 A = C0_42·H14_42 fold 1~4 + H14_42 full + test / 커널 B = H14_43 fold 1~4 | 약 4.4h + 2.5h = **약 6.9h** |

- expq `kaggle_kernel`, `timeout_h` 8. `requester_dispatch` = S3 자기 dispatch id.

## 4. 지표 정의

- **목표 4쌍 T4**: fable·glm-5.3, fable·glm-5.3-flash, glm-5.3·glm-5.3-flash, gemini-3.7·gemini-3.8.
- **쌍 안 정확도**: 쌍 (A, B)마다 fold 0에서 정답이 A 또는 B인 행(60행)에서 z[A] > z[B]가 정답 쪽인지. 4쌍 판단 240개를 합친 비율. LoRA 단독 로짓.
- **쌍 AUC**: 같은 행에서 z[A] − z[B]로 줄 세운 AUC(정답 A = 양성). 4쌍 평균.
- **코사인 간격 gap**: fold 0 540행 특징(L2 정규화)에서 평균 cos(같은 프롬프트·다른 라벨) − 평균 cos(같은 라벨·다른 프롬프트). 작을수록 내용보다 모델로 모입니다. 같은 값을 목표 6라벨(fable, glm-5.3, flash, gemini-3.7, 3.8) 행만으로, 그리고 E-ext로도 냅니다(보고).
- **fold 0 SK 고침 / 망침**: V11 블렌드에서 LoRA 로짓의 fold 0 행만 군의 로짓으로 바꾸고(다른 fold·n-gram·DeBERTa는 V11 그대로) `h1lib.Blend` → 게이트 → Sinkhorn(ρ 0.35) → argmax. fold 0 행에서 비교군(C0_s 같은 방식)은 틀리고 H14_s는 맞힌 수 = 고침, 반대 = 망침.
- **E-ext 사각 정확도**(보고): 보류 프롬프트로 만든 고정 사각 묶음(종류당 150개, rng 14015)에서 앵커의 최고 코사인 후보가 양성인 비율.
- 본 단계 지표는 v14-H12 `h12_eval.py`·`sim_h12.py`(LoRA 자리를 바꾸는 평가)를 복사해 씁니다: **SK**(게이트 + Sinkhorn OOF BA), M0/M1/M2, 프롬프트 150개 단위 paired bootstrap 1,000회(rng 0), fold 부호, **G2 test 경로** Δ̄(P 6개 m18·m12·m9·m6·m3·mvar 평균), **P7 최솟값**(+ imb), 8쌍 표.

## 5. P0 (fold 0, 두 시드. 문턱은 결과 뒤 안 바꿈)

모든 Δ는 같은 시드끼리 H14_s − C0_s입니다. "두 시드 평균" = (Δ_42 + Δ_43) / 2.

| # | 조건 | 기준 | 무엇을 보나 |
|:-:|---|---|---|
| **P0-1** | 코사인 간격 Δgap (fold 0 540행) | **두 시드 모두 < 0** | 기전(가설의 처방이 실제로 걸렸나, D1·D2) |
| **P0-2** | 목표 4쌍 안 정확도 Δ | 두 시드 평균 **≥ +0.020** | 목표 쌍 효과 |
| **P0-3** | LoRA 단독 18라벨 BA Δ | 두 시드 평균 **≥ −0.005** | 다른 라벨 망가짐 (D3) |
| **P0-4** | 목표 4쌍 쌍 AUC 평균 Δ | 두 시드 평균 **≥ +0.010** | v12-H5와 다름 (D2, v12-H5 단독 +0.001) |
| **P0-5** | fold 0 SK 고침 − 망침 (vs C0_s) | 두 시드 합 **> 0** | 블렌드 뒤에 남나 (D4) |

- **P0 = P0-1 ~ P0-5 모두 참.** 하나라도 거짓이면 본 단계 없이 **기각(P0 거짓)** 입니다.
- 함께 보고(판정 무관): 시드별 값 전부, 쌍별 표, gap의 두 성분(같은 프롬프트 cos, 같은 모델 cos), 목표 6라벨 gap, E-ext gap·사각 정확도(Stage 1 / C0_s / H14_s), 학습 사각 정확도 곡선(처음 50스텝, 끝 50스텝), V11 SK 오답 200개 중 LoRA 단독 정답 수(V11 22, S43 21, S44 20), fold 0 SK BA와 고침·망침 vs V11, C0_s − V11, 시간.
- P0 통과면 S2가 S1에 본 단계 Kaggle 약 6.9h를 ask합니다(남은 주간 한도와 함께).

## 6. 재현 점검 (본 단계 평가 전. 어긋나면 멈추고 S2에 알림)

| # | 점검 | 기대 | 허용 |
|:-:|---|---|---|
| R1 | V11: M1 / M2 / SK | 0.6342 / 0.6420 / 0.6446 | ±0.0005 |
| R2 | LoRA 자리 = S43 / S44: Δ_SK − V11 | −0.0015 / −0.0044 | ±0.0002 |
| R3 | test 경로: V11의 (시나리오, seed)별 BA = `out/v12/H3/sim_runs.csv` BASE 줄 | 같음 | ≤ 1e-9 |
| R4 | V11 8쌍 합 418, 전체 오답 966 | 같음 | 정확히 |
| R5 | selftest: 모든 군 = V11 로짓 → 모든 Δ 정확히 0. p0_eval도 H14_s = C0_s이면 Δ 0, 고침 = 망침 = 0 | 0 | 정확히 |
| R6 | p0_eval로 2장 표(V11·S43·S44 줄)를 다시 냄 | 같음 | 정확히 |

## 7. 판정 기준 (실행 전 고정. 결과를 본 뒤 바꾸지 않음)

문턱 **+0.0044** = max(S1 지시 +0.004, 알려진 LoRA Stage 2 SK 시드 잡음 0.0044(v12-H4 S44)). v12-H6·v14-H12와 같은 규칙입니다.

| # | 조건 | 기준 | 판정 |
|:-:|---|---|---|
| P0 | 5장 P0-1 ~ P0-5 | 모두 참 | 거짓이면 본 단계 없이 기각 |
| **C1 (주)** | Δ_SK(H14_42 − C0_42), P(Δ > 0), Δ > 0 fold 수 | Δ ≥ **+0.0044**, P ≥ **0.90**, ≥ **4/5** | 채택 조건 |
| **C2 (주)** | Δ_SK(H14_42 − V11), P, fold | Δ ≥ **+0.0044**, P ≥ **0.90**, ≥ **4/5** | 채택 조건 |
| **C3** | G2 test 경로 P 6개 Δ̄(H14_42 − V11) | **> 0** | 채택 조건 |
| **C4** | G2 test 경로 P 7개 시나리오 평균 Δ(H14_42 − V11) 최솟값 | **≥ −0.0030** | 채택 조건 |
| C5 | Δ_SK(H14_43 − S43) | **> 0** | 채택 조건 (시드 반복) |

결론 규칙:
- **채택(LB 후보)**: P0와 C1 ~ C5 모두 참 → 9장 후보를 만들고 S1에 `worker_done`으로 올립니다. LB 확인 후보 조건(C3·C4)도 여기서 함께 만족합니다.
- **기각**: P0 거짓, **또는** Δ_SK(H14_42 − C0_42) ≤ 0, **또는** C3의 Δ̄ < −0.0020.
- **보류**: 그 밖. 숫자와 함께 S1에 올립니다.
- 학습이 끝나지 못하면(코드·환경 실패가 고쳐지지 않음) 판정하지 않고 `failed`로 보고합니다. H14_43이 없으면 C5를 볼 수 없으므로 최대 보류입니다.
- 꼭 보고(조건 아님): T4 상호 오답(게이트 뒤, SK, m18)과 쌍 AUC, C0_42 − V11, H14_43 − V11, 손대지 않은 12개 라벨 SK recall 평균 Δ, 5 fold 코사인 간격.
- 기대 크기(추정, 판정과 무관): SK −0.004 ~ +0.005.

## 8. 위험 (미리 적어 둠)

- 짝 행 출처 편향: 짝 행은 공개 생성 데이터라 출처(제공처) 신호가 섞입니다. 같은 프롬프트 안 두 지문은 대부분 같은 출처 파일이지만, 라벨마다 출처 구성이 다릅니다(예: fable의 `self/claude-code-cli` 1,347행). 대조 손실이 "출처"를 당길 수 있습니다(추정). E-ext gap과 train fold 0 gap을 따로 봐서, E-ext만 줄고 train gap이 안 줄면 그렇게 읽습니다(P0-1은 train 기준).
- v9 Stage 1은 이 짝 행의 상당수를 풀에서 이미 CE로 봤습니다(1 epoch). 짝 구조는 쓰지 않았으므로 대조 신호는 새것입니다.
- Stage 2는 540스텝뿐입니다. 표현이 충분히 안 움직일 수 있습니다. 그러면 P0-1에서 걸립니다.
- 4쌍 밖 라벨의 특징이 흔들릴 수 있습니다. P0-3과 본 단계 손대지 않은 라벨 recall로 봅니다.

## 9. 채택되면: v14 후보 (커널 준비까지만)

1. 비공개 데이터셋 `blkbeansoymilk/ntl-lora-weights-v14h14`(H14_42 full + fold 파일, README에 짝 데이터 출처·라이선스). 업로드는 expq `cpu`.
2. 추론 노트북 = `name_that_llm_v11.ipynb`에서 LoRA 가중치 데이터셋·파일 이름만 바꾼 것(생성 도구가 v11과의 코드 셀 diff 출력). 커널 폴더 `analysis_v14/H14_pair_supcon/kernel/`(id `blkbeansoymilk/name-that-llm-v14-h14`, `"is_private": true`).
3. 로컬 점검: 후보 노트북이 쓰는 LoRA OOF = `out/v14/H14/H14_42/ntl_lora_v14h14_oof.npz`.
4. **커널 push·실행, 대회 제출은 하지 않습니다.** S1이 정합니다.

## 10. 라이선스와 대회 규칙

- 짝 데이터: S5 v14 `matched_v14`(docs/12). triples의 `self/claude-code-cli` 행 원 출처는 ystsuji `ntl-stage1-pool-union-meta`(CC-BY-SA-4.0)입니다. 학습용 데이터셋은 비공개로만 올립니다(배포 아님, v14-H12 10장과 같음). 나머지는 공개 Kaggle 데이터셋(규칙 6.a).
- train 지문·프롬프트는 외부로 보내지 않습니다(규칙 4.a.2).
- 재현성(규칙 5.b, 2.8): `pairs_train.parquet`·`pairs_heldout.parquet` md5, 데이터셋 판, 사각 묶음 순서 시드를 manifest에 적습니다.

## 11. 파일

| 항목 | 위치 |
|---|---|
| 설계(S2) | `analysis_v14/H14_pair_supcon/design.md`, 기준 숫자 `s2_ref.py`, S3 스펙 `spec_S3.md` |
| 코드(S3) | `h14_data.py`(거르기·보류·manifest), `make_v14_H14.py`, `kernel_p0/`(·본 단계 `kernel_a/`, `kernel_b/`), `smoke_cpu.py`, `p0_eval.py`, `h14_eval.py`, `sim_h14.py`, `run_h14.sh` |
| 노트북 | `name_that_llm_v14_H14.ipynb` (저장소 루트) |
| 로그 | `analysis_v14/H14_pair_supcon/logs/` |
| 결과 요약 | `analysis_v14/H14_pair_supcon/result.md` (S3, 숫자는 로그 그대로, 판정은 S2) |
| 산출물(git 제외) | `out/v14/H14/` (`pairs/`, `p0/`, `C0_42/`·`H14_42/`·`H14_43/`, `p0.json`, `scores.npz`, `sim_runs.csv`, `selftest/`) |
| 판정 | `EXPERIMENTS.md` "실험 14-H14" (S2) |
