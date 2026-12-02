# 실험 14-H6 설계: 다른 계열 디코더 Gemma-4-E4B LoRA를 네 번째 분기로 더하기 (이 PC RTX 3060)

작성: S2 "실험 설계 v14-H6 (WSL)" (task task_408481cf8424, 상위 W팀장), 2026-12-02. 출처: 자체(새 아키텍처, Qwen 밖 디코더).
**실행 전에 쓴 문서입니다. 3.4절(P0)과 6장(판정)의 기준은 결과를 본 뒤 바꾸지 않습니다.**
틀은 `analysis_v14/H4_modernbert/design.md`(v14-H4), `analysis_v14/H2_canine/design.md`(v14-H2)와 같습니다. 학습 코드는 v12-H6(`name_that_llm_v12_H6.ipynb`, v9 LoRA 셀 + 탐침·fold 부분 실행)을 복사해 백본만 바꿉니다.

## 1. 가설과 바꾸는 요소

- 가설: 지금 LoRA 분기는 Qwen 계열뿐입니다. v12-H6(Qwen3-8B)은 같은 계열이라 블렌드 뒤 이득이 v4 4B 대조(D4B)와 같았습니다(SK H6 − D4B −0.0004, `analysis_v12/H6_qwen8b_lora/result.md`). **사전학습 말뭉치·토크나이저·구조가 다른 Google Gemma-4-E4B**를 v9 LoRA 틀 그대로 미세조정해 네 번째 분기로 섞으면, Qwen과 오차가 덜 겹쳐서 게이트 + Sinkhorn(SK) OOF BA와 G2 test 경로가 오릅니다. Gemma는 Gemini와 같은 회사라 gemini-3.7·3.8 쌍에 도움이 될 수 있습니다(추정).
- 바꾸는 요소는 **Gemma LoRA 분기 하나를 블렌드에 더하는 것**입니다. 아래는 v11 그대로 둡니다.
  - n-gram(v8), 4B LoRA(v9), DeBERTa(H4), 분기별 온도(OOF NLL 최소).
  - 회사 게이트(α, C, 특화 LR 입력은 세 분기 ng·4B·deb 그대로), Sinkhorn(ρ 0.35), test 후처리 G2 γ(n_c).
- 블렌드 몫은 실험 전에 고정합니다: **Gemma w = 0.15, 기존 몫은 비례로 0.85배** → ng 0.17 / 4B 0.51 / deb 0.17 / Gemma 0.15. (v14-H2·H4와 같음)

### 백본 (실험 전 고정)

| 항목 | **Gemma-4-E4B** (고름) | Gemma 3 4B (안 고름) | 지금 분기 Qwen3-4B-Base (v9) |
|---|---|---|---|
| HF id | `google/gemma-4-E4B` (사전학습판, -it 아님), revision `11b8250ef59eb3ebc5dae7b21144d7b84f2c06dd` | `google/gemma-3-4b-pt` | Qwen3-4B-Base |
| 라이선스·받기 | **Apache 2.0, 게이트 없음**(로그인·동의 불필요, S2가 받아 둠) | Gemma 이용약관, 게이트(수동 승인 + HF 로그인 필요) | Apache 2.0 |
| 토크나이저 | Gemma SentencePiece BPE, 어휘 262,144, BOS 있음 | 같은 계열 262k | Qwen BPE 151k, BOS 없음 |
| 구조 | 42층, 은닉 2,560, 주의 헤드 8(KV 2), head_dim 256(전역 층 512), 국소(창 512) 5층 : 전역 1층, 층별 임베딩(PLE, 층마다 256차원), 뒤 18층은 KV 공유 | 34층, 은닉 2,560 | 36층, 은닉 2,560 |
| 이 실험에서 쓰는 몸통 | **앞 18층**(층 0~17, 전역 주의 층 5·11·17 포함), 1.72B 파라미터 | | 앞 18층 1.8B(추정) |

- 고른 이유: (1) 로그인·약관 동의가 필요 없어 이 PC에서 바로 받습니다(15.99GB, 9.5분에 받음). (2) Gemma 3 4B와 같은 계열 말뭉치·토크나이저이고, 2026년 모델이라 최신 LLM 출력 문체를 더 봤을 수 있습니다(추정). (3) 은닉 2,560이 Qwen3-4B와 같아 헤드 크기(2,560 × 7 → 18)가 v9와 같습니다.
- **층 수 18 (설계에서 고정)**: v9는 36층 중 앞 절반 18층입니다. Gemma-4 config는 마지막 층이 전역 주의여야 해서(transformers가 강제로 바꿈) 절반인 21층으로는 가중치 모양이 맞지 않습니다(S2 실현성 점검에서 확인, `logs/s2_feas.log` 첫 실행). 전역 주의 경계 18층과 24층 중 **18층**을 고릅니다. v9와 층 수·깊이 탭 `[2, 4, 6, 9, 12, 15, 18]`이 같고, 연산이 적습니다(상대 깊이 0.43, v9 0.5).
- 앞 18층은 KV 공유 층(24~41)과 겹치지 않으므로, 잘라낸 몸통의 은닉 상태는 원래 42층 모델의 같은 깊이 은닉 상태와 같습니다(S3 점검 T2b).
- 이미지·음성 탑(0.47B)과 18층 뒤 층은 읽지 않습니다.

### Gemma 때문에 v9 틀에서 바꾸는 것 (이것뿐)
1. **몸통 읽기**: `Gemma4TextModel`을 text_config로 만들고(`num_hidden_layers=18`, `layer_types[:18]`, `num_kv_shared_layers=0`), 체크포인트 `model.language_model.*`에서 앞 18층만 읽습니다. 층별 임베딩 표 `embed_tokens_per_layer`(262,144 × 10,752)와 `per_layer_model_projection`(10,752 × 2,560)은 층 순서로 묶인 텐서라 **앞 18 × 256 = 4,608열(행)만 잘라** 읽습니다. 누락·남는 키 0개를 assert합니다. 코드: `analysis_v14/H6_gemma_lora/s2_feas.py`(S2 점검, 그대로 복사해 씀).
2. **임베딩 두 표는 CPU에 둡니다**(얼린 표, 조회만): `embed_tokens` 0.67B, 잘린 PLE 1.21B 파라미터. 배치마다 CPU에서 조회해 GPU로 보내고 `inputs_embeds` + `per_layer_inputs`로 넘깁니다. 수치는 GPU 조회와 같습니다(bf16 조회 + 같은 배율). GPU 가중치는 3.24GiB입니다.
3. **입력**: v9 echo 그대로(`지문 + "\n\n" + 지문`, 두 번째 사본만 평균 풀링, 사본당 max_len 384)이고, **맨 앞에 BOS(id 2) 하나를 붙입니다.** Gemma는 BOS를 전제로 학습됐습니다(Qwen은 BOS가 없어 v9에는 없음). 패딩 id 0, 오른쪽 패딩.
4. **정밀도**: RTX 3060(sm 8.6)은 bf16이 됩니다. 가중치 bf16 + autocast bf16, GradScaler 없음(v9 코드가 이미 sm ≥ 8이면 bf16을 고름).
5. **어텐션**: `sdpa`. 국소 층 창 512는 Gemma 구조 그대로입니다(echo 최대 768토큰이라 둘째 사본 끝은 첫 사본 앞부분을 국소 층에서 못 봄. 전역 층 5·11·17은 다 봄).
6. **fold**: 이 PC의 scikit-learn 1.9.1은 `StratifiedGroupKFold` 분할이 Kaggle 분할과 다릅니다(S2 확인: 같지 않음). 그래서 **fold는 `analysis_v4/oof_v4.npz`의 `fold`(Kaggle 분할)에서 만듭니다**(ids·y는 `analysis_v10/oof_v10.npz`와 같음 확인).

### 지문 길이 (S2 계산, Gemma 토크나이저, `logs/s2_tok_len.log`)
- train 2,699행: 평균 141.5토큰, 중앙값 125, 99% 303, 최대 361. echo 뒤(BOS 포함) 평균 284.9, 최대 724.
- P0 Stage 1 표본 44,984행(라벨별 2,496~2,500, train 프롬프트 id 행 16개 뺌): 평균 140.3, 99% 310, 최대 383. **384 넘는 행 0.0%**(잘리는 행 없음). echo 뒤 평균 282.6, 최대 768.

## 2. 목표 쌍, 근거, 위험

- 목표 쌍(v11 SK 상호 오답): gemini-3.7·3.8 87, glm-5.3·flash 70, fable-5·glm-5.3-flash 54, fable-5·glm-5.3 59.
- 방향: 다른 방향(다른 계열 디코더). v14-H2(문자 인코더)와 v14-H4(인코더)는 인코더입니다. 이번 것은 v9와 같은 디코더 LoRA 틀이라 단독이 강할 수 있고(8B 단독 0.5834), 계열이 달라 오차가 덜 겹칠 수 있습니다.
- **위험**: (1) 다른 계열이어도 같은 LoRA 틀·같은 데이터면 오차 패턴이 비슷할 수 있습니다. (2) 표본 풀(4.5만 행)이라 v9(풀 전체)보다 단독이 약합니다. (3) 블렌드 뒤 이득이 "아무 네 번째 분기"(D15)와 같을 수 있습니다(C4).
- 기대 크기(추정, 판정과 무관): SK Δ −0.002 ~ +0.006.

### 기준 숫자 (S2가 이 PC에서 계산, 판정 전 고정)

계산: `h1lib.Blend` V11 SK 재현(0.6446) 위에서 분기 로짓 argmax로 셈. fold 0은 540행, V11 SK 오답 200개. 코드 `analysis_v14/H6_gemma_lora/s2_p0_ref.py`(H4 것 복사 + vs v4 4B 열), 로그 `logs/s2_p0_ref.log`.

| 분기 (fold 0) | 단독 BA | 불일치 vs v9 4B | vs n-gram | vs DeBERTa H4 | **vs v4 4B** | V11 SK 오답 200개 중 정답 |
|---|---|---|---|---|---|---|
| **v4 4B** (라벨당 2,500 표본 Stage 1) | **0.5426** | **0.3167** | **0.5056** | **0.4278** | — | **40** |
| v12-H6 8B (같은 표본, Qwen) | 0.5630 | 0.3463 | 0.4611 | 0.4370 | **0.3148** | 40 |
| v9 4B | 0.5870 | — | 0.4796 | 0.3667 | 0.3167 | 22 |
| DeBERTa H4 | 0.6019 | 0.3667 | 0.5056 | — | 0.4278 | 44 |
| n-gram v8 | 0.4796 | 0.4796 | — | 0.5056 | 0.5056 | 35 |
| CANINE-C P0 (v14-H2, 기각) | 0.3593 | 0.5796 | 0.6093 | 0.6111 | | 36 |

- 같은 표본 데이터의 Qwen 두 개(8B와 v4 4B)의 1순위 불일치율은 0.3148입니다. Gemma가 "Qwen과 덜 겹친다"면 vs v4 4B 불일치율이 이 값보다 커야 합니다. **이것은 함께 보고(P0-6 참고)이고 판정에는 쓰지 않습니다**(스펙: H2 3.4절 + H4 P0-5 틀 재사용).

## 3. P0 (싼 점검, 이 PC GPU 최대 4시간, S1 승인)

### 3.1 무엇을 하나
- Stage 1: **라벨당 2,500개 표본 풀**(v4·v12-H6·v14-H2·H4와 같은 표본 규칙: `lora_pool_mode="sample"`, `lora_pool_per_label=2500`, seed 42, match_weight 비례 비복원 추출, train 프롬프트 id 행 제외 → 44,984행), **1 epoch**.
- Stage 2: **fold 0만**, 2 epoch. fold는 `analysis_v4/oof_v4.npz` `fold`(1장 6번).
- **P0의 Stage 1과 fold 0은 본 학습에 그대로 씁니다**(4.1절: 본 학습도 같은 표본 풀). 그래서 P0는 본 학습의 앞부분이고, 파일 tag는 처음부터 `v14h6`입니다.
- 산출(작업 폴더 `out/v14/H6/run/`): `ntl_lora_v14h6_stage1.pt`, `probe.json`, `ntl_lora_v14h6_stage1_val.jsonl`(곡선 10점), fold 0 조각 `ntl_lora_v14h6_oof_fold0.npz`(키 `oof` [540 × 18], `idx`(2,699행 기준 위치), `fold`, `y`, `ids`, `test`, `test_ids`), `ntl_lora_v14h6_fold0.pt`, 로그 `p0.log`.

### 3.2 학습 설정 (P0와 본 학습 같음)

`name_that_llm_v12_H6.ipynb` 셀 8·10·14·18·19(LoRA 부분, `sample_pool`은 셀 16에서)를 **스크립트** `analysis_v14/H6_gemma_lora/train_h6.py`로 복사해 1장 "Gemma 때문에 바꾸는 것"만 바꿉니다(WSL 규칙: 노트북 대신 스크립트 허용). n-gram·DeBERTa·블렌드 셀은 넣지 않습니다.

| 항목 | 값 | v9 / v12-H6과 비교 |
|---|---|---|
| 백본 | `google/gemma-4-E4B` 언어 모델 앞 18층, `NTL_BASE_MODEL=/home/linux/jw/models/gemma-4-E4B`(저장소 밖) | Qwen3-4B / 8B 앞 18층 |
| config assert (T2) | 원래 `model_type == "gemma4_text"`, hidden 2,560, 층 42, `hidden_size_per_layer_input` 256 / 남긴 층 18, `layer_types[:18]`의 마지막이 `full_attention`, LoRA 층 72 | 8B: 4096 / 36 / 18 / 72 |
| 풀링·헤드 | 깊이 `[2, 4, 6, 9, 12, 15, 18]` 층별 LayerNorm + 평균 풀링(둘째 사본), dropout 0.1, Linear(2,560 × 7 → 18). 마지막 norm은 Identity | 같음 |
| LoRA | r 16, α 32, dropout 0.05, q·k·v·o_proj (18층 × 4 = 72개), 학습 파라미터 5,027,858개 | 같음 |
| 입력 | BOS + echo(지문 + 빈 줄 + 지문), 사본당 max_len 384 | BOS만 더함 |
| 손실·최적화 | CE label smoothing 0.05, Stage 1 라벨 균형 가중치(표본이라 약 1), AdamW wd 0.01, 헤드 LR × 5, warmup 5% + cosine, grad clip 1.0 | 같음 |
| Stage 1 | 1 epoch, lr 2e-4, 표본 44,984행 | v12-H6과 같음 |
| Stage 2 | 2 epoch, lr 5e-5, fold 5개 + 전체 | 같음 |
| 실효 배치 | 8 (마이크로 배치는 탐침으로, 3.3절) | 같음 |
| 정밀도 | bf16 가중치 + bf16 autocast, GradScaler 없음 | T4는 fp16 |
| 배치 순서 seed | Stage 1 `42 + epoch`, Stage 2 `lora_stage2_seed + epoch`(42, H6s 142) | 같음 |
| 파일 tag | `v14h6`(P0·본 학습), Stage 2 시드 반복 `v14h6s` | |

### 3.3 실행 전 고정 규칙 (S3 스크립트 시작 때)
- **GPU 메모리 상한**: WSL은 GPU 메모리를 넘으면 OOM 대신 시스템 메모리로 넘쳐 느려집니다(S2 점검 4 × 2: 최대 12.31GiB, 2.35초/스텝). 그래서 `torch.cuda.set_per_process_memory_fraction`으로 **10.5GiB**를 상한으로 걸어 넘으면 진짜 OOM이 나게 합니다.
- **탐침** (v12-H6 `mem_probe` 그대로, 후보만 바꿈. 실효 배치 8):

  | 후보 | 마이크로 배치 × 누적 | gradient checkpointing | S2 점검 (train 길이, `logs/s2_feas.log`) |
  |---|---|---|---|
  | P1 | 2 × 4 | 끔 | 최대 7.81GiB, 1.422초/스텝 |
  | P2 | 4 × 2 | 켬 (`use_reentrant=False`) | 4.41GiB, 1.447초/스텝 |
  | P3 | 1 × 8 | 끔 | (안 잼) |
  | P4 | 8 × 1 | 켬 | 5.56GiB, 1.750초/스텝 |

  - 각 후보: 가장 긴 지문(echo 768토큰)으로 채운 마이크로 배치 순전파·역전파 3번 → 최대 메모리, 실제 갱신 20번(앞 3번 뺌) → s/스텝.
  - **고르는 규칙**: OOM이 없고 최대 메모리 **≤ 10.0GiB**인 후보 중 s/스텝이 가장 작은 것. 5% 안 동률이면 P1 → P2 → P3 → P4 순서. 결과 `out/v14/H6/run/probe.json`.
- **비정상 손실**: bf16이라 GradScaler가 없습니다. 손실 NaN/inf로 건너뛴 마이크로 배치가 Stage 1 전체의 1%를 넘으면 멈추고 S2에 알립니다(T4).
- **시간 멈춤**: 예상 Stage 1 시간(고른 s/스텝 × 5,623스텝)이 **3.0시간**을 넘으면 Stage 1을 시작하지 않고 멈춥니다(P0 4시간 한도 − S2 점검 약 0.2시간 − Stage 2·준비 약 0.6시간). `stage1_budget_h=3.2`, `stage1_ckpt_min=30`(끊기면 이어 하기).
- Stage 1 곡선: Stage 1 스텝의 10%마다 fold 0의 540행으로 검증 손실·BA(10점, v12-H6 `stage1_val`). 기록만 하고 선택에 쓰지 않습니다. 마지막 가중치를 씁니다.

### 3.4 P0 판단 (실행 전 고정)

| # | 조건 | 기준 (모두 참이면 통과) | 근거 |
|:-:|---|---|---|
| P0-1 | 단독 fold 0 BA | ≥ **0.4926** | v4 4B fold 0 0.5426 − 0.05 (v14-H2·H4와 같음) |
| P0-2 | fold 0 1순위 불일치율 vs v9 4B | ≥ **0.3167** | v4 4B fold 0 값 (v14-H2·H4와 같음) |
| P0-3 | fold 0 V11 SK 오답 200개 중 단독 정답 수 | ≥ **40** | v4·8B fold 0 값 (v14-H2·H4와 같음) |
| P0-4 | fold 0 1순위 불일치율 vs n-gram | ≥ **0.40** | v14-H2·H4와 같음 |
| P0-5 | fold 0 1순위 불일치율 vs DeBERTa H4 | ≥ **0.4278** | v4 4B fold 0 값 (v14-H4 P0-5 그대로) |

- **하나라도 거짓이면 중단하고 기각**(P0 거짓)으로 판정합니다. 본 학습은 하지 않습니다.
- 함께 보고(판정 안 함): **P0-6 참고 = fold 0 불일치율 vs v4 4B(같은 표본 Qwen 4B)와 8B의 같은 값 0.3148 비교**, 정답 클래스 log 확률 Spearman(vs v9 4B, v4 4B, DeBERTa, ng), 목표 4쌍의 fold 0 단독 쌍 AUC(v4 4B·8B 값과 나란히), s/스텝, Stage 1 곡선 10점, GPU 메모리 최대, 시간.
- P0 통과면 4.2절 본 학습 시간 추정(탐침 실측으로 다시 계산)이 **20시간 이하이므로 S1 규칙대로 바로 본 학습**을 합니다(W팀장에게 묻지 않음). 20시간을 넘으면 W팀장에게 ask합니다.

## 4. 본 학습 (P0 통과 뒤 바로)

### 4.1 학습
- **본 학습 Stage 1 = P0 Stage 1(같은 표본 풀 44,984행)**입니다. v9는 풀 전체(230,950행)였지만, 이 가설의 비교 대상은 "같은 표본 데이터의 Qwen"(v4 4B, 8B)이고 D15 대조도 같은 표본 데이터의 v4 4B입니다. 같은 데이터로 계열만 바꿔야 "다른 계열이라 덜 겹친다"를 가를 수 있습니다. 풀 전체 Stage 1은 이 PC에서 약 11.4시간(28,869스텝 × 1.42초, 추정)이 더 들어 P0 Stage 1을 버리게 됩니다. 채택되면 풀 전체판은 다음 가설 후보로 S1에 올립니다.
- **H6**: Stage 2 = fold 1~4 + 전체(fold 0은 P0 것), 2 epoch. 합친 OOF·test 로짓 `out/v14/H6/ntl_lora_v14h6_oof.npz`(키 `oof` [2,699 × 18], `test`, `y`, `fold`, `ids`, `test_ids`, v9 OOF 파일과 같은 키). v12-H6 `merge_lora_pieces` 그대로.
- **H6s (잡음 대조)**: 같은 Stage 1 가중치에서 Stage 2만 fold 0~4를 다시(`lora_stage2_seed=142`, 배치 순서 +100, 전체 학습 없음). `out/v14/H6/h6s/ntl_lora_v14h6s_oof.npz`.
- fold·전체 LoRA 가중치(각 약 20MB)는 작업 폴더에 남깁니다(커널 OOF 재계산용).

### 4.2 GPU 시간 추정 (S2 계산. RTX 3060 실측 기반)

S2 실현성 점검(`logs/s2_feas.log`, train 길이 분포, P1 2 × 4): **1.422초/스텝**, 추론 10.2행/초(bf16, 배치 16, CPU 임베딩 조회 포함). Stage 1 표본은 echo 평균 282.6토큰으로 train(284.9)과 비슷합니다.

| 단계 | 스텝 | 예상 시간 |
|---|---|---|
| S2 실현성 점검 (끝남) | | 약 0.2시간 (P0 한도에 셈) |
| P0 준비 (몸통 읽기, 토크나이즈, 탐침 후보 4개) | | 약 0.2시간 |
| P0 Stage 1 (44,984행) | 5,623 | **약 2.2시간** (1.3 ~ 1.6초/스텝이면 2.0 ~ 2.5시간) |
| Stage 1 곡선 10점 (540행씩) | | 약 0.15시간 |
| P0 Stage 2 fold 0 (2,159행 × 2) + 예측 | 540 | 약 0.25시간 |
| **P0 합계** | | **약 2.8시간** (한도 4시간) |
| 본 학습 Stage 2 fold 1~4 + 전체 | 2,160 + 676 | 약 1.15시간 |
| H6s fold 0~4 | 2,700 | 약 1.1시간 |
| 예측(fold마다 OOF 540행 + test) | | 약 0.15시간 |
| **본 학습 합계** | | **약 2.4시간** (20시간 이하 → 바로 진행) |

- 전체 GPU 약 5.2시간(추정). 실제 s/스텝은 P0 탐침에서 나옵니다. S3가 P0 보고에 다시 계산해 넣습니다.

### 4.3 Kaggle 추론 커널 시간 추정 (채택 때)
- 커널에 필요한 것: (1) 잘린 몸통 가중치(앞 18층 3.4GB + 임베딩 1.34GB + 잘린 PLE 2.4GB ≈ 7.2GB bf16, 비공개 데이터셋. Kaggle Models에 Gemma 4가 있으면 그것을 씀), (2) LoRA·헤드 가중치 6개(각 약 20MB), (3) transformers ≥ 5.5(gemma4). Kaggle 이미지에 없으면 wheel 데이터셋.
- T4는 bf16 연산이 느립니다. **fp16 추론 점검**(커널 OOF 로짓이 이 PC bf16 OOF와 argmax 일치 ≥ 99%, 비정상 값 0)을 통과하면 fp16, 아니면 fp32로 돌립니다.
- 행 수: OOF 재계산 2,699행(fold 가중치 5개) + test 약 4,000행(v12-H6 설계 추정) ≈ 6,700행.
  - fp16: T4 fp16을 3060 bf16과 비슷하다고 보면(추정) 약 10행/초 → 약 11분.
  - fp32: 약 1/4 속도(추정) → 약 45분.
- **v11 커널 32.0분 + Gemma 약 15 ~ 50분(읽기 포함) ≈ 약 47 ~ 82분**(추정). 제한 9시간 안에 충분합니다. 4B 모델은 Gemma를 읽기 전에 GPU에서 내립니다.

## 5. 평가 (CPU, 이 PC)

### 5.1 군

분기 로짓: ng = `analysis_v10/oof_v10.npz` `ng_logits`, 4B = `lora_logits`(v9), deb = `out/v11/H4/ntl_deb_v11h4_oof.npz`.

| 군 | 블렌드 (ng / 4B / deb / 추가) | 추가 분기 | 역할 |
|---|---|---|---|
| **V11** | 0.2 / 0.6 / 0.2 / — | 없음 | 기준 |
| **H6** | 0.17 / 0.51 / 0.17 / 0.15 | Gemma (`out/v14/H6/ntl_lora_v14h6_oof.npz`) | **판정군** |
| **H6s** | 0.17 / 0.51 / 0.17 / 0.15 | Gemma Stage 2 시드 반복 (`out/v14/H6/h6s/ntl_lora_v14h6s_oof.npz`) | 학습 잡음 대조 |
| **D15** | 0.17 / 0.51 / 0.17 / 0.15 | v4 4B (`analysis_v4/oof_v4.npz` `lora_oof`) | "같은 표본 데이터의 Qwen 네 번째 분기" 대조 |

- 블렌드 log 확률 = 0.85 · `V11.blend(W_BASE)` + 0.15 · lsm(z_add / T_add). T_add는 추가 분기마다 `best_t`(OOF NLL 최소).
- 게이트 특화 LR 입력은 네 군 모두 V11의 세 분기입니다.
- 구현: `analysis_v14/H4_modernbert/h4_eval.py`, `sim_h4.py`, `run_h4.sh`, `p0_eval.py`를 `analysis_v14/H6_gemma_lora/`에 **복사**해 군 이름·파일·파이썬 경로(`/home/linux/jw/venv-ntl/bin/python`)만 바꿉니다. `h1lib.py`는 import만 합니다.

### 5.2 지표
- **SK (주)** = 게이트 뒤 + Sinkhorn OOF BA(ρ 0.35, 10회, damping 0.5, 2,699행) → argmax. V11 0.6446.
- Δ: 같은 행 짝 BA 차이, 프롬프트 150개 단위 paired bootstrap 1,000회(seed 0), fold별 Δ > 0인 fold 수.
- **G2 test 경로**: sim_h4.py 방식 그대로(시나리오 17개, P 6개 m18·m12·m9·m6·m3·mvar 평균 Δ의 가중 평균 Δ̄, P 7개(+ imb) 시나리오 평균 Δ의 최솟값).
- 8쌍 지표(게이트 뒤, SK), Gemma 단독 BA, 오차 겹침은 7장 보고용.

### 5.3 재현 점검 (어긋나면 멈추고 S2에 알림)
| # | 점검 | 기대값 | 허용 |
|:-:|---|---|---|
| R1 | V11: 4B 단독 / M1 / M2 / SK | 0.6072 / 0.6342 / 0.6420 / 0.6446 | ±0.0005 |
| R2 | H6 경로에서 w = 0 | V11과 M2·SK argmax 다른 지문 0개 | 0 |
| R3 | test 경로 V11 (시나리오, seed)별 BA = `out/v12/H3/sim_runs.csv` BASE 줄 | 같음 | ≤ 1e-9 |
| R4 | D15 추가 분기 단독 BA | 0.5631 | ±0.0005 |
| R5 | P0 기준 숫자 재계산 (v4 4B fold 0) | 0.5426 / 0.3167 / 0.5056 / 40 / 0.4278 (S2 이 PC 재계산 같음) | 같음 |

- R1~R5는 학습 전에 **selftest**(H6 자리에 v9 4B 로짓 사본)로 먼저 돌립니다. D15 숫자가 미리 나오지만 6장 기준은 바꾸지 않습니다.

### 5.4 학습 점검 (어긋나면 S3가 멈추고 S2에 알림)
| # | 점검 | 기대 |
|:-:|---|---|
| T1 | fold = `oof_v4.npz` `fold`, ids·y = `oof_v10.npz` | True (로컬 StratifiedGroupKFold로 만들지 않음) |
| T2 | config: model_type / hidden / 원래 층 / 남긴 층 / 마지막 층 종류 / LoRA 층 / 누락·남는 키 | gemma4_text / 2560 / 42 / 18 / full_attention / 72 / 0·0 |
| T2b | 잘린 몸통의 은닉 상태(깊이 1~18) = 공식 42층 모델(`from_pretrained`, CPU bf16, train 지문 3개, BOS 포함, echo 없음)의 같은 깊이 | 깊이마다 코사인 ≥ 0.9999, 최대 절대 차이 보고 |
| T3 | Stage 1 행 수, 라벨별 | 44,984, 2,496 ~ 2,500 (v14-H2·H4 표본과 같음) |
| T4 | Stage 1 스텝 수 / 비정상 손실로 건너뜀 / 예산 미완료 | 5,623 / 1% 미만 / 없음 |
| T5 | 384토큰 넘어 잘린 지문 (train, 표본) | 0.0% (S2 계산) |
| T6 | OOF 파일 `fold`·`y`·`ids` | `oof_v10`·`oof_v4`와 같음 |
| T7 | 첫 갱신 LoRA B grad norm, BOS가 모든 입력의 첫 토큰, 패딩 id 0, 어텐션 sdpa | > 0 / True / 0 / sdpa |
| T8 | GPU 메모리 상한 10.5GiB 설정, 고른 탐침 후보의 최대 메모리 | 설정됨 / ≤ 10.0GiB |

### 5.5 T2b 기록 (2026-12-02, P0 전, S2 결정)
- bf16 점검(`logs/t2b_check.log`): 깊이 1~14 코사인 ≥ 0.99992, 깊이 15~18 0.99980 ~ 0.99989로 0.9999 미달. 임베딩(깊이 0) 차이 0.
- fp32 점검(`logs/t2b_check_fp32.log`, 공식 모델의 language_model에서 18층 뒤를 떼고 norm Identity): 깊이 1~18 모두 코사인 ≥ 0.99999215.
- S2 판단: 잘라 읽기 구현은 공식 모델과 같습니다. bf16 차이는 행렬 모양(PLE 투영 10,752열 vs 4,608열)에 따른 반올림 누적으로 봅니다(추정). **T2b는 fp32 점검으로 통과**로 하고 P0를 시작합니다. T2b는 구현 점검이고 3.4절·6장 판정 기준이 아니므로, 판정 기준은 바뀌지 않습니다.
- S3가 넣은 것: `per_layer_config`를 남긴 층 항목만 남기도록 고침(E4B 가중치 모양은 같음), LoRA·헤드 초기화 전 `torch.manual_seed(42)`(재현용, v9에는 없음).

### 5.6 평가 환경 (2026-12-02 23:2x, P0 진행 중·결과 전, S2 결정)
- 이 PC(i9-12900K, AVX-512 없음)에서 selftest R1 M2가 0.6431(기대 0.6420 ± 0.0005), R3 test 경로 최대 차이 0.0111(기준 ≤ 1e-9)로 어긋났습니다. 패키지 버전은 서버와 같고, `OPENBLAS_CORETYPE`에 따라 값이 바뀌어 게이트 LR(lbfgs)의 BLAS 커널 차이로 확인됐습니다(S3). SK 0.6446, R2·R4·R5는 맞습니다.
- **판정(6장 C1~C5)은 서버에서 돌린 `run_h6.sh` 결과로 합니다**(R1~R5가 맞는 환경). S3는 OOF를 `out/v14/H6/`에 두고 스크립트를 커밋하며, S2가 W팀장에게 서버 실행을 요청합니다. 이 PC 결과는 참고로만 보고합니다(재현 점검 실패 표시 그대로).
- P0 판단(3.4절)은 이 PC 값으로 합니다: `h1lib` SK 0.6446과 R5 기준 숫자가 이 PC에서 재현됩니다(`logs/s2_p0_ref.log`).

## 6. 판정 기준 (실행 전 고정. 결과를 본 뒤 바꾸지 않음)

모든 Δ는 같은 행 짝 SK 차이입니다.

| # | 조건 | 기준 | 판정 |
|:-:|---|---|---|
| P0 | 3.4절 P0-1 ~ P0-5 | 모두 참 | 거짓이면 **기각**(본 학습 안 함) |
| **C1 (주)** | Δ_SK(H6 − V11), P(Δ > 0), Δ > 0인 fold 수 | Δ ≥ **+0.004**, P ≥ **0.90**, fold ≥ **4/5** | 채택 조건 |
| C2 | G2 test 경로 P 6개 Δ̄(H6 − V11) | **> 0** | 채택 조건 |
| C3 | G2 test 경로 P 7개 시나리오 평균 Δ(H6 − V11)의 최솟값 | **≥ −0.003** | 채택 조건 |
| C4 | Δ_SK(H6 − D15) | **> 0** | 채택 조건 |
| C5 | Δ_SK(H6s − V11) | **> 0** | 채택 조건 (학습 시드 잡음) |

결론 규칙:
- **채택**: C1 ~ C5 모두 참. → LB 확인 후보로 W팀장에게 올립니다(8장). C2·C3가 참이므로 v14 LB 확인 규칙(G2 Δ̄ > 0, P7 최솟값 ≥ −0.003)을 만족합니다.
- **기각**: P0 거짓, **또는** Δ_SK(H6 − V11) ≤ 0, **또는** P(Δ > 0) < 0.70, **또는** Δ_SK(H6 − D15) ≤ 0, **또는** C2의 Δ̄ < −0.0020.
- **보류**: 그 밖.
- C4를 둔 이유: v12-H6에서 8B의 SK 이득(+0.0030)은 이미 있는 v4 4B를 같은 자리에 넣은 D4B(+0.0033)와 같았습니다. Gemma가 D15보다 낫지 않으면 이득은 "다른 계열"이 아니라 "네 번째 분기를 섞은 효과"이고, D4B는 LB 0.605(v13-H1)였습니다.
- 학습을 마치지 못하면(코드·환경 실패가 고쳐지지 않음, 3.3절 멈춤 포함) 판정하지 않고 `failed`로 보고합니다.

## 7. 함께 보고할 것 (판정에 안 씀)
- 요약 표: V11 / H6 / H6s / D15의 추가 분기 단독, M1, M2, SK. 차이 줄 H6 − V11, H6s − V11, D15 − V11, H6 − D15 (점 추정, 95% 구간, P, fold별 Δ).
- Gemma 단독 OOF BA와 fold별 BA, H6 vs H6s 단독 차이, 같은 표본 Qwen(v4 4B 0.5631, 8B 0.5834)과의 비교.
- 오차 겹침(전체 2,699행): 1순위 불일치율 vs v9 4B·v4 4B·8B·DeBERTa·ng, 정답 클래스 log 확률 Spearman, V11 SK 오답 959개 중 단독 정답 수, SK 최종 예측이 V11과 다른 수(고침/망침).
- 8쌍 표(V11 → D15 → H6), 경로 두 개(게이트 뒤, SK). 목표 4쌍 상호 오답(특히 gemini-3.7·3.8).
- G2 시나리오별 Δ(H6, H6s, D15 − V11).
- 참고(판정 안 함): w ∈ {0, 0.05, 0.1, 0.15, 0.2, 0.3}별 SK, fold-nested w.
- 학습: 탐침 표, 곡선, s/스텝, 시간, GPU 메모리.

## 8. 채택되면: LB 후보 (커널 준비까지만)
- 가중치 데이터셋 폴더(비공개) `out/v14/H6/kaggle_ds/`: LoRA·헤드 fold 5개 + 전체, 잘린 몸통 가중치·config·토크나이저(4.3절), 필요하면 transformers wheel.
- 노트북 `name_that_llm_v14_H6_kernel.ipynb` = `name_that_llm_v11.ipynb` + Gemma 셀(fold 가중치로 OOF 재계산, full로 test, ids·fold assert, 파일이 없으면 멈춤, fp16 점검 → fp32 대체) + 블렌드 0.17 / 0.51 / 0.17 / 0.15. 게이트 입력은 v11 세 분기. 생성 도구가 v11과의 코드 diff를 출력합니다.
- 커널 폴더 `analysis_v14/H6_gemma_lora/kernel/`(`"is_private": true`). 로컬 점검: 커널이 쓸 OOF로 6장 SK와 같은 값(± 0.0010).
- **데이터셋 업로드, 커널 push·실행, 대회 제출은 하지 않습니다.** S2가 `worker_done`으로 올리고 S1이 정합니다.

## 9. 파일
| 항목 | 위치 |
|---|---|
| 설계·S3 스펙·S2 점검 (S2) | `analysis_v14/H6_gemma_lora/design.md`, `spec_S3.md`, `s2_p0_ref.py`, `s2_tok_len.py`, `s2_feas.py`, `logs/s2_*.log` |
| 백본 (git·rsync 밖) | `/home/linux/jw/models/gemma-4-E4B/` (S2가 받음, revision 11b8250e, `model.safetensors` 15,992,595,884바이트) |
| 학습 스크립트 | `analysis_v14/H6_gemma_lora/train_h6.py` (`name_that_llm_v12_H6.ipynb` 셀과의 diff `logs/train_h6_diff.log`), `smoke_cpu.py` |
| 평가 | `analysis_v14/H6_gemma_lora/` (`p0_eval.py`, `h6_eval.py`, `sim_h6.py`, `run_h6.sh`, `logs/`) |
| 결과 요약 | `analysis_v14/H6_gemma_lora/result.md` (S3가 로그에서 옮김. 판정은 S2) |
| 산출물 (git 제외, 서버가 rsync) | `out/v14/H6/` (`run/` 작업 폴더, `ntl_lora_v14h6_oof.npz`, `h6s/`, `p0_eval.json`, `sim_runs*.csv`) |

## 10. 환경 (이 PC)
- WSL2, RTX 3060 12GB(빈 메모리 약 10.98GiB), 가상 환경 `/home/linux/jw/venv-ntl`(Python 3.12, torch 2.15.0+cu132, transformers 5.24.1 — `transformers.models.gemma4` 있음, scikit-learn 1.9.1, numpy 2.5.5, pandas 3.1.1). 추가 설치 없음(peft·bitsandbytes 안 씀: LoRA는 v9 자체 구현, 4-bit 양자화 없이 bf16으로 메모리가 맞음).
- 데이터: `data/name-that-llm/train.csv`(2,699행), `data/open-pool/ntl_open_pool.parquet`(md5 `10d1c13b5a9f9a8c3c2cf64a1d4508b8`, v9·v11 고정판과 같음).
- GPU 작업은 한 번에 하나, `nohup`으로 돌립니다. expq·S4·Colab·Kaggle은 쓰지 않습니다. 외부 API를 쓰지 않습니다.
