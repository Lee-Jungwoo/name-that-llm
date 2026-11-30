# 실험 12-H6 설계: Qwen3-8B-Base LoRA를 네 번째 분기로 더하기

작성: S2 "실험 설계 v12-H6" (dispatch ctx_53d1f5fbc537, 상위 S1 ctx_c46b8714a863), 2026-11-30. 출처: 리포트 §3.1·§8-1.
**실행 전에 쓴 문서입니다. 6장의 판정 기준은 결과를 본 뒤 바꾸지 않습니다.**

## 1. 가설과 바꾸는 요소

- 가설: 리포트 §3.1·§8-1은 상위 파이프라인이 Qwen3-4B 하나가 아니라 Qwen3-8B-Base LoRA도 함께 쓴다고 합니다. 리포트는 이를 "가장 큰 단일 성능 향상"이라고 적었습니다(출처 리포트). **v11 LoRA 분기와 같은 구조로 Qwen3-8B-Base LoRA를 학습해 네 번째 분기로 섞으면**, 4B와 다른 표현이 들어가 v11의 게이트 뒤 + Sinkhorn OOF BA가 오릅니다.
- 바꾸는 요소는 **8B LoRA 분기를 블렌드에 더하는 것 하나**입니다. 아래는 v11 그대로 둡니다.
  - 4B LoRA(v9 가중치), n-gram(v8), DeBERTa(H4), 분기별 온도(OOF NLL 최소).
  - 회사 게이트(α, C, 특화 LR의 입력), Sinkhorn(ρ 0.35), test 후처리 G2 γ(n_c).
- 블렌드 가중치는 실험 전에 **고정**합니다(3.4절): ng 0.2 / **4B 0.4 / 8B 0.2** / deb 0.2. v11은 ng 0.2 / 4B 0.6 / deb 0.2입니다.
- 게이트 입력에는 **8B를 넣지 않습니다.** 게이트의 회사별 특화 LR은 v11과 같은 세 분기(ng, 4B, deb)의 log 확률로 학습합니다. 8B는 게이트에 들어가는 블렌드 점수에만 들어갑니다. 요소 하나 원칙 때문입니다.

## 2. 목표 쌍, 근거, 위험

### 목표 쌍과 방향
- 주 목표 쌍 4개(v11이 못 고친 쌍, `hypotheses_v12.md` "쌍별 v10 → v11 변화", 게이트 뒤 상호 오답 v10 → v11):
  - gemini-3.7-flash · gemini-3.8-flash: 81 → 86
  - glm-5.3 · glm-5.3-flash: 64 → 70
  - claude-fable-5 · glm-5.3-flash: 55 → 57
  - claude-fable-5 · glm-5.3: 57 → 58
- GPT 쌍(luna·sol 42, sol·terra 36)도 함께 봅니다.
- 방향: **다른 방향(새 백본 표현)**입니다.
  - 같은 백본을 더 세게 한 v11-H4는 GPT 쌍만 고쳤습니다.
  - 같은 정보를 보는 헤드·분기를 더한 v11-H10(동결 피처, Spearman 0.906)과 v12-H2(GPT 헤드)는 블렌드에서 이득이 없었습니다.
  - 8B는 4B와 은닉 크기(4096 vs 2560)와 사전학습 규모가 다릅니다. 그래서 다른 표현을 줄 수 있습니다(추정).

### 근거와 이전 결과

| 항목 | 값 | 출처 |
|---|---|---|
| v4 LoRA (4B, 라벨당 2,500개 표본 Stage 1) 단독 OOF BA | 0.5631 | EXPERIMENTS 11-H7 표 D-w1.0, `analysis_v4/oof_v4.npz` `lora_oof` |
| v9 LoRA (4B, 풀 전체 Stage 1) 단독 OOF BA | 0.6072 | v9 Kaggle 학습 로그 |
| v11-H7: v9 0.8 + v4 0.2 섞기 (LoRA 분기 안) | LoRA 단독 +0.0063, 게이트 뒤 −0.0037 (기각), test 경로(중심화 + Sinkhorn) +0.0056 (P 0.967) | EXPERIMENTS 11-H7 |
| v11 SK (게이트 뒤 + Sinkhorn OOF BA) | 0.6446 | `analysis_v11/H4_deb_stage1_ep2/logs/h4_eval.log` |

- v11-H7은 "같은 4B, 다른 Stage 1 데이터"로 만든 두 번째 LoRA를 섞은 실험입니다. 게이트 뒤는 내렸지만 Sinkhorn이 들어간 경로는 올랐습니다. 그래서 이 실험은 **같은 표본 데이터의 4B(v4)를 같은 자리에 넣은 대조군 D4B**를 함께 봅니다(4.1절). 8B의 이득이 "두 번째 LoRA를 섞은 효과"가 아니라 "8B 백본의 효과"인지 가르기 위해서입니다.

### 위험
- 분기 단독 이득은 블렌드에서 거의 사라졌습니다(v11-H7: 단독 +0.0063 → 게이트 뒤 −0.0037).
- 4B와 8B는 같은 계열이라 오차가 겹칠 수 있습니다. 1순위 불일치와 "v11 오답, 8B 정답" 수를 보고합니다(7장).
- 8B는 표본 풀(45,000행)로만 Stage 1을 합니다. 풀 전체로 학습한 v9 4B보다 단독 BA가 낮을 수 있습니다(추정 0.57 ~ 0.61).
- 기대 크기(추정, 판정과 무관): SK Δ −0.003 ~ +0.006.

## 3. 학습 (GPU)

### 3.1 구조 (v9 노트북 LoRA 셀 그대로, 백본만 바꿈)

| 항목 | 값 | v11 4B와 비교 |
|---|---|---|
| 백본 | **Qwen3-8B-Base** (36층, 은닉 4096, FFN 12288, Q 32 / KV 8 헤드) | 4B: 은닉 2560, FFN 9728 |
| 절단 | 앞 **18층** (36층 중) | 같음. 두 모델 모두 36층이라 상대 깊이도 같음 |
| 풀링 | 깊이 [2, 4, 6, 9, 12, 15, 18] Per-Tap LayerNorm + 평균 풀링, 헤드 Linear(4096 × 7 → 18) | 같음 (헤드 입력만 4096 × 7) |
| LoRA | r 16, α 32, dropout 0.05, q·k·v·o_proj | 같음 |
| 입력 | echo(지문 + 빈 줄 + 지문, 두 번째 사본만 풀링), max_len 384 | 같음 |
| 손실·최적화 | label smoothing 0.05, AdamW wd 0.01, 헤드 LR × 5, warmup 5% + cosine, grad clip 1.0 | 같음 |
| 정밀도 | 가중치 fp16 + autocast fp16 + GradScaler (T4) | 같음 |
| Stage 1 | 1 epoch, lr 2e-4, **라벨당 2,500개 표본(45,000행)** | v9는 풀 전체(230,950행) |
| Stage 2 | 2 epoch, lr 5e-5, fold 5개 + 전체 | 같음 |
| 실효 배치 | 8 (마이크로 배치 × 누적, 3.3절) | 같음 (v9: 4 × 2) |

- 절단 층 수는 **18 하나로 정합니다.** 8B도 36층이라 18층이 4B와 같은 상대 깊이(절반)입니다. 깊이 목록도 그대로 쓸 수 있습니다.
- 8B 18층의 파라미터는 약 4.1B입니다(층당 약 193M × 18 + 임베딩 0.62B, Kaggle 모델 카드의 비임베딩 6.95B / 36층으로 계산). fp16 가중치 약 8.2GB입니다. 4B 18층은 약 2.2B, 4.4GB입니다. 층 연산량 비는 약 1.93배입니다.
- 노트북 `AutoModel.from_pretrained(config=18층)`은 잘라낸 층과 lm_head를 읽지 않습니다. 그래서 GPU에는 18층만 올라갑니다.

### 3.2 Stage 1 데이터

- v9 노트북의 `lora_pool_mode="sample"`(v8까지의 방식: 라벨당 `lora_pool_per_label`개를 match_weight 비례로 비복원 추출, seed 42)을 씁니다. `lora_pool_per_label=2500`. 모든 라벨이 풀에 2,500개 이상 있으므로(최소 gemini-3.7-flash 3,541) 45,000행입니다.
- `lora_drop_train_prompt_ids=True`(v9·v11 4B와 같음, 누수 방지)입니다. `lora_pool_balance`는 표본 수가 같아 가중치가 모두 1입니다. S3가 로그로 확인합니다.
- Open Pool은 고정판 `blkbeansoymilk/ntl-open-pool-20261118`(231,036행, md5 `10d1c13b5a9f9a8c3c2cf64a1d4508b8`)입니다. v9·v11 커널과 같습니다.
- v4 LoRA의 표본과 같은지는 보고만 합니다(T7). v4는 train 프롬프트 id 행을 빼지 않았으므로 몇 행 다를 수 있습니다(약 17행, 86 × 45,000 / 230,950로 추정).

### 3.3 T4 메모리와 마이크로 배치 (실행 전 고정 규칙)

- 4B는 T4에서 마이크로 배치 4 × 누적 2, gradient checkpointing 없이 Stage 1 GPU 메모리 최대 **13.3GB**였습니다(`analysis_v9/logs/colab_lora_t4_run2.log` 168행). 8B는 가중치만 3.8GB 더 크고 활성값도 약 1.4배입니다(추정). 그래서 같은 설정은 T4 16GB(쓸 수 있는 약 15GB)를 넘습니다(추정 약 20GB).
- 그래서 Stage 1 커널 시작 때 **메모리 탐침**을 돌려 설정 하나를 고릅니다. 후보 셋(실효 배치는 모두 8):

| 후보 | 마이크로 배치 × 누적 | gradient checkpointing | 예상 최대 메모리 (추정) | 예상 s/스텝 (추정) |
|---|---|---|---|---|
| P1 | 2 × 4 | 없음 | 약 14.5GB | 약 3.8 |
| P2 | 1 × 8 | 없음 | 약 11.5GB | 약 4.3 |
| P3 | 4 × 2 | 있음 (`use_reentrant=False`) | 약 10GB | 약 5.1 |

- 탐침: 각 후보로 (1) Stage 1 표본에서 **가장 긴 지문(echo 뒤 최대 769토큰)으로만 채운 마이크로 배치**로 순전파·역전파 3번, `torch.cuda.max_memory_allocated()` 기록, (2) 무작위 배치 순서의 실제 갱신 20번(앞 3번은 시간에서 뺌)으로 s/스텝을 잽니다. 탐침이 바꾼 LoRA·헤드 가중치와 옵티마이저는 버리고, Stage 1은 처음 상태에서 시작합니다.
- **고르는 규칙:** OOM이 없고 최대 메모리가 **14.0GiB 이하**인 후보 중 s/스텝이 가장 작은 것. 동률(5% 안)이면 P1 → P2 → P3 순서.
- 셋 다 안 되면 Stage 1을 시작하지 않고 멈춥니다(실패 표시). S3가 S2에 알리고, S2가 S1에 올립니다. 층 수나 max_len을 바꾸는 일은 이 설계 밖입니다.
- **예상 Stage 1 시간 = 고른 s/스텝 × 5,625스텝이 10.0시간을 넘으면** 같은 방식으로 멈춥니다.
- 고른 설정은 Stage 2에도 그대로 씁니다. 탐침 결과(후보별 최대 메모리, s/스텝, 고른 것)를 로그와 `out/v12/H6/stage1/probe.json`에 남깁니다.

### 3.4 블렌드 가중치 (실행 전 고정)

- **고정 W_H6 = ng 0.2 / 4B 0.4 / 8B 0.2 / deb 0.2.**
- 이유:
  - LoRA 몫의 합 0.6은 v11에서 정한 값 그대로 둡니다. 바뀌는 것은 LoRA 몫 안의 구성뿐입니다.
  - 8B 단독은 표본 풀이라 v9 4B보다 약할 수 있습니다(2장). 그래서 4B 몫을 더 크게 둡니다. 8B 몫 0.2는 다른 보조 분기(ng, deb)와 같습니다.
  - nested 선택은 fold 5개에서 다시 고르는 잡음이 큽니다(v12-H1: nested 선택의 이득이 test 경로에 남지 않음). 그래서 판정은 고정 가중치로 합니다.
- 참고(판정 안 함): nested. fold k를 뺀 fold 4개에서 SK가 가장 높은 8B 몫 w8 ∈ {0, 0.1, 0.2, 0.3, 0.4}(4B = 0.6 − w8, ng·deb 0.2 고정)를 fold k에 적용합니다. 고른 w8과 SK를 보고합니다.

### 3.5 GPU 실행 계획 (Kaggle, 커널 두 개)

Colab은 v12-H5가 다음 차례이고, Colab VM은 8시간 뒤 사라집니다. Stage 1이 7시간 안팎이라 **Kaggle 비공개 커널 두 개**로 나눕니다. Kaggle 세션 제한은 12시간입니다.

| 커널 | id (비공개) | 입력 | 하는 일 |
|---|---|---|---|
| K1 Stage 1 | `blkbeansoymilk/ntl-v12h6-8b-stage1` | 대회 데이터, `ntl-open-pool-20261118`, 모델 `qwen-lm/qwen-3/Transformers/8b-base/1` | 3.3절 탐침 → Stage 1(5,625스텝) → Stage 1 가중치 저장, Stage 1 fold 0 BA 출력 |
| K2 Stage 2 | `blkbeansoymilk/ntl-v12h6-8b-stage2` | 대회 데이터, 모델 8b-base, **`kernel_sources`: K1** (K1 출력의 Stage 1 가중치를 입력으로 받음) | fold 5개 + 전체 Stage 2, OOF·test 로짓 저장 |

- Qwen3-8B-Base는 Kaggle Models `qwen-lm/qwen-3/Transformers/8b-base/1`(버전 1, 16,393,043,378바이트, Apache 2.0)로 오프라인으로 붙일 수 있습니다(`kaggle models instances get`으로 이 설계에서 확인). 노트북은 `base_preference=["8b-base"]`로 두고, 읽은 config의 `hidden_size == 4096`, `num_hidden_layers == 36`을 assert합니다(4B를 잘못 읽지 않게).
- K1 시간 예산: `stage1_budget_h`를 **10.5**로 둡니다. 예산에 닿으면 체크포인트(가중치, Adam, 스케줄러, 진행 위치)를 출력에 두고 **Stage 1 가중치 파일은 쓰지 않습니다.** "STAGE1 미완료"를 출력합니다. 그러면 S3가 그 출력을 `kernel_sources`로 받는 이어 하기 커널 K1b를 냅니다. (v9 코드는 예산에 닿아도 가중치를 저장하고 체크포인트를 지우므로, 이 부분만 바꿉니다.)
- K2의 Stage 2는 **T4 두 장을 나눠 씁니다.** Kaggle T4 머신은 GPU 2장입니다. 프로세스 두 개를 띄웁니다(GPU0: fold 0, 1, 2 / GPU1: fold 3, 4, 전체). 두 프로세스는 같은 코드와 같은 Stage 1 가중치에서 시작하고, fold마다 배치 순서 seed(`CFG["seed"] + epoch`)가 v9와 같습니다. 그래서 fold 학습 내용은 순차 실행과 같습니다(GPU 비결정성만 다름). fold마다 가중치와 그 fold의 OOF 조각을 저장하고, 마지막에 합칩니다. `torch.cuda.device_count() < 2`이면 순차로 돕니다.
- 파일 이름 tag는 `v12h6_8b`입니다: `ntl_lora_v12h6_8b_stage1.pt`, `ntl_lora_v12h6_8b_fold{k}.pt`, `ntl_lora_v12h6_8b_full.pt`, `ntl_lora_v12h6_8b_oof.npz`(키 `oof` [2,699 × 18], `test`, `y`, `fold`, `ids`, `test_ids`, v9 OOF 파일과 같은 키). `out/v9/` 등 기존 폴더에는 아무것도 쓰지 않습니다.

### 3.6 예상 GPU 시간 (S2 계산)

측정값(4B, T4, 마이크로 배치 4 × 2, checkpointing 없음):
- Stage 1: 16,156 → 25,335스텝이 270.4분 → **1.77초/스텝** (`colab_lora_t4_run2.log` 46·130행).
- Stage 2 전체 학습: 676스텝 19.4분 → **1.72초/스텝** (`analysis_v9/logs/kaggle_train_kernel_v1.log` 24행).
- Stage 2 fold 5개(OOF 예측 포함): 85분 → fold당 약 17분 (v9 Colab 로그 378.7 → 463.6분).

8B 추정 = 4B × 1.93(층 연산량) × 후보 보정(P1 1.1, P2 1.25, P3 1.5)(추정):

| 후보 | s/스텝 | K1 Stage 1 (5,625스텝) | K2 fold 5개 + 전체 (순차) | K2 (GPU 2장) |
|---|---|---|---|---|
| P1 | 약 3.8 | 약 5.9시간 | 약 3.7시간 | 약 1.9시간 |
| P2 | 약 4.3 | 약 6.7시간 | 약 4.2시간 | 약 2.2시간 |
| P3 | 약 5.1 | 약 8.0시간 | 약 5.0시간 | 약 2.6시간 |

- 커널마다 준비(모델 읽기, 토크나이즈, 탐침) 약 0.4시간을 더합니다.
- **합계 예상: 약 9.5 ~ 11.5시간(K1 약 7 ~ 8.5시간 + K2 약 2.5 ~ 3시간).** P1은 메모리에 들지 않을 가능성이 커서(3.3절 추정 14.5GB) P2나 P3일 것으로 봅니다(추정). Kaggle 대기 시간은 따로입니다.
- 실제 s/스텝은 K1 탐침에서 나옵니다. S3가 K1 로그의 탐침 결과로 K2 예상을 다시 계산해 S2에 알립니다.
- Kaggle 주간 GPU 한도(약 30시간, 추정) 중 약 10 ~ 12시간을 씁니다. v12-H4가 같은 주에 약 4시간을 씁니다.

### 3.7 S1 결정 (2026-11-30, msg_b8c3c5ae5518)

- **승인**: Kaggle GPU로 v12-H4가 끝난 뒤(18:40쯤) K1 → K2 순서로 돌립니다.
- 조건:
  - K1 탐침의 멈춤 장치(예상 Stage 1 > 10.0시간이면 멈춤, 3.3절)를 그대로 둡니다.
  - Stage 1 체크포인트를 **1시간마다**(`stage1_ckpt_min` 60) 출력에 저장합니다. 12시간 제한으로 끊기면 K1b로 이어 하기 위해서입니다.
  - expq `timeout_h`: **K1 12, K2 8.**
  - K1이 끝나면 K2를 내기 전에 **Stage 1 학습 곡선(검증 손실·BA)을 한 줄로 S1에 알립니다.** 곡선이 이상하면 K2를 내지 않고 S1에 묻습니다. 그래서 K1은 Stage 1 스텝의 10%마다 train fold 0(540행, Stage 1에 쓰지 않은 지문)으로 검증 손실과 BA를 잽니다(10점, 8B 추론 약 1.4분씩, 합계 약 15분 추정).
- **이번 주 Kaggle GPU 사용 누계(추정)**: 이 실험 전 약 6.5시간 + 이 실험 약 11.5시간(최대 예상) ≈ **약 18시간**.
- 판정 기준(6장)은 68fd593 그대로입니다.

### 3.8 N_L 확정 (2026-11-30 18:4x, 결과 전에 기록)

- v12-H4 평가 로그 `analysis_v12/H4_lora_seed_avg/logs/h4_eval.log`(EXPERIMENTS 12-H4, e640000)에 SK(게이트 + Sinkhorn) 줄이 있습니다. 그래서 4.2절 식을 SK로 씁니다.
  - SK: BASE 0.6446, S43 − BASE −0.0015(59행), S44 − BASE −0.0044(64행).
  - **N_L = max(0.0015, 0.0044) = 0.0044.** C1 문턱 = max(+0.0030, 0.0044) = **+0.0044**.
- 참고: 게이트 뒤 BA로 같은 식을 쓰면 0.0004입니다(v9 / s43 / s44 = 0.6420 / 0.6424 / 0.6420). 4.2절은 "SK 줄이 없을 때만" 게이트 뒤를 쓰므로 판정에는 0.0044를 씁니다.

## 4. 평가 (CPU)

### 4.1 군

분기 로짓: ng = `analysis_v10/oof_v10.npz` `ng_logits`, 4B = 같은 파일 `lora_logits`(v9, 커널 재계산본), deb = `out/v11/H4/ntl_deb_v11h4_oof.npz`.

| 군 | 블렌드 (ng / 4B / 추가 / deb) | 추가 분기 | 역할 |
|---|---|---|---|
| **V11** | 0.2 / 0.6 / — / 0.2 | 없음 | 기준 |
| **H6** | 0.2 / 0.4 / 0.2 / 0.2 | **8B** (`out/v12/H6/stage2/ntl_lora_v12h6_8b_oof.npz` `oof`) | **판정군** |
| **D4B** | 0.2 / 0.4 / 0.2 / 0.2 | v4 4B (`analysis_v4/oof_v4.npz` `lora_oof`, 단독 0.5631) | 대조군: 같은 표본 데이터의 4B를 같은 자리에 넣음 |
| 참고 H6-nested | 0.2 / 0.6 − w8 / w8 / 0.2 | 8B | 3.4절, 판정 안 함 |

- 블렌드 log 확률 = Σ w_b · lsm(z_b / T_b). T_b는 분기마다 `best_t`(그리드 0.05~3, OOF NLL 최소)로 고릅니다. 추가 분기도 자기 온도를 따로 고릅니다.
- 게이트: 회사별 특화 LR은 **V11과 같은 세 분기(ng, 4B, deb)**로 학습합니다. 그래서 세 군의 특화 LR은 같습니다. 블렌드 log 확률만 군마다 다르고, 이것을 V11과 같은 `Blend.gate()`에 넣습니다.
- 구현: `analysis_v12/H1_blend_w/h1lib.py`의 `Blend(ng, lora=4B, deb)`를 **import**해 V11 객체를 만듭니다. 블렌드 log 확률은 `0.2·L_ng + 0.4·L_4B + 0.2·L_deb + 0.2·lsm(z_add / T_add)`로 만들고, `V11.gate()`, `sinkhorn_balance()`에 넣습니다. h1lib.py는 고치지 않습니다.

### 4.2 지표

- **SK (주)** = 게이트 뒤 + Sinkhorn OOF BA. 블렌드 → 회사 게이트 → Sinkhorn(ρ 0.35, 10회, damping 0.5, OOF 2,699행 전체) → argmax. V11 값 0.6446.
- 다른 지표: M1 블렌드, M2 게이트 뒤, 추가 분기 단독 OOF BA.
- Δ: 같은 행에서 짝지은 BA 차이. 구간과 P(Δ > 0)는 프롬프트 150개 단위 paired bootstrap 1,000회(rng seed 0, h4_eval.py `BOOT`와 같은 표본). fold 부호: fold별 Δ > 0인 fold 수(0은 양수로 세지 않음).
- **G2 test 경로**: v12-H3 `analysis_v12/H3_gbdt_meta/sim_h3.py` 방식을 복사해 군만 V11·H6·D4B로 바꿉니다. 군의 점수 G = 게이트 뒤 OOF 점수 → `center_by_cluster_gamma(G, cl, GAMMA_FNS["G2"])` → 지문 200개 이상이면 Sinkhorn → argmax. 시나리오 17개, 난수 규칙, Δ̄(P 6개 m18, m12, m9, m6, m3, mvar 평균 Δ의 같은 가중 평균)는 sim_h3.py 그대로입니다.
- **8쌍 지표**: `analysis_v12/pair_table/pair_v10_v11.py`의 `pair_stats`(상호 오답 A→B + B→A, 두 recall, 쌍 AUC = A·B 정답 행에서 log p(A) − log p(B)로 줄 세운 AUC)를 옮겨 씁니다(그 파일은 import하면 실행되므로 복사). 경로 두 개(게이트 뒤, SK)로 냅니다.
- **8B 단독**: 단독 OOF BA, fold별 BA. 같은 표본 데이터의 4B(v4, 0.5631)와 비교합니다(같은 행 paired bootstrap Δ도 함께).
- **LoRA 잡음 N_L**: v12-H4 평가 로그(`analysis_v12/H4_lora_seed_avg/logs/h4_eval.log`)의 단독 시드 군 S43·S44로 정합니다. N_L = max(|SK(S43) − SK(BASE)|, |SK(S44) − SK(BASE)|). H4 로그에 SK 줄이 없으면 같은 식을 게이트 뒤 BA로 씁니다. **H6 판정 때 H4 평가 로그가 없으면 N_L = 0.004**로 둡니다. S3가 판정 입력 줄에 N_L 값과 출처(H4 / 기본값)를 적습니다.

### 4.3 재현 점검 (하나라도 어긋나면 멈추고 S2에 알림)

| # | 점검 | 기대값 | 허용 |
|:-:|---|---|---|
| R1 | V11: 4B 단독 / M1 / M2 / SK | 0.6072 / 0.6342 / 0.6420 / 0.6446 | ±0.0005 |
| R2 | H6 경로에서 추가 분기 몫을 0으로 (0.2 / 0.6 / 0 / 0.2) | V11과 M2·SK argmax가 다른 지문 0개 | 0 |
| R3 | test 경로: V11의 (시나리오, seed)별 BA = `out/v12/H3/sim_runs.csv` BASE 줄 | 같음 | ≤ 1e-9 |
| R4 | D4B 추가 분기 단독 OOF BA | 0.5631 | ±0.0005 |
| R5 | V11 8쌍 게이트 뒤 = `analysis_v12/pair_table/logs/pair_v10_v11.log` "v11 게이트 뒤" (상호 오답 합 418, 전체 오답 966) | 같음 | 어긋나면 기록만 |

- R1~R5는 학습 결과 없이 돌 수 있습니다. GPU 실행 전에 **selftest**(H6의 8B 자리에 v9 4B 로짓을 넣은 가짜 입력)로 먼저 돌립니다. D4B는 실제 입력이므로 selftest에서 D4B 숫자가 미리 나옵니다. 이 숫자를 보고 6장 기준을 바꾸지 않습니다.

### 4.4 학습 점검 (어긋나면 S3가 멈추고 S2에 알림)

| # | 점검 | 기대 |
|:-:|---|---|
| T1 | "StratifiedGroupKFold가 Kaggle 커널 분할과 같은가" | True |
| T2 | 읽은 config: `hidden_size` / `num_hidden_layers` / 남긴 층 / LoRA 층 수 | 4096 / 36 / 18 / 72 |
| T3 | Stage 1 데이터 행 수, 라벨별 행 수, 행 가중치 | 45,000행 이하(train 프롬프트 id 행 제외 뒤), 라벨별 2,500 안팎, 가중치 모두 1 또는 라벨 균형 |
| T4 | Stage 1 스텝 수 / 비정상 손실로 건너뜀 / "STAGE1 미완료" 없음 | 5,625 안팎(행 수 ÷ 8 올림) / 전체의 1% 미만 / 없음 |
| T5 | Stage 1 fold 0 BA | 0.45 이상 (v9 4B 풀 전체 0.5611. 표본 풀이라 낮을 수 있음. 0.45 미만이면 학습 실패 의심) |
| T6 | Stage 2: fold마다 540스텝, 전체 676스텝, 건너뜀 0회에 가까움 | 540 / 676 |
| T7 | Stage 1 표본이 v4 노트북 표본과 겹치는 행 수 | 보고만 (멈추지 않음) |
| T8 | OOF 파일의 `fold`, `y`, `ids` | `analysis_v10/oof_v10.npz`·`analysis_v4/oof_v4.npz`와 같음 |
| T9 | 탐침 결과와 고른 설정 | 3.3절 규칙대로 |

## 5. GPU 전 CPU 점검 (S3)

- 학습 노트북 `name_that_llm_v12_H6.ipynb`(저장소 루트)는 `name_that_llm_v12_H4.ipynb`(v9 LoRA 셀과 같은 코드 + `lora_file_tag`)나 `name_that_llm_v9.ipynb`에서 만듭니다. 생성 도구 `analysis_v12/H6_qwen8b_lora/make_v12_H6.py`가 끝에 원본과의 코드 셀 줄 단위 diff를 출력합니다. 바뀌는 것은 다음뿐이어야 합니다.
  1. CFG: `base_preference=["8b-base"]`, `lora_pool_mode="sample"`, `lora_pool_per_label=2500`, `stage1_budget_h=10.5`, `lora_file_tag="v12h6_8b"`, 새 키 `lora_grad_ckpt`(기본 False), `lora_mem_probe`(기본 True), `lora_fold_subset`(기본 None = 전부).
  2. config assert(T2), 메모리 탐침과 설정 선택(3.3절), gradient checkpointing 켜기(P3일 때).
  3. 예산에 닿으면 체크포인트만 남기고 Stage 1 가중치를 쓰지 않음(3.5절).
  4. fold 부분 실행과 fold별 OOF 조각 저장, 합치기(3.5절 K2).
  5. 파일 이름 tag.
- CPU 점검(expq `cpu`): 작은 가짜 Qwen3(`out/v12/H4/cpu_check/tiny_qwen3`을 복사해 쓰거나 새로 만듦, 원본은 고치지 않음)로 다음을 봅니다.
  - sample 모드 Stage 1 데이터가 45,000행 안팎이고 라벨별 수가 맞는지(풀은 실제 고정판).
  - 탐침이 후보 셋을 돌고 규칙대로 고르는지(CPU에서는 메모리 값 대신 가짜 값을 넣어 규칙만 확인).
  - 예산 0.01시간으로 Stage 1을 끊으면 체크포인트만 남고 가중치 파일이 없는지, 이어 하기가 그 자리에서 시작하는지.
  - fold 부분 실행 두 번(0,1,2 / 3,4,full) 뒤 합친 OOF가 한 번에 돈 OOF와 같은 모양·키·ids·fold인지([2,699 × 18]).

## 6. 판정 기준 (실행 전 고정. 결과를 본 뒤 바꾸지 않음)

모든 Δ는 같은 행에서 짝지은 SK(게이트 뒤 + Sinkhorn OOF BA) 차이입니다. V11 SK는 로컬 0.6446입니다.

| # | 조건 | 기준 | 판정 |
|:-:|---|---|---|
| **C1 (주)** | Δ_SK(H6 − V11), P(Δ > 0), Δ > 0인 fold 수 | Δ ≥ max(+0.0030, N_L), P ≥ 0.90, ≥ 4/5 | 채택 조건 |
| C2 | Δ_SK(H6 − D4B) | > 0 | 채택 조건 |
| C3 | G2 test 경로 P 6개 Δ̄(H6 − V11) | ≥ 0 | 채택 조건 |
| C4 | G2 test 경로 P 7개(+ imb) 시나리오 평균 Δ(H6 − V11)의 최솟값 | ≥ −0.0030 | 채택 조건 |
| C5 | 주 목표 쌍 4개 중 SK 경로 상호 오답이 V11보다 줄어든 쌍 수 | ≥ 2/4 | 채택 조건 |

결론 규칙:
- **채택**: C1 ~ C5 모두 참. → 8장 후보를 준비합니다.
- **기각**: Δ_SK(H6 − V11) ≤ 0, **또는** P(Δ > 0) < 0.70, **또는** Δ_SK(H6 − D4B) ≤ 0, **또는** C3의 Δ̄ < −0.0020.
- **보류**: 그 밖.
- C2를 둔 이유: D4B(같은 표본 데이터의 4B)는 GPU 없이 이미 있는 분기입니다. H6가 D4B보다 낫지 않으면 이득은 "8B 백본"이 아니라 "두 번째 LoRA를 섞은 효과"입니다. 그 경우 8B의 GPU·추론 비용을 쓸 이유가 없으므로 H6는 기각합니다. D4B 숫자는 S1에 따로 보고합니다(새 가설 후보로 쓸지는 S1이 정함).
- K1 또는 K2를 마치지 못하면(코드·환경 실패가 고쳐지지 않음, 3.3절 멈춤 규칙 포함) 판정하지 않고 `failed`로 보고합니다.

## 7. 함께 보고할 것 (판정에 안 씀)

- 요약 표: V11 / H6 / D4B의 추가 분기 단독, M1, M2, SK. 차이 줄: H6 − V11, D4B − V11, H6 − D4B (각각 점 추정, 95% 구간, P, fold별 Δ).
- **8B 단독 vs 4B**: 8B 단독 OOF BA와 fold별 BA. v4 4B(같은 표본) 대비 Δ(paired bootstrap), v9 4B(풀 전체) 대비 Δ.
- **오차 겹침**:
  - 단독 1순위 불일치 비율: 8B vs v9 4B, v4 4B vs v9 4B, 8B vs v4 4B.
  - 정답 클래스 log 확률(온도 뒤)의 Spearman: 8B vs v9 4B, v4 vs v9 4B.
  - "V11 SK 오답이면서 추가 분기 단독 정답"인 지문 수: 8B, v4 4B.
  - SK 최종 예측이 V11과 다른 지문 수(고침 / 망침): H6, D4B.
- 8쌍 표 (V11 → D4B → H6): 상호 오답, A→B / B→A, 두 recall, 쌍 AUC. 8쌍 합과 전체 오답 수. 경로 두 개(게이트 뒤, SK).
- G2 test 경로: 시나리오별 평균 Δ(H6 − V11, D4B − V11), Δ̄의 bootstrap 구간.
- 참고 H6-nested: fold별 고른 w8과 SK.
- 학습: 탐침 표(후보별 최대 메모리, s/스텝, 고른 것), Stage 1 손실 곡선 10점, Stage 1 fold 0 BA, fold별 Stage 2 시간, 커널 실행 시간.
- 고른 온도: 8B, v4 4B.

## 8. 채택되면: v12 후보 (커널 준비까지만)

1. 비공개 데이터셋 폴더 `out/v12/H6/kaggle_ds/`(`dataset-metadata.json` id 예 `blkbeansoymilk/ntl-lora-weights-v12h6-8b`): `ntl_lora_v12h6_8b_fold{0..4}.pt`, `ntl_lora_v12h6_8b_full.pt`, `ntl_lora_v12h6_8b_oof.npz`.
2. 노트북 `name_that_llm_v12_H6_kernel.ipynb` = `name_that_llm_v11.ipynb`에 다음을 넣습니다. 생성 도구 `make_v12_H6_kernel.py`는 끝에 v11과의 코드 셀 줄 단위 diff를 출력합니다.
   - v9 4B 부분은 그대로 둡니다.
   - 그 뒤에 8B 셀: 8B 백본을 읽어(config assert) fold 가중치 5개로 OOF를 다시 계산하고(v11이 4B에서 하는 방식), full 가중치로 test 로짓을 만듭니다. ids·fold를 assert합니다. 파일이 없으면 멈춥니다(v11로 조용히 돌아가지 않게). 4B 모델은 8B를 읽기 전에 GPU에서 내립니다.
   - 블렌드: `blend3`에 8B 몫을 더해 ng 0.2 / 4B 0.4 / 8B 0.2 / deb 0.2. 게이트 특화 LR 입력은 v11과 같은 세 분기.
   - 셀 0 머리말 한 줄.
3. 커널 폴더 `analysis_v12/H6_qwen8b_lora/kernel/`: `kernel-metadata.json`(id `blkbeansoymilk/name-that-llm-v12-h6`, `"is_private": true`, 나머지는 `analysis_v11/v11_final/kernel/kernel-metadata.json`과 같고 `dataset_sources`에 새 데이터셋, `model_sources`에 `qwen-lm/qwen-3/Transformers/8b-base/1`을 더함), 노트북 사본(바이트까지 같음).
4. 로컬 점검: 8B 셀이 쓸 OOF로 4장의 H6 M2·SK와 같은 값이 나오는지 확인합니다(커널 재계산 몫 ± 0.0010).
5. **예상 커널 시간**: v11 커널 실행 32.0분 + 8B 약 20분(읽기 약 3분, fold 5개 OOF 2,699행 약 7분, test 약 4,000행 약 10분. v11 4B 추론 초당 약 12.5행 ÷ 1.93으로 추정) ≈ **약 52분**(추정). Kaggle 제출 제한 9시간 안에 충분히 듭니다.
6. **데이터셋 업로드, 커널 push·실행, 대회 제출은 하지 않습니다.** S2가 후보를 S1에 `worker_done`으로 올리고, S1이 정합니다.

## 9. 파일

| 항목 | 위치 |
|---|---|
| 설계·S3 스펙 (S2) | `analysis_v12/H6_qwen8b_lora/design.md`, `spec_S3.md` |
| 학습 노트북 | `name_that_llm_v12_H6.ipynb` (생성 `make_v12_H6.py`) |
| Kaggle 학습 커널 폴더 | `analysis_v12/H6_qwen8b_lora/kernel_stage1/`, `kernel_stage2/` |
| CPU 점검·평가 | `analysis_v12/H6_qwen8b_lora/` (`cpu_check.py`, `h6_eval.py`, `sim_h6.py`, `run_h6.sh`, `logs/`) |
| 결과 요약 | `analysis_v12/H6_qwen8b_lora/result.md` (S3가 로그에서 옮김. 판정은 S2) |
| 산출물 (git 제외) | `out/v12/H6/` (`stage1/`, `stage2/`, `cpu_check/`, `sim_runs*.csv`) |
