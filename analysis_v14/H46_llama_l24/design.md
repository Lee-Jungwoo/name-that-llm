# 실험 14-H46 설계: 우리가 직접 학습하는 L24 판독기 — Llama-3.1-8B base 앞 24층 LoRA를 넷째 분기로 (이 PC RTX 3060)

작성: S2 "실험 설계 v14-H46 (WSL)" (task task_da6bc2edbf97, 상위 W팀장 = 이 PC Orca 코디네이터, 그 위 S1 ctx_e33261833b1a), 2026-12-03. 출처: v14-H39 P1 B항 구조(공개 분해 AC 36 +0.012), 사용자 결정(12-03: 남의 어댑터·가중치 불허, 베이스만 받아 직접 학습).
**실행 전에 쓴 문서입니다. 6장(P0 판정)과 8장(본 판정)의 숫자는 결과를 본 뒤 바꾸지 않습니다.**
틀은 v14-H6(`analysis_v14/H6_gemma_lora/design.md`, 이 PC에서 다른 계열 디코더 LoRA 분기, 학습 코드 `train_h6.py`)과 v14-H20(`analysis_v14/H20_lora_s2_aug/design.md`, fold 0 P0 + 블렌드 뒤 지표 + 서버 판정)을 따릅니다.

## 1. 가설과 바꾸는 요소

- 가설: 공개 0.730 계열의 중심은 서로 다른 계열의 L24 판독기 여러 개(Qwen3-14B/8B, Llama-3.1-8B; 앞 24층만 남기고 층 [2, 4, 6, 8, 12, 16, 20, 24] 풀링, 384토큰)입니다(H39 P1 B항). 우리 LoRA 분기는 Qwen3 계열 하나뿐입니다(v12-H6·H25 8B는 같은 계열이라 이득 없음). **다른 계열 백본 Llama-3.1-8B base**를 같은 판독기 구조로 **우리 데이터(Open Pool 표본 + train)로 직접 학습**해 넷째 분기로 더하면, 계열 차이에서 오는 오류 다양성이 블렌드 이득이 됩니다.
- 바꾸는 요소는 **블렌드에 새 분기 하나(Llama L24 판독기)를 더하는 것**입니다. n-gram v8, LoRA v9, DeBERTa H4, 분기별 온도, 블렌드 0.6 / 0.2 / 0.2(새 분기 몫 w만큼 비례 축소), 회사 게이트(특화 LR 입력은 V11 세 분기 그대로), Sinkhorn(ρ 0.35), G2 γ(n_c)는 v11 그대로입니다. **새 분기 몫 w만 nested로 고릅니다**(5장).
- 사용자 결정(12-03): 남이 학습해 공개한 어댑터·미세조정 가중치는 초기값으로도 쓰지 않습니다. 베이스 사전학습 모델(`meta-llama/Llama-3.1-8B`, 공식 원본)만 받고 LoRA·머리는 처음부터 우리가 학습합니다.

### 1.1 이 PC에서 앞서 기각된 비슷한 가설 (P0 설계에 반영)
| 가설 | 무엇 | 기각 이유 | 이 설계에서 |
|---|---|---|---|
| v14-H6 | Gemma-4-E4B 앞 18층 LoRA를 w 0.15로 | fold 0 P0는 통과(지표가 단독·불일치만), 본 학습 SK −0.0030, D15(v4 4B 넷째 분기) 대비 −0.0041. 단독 BA가 낮아(0.4890) 섞으면 망침 > 고침 | P0에 **블렌드 뒤 SK Δ·고침/망침·G2 근사**를 넣고, 단독 BA 하한을 v9 − 0.03으로 높임. 본 판정에 D4 대조(C4) |
| v14-H13·H30·H35·H20 | 전문가·TTA·가중 평균·Stage 2 외부 행 | 블렌드 뒤 이득 없음 | 판정은 블렌드·게이트·SK·G2 뒤로만 |
| v12-H6·v14-H25 | Qwen3-8B (같은 계열) | 같은 계열이라 D4B와 같음 | 계열이 다른 Llama. 같은 표본 데이터라 8B·Gemma와 바로 비교 가능 |

### 1.2 기대와 위험
- 기대(추정, 판정과 무관): 단독 fold 0 BA 0.55 ~ 0.58(같은 표본 Qwen3-8B 0.5630, 층·파라미터 더 많음), 블렌드 SK Δ −0.004 ~ +0.006.
- 위험: (1) Stage 1을 풀 표본(44,984행)으로만 해 v9(풀 전체 230,950행)보다 약할 수 있습니다. (2) nf4 양자화가 표현을 흐릴 수 있습니다(공개 판독기도 4비트 QLoRA로 학습했다고 봄, 추정). (3) fold 0 P0 Δ는 잡음이 큽니다: S2 참고 계산(6.4절)에서 Gemma는 fold 0 nested Δ +0.0037이었지만 전체 OOF에서는 −0.0030이었습니다. 그래서 P0는 본 단계로 갈지 정하는 거름망이고, 채택은 8장 5 fold 판정으로만 합니다.

## 2. P0-0 (비용 0): 베이스 가중치, 라이선스, v9에서 바뀌는 것

### 2.1 베이스 가중치 (S2가 받아 확인, `logs/s2_download.log`, `logs/s2_feas.log`)
| 항목 | 값 |
|---|---|
| 출처 | Hugging Face `meta-llama/Llama-3.1-8B` (Meta 공식, 게이트 모델; 이 PC HF 계정은 이미 접근됨). **base**(Instruct 아님). 비게이트 사본·남의 어댑터·미세조정 가중치 안 씀 |
| revision | `d04e592bb4f6aa9cfee91e2e20afa771667e1d4b` |
| 위치 | `/home/linux/jw/models/Llama-3.1-8B/` (저장소 밖, rsync 밖). `original/`(consolidated.pth) 안 받음. 15GB, 받기 239초 |
| safetensors sha256 (= HF LFS 메타데이터, 4개 모두 일치) | 00001 `f8b9704ab09cdeb097aa4a0a24bca96f906eec36bad63ab495bc21475058601b` (4,976,698,672B) · 00002 `c28b25e7541751056ee126627e007f8d4288319733285e9f7b17b9ff6eb313f0` (4,999,802,720B) · 00003 `d8e9504dd4e4a146d484c52a97584ec14dac92237c46b064934af67a85e7d383` (4,915,916,176B) · 00004 `e4486f35c040f683f7d790354f66c169c109eb9fa0954a4a35d7c458a108405d` (1,168,138,808B). 전체 값은 `out/v14/H46/s2_feas.json` `files` |
| config | `LlamaForCausalLM`, model_type llama, hidden 4,096, 층 32, 헤드 32(KV 8), FFN 14,336, 어휘 128,256, rope_theta 500,000(llama3 rope_scaling factor 8), bos 128000, eos 128001, bf16, `tie_word_embeddings` false |
| 그 밖 파일 md5 | config.json `2131dc32d5494dd600afe4fd2bbed70c`, tokenizer.json `c78db1e4b2b306efca2b39555ee69106`, tokenizer_config.json `53cf4cf12df1da52a733f02170292cbd`, model.safetensors.index.json `b0f1d45ab1be77e4326454bebfaadc28` |
| 디스크 | 받기 전 `df` 남은 공간 798GB (`/dev/sdd`) | → 받은 뒤 783GB |

### 2.2 라이선스와 대회 사용
- Llama 3.1 Community License(`LICENSE`, 받은 폴더). 사용·수정·파생 허용(1.a). 배포하면 라이선스 사본과 "Built with Llama" 표기, Llama로 학습한 모델을 배포하면 이름 앞에 "Llama"(1.b.i). 월 사용자 7억 명 조건은 해당 없음. 이용 정책(AUP) 금지 용도에 텍스트 저자 분류는 들지 않습니다(추정).
- 대회: 규칙 6.a(공개 외부 데이터·모델)와 공개 상위 노트북들이 Llama-3.1-8B 기반 판독기를 씀(H39 p00.md: `alexchilton/llama-3-1-8b-base`, 라이선스 "Other"). **규칙 원문은 이 PC에 없어 S2가 직접 확인하지 못했습니다**(서버 `out/aug_pairs/comp_pages/rules.clean.txt`). S1이 채택 때 확인할 항목으로 남깁니다.
- 커널에서 쓸 가중치: Kaggle Models `metaresearch/llama-3.1/transformers/8b`(Meta 공식, Kaggle에서 라이선스 동의 필요 = 사용자 조치) 또는 이 PC 사본을 비공개 데이터셋(라이선스 사본 포함). 채택 때만 정합니다(9장).

### 2.3 v9 LoRA 학습 코드(Qwen3-4B 앞 18층, 7층 풀링)를 Llama 24층으로 옮길 때 바뀌는 것

학습 코드는 `analysis_v14/H6_gemma_lora/train_h6.py`(v9·v12-H6 셀을 이 PC 스크립트로 옮긴 것)를 복사해 아래만 바꿉니다.

| 항목 | v9 (Qwen3-4B-Base) | **H46 (Llama-3.1-8B base)** | 이유 |
|---|---|---|---|
| 몸통 | 36층 중 앞 18층, bf16/fp16 | **32층 중 앞 24층**, `LlamaModel.from_pretrained(config.num_hidden_layers=24)`, 남는 키 = 층 24~31·lm_head(73개), 누락 0 | H39 L24 구조 |
| 양자화 | 없음 | **nf4 4비트(bitsandbytes, double quant, compute bf16)**, 선형층 168개. 임베딩(128,256 × 4,096)은 bf16 그대로 GPU. GPU 가중치 3.54GiB | 12GB (bf16 24층은 약 10.5GB라 안 들어감) |
| 마지막 norm | Identity | Identity | 같음 |
| 풀링 깊이 | `[2, 4, 6, 9, 12, 15, 18]` (7개) | **`[2, 4, 6, 8, 12, 16, 20, 24]` (8개)**, 깊이마다 LayerNorm + 평균 풀링 | H39 L24 구조 |
| 머리 | Linear(2,560 × 7 → 18) | **Linear(4,096 × 8 → 18)**, dropout 0.1 | 은닉·탭 수 |
| LoRA | r 16, α 32, dropout 0.05, q·k·v·o 72개 | 같은 값, q·k·v·o **96개**(24층 × 4), LoRA A·B는 fp32. 학습 파라미터 **10,878,994** | 같은 틀 |
| 입력 | echo(지문 + 빈 줄 + 지문, 두 번째 사본만 풀링), 사본당 384 | **echo 없음: BOS(128000) + 지문, 최대 384토큰, 지문 토큰 전체 평균 풀링(BOS 제외)** | H39 판독기 구조(384토큰). echo 효과는 v4 이후 확인된 적 없음(docs/05 5장). 시간 절반 |
| 패딩 | Qwen pad | **128001(`<|end_of_text|>`), 오른쪽, attention_mask로 가림** | Llama base에 pad 없음 |
| 정밀도 | T4 fp16 + GradScaler / 3060 bf16 | **bf16 autocast, GradScaler 없음** | 3060 bf16 |
| gradient checkpointing | 끔(v9) | **켬** (`use_reentrant=False`) | 12GB |
| 어텐션 | sdpa | sdpa | 같음 |
| Stage 1 | 풀 전체 230,950행, 1 epoch, lr 2e-4 | **라벨당 2,500 표본 44,984행**(v4·v12-H6 8B와 같은 추출 규칙, **v14-H6 Gemma 표본과 지문 md5 일치** S2 확인), 1 epoch, lr 2e-4, 라벨 균형 가중, train 프롬프트 id 행 16개 제외 | 하루 안. 같은 데이터의 8B·Gemma와 계열만 다르게 비교 |
| Stage 2 | 2 epoch, lr 5e-5, 실효 배치 8 | 같음 | 같음 |
| 손실·최적화 | CE label smoothing 0.05, AdamW wd 0.01, 머리·norm lr × 5, warmup 5% + cosine, clip 1.0 | 같음 | 같음 |
| fold | Kaggle 분할 | `analysis_v4/oof_v4.npz` `fold` (이 PC sklearn은 다름) | H6과 같음 |
| 새 패키지 | — | **bitsandbytes 0.50.2, accelerate 1.16.0** (psutil 7.2.2 함께) `uv pip install`로 venv에 설치 (12-03, S2). peft 안 씀(LoRA는 v9 자체 구현을 Linear4bit에 감쌈) | |

### 2.4 길이 (S2, Llama 토크나이저, BOS 제외 토큰 수, `logs/s2_feas.log`)
| 데이터 | 평균 | 중앙 | 99% | 최대 | BOS 포함 384 넘어 잘림 | 256 넘어 잘림 |
|---|---|---|---|---|---|---|
| train 2,699행 | 146.6 | 130 | 315 | 381 | **0.0%** | 11.0% |
| Stage 1 표본 44,984행 | 144.2 | 128 | 317 | 396 | **0.00%** (최대 396이라 몇 행만 잘림) | 10.3% |

## 3. 자원 (S2 실측, 이 PC RTX 3060 12GB, `logs/s2_feas.log`, `out/v14/H46/s2_feas.json`)

| 항목 | 값 |
|---|---|
| GPU | RTX 3060 12GiB, 빈 메모리 10.98GiB, `set_per_process_memory_fraction` 상한 **10.5GiB** (WSL은 넘치면 느려지므로 OOM이 나게 함) |
| 가중치 | GPU 3.54GiB (nf4 24층 + bf16 임베딩 + LoRA·머리) |

탐침 (실효 배치 8. 최대 메모리 = 384토큰으로 꽉 찬 마이크로 배치 순전파·역전파 3번; s/스텝 = Stage 1 표본 실제 길이로 200행 묶음 길이순 배치 갱신 12번 중 뒤 10번 평균):

| 후보 | 마이크로 배치 × 누적 | checkpointing | **384토큰 1스텝 최대 메모리** | s/스텝 |
|---|---|---|---|---|
| P1 | 2 × 4 | 켬 | 4.06GiB | 2.718 |
| P2 | 4 × 2 | 켬 | 4.50GiB | 2.116 |
| **P3** | **8 × 1** | **켬** | **5.20GiB** | **1.838** |
| P4 | 1 × 8 | 켬 | 3.96GiB | 3.441 |
| (P5, 참고) | 2 × 4 | 끔 | 7.27GiB | 1.755 |

- **384토큰 1스텝 최대치는 모든 후보가 11GB보다 한참 아래**(최대 5.20GiB, checkpointing 끈 P5도 7.27GiB)입니다. 그래서 **길이 384·24층을 그대로 씁니다**(256토큰·20층으로 낮추지 않음, W팀장 규칙).
- W팀장 지시대로 checkpointing은 켭니다(P5는 참고만, 고르지 않음). **고르는 규칙(S3 시작 때 다시 잼)**: P1~P4 중 OOM 없고 최대 메모리 ≤ 10.0GiB인 후보 가운데 s/스텝 최소, 5% 안 동률이면 P2 → P3 → P1 → P4 순서. S2 값으로는 **P3(8 × 1)**. 실효 배치 8과 손실 식(`(per_row · w).mean()` / 누적)이 v9와 같아 수학적으로 같은 갱신입니다(배치 묶음 크기만 다름).
- 추론: 배치 16, train 길이 표본 **11.8행/초** (fold 0 540행 약 46초).
- 몸통 읽기 2초(이미 받은 safetensors에서 nf4로 바로 양자화).

## 4. 학습 (S3, `nohup`)

### 4.1 P0 실행 (fold 0, GPU 승인 범위)
1. 준비: 백본 읽기(T2), 토크나이즈, 탐침(3장 후보, 고르는 규칙 그대로) → `out/v14/H46/run/probe.json`.
2. **Stage 1**: 44,984행, 1 epoch, lr 2e-4, 배치 순서 seed `42 + epoch`. 30분마다 체크포인트(이어 하기). Stage 1 스텝의 10%마다 fold 0 540행 검증 손실·BA(10점, 기록만). 끝나면 `ntl_lora_v14h46_stage1.pt`(LoRA + norm + 머리, 약 45MB) 저장, **Stage-1만 fold 0 로짓(S1)** 저장.
3. **Stage 2 fold 0**: Stage 1 가중치에서, train(fold ≠ 0) 2,159행, 2 epoch, lr 5e-5, 시드 **42 → 1042** 순서(배치 순서 `s + epoch`, dropout 난수 s). 시드마다 fold 0 540행 로짓 저장, 가중치 `ntl_lora_v14h46_fold0_s{s}.pt` 저장.
4. 멈춤: (a) 탐침이 고른 s/스텝으로 셈한 Stage 1 예상 시간이 **7.0시간**을 넘으면 Stage 1을 시작하지 않고 멈춰 S2에 알림. (b) Stage 1 예산 `stage1_budget_h = 7.5`(닿으면 체크포인트만 남기고 멈춤, 판정하지 않음). (c) 비정상 손실로 건너뛴 마이크로 배치 > 1%면 멈춤.

산출물 (`out/v14/H46/`, git 제외, 서버가 rsync로 가져감):

| 파일 | 내용 |
|---|---|
| **`h46_fold0_logits.npz`** | `ids`, `y`, `rows`(fold 0 행 번호, `oof_v4` 기준), `labels`(18, `oof_v4` 순서), `L_42`, `L_1042` [540 × 18] fp32 (Stage 2 fold 0 로짓), `S1` [540 × 18] (Stage-1만 로짓) |
| `h46_gpu.json` | T1~T8 값, 탐침 결과, 시드마다 스텝·warmup·시간·건너뜀·GPU 최대 메모리·첫 grad norm·배치 순서 해시, Stage 1 곡선 |
| `h46_gpu.log` | 실행 로그. 끝 표시 `== H46 P0 GPU DONE ==`, 실패 `== H46 FAIL ==` |
| `run/` | `probe.json`, `ntl_lora_v14h46_stage1.pt`, `ntl_lora_v14h46_stage1_ckpt.pt`(이어 하기용, 끝나면 삭제 후보), `ntl_lora_v14h46_fold0_s42.pt`, `_s1042.pt`, `stage1_val.jsonl`, `stage1_rows.npz`(표본 md5) |

### 4.2 학습 점검 (어긋나면 S3가 멈추고 S2에 알림)
| # | 점검 | 기대 |
|:-:|---|---|
| T1 | fold = `oof_v4.npz` `fold`, ids·y = `oof_v10.npz`, fold 0 540행 | True |
| T2 | 백본: model_type llama, hidden 4,096, 원래 층 32, 남긴 층 24, Linear4bit 168, LoRA 96, 학습 파라미터 10,878,994, 누락 키 0, 남는 키 73 | 같음 |
| T3 | Stage 1 44,984행, 라벨별 2,496 ~ 2,500, 지문 md5가 `out/v14/H6/run/ntl_lora_v14h6_stage1_rows.npz`와 같음 | 같음 |
| T4 | Stage 1 스텝 = ⌈44,984 / 실효 8⌉ 근처(탐침 설정의 v9 누적 규칙), 건너뜀 < 1%, 예산 미완료 없음. Stage 2 fold 0 2,159행 540스텝 warmup 27 | 같음 |
| T5 | 384토큰 넘어 잘린 지문(train, 표본), 모든 입력 첫 토큰 BOS, 풀링 마스크에 BOS·패딩 없음 | 0 / True / True |
| T6 | bf16 autocast, GradScaler 없음, checkpointing 켬, 첫 갱신 LoRA B grad norm > 0 | 같음 |
| T7 | GPU 메모리 상한 10.5GiB 설정, 고른 탐침 후보 최대 메모리 ≤ 10.0GiB | 같음 |
| T8 | 로짓 NaN/inf 0 (S1, L_42, L_1042) | 0 |

## 5. 블렌드·지표 정의 (P0와 본 단계 공통)

- 분기 로짓: n-gram = `analysis_v10/oof_v10.npz` `ng_logits`, LoRA v9 = `lora_logits`, DeBERTa = `out/v11/H4/ntl_deb_v11h4_oof.npz`, 새 분기 Llama = X.
- **4분기 블렌드**: BL_w = (1 − w) · V11 블렌드(`h1lib.Blend.blend(W_BASE)`) + w · lsm(X / T_X). T_X = `best_t(X, y)`(h1lib 격자, 쓰는 행에서 OOF NLL 최소). 게이트 = V11 `Blend.gate`(특화 LR은 V11 세 분기), Sinkhorn = `sinkhorn_balance`(ρ 0.35, 10회, damping 0.5, 2,699행) → argmax. (v14-H6 h6_eval 4분기 식과 같고 w만 nested.)
- **w 격자** W_GRID = {0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30}. 동률이면 작은 w.
- **P0 nested (fold 0 안)**: X는 fold 0 행에만 있으므로 fold 0 행만 BL_w, 나머지 행은 V11 블렌드 그대로(하이브리드). fold 0의 30개 프롬프트를 고정 5묶음(정렬한 고유 prompt_id에 `np.random.default_rng(0).permutation`, 묶음 g = 순열의 g::5, 각 6프롬프트 108행)으로 나누고, 묶음 g의 w_g = 나머지 4묶음 행의 SK BA가 가장 높은 격자 값(SK는 fold 0 전체에 같은 w를 넣고 2,699행으로 계산). 그 뒤 행마다 w_g를 넣은 BL로 게이트 → SK 한 번 → fold 0 540행 BA. **Δ = BA(nested) − BA(V11 SK)** (V11 fold 0 SK 0.6296). T_X는 fold 0 540행에서.
- **본 단계 nested (fold 사이)**: fold k의 w_k = fold k 밖 4개 fold 행 SK BA가 가장 높은 격자 값(SK는 2,699행 전체에 같은 w), 행마다 w_k를 넣은 BL로 게이트 → SK → 2,699행 BA. T_X는 2,699행 OOF에서(v14-H6과 같음).
- **고침/망침**: V11 SK 오답 → X 군 SK 정답(고침), 반대(망침).
- **G2 경로 fold 0 근사 (P0)**: H20 `h20_p0_eval.py` B4 정의 그대로(sim_h23.py P 시나리오 7개, m18 R 1, 나머지 R 20, `default_rng([crc32(이름), seed])`, 하이브리드 G = `Blend(lsm_fn=_lsm)` 게이트 뒤(fold 0 행은 위 nested BL) → `center_by_cluster_gamma`(G2) → 지문 200개 이상이면 Sinkhorn → argmax, BA는 표본 안 fold 0 행만). Δ̄_f0 = P 6개(m18, m12, m9, m6, m3, mvar) 평균 Δ(X − V11)의 평균, P7_f0 = 7개 평균 Δ의 최솟값.
- **G2 test 경로 (본 단계)**: v14-H6 `sim_h6.py` 방식(시나리오 17개, P 6개 Δ̄, P 7개 최솟값), 군 G = nested BL 게이트 뒤.
- **오답 겹침 (보고)**: 1순위 불일치율 X vs v9 4B·n-gram·DeBERTa H4·v4 4B·8B(v12-H6)·Gemma(v14-H6), V11 SK 오답 중 X 단독 정답 수, **둘 다 틀림 비율**(X와 v9 4B가 같이 틀린 행 비율, X 단독 오답과 V11 SK 오답이 겹치는 비율), 정답 클래스 log 확률 Spearman(vs v9, DeBERTa, n-gram), 목표 4쌍(gemini-3.7·3.8, glm-5.3·flash, fable·flash, fable·glm-5.3) 단독 쌍 안 정확도·쌍 AUC.

## 6. P0 (fold 0)

### 6.1 재현 점검
| # | 점검 | 기대 | 어긋나면 |
|:-:|---|---|---|
| R1 | V11 fold 0 SK BA (하이브리드 fold 0 = V11) | 0.6296, 오답 200 | 멈춤 |
| R2 | selftest A: X = v9 4B 사본 → nested w 모두 0, Δ 정확히 0, 고침 = 망침 = 0 | 같음 | 멈춤 |
| R3 | selftest B: X = v4 4B(`oof_v4.npz` `lora_oof`) → 단독 0.5426, nested w [0, 0, 0.15, 0, 0.15], Δ −0.0056, 고침 1 / 망침 4 (S2 `logs/s2_p0_ref.log`) | 같음 | 멈춤 |
| R4 | (서버) V11 전체 SK 0.6446, M2 0.6420(±0.0005), G2 근사 V11 = `out/v12/H3/sim_runs.csv` `ba_BASE`(≤ 1e-9) | 같음 | 이 PC는 BLAS 차이로 M2 0.6431(H6·H20·H30·H35). **판정은 서버 값** |
| R5 | 4.2절 T1~T8 | 같음 | 멈춤 |

### 6.2 P0 판정 (실행 전 고정)

"두 시드" = Stage 2 시드 42·1042의 평균(Stage 1은 하나). 기준은 S1 스펙("단독 BA ≥ v9 fold 0 − 0.03, 블렌드 SK Δ > 0")에 W팀장 지시(고침/망침, G2 경로)를 더한 것입니다.

| # | 조건 | 기준 | 거짓이면 |
|:-:|---|---|---|
| **P0-1** | Llama 단독 fold 0 BA, 두 시드 평균 | **≥ 0.5570** (= v9 fold 0 0.5870 − 0.03) | 기각 |
| **P0-2** | 4분기 nested SK fold 0 Δ(X − V11), 두 시드 평균 | **> 0** | 기각 |
| **P0-3** | 고침 vs 망침 (nested SK, V11 대비), 두 시드 합 | 고침 **>** 망침 | 기각 |
| **P0-4** | G2 경로 fold 0 근사 Δ̄_f0, 두 시드 평균 | **≥ 0** | 기각 |

- P0 = 넷 다 참. 하나라도 거짓이면 **기각**(본 단계 없음).
- **판정용 평가는 서버에서** 돕니다(`run_h46_p0.sh`, 기본 `PY=.venv/bin/python`). 이 PC 값은 참고입니다. 서버와 이 PC의 P0 참/거짓이 다르면 서버 값을 씁니다.
- **P0가 참이어도 본 단계는 바로 돌리지 않습니다**(W팀장 GPU 승인 범위 = fold 0 P0). S2가 P0 실측으로 본 단계 시간을 다시 셈해 W팀장에게 `ask`로 승인을 청합니다(W팀장이 S1 판정을 받아 줌).
- 함께 보고(판정 안 함): 시드별 값, 고정 w 격자별 SK Δ, nested w 선택, Stage-1만(S1) 단독 BA, 5장 오답 겹침 전부, P7_f0, Stage 1 곡선, 시간·메모리, 6.4절 참고 분기와 나란히.

### 6.3 시간 (S2 탐침 기준, P0 다시 셈)
| 단계 | 스텝 | S2 탐침 1.838초/스텝 기준 | 1.5배 느릴 때 (H20 실측은 탐침보다 1.57배 느렸음) |
|---|---|---|---|
| 준비 (읽기·토크나이즈 4.7만 행·탐침 4후보) | | 약 0.1시간 | 0.15시간 |
| **Stage 1** (44,984행, 실효 8) | 5,623 | **2.87시간** | 4.3시간 |
| Stage 1 곡선 10점 + Stage-1만 로짓 (540행 × 11번) | | 0.14시간 | 0.2시간 |
| Stage 2 fold 0 × 시드 2개 (2,159행 × 2 epoch) + 예측 | 540 × 2 | 0.58시간 | 0.85시간 |
| **P0 합계** | | **약 3.7시간** | **약 5.5시간** |

- 멈춤 규칙(4.1-4)은 S3 탐침으로 셈한 Stage 1 예상 > 7.0시간, Stage 1 예산 7.5시간입니다. 하루 안(W팀장 승인 범위)에 들어갑니다.
- 본 단계(7장) 추정: Stage 2 시드 42 fold 1~4 + 전체(4 × 540 + 676) + 시드 1042 fold 1~4(2,160) = 4,996스텝 × 1.838초 ≈ 2.55시간 + 예측 약 0.2시간 ≈ **2.8시간**(1.5배면 4.1시간). P0 실측으로 다시 셈해 승인 요청에 적습니다.

### 6.4 참고: 이미 있는 분기를 넷째로 넣었을 때 fold 0 P0 지표 (S2, `s2_p0_ref.py`, `logs/s2_p0_ref.log`, 이 PC; 판정에 안 씀)

| 넷째 분기 X (fold 0) | 단독 BA | 불일치 vs v9 / ng / deb | V11 SK 오답 200 중 단독 정답 | 둘 다 틀림 vs v9 | nested w (5묶음) | **nested SK Δ** | 고침 / 망침 |
|---|---|---|---|---|---|---|---|
| v9 4B 사본 (점검) | 0.5870 | 0 / 0.4796 / 0.3667 | 22 | 0.4130 | 0 ×5 | +0.0000 | 0 / 0 |
| v4 4B (같은 표본 Qwen3-4B) | 0.5426 | 0.3167 / 0.5056 / 0.4278 | 40 | 0.3352 | 0, 0, 0.15, 0, 0.15 | **−0.0056** | 1 / 4 |
| v12-H6 8B (같은 표본 Qwen3-8B) | 0.5630 | 0.3463 / 0.4611 / 0.4370 | 40 | 0.3130 | 0, 0, 0, 0, 0.2 | **−0.0056** | 0 / 3 |
| v14-H6 Gemma-4-E4B (같은 표본) | 0.4944 | 0.4204 / 0.4815 / 0.4815 | 40 | 0.3204 | 0.15 ×5 | **+0.0037** | 5 / 3 |

- Gemma는 fold 0 nested Δ가 양수였지만 전체 OOF에서 SK −0.0030(기각)이었습니다. fold 0 P0는 거름망일 뿐이고, 채택은 8장 판정으로만 합니다.

## 7. 본 단계 (5 fold, P0 참 + W팀장·S1 승인 뒤에만)

- 학습(이 PC): 같은 Stage 1 가중치에서 Stage 2 시드 42 fold 1~4 + 전체(train 2,699행, 676스텝), 시드 1042 fold 1~4(fold 0은 P0 로짓 그대로). 합친 OOF `out/v14/H46/ntl_lora_v14h46_oof.npz`(키 `oof`, `test`, `y`, `fold`, `ids`, `test_ids`, v9 OOF와 같은 키), 시드 반복 `ntl_lora_v14h46s_oof.npz`. fold·전체 가중치(각 약 45MB) `run/`.
- 평가(서버, 판정용): `h46_eval.py`(`analysis_v14/H6_gemma_lora/h6_eval.py` 복사, 군 V11 / L42 / L1042 / D4, w는 5장 본 단계 nested), `sim_h46.py`(`sim_h6.py` 복사), `run_h46.sh`. D4 = 넷째 분기에 v4 4B(`oof_v4.npz` `lora_oof`)를 같은 nested로 넣은 대조(v14-H6 D15와 같은 역할). 이 PC 값은 참고.
- 재현 점검(서버): V11 M0 0.6072 / M1 0.6342 / M2 0.6420 / SK 0.6446(±0.0005), test 경로 V11 = `out/v12/H3/sim_runs.csv` BASE(≤ 1e-9), 각 OOF의 fold 0 = P0 로짓(최대 차이 ≤ 1e-6), selftest(X = v9 사본 → nested w 0, Δ 정확히 0).

## 8. 본 판정 (실행 전 고정. 결과를 본 뒤 바꾸지 않음)

모든 Δ는 같은 행 짝 SK BA 차이, bootstrap은 프롬프트 150개 단위 paired 1,000회(seed 0). L42 = 판정 군, L1042 = Stage 2 시드 반복.

| # | 조건 | 기준 | 판정 |
|:-:|---|---|---|
| P0 | 6.2절 | 넷 다 참 | 거짓이면 본 단계 없이 기각 |
| **C1 (주)** | Δ_SK(L42 − V11), P(Δ > 0), Δ > 0인 fold 수 | Δ ≥ **+0.004**, P ≥ **0.90**, ≥ **4/5** | 채택 조건 |
| **C2** | G2 test 경로 P 6개 Δ̄(L42 − V11) | **> 0** | 채택 조건 |
| **C3** | G2 test 경로 P 7개 시나리오 평균 Δ(L42 − V11)의 최솟값 | **≥ −0.003** | 채택 조건 |
| C4 | Δ_SK(L42 − D4) | **> 0** | 채택 조건 ("아무 넷째 분기"와 구별) |
| C5 | Δ_SK(L1042 − V11) | **> 0** | 채택 조건 (Stage 2 시드 잡음) |

결론 규칙:
- **채택(LB 확인 후보)**: P0와 C1 ~ C5 모두 참 → W팀장에게 `worker_done`으로 후보를 올림(v14 공통 LB 후보 기준 = C1·C2·C3). LB 확인 여부는 S1이 정합니다.
- **기각**: P0 거짓, **또는** Δ_SK(L42 − V11) ≤ 0, **또는** P(Δ > 0) < 0.70, **또는** Δ_SK(L42 − D4) ≤ 0, **또는** C2 Δ̄ < −0.0020.
- **보류**: 그 밖.
- 학습·평가가 끝나지 못하면 판정하지 않고 `failed`로 보고합니다.
- 꼭 보고(조건 아님): 고정 w 0.15 값, nested w 선택, Llama 단독 OOF BA·fold별, 5장 오답 겹침(전체 2,699행), 8쌍 표, G2 시나리오별 Δ.

## 9. 채택되면 (S1이 정할 때만)
- 커널: v11 노트북 + Llama 셀(nf4 4비트, 앞 24층, fold 가중치 5개로 OOF 재계산 + 전체 가중치로 test). 베이스는 Kaggle Models `metaresearch/llama-3.1/transformers/8b`(Kaggle 라이선스 동의 = 사용자 조치) 또는 이 PC 사본 비공개 데이터셋(라이선스 사본 포함). bitsandbytes가 Kaggle 이미지에 없으면 wheel 데이터셋.
- 추론 시간 추정: 3060 추론 11.8행/초(nf4, bf16 연산). T4는 bf16이 느려 nf4 + fp16 연산으로 돌리고, 3060의 약 0.6배(추정)로 보면 약 7행/초입니다. OOF 재계산 2,699행(fold 어댑터 5개) + test 약 4,000행(v12-H6 설계 추정) ≈ 6,700행 ≈ 16분 + 몸통 읽기·양자화 약 3분(추정). v11 커널 32.0분 + 약 20분 ≈ **약 52분**(추정), 9시간 제한 안. v9 4B를 내린 뒤 Llama를 올립니다(T4 16GB에 4.1GiB 추론).
- 데이터셋 업로드, 커널 실행, 대회 제출은 하지 않습니다(S1 결정).

## 10. 파일과 비용

| 항목 | 위치 |
|---|---|
| 설계(S2) | `analysis_v14/H46_llama_l24/design.md`, S3 스펙 `spec_S3.md`, `s2_feas.py`, `s2_p0_ref.py`, `logs/s2_download.log`, `logs/s2_feas.log`, `logs/s2_p0_ref.log` |
| 학습(S3) | `train_h46.py`(`train_h6.py` 복사, 모드 `p0` / `main` / `h46s`), `run_h46_gpu.sh`, `smoke_cpu.py`(작은 무작위 Llama, CPU) |
| 평가(S3) | `h46_p0_eval.py`(`h20_p0_eval.py`·H6 `p0_eval.py` 틀), `run_h46_p0.sh`(서버용, `PY`), 본 단계 `h46_eval.py`, `sim_h46.py`, `run_h46.sh` |
| 결과 | `result.md`(S3, 숫자는 로그 그대로, 판정은 S2), `logs/` |
| 산출물(git 제외) | `out/v14/H46/` (`s2_feas.json`, `h46_fold0_logits.npz`, `h46_gpu.json`, `h46_gpu.log`, `run/`) |
| 백본(git·rsync 밖) | `/home/linux/jw/models/Llama-3.1-8B/` (15GB) |
| 판정 | `EXPERIMENTS.md` "실험 14-H46" (S2) |

- 외부 API 없음. train 지문을 외부로 보내지 않습니다. 로그·문서에 지문 원문을 옮기지 않습니다.
- 디스크: P0 산출물 약 0.2GB(가중치·체크포인트). 판정 뒤 S3가 삭제 후보와 크기를 result.md에 적습니다(직접 지우지 않음).
