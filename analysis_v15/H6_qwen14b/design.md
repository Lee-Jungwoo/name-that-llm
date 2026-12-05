# 실험 15-H6 설계: 주 분기 백본을 Qwen3-14B-Base로 (L18A, P0 예산 A → 통과면 풀 전체) (이 PC RTX 3060)

작성: S2 "실험 설계 v15-H6 (WSL)" (task task_e5f9f6fbfa56, 상위 W팀장 = 이 PC Orca 코디네이터, 그 위 서버 S1), 2026-12-05.
위임: `out/orchestration/wsl/inbox/H6_14b.md`(S1, 본 스펙). 공통 규칙 `out/orchestration/spec_v15.md`, `common_v15_S2.md`, `PROTOCOL.md`, `spec_W_lead.md`.
**이 실험은 v15-H6입니다.** 이 PC에 있는 옛 v14-H6(`analysis_v14/...`, Gemma, 기각)·v12-H6(8B 예산 A)과 다릅니다. 설계·코드 `analysis_v15/H6_qwen14b/`, 산출물 `out/v15/H6/`, 문서 `EXPERIMENTS.md` "실험 15-H6".
**실행 전에 쓴 문서입니다. 5장(P0 판정)과 7장(본 판정)의 숫자와 규칙은 결과를 본 뒤 바꾸지 않습니다.** 2·3장의 P0-0 값(가중치 확인, 메모리·속도 탐침)은 S2가 이 PC에서 잰 값이고 판정과 무관합니다.

외부 가중치: **`Qwen/Qwen3-14B-Base` 공식 원본만**(Qwen 공식 범용 사전학습 모델, revision `0b0bd3732e2c374d483664439ea334928b65f304`, `/home/linux/jw/models/Qwen3-14B-Base`). LoRA·norm·머리는 우리 데이터(Open Pool 고정판 + train)로 처음부터 학습합니다. 남이 학습해 공개한 가중치·어댑터·임베딩·모델 조각은 블렌드·초기값·진단 재실행·제출 어디에도 쓰지 않습니다(사용자 결정 12-03/04/05). 유료 자원 없음. 학습 데이터 생성에 외부 API를 쓰지 않습니다.

## 1. 가설과 바꾸는 요소 (하나: 백본 크기)

- 가설: 주 분기(LoRA, 블렌드 몫 0.6)의 백본을 Qwen3-8B-Base에서 **Qwen3-14B-Base**로 키우면(구조 L18A·데이터·학습 설정은 H3m 그대로) 단독 OOF와 블렌드 뒤 SK가 오릅니다.
- 근거(위임문): 백본을 키운 두 번이 모두 올랐습니다. v9 4B(LB +0.032), v15-H3m 8B 풀 전체(단독 OOF 0.6164 = 4B 0.6072 + 0.0092, 교체 SK +0.0052, 작은 묶음 경로 +0.012). 같은 계열의 다른 손잡이(Embedding-8B 백본 R10, 새 행 이어 학습 H4)는 닫혔습니다.
- 바뀌는 자리: 블렌드의 LoRA 자리(w 0.6)를 H6 OOF로 **교체**. n-gram v8, DeBERTa H4, 몫 0.2 / 0.6 / 0.2, 분기별 온도, 회사 게이트, Sinkhorn(ρ 0.35), test 후처리 G2는 v15 그대로(`tools/eval/ntl_eval.py --mode replace --slot lora`).
- 이 PC 교훈(W팀장): 단독 지표가 올라도 블렌드 뒤 이득은 작습니다(H3m 단독 +0.0092 → SK +0.0052). 고침·망침을 꼭 같이 봅니다. 그래서 판정은 블렌드·게이트·SK 뒤 Δ로만 하고, 같은 기계 H3m(시드 42)과의 짝 차이를 함께 적습니다.

## 2. P0-0: 베이스 가중치와 H3m(8B L18A)에서 바뀌는 것

### 2.1 베이스 가중치 (S2가 받아 확인, `logs/s2_download.log`, `logs/s2_feas.log`, `out/v15/H6/s2_feas.json`)
| 항목 | 값 |
|---|---|
| 출처 | Hugging Face `Qwen/Qwen3-14B-Base`(Qwen 공식 원본, gated 아님), **revision `0b0bd3732e2c374d483664439ea334928b65f304`** |
| 위치 | `/home/linux/jw/models/Qwen3-14B-Base/` (저장소 밖). 지우지 않음(8B·4B도) |
| 받기 | `s2_download.py`(`snapshot_download`, revision 고정, `HF_HUB_DISABLE_XET=1`) 530초, 받기 전 디스크 여유 778G |
| safetensors sha256 (= HF LFS 메타데이터, 8개 모두 일치, revision `model_info().sha`와 같음) | 00001 `fd1c6d2cf56f0a67d4d1491e8fee36cc6e5bfd6a114ab4e61667a63763662b3a` (3,841,788,544B) · 00002 `92dbde5d38ecb4fb25b405d1c4d46907481317be6646e8492a22463b48fd09a5` (3,963,750,816B) · 00003 `60945918edc6fb2eca950ca2d6d350020f31b805d02b7cac53cd1fac96c1a804` (3,963,750,880B) · 00004 `dc3757a85266e177e57719b334052137d881f4d5a586a4a239c5844c00f9fbb5` (3,963,750,880B) · 00005 `10d1be9a383fd3371f00916d26484a263c08649bfc59ba94a7afe78ae86285ce` (3,963,750,880B) · 00006 `c046e2c218ad550b8a535ce001b258913c5d956e243d01c2a67acc8c4bca8294` (3,963,750,880B) · 00007 `27a80e8c324120762187ae76b8cb4983e332b6843645d79137cefe964b19ed2a` (3,963,750,880B) · 00008 `73bcc7f129c1884540a8ea079cd5e8b3ec07f4cd66bf1b5a71d3d2c276af160f` (1,912,371,880B). 합 29,536,665,520B |
| 그 밖 파일 md5 | config.json `9a3272cf83c518f1cc588455979ec570`, model.safetensors.index.json `00e27550cbdb95dee362d8c12e3d333a`, generation_config.json `d3b11cefdd85a496a54132d731e81e40` |
| config | `Qwen3ForCausalLM`, qwen3, hidden 5,120, 층 40, 헤드 40(KV 8, head_dim 128), FFN 17,408, 어휘 151,936, rope_theta 1,000,000, bos·eos 151643, bf16, `tie_word_embeddings` false, sliding window 안 씀 |
| 토크나이저 | **8B와 같은 파일**: tokenizer.json md5 `3f99a313c3754208a7f3acfccadc53cd`, tokenizer_config.json `5a655ca7878bcd7dd398020de8f7df9b`, vocab.json `613b8e4a622c4a2c90e9e1245fc540d6`, merges.txt `72dacf1de43bc354dc3c521e44ed0b24`(8B와 모두 같음). 그래서 길이 표(H3 설계 2.3절: 예산 A 44,984행 잘림 3개, 풀 전체 230,950행 잘림 39개, train 0개)가 그대로입니다 |
| 라이선스 | Apache-2.0 (Qwen3 공식 카드). 8B·4B와 같은 계열·같은 방식 |
| 풀 | `data/open-pool/ntl_open_pool.parquet` md5 `10d1c13b5a9f9a8c3c2cf64a1d4508b8` (고정판) |

### 2.2 코드와 바뀌는 것
학습 코드는 H3m에서 돈 `analysis_v15/H3_qwen8b_l24/train_h3.py`(커밋 087401f 판과 같음)를 **복사**해 `analysis_v15/H6_qwen14b/train_h6.py`로 만들었습니다. `run_h3_gpu.sh` → `run_h6_gpu.sh`, `smoke_cpu.py` → `smoke_cpu_h6.py`, `p0_decision.py` → `p0_decision_h6.py`, `s2_feas.py` → `s2_feas.py`(H6 폴더). **H3 원본은 고치지 않습니다.** 바뀐 줄에는 `H6:` 표시가 있습니다. CFG 키 이름(`h3_*`)은 그대로 둡니다.

| 항목 | H3m (8B L18A, 그대로 물려받음) | **H6 (14B L18A)** |
|---|---|---|
| 백본 | Qwen3-8B-Base 36층 중 앞 18층 (깊이 50%) | **Qwen3-14B-Base 40층 중 앞 18층** (깊이 45%, 위임문 "앞 18층" 그대로) |
| hidden / 헤드 / FFN | 4,096 / 32(KV 8) / 12,288 | **5,120 / 40(KV 8) / 17,408** |
| 풀링 깊이 | [2, 4, 6, 9, 12, 15, 18] | 같음 |
| 머리 | Linear(4,096 × 7 → 18), 깊이마다 LayerNorm, dropout 0.1 | **Linear(5,120 × 7 → 18)**, 같은 방식 |
| LoRA | r 16, α 32, dropout 0.05, q·k·v·o 72개, A·B fp32 | 같음 (q 5,120→5,120, k·v 5,120→1,024, o 5,120→5,120) |
| 학습 파라미터 (T2) | 8,241,170 (층당 425,984) | **10,154,002** = 층당 524,288 × 18 + LayerNorm 10,240 × 7 + 머리 5,120 × 7 × 18 + 18 |
| Linear4bit / 남는 키 (T2) | 126 / 199 (= 18 × 11 + 1) | 126 / **243** (= 22 × 11 + 1, 층 18~39와 lm_head) |
| 양자화·정밀도 | nf4(double quant, compute bf16), 임베딩 bf16, bf16 autocast, GradScaler 없음, checkpointing, GPU 상한 10.5GiB | 같음. **몸통 읽기는 `from_pretrained(..., quantization_config=nf4, device_map={"": 0})`(transformers 5.24.1 기본 low_cpu_mem_usage): safetensors를 shard별로 읽어 바로 GPU에서 양자화**하고, 남기지 않는 층 18~39는 읽지 않습니다(남는 키). 29.5GB bf16 전체를 RAM에 올리지 않습니다 |
| 입력 | echo: 접두 151643 + 지문 + "\n\n" + 지문, 사본당 383토큰, 두 번째 사본만 풀링, 패딩 151643 오른쪽 | 같음 (토크나이저가 같음) |
| 손실·최적화 | CE label smoothing 0.05, AdamW wd 0.01, 머리·norm lr × 5, warmup 5% + cosine, clip 1.0, 실효 배치 8, Stage 1 lr 2e-4 1 epoch, Stage 2 lr 5e-5 2 epoch | 같음 |
| 탐침 | P1 2×4 / P2 4×2 / P3 8×1 / P4 1×8, 최대 ≤ 10.0GiB 중 s/스텝 최소, 5% 안 동률이면 P2 → P3 → P1 → P4 | 같음 |
| fold | `analysis_v4/oof_v4.npz` `fold` | 같음 |
| P0 | (H3 P0는 L24M, 시드 42·1042) | **L18A, Stage 2 시드 42 하나**(위임문) |
| P0 시간 멈춤 | 탐침 예상 Stage 1 > 6.0시간이면 시작 안 함, Stage 1 예산 6.5시간 | **탐침 예상 Stage 1 > 9.0시간이면 시작 안 함, Stage 1 예산 10.5시간**(P0 승인 12시간 안: 9.0 × 실측 비 약 1.17 + Stage 2·예측 약 1시간) |
| 본 학습 멈춤 | 예상 합계 × r > 40시간이면 시작 안 함 | **45시간**(위임문 승인 범위) |
| T3 표본 대조 | `out/v14/H6/run/ntl_lora_v14h6_stage1_rows.npz` | **`out/v12/H6/stage1/ntl_lora_v12h6_8b_stage1_rows.npz`(v12-H6 K1 표본)** — 2.3절 |
| 산출 | `out/v15/H3/`, tag `v15h3`, `h3_*` | **`out/v15/H6/`, tag `v15h6`, `h6_*`**, 끝 표시 `== H6 P0 GPU DONE ==` / `== H6 MAIN GPU DONE ==`, 실패 `== H6 FAIL ==` |

- 패키지: 새로 설치하지 않습니다(torch 2.15.0+cu132, transformers 5.24.1, bitsandbytes 0.50.2, accelerate 1.16.0, huggingface_hub 2.5.0, safetensors 0.8.0). peft는 쓰지 않습니다(LoRA는 v9 자체 구현을 Linear4bit에 감쌈).
- 앞 18층만 쓰는 위험(추정): 14B는 40층이라 앞 18층이 전체 깊이의 45%입니다(8B는 50%). 같은 층 수라도 덜 깊은 표현일 수 있습니다. 위임문이 구조를 "H3m과 같음"으로 고정했으므로 그대로 갑니다.

### 2.3 입력 표본 (S2 확인)
- 예산 A 표본 = 고정 풀에서 라벨당 2,500을 match_weight 비례 비복원 추출(seed 42), train 지문 정규화 같음 제외, train 프롬프트 id 행 제외 → **44,984행**(코드가 매번 다시 뽑고 T3에서 대조).
- 대조 파일 세 개가 **바이트까지 같음**(S2, 12-05): `out/v12/H6/stage1/ntl_lora_v12h6_8b_stage1_rows.npz`(v12-H6 K1) = `out/v14/H6/run/ntl_lora_v14h6_stage1_rows.npz` = `out/v15/H3/run_p0/ntl_lora_v15h3_stage1_rows.npz`, 파일 md5 **`0b531d6ca8ed88d4f2e2fa7e00b1e03b`**, 행 md5·라벨 44,984개 같음. T3는 v12-H6 K1 파일과 지문 md5·라벨·순서가 같아야 통과합니다.
- 풀 전체(본 학습) 230,950행(H3m T3와 같음, 행 md5 `58d29eeda2a767fca6fe003c90a3df50`).

### 2.4 P0-0 실측 (S2, `logs/s2_feas.log`, `out/v15/H6/s2_feas.json` md5 `b7eb0c2c36af5b54e8f3b757ce3e33e5`)
- 몸통 읽기(nf4, 앞 18층): `Qwen3Model`, 원래 층 40 → 남긴 층 18, 누락 키 0, 남는 키 **243**(층 18~39의 11종 × 22 + lm_head), 읽기 **3.7초**, layer_types full_attention.
- LoRA 72, Linear4bit 126, 학습 파라미터 **10,154,002**(2.2절 식과 같음), GPU 가중치 할당 **4.34GiB**(8B L18A 2.86GiB), 읽는 동안 GPU 최대 4.45GiB, 임베딩 bf16.
- 길이: 8B와 같은 토크나이저라 H3 설계 2.3절과 한 자리도 같음(train 잘림 0, 예산 A 3개, 풀 전체 39개). 풀 전체 230,950행, 예산 A 표본 44,984행(v14-H6 표본과 지문 md5 같음 True).
- **RAM**(0.2초 간격 표본): 몸통 읽는 동안 프로세스 RSS 최대 **12.96GiB**(ru_maxrss 13.0GiB)이지만 **시스템 MemAvailable 최소 18.9GiB**(읽기 전 18.9GiB → 그대로). RSS의 대부분은 safetensors를 mmap으로 읽은 파일 페이지(되찾을 수 있는 캐시)이고, 익명 메모리로 RAM을 채우지 않았습니다(추정: RSS 최대와 MemAvailable 차이로 봄). 학습 단계 RSS 3.1GiB. 23GiB RAM에 문제없습니다.

## 3. 자원 (P0-0 탐침, 이 PC RTX 3060 12GB, RAM 23GiB, `logs/s2_feas.log`)
GPU 빈 메모리 10.98GiB, 상한 10.5GiB. 탐침: 실효 배치 8, 모두 gradient checkpointing 켬. "가장 긴 배치 최대" = 꽉 찬 echo 768토큰 마이크로 배치 순전파·역전파 3번의 최대 할당. s/스텝 = 예산 B 풀 길이 분포로 200행 묶음 안 길이순 배치 갱신 12번 중 뒤 10번 평균(H3 s2_feas.py와 같은 방식).

| 후보 | 마이크로 × 누적 | 가장 긴 배치 최대 GiB | **s/스텝 (14B)** | 참고: 8B L18A S2 탐침 s/스텝 |
|---|---|---|---|---|
| P1 | 2 × 4 | 5.38 | 4.496 | 3.174 |
| **P2** | **4 × 2** | 6.27 | **4.355 (가장 빠름)** | 3.545 |
| P3 | 8 × 1 | 7.99 | 4.838 | 3.607 |
| P4 | 1 × 8 | 5.05 | 6.090 | 3.729 |

- **메모리: 모든 후보가 10.0GiB 아래(최대 7.99GiB)** → 12GB에 들어갑니다. 마이크로 배치를 줄일 필요가 없습니다(위임문 "11GB 넘으면 줄임"에 걸리지 않음).
- 추론(배치 16, train 길이): 무작위 480행 **5.70행/초**, 가장 긴 480행 3.28행/초(8B L18A 9.30 / 5.25).
- 속도: 14B는 8B보다 탐침 최빠른 값 기준 4.355 / 3.174 = **1.37배** 느립니다(추정 FLOPs 비 약 1.6배보다 작음).
- 참고(8B H3m): S2 탐침 최빠른 3.174(P1) → 본 실행 탐침 P3 2.348(실데이터 배치, 0.74배) → 본 실행 실측 2.7379(본 실행 탐침의 1.166배). 본 실행 탐침이 S2 탐침과 다른 후보·값을 고를 수 있으므로 시간은 **본 실행 탐침 값 × r**로 다시 셉니다(6.1-4(a)).

### 3.1 P0 시간 (S2 탐침 P2 4.355초/스텝 그대로, 추정)
| 단계 | 스텝·행 | 탐침 그대로 | 학습 부분 × 1.166 |
|---|---|---|---|
| 준비·탐침 | | 약 0.2시간 | 0.2 |
| Stage 1 (44,984행, 4 × 2) | 5,623 | **6.80시간** | 7.93 |
| 곡선 8점 + Stage-1만 로짓 (4,860행 ÷ 5.70행/초) | | 0.24 | 0.24 |
| Stage 2 fold 0 시드 42 (2,159행 × 2 epoch) + 예측 1,080행 | 540 | 0.70 | 0.81 |
| **P0 합계** | | **약 7.9시간** | **약 9.2시간** |

- P0 승인 12시간 안입니다. 멈춤 4.1-4(a)(탐침 예상 Stage 1 > 9.0시간)는 탐침이 약 5.76초/스텝보다 느릴 때만 걸립니다. H3m처럼 본 실행 탐침이 S2 탐침의 0.74배면 P0는 약 6.7시간입니다(추정).

## 4. P0 (예산 A, fold 0, 같은 예산 비교)

### 4.1 순서 (`run_h6_gpu.sh p0` → `train_h6.py --stage p0`, `nohup`)
1. 준비: 백본 읽기(T2), 토크나이즈(T5), 탐침(2.2절 후보·고르는 규칙) → `out/v15/H6/run_p0/probe.json`.
2. **Stage 1**: 예산 A 44,984행(2.3절, T3 대조), 1 epoch, lr 2e-4, 라벨 균형 가중치(표본이라 거의 1), 배치 순서 seed `42 + epoch`. 30분마다 체크포인트(이어 하기). **Stage 1 스텝의 12.5%마다 fold 0 540행 검증 손실·BA (8점 = 중간 점검 4번 이상)**. 끝나면 Stage 1 가중치와 **Stage-1만 fold 0 로짓(S1)** 저장.
3. **Stage 2 fold 0**: Stage 1 가중치에서 train(fold ≠ 0) 2,159행, 2 epoch, lr 5e-5, **시드 42**. epoch 1 끝 fold 0 BA를 로그(기록만). fold 0 로짓과 가중치 저장.
4. 멈춤: (a) 탐침이 고른 s/스텝으로 셈한 P0 Stage 1 예상이 **9.0시간**을 넘으면 Stage 1을 시작하지 않음 → S2가 `H6_need_*`(첫 줄 기본값 "기각 제안(P0가 12시간 승인에 안 들어감)"). (b) Stage 1 시간 예산 **10.5시간**(닿으면 체크포인트만 남기고 멈춤, 판정 안 함). (c) 비정상 손실로 건너뛴 마이크로 배치 > 1%. (d) 메모리: 모든 탐침 후보가 OOM이거나 최대 > 10.0GiB면 멈춤 → `H6_need_*`(첫 줄 기본값 "기각 제안(12GB에 안 들어감)").

산출물 `out/v15/H6/` (git 제외):
| 파일 | 내용 |
|---|---|
| `h6_p0_fold0_logits.npz` | `ids`, `y`, `rows`(fold 0 행 번호), `labels`(oof_v4 순서), `L_42`, `S1` [540 × 18] fp32 |
| `h6_p0_L42.npz` | `ntl_eval.py`용: 키 `oof` [540 × 18], `ids`, `y` |
| `h6_gpu_p0.json`, `h6_gpu_p0.log` | T1~T8, 탐침, 시간·메모리, Stage 1 곡선. 끝 표시 `== H6 P0 GPU DONE ==`, 실패 `== H6 FAIL ==` |
| `run_p0/` | `probe.json`, Stage 1 가중치, `*_ckpt*.pt`(이어 하기용, 판정 뒤 삭제), fold 0 가중치, `stage1_val.jsonl`, `stage1_rows.npz` |

### 4.2 학습 점검 (어긋나면 S3가 멈추고 S2에 알림)
| # | 점검 | 기대 |
|:-:|---|---|
| T1 | fold = `oof_v4.npz` `fold`, ids·y = `oof_v10.npz`, fold 0 540행, Stage 2 학습 행에 fold 0 행·지문 0개 | True |
| T2 | model_type qwen3, hidden **5,120**, 원래 층 **40**, 남긴 층 18, Linear4bit 126, LoRA 72, 학습 파라미터 **10,154,002**, 누락 키 0, 남는 키 **243**(층 18~39와 lm_head뿐) | 같음 |
| T3 | 예산 A 44,984행, 라벨별 2,496 ~ 2,500, 지문 md5·라벨·순서가 v12-H6 K1 표본과 같음 (본 학습: 230,950행, 18라벨) | True |
| T4 | Stage 1 스텝 = ⌈⌈행/마이크로⌉/누적⌉, 건너뜀 < 1%, 예산 미완료 없음. Stage 2 fold 0 2,159행 540스텝 warmup 27 | 같음 |
| T5 | train 잘린 지문 0(사본당 383), 모든 입력 첫 토큰 151643, 풀링 마스크는 두 번째 사본만(접두·패딩 없음) | True |
| T6 | bf16 autocast, GradScaler 없음, checkpointing 켬, 첫 갱신 LoRA B grad norm > 0 | True |
| T7 | GPU 상한 10.5GiB 설정, 고른 후보 최대 메모리 ≤ 10.0GiB | True |
| T8 | 로짓 NaN/inf 0 | 0 |

## 5. P0 판정 (실행 전 고정, 결과 뒤 바꾸지 않음)

같은 예산 비교값은 `analysis_v15/budget_ladder.md` 예산 A(대조군을 다시 학습하지 않음): **Qwen3-8B-Base 앞 18층 attention LoRA fold 0 단독 0.5630**(v12-H6), 4B 0.5426.
"BA" = Stage 2 시드 42 fold 0(540행) 단독 balanced accuracy(1순위 기준). 계산은 `p0_decision_h6.py`(로그 `logs/h6_p0_decision.log`).

| 결과 | 조건 | 다음 |
|---|---|---|
| **통과** | BA ≥ **0.5630** (8B보다 낮지 않음) | **S1 답 없이 본 학습(6장)으로 감** |
| **기각 제안** | BA < 0.5630 이고, Stage 1 곡선 오름폭 ≤ (0.5630 − BA) | 멈추고 W팀장에게 worker_done(기각 제안) |
| **미결(예산 부족)** | BA < 0.5630 이고, 오름폭 > (0.5630 − BA) | 멈추고 worker_done(미결 제안, 체크포인트 남김). 긴 학습으로 올릴지는 S1이 정함(`common_v15_S2.md` 미결 규칙) |

- **오름폭 정의**: Stage 1 검증 곡선(Stage-1만 fold 0 540행 BA, 12.5%마다 8점)의 **100% 점 BA − 75% 점 BA**(H3 설계 5장과 같은 정의).
- fold 0 540행 단독 BA 차이의 SD는 대략 √(f/540) ≈ 0.02입니다(`budget_ladder.md` 머리말, 추정). |BA − 0.5630| < 0.02이면 보고에 "문턱 ±0.02 안, 잡음 안"이라고 함께 적되, 결과는 위 규칙대로 합니다.
- **참고(판정에 안 씀)**: Stage-1만 fold 0 BA를 같은 예산 8B 0.5259와 나란히. `ntl_eval.py --allow-mismatch --mode replace --slot lora`에 fold 0 행만 넣은 SK Δ(예산이 달라 불리한 비교)와 같은 예산 8B fold 0 교체 Δ(이 PC −0.0241, 고침 29 / 망침 42)를 나란히, 고침·망침, f.
- `budget_ladder.md` 예산 A 표에 넣을 한 줄(이 문서는 표를 고치지 않음, S1 몫): `| Qwen3-14B-Base 앞 18층 nf4 LoRA attention, echo (L18A) | Stage-1만 fold 0 | 단독 fold 0 (시드 42) | 안 잼 | v15-H6 P0 (PC) |`
- P0 결과 요약은 S2가 `out/orchestration/wsl/outbox/H6_p0_<YYYYMMDD-HHMM>.md`로 남기고 W팀장에게 status로 파일 이름을 알립니다(판정 파일 아님).

## 6. 본 학습 (풀 전체, 5 fold) — P0 통과일 때만, S1 답 없이

### 6.1 순서 (`run_h6_gpu.sh main` → `train_h6.py --stage main`, `nohup`, 이어 하기)
1. **Stage 1**: Open Pool 고정판 전체 230,950행(18라벨, train 지문 정규화 같음 제외, train 프롬프트 id 행 제외), 라벨 균형 가중치, 1 epoch, lr 2e-4, warmup 5% + cosine. **P0 Stage 1 가중치에서 이어 가지 않고 백본에서 새로 시작**(H3m과 같음). **30분마다 체크포인트**, 같은 명령으로 이어 함. **Stage 1 스텝의 12.5%마다 fold 0 540행 검증 손실·BA (8점)**. 끝나면 Stage 1 가중치 저장. 체크포인트는 판정 입력까지 남김(H3m 10.2 코드).
2. **Stage 2**: fold 0~4, 시드 42, train(fold ≠ k) 2 epoch, lr 5e-5. fold마다 가중치 `run_main/ntl_lora_v15h6_fold{k}_s42.pt`, fold 행 로짓과 test 로짓 저장. epoch마다 fold BA 로그.
3. 합친 OOF: **`out/v15/H6/oof.npz`** — 키 `oof` (2699, 18) fp32, `test` (3, 18)(fold 5개 평균), `y`, `fold`, `ids`, `test_ids`, `labels`.
4. 멈춤:
   - (a) **45시간 점검**: 본 실행 탐침이 고른 후보의 예상 합계(Stage 1 + Stage 2 5 fold + 예측) × **r**이 **45시간**을 넘으면, 코드가 Stage 1을 시작하지 않습니다. 그때 S3가 `NTL_CFG='{"stage1_frac": 0.6, "h3_speed_ratio": r}'`로 **바로 다시 시작**하고, S2가 `out/orchestration/wsl/outbox/H6_need_<시각>.md`(첫 줄 기본값 "Stage 1을 풀 전체 앞 60%에서 멈추고 그 체크포인트로 Stage 2", 숫자 포함)를 쓰고 기본값으로 계속합니다. 구현: 배치 순서(seed 42)의 앞 60% 갱신에서 Stage 1을 끝내되 cosine 일정은 줄인 스텝 수로 다시 잡음(H3 설계 6.1-4(a), 코드 그대로).
   - **r(실측 비) 정의**: r = max(r_P0, 1.166). r_P0 = P0 Stage 1 실측 초/스텝(`h6_gpu_p0.json` run.stage1.s_per_step, 검증 시간 뺌) ÷ P0 탐침이 고른 후보의 s/스텝. 1.166 = H3m 본 실행 실측 2.7379 ÷ 탐침 2.348(풀 전체에서 P0보다 실측 비가 컸음). 두 값 중 큰 것을 써서 45시간을 넘길 위험을 줄입니다.
   - (b) Stage 1 시간 예산 = 45 − (탐침 기준 Stage 2·예측 추정 + 0.5)시간(코드). 닿으면 체크포인트만 남기고 멈춰 S2에 알림.
   - (c) 건너뜀 > 1%.
5. 끊기면 같은 명령(같은 NTL_CFG)으로 이어 합니다. 끊긴 시간은 GPU 사용 분에 넣지 않고 로그에 적습니다.

### 6.2 시간 (3장 탐침 기준 추정, S3가 본 실행 탐침과 P0 실측 r로 다시 셈)
| 기준 s/스텝 | Stage 1 (28,869스텝) | Stage 2 5 fold (각 540스텝) | 예측 9,735행 (5.70행/초) | 합계 | × r 1.166 |
|---|---|---|---|---|---|
| S2 탐침 P2 4.355 그대로 | 34.93시간 | 3.27 | 0.47 | 38.67 | **45.08 (45시간을 조금 넘음)** |
| H3m처럼 본 실행 탐침 = S2 탐침 × 0.74 (3.222, 추정) | 25.84 | 2.42 | 0.47 | 28.73 | 33.5 |

- S2 탐침 값 그대로면 × r 1.166 합계가 45시간을 조금 넘어 6.1-4(a) 기본값(Stage 1 앞 60%)이 걸립니다. H3m에서는 본 실행 탐침이 S2 탐침보다 빨랐으므로(0.74배) 풀 전체로 들어갈 가능성이 큽니다(추정). **어느 쪽이든 코드의 45시간 점검(본 실행 탐침 × r)이 정하고, 걸리면 기본값으로 갑니다.** 결과를 보고 바꾸지 않습니다.
- 앞 60%면: Stage 1 17,322스텝 × 4.355 = 20.96시간 + 3.74 → 24.7 × 1.166 = 28.8시간(추정).
- Stage 1 체크포인트(LoRA + 옵티마이저 상태, 약 0.12GB, 추정) 30분마다, 이어 하기.
- **GPU 합계(추정)**: P0 약 7~9시간 + 본 학습 약 33~45시간 + 평가(CPU) → 판정 입력까지 약 2일.

### 6.3 중간 점검과 진행 보고
- Stage 1 검증 8점(`run_main/ntl_lora_v15h6_stage1_val.jsonl`). **다섯째 점(62.5%)이 찍히면** S3가 S2를 깨우고, S2가 `out/orchestration/wsl/outbox/H6_p0_<시각>.md`(진행 보고, 판정 아님: 곡선 5점, 경과 시간, 남은 예상)를 한 번 쓰고 W팀장에게 status로 알립니다.
- 참고값(판정에 안 씀): H3m(8B L18A 예산 B) Stage 1 곡선 0.2833 / 0.4537 / 0.4444 / 0.4741 / 0.4815 / 0.5333 / 0.5426 / 0.5630.

## 7. 본 판정 (v15 규칙 `spec_v15.md` "판정", 실행 전 고정)

평가는 모두 이 PC에서 `PY=/home/linux/jw/venv-ntl/bin/python`, `$PY -I -W ignore tools/eval/ntl_eval.py --allow-mismatch ...`(이 PC 기준 재현: 블렌드 0.6342 / 게이트 뒤 **0.6431**(서버 0.6420) / SK 0.6446, R4 M2 값). 로그 `analysis_v15/H6_qwen14b/logs/`, `--save` 파일 `out/v15/H6/eval/`.

| # | 후보 | 명령 꼬리 | 로그 | 쓰임 |
|:-:|---|---|---|---|
| **E1** | H6 | `--cand H6=out/v15/H6/oof.npz:oof --mode replace --slot lora --save out/v15/H6/eval/p_h6_replace.npz` | `h6_eval_replace.log` | **판정** |
| E2 | H3m 시드 42 (대조, 같은 기계·같은 Stage 2 시드) | `--cand H3m=out/v15/H3/oof.npz:oof --mode replace --slot lora --save out/v15/H6/eval/p_h3m_replace.npz` | `h3m_eval_replace_save.log` | 짝 비교 입력 (H3m 값 +0.0052가 다시 나와야 함) |
| E3 | H6 − H3m 짝 | `$PY -I -W ignore analysis_v15/R6_8b_seed3/pair2.py H6=out/v15/H6/eval/p_h6_replace.npz:H3m=out/v15/H6/eval/p_h3m_replace.npz` | `h6_pair.log` | 보고 (R6 `pair2.py` 방식, 읽기만) |
| E4 | H6 더하기 | `--cand H6=out/v15/H6/oof.npz:oof --mode add --take lora --w 0.1,0.2,0.3` | `h6_eval_add.log` | 보고만 (nested 줄) |

### 7.1 주 판정 (E1, SK Δ = 교체 구성 SK − v15 기준 SK, 프롬프트 150개 paired bootstrap)
| 판정 | 조건 |
|---|---|
| **채택 후보** | SK Δ ≥ **+0.007** 이고 95% 구간 아래 끝 > 0 → 커널·제출 여부는 S1이 정함 |
| **묶음 후보** | 0 < SK Δ < +0.007 ("잡음 안") |
| **기각** | SK Δ ≤ 0 |

- **1 SD 표기**: s = E1 도구 출력의 "OOF 차이의 SD". |SK Δ − 0.007| < s 또는 |SK Δ| < s이면 "문턱에서 1 SD 안"이라고 적습니다(서버 재평가는 S1이 정함).
- 로그의 "판정 입력" 줄(`ntl_eval.py` 출력)을 그대로 result.md와 보고에 옮깁니다.
- Stage 1을 앞 60%로 줄였으면(6.1-4(a)) 그 사실을 판정 줄 옆에 적습니다. 판정 규칙은 같습니다.

### 7.2 함께 보고 (판정에 안 씀)
1. E1의 고침·망침, f, P(Δ > 0), Δ > 0 fold 수, 게이트 뒤·블렌드 Δ, OOF 차이의 SD, 작은 묶음 경로 Δ(m3·m2·m1 평균, LB 제출의 필요 조건으로만).
2. E3 짝 차이 H6 − H3m(시드 42): SK Δ, 95% 구간, P, fold 수, 고침·망침, 다른 지문 수. **P(Δ > 0) ≥ 0.90이면 "14B가 8B보다 더함"**, 아니면 "14B가 더한다고 가리지 못함". 주 판정은 바꾸지 않습니다.
3. 단독 OOF BA와 fold별 BA를 **H3m 0.6164**(fold별 0.6093 / 0.6148 / 0.6407 / 0.6117 / 0.6056)와 나란히. Stage-1만 fold 0을 H3m 0.5630과 나란히. 단독 1순위가 H3m과 다른 비율.
4. E4 nested 줄(Δ, 구간, 고침·망침, f)과 w별 Δ.
5. Stage 1 곡선 8점과 마지막 1/4 오름폭.
6. `budget_ladder.md` 예산 B 표에 넣을 한 줄(S1 몫): `| Qwen3-14B-Base 앞 18층 nf4 LoRA attention, echo (L18A) | Stage-1만 fold 0 | 단독 fold 0 | 단독 OOF | v15-H6 (PC) |`.

## 8. 산출물·삭제·보고

- 산출물 `out/v15/H6/` (git 제외, S1이 `wsl_sync.sh pull out/v15/H6/`): `s2_feas.json`, P0 `h6_p0_*.npz`·`h6_gpu_p0.*`, 본 학습 `oof.npz`·`h6_gpu_main.*`, `run_p0/`·`run_main/`(Stage 1 가중치, fold 가중치·조각, 곡선, `stage1_rows.npz`, `probe.json`), `eval/p_*.npz`. 14B 몸통은 보내지 않습니다(커널은 공식 원본을 씀, 추정).
- **삭제(판정 입력 뒤, 승인 없이)**: 이 가설이 만든 이어 하기 체크포인트 `out/v15/H6/run_p0/*_ckpt*.pt`, `out/v15/H6/run_main/*_ckpt*.pt`와 smoke 산출물 `out/v15/H6/smoke/`만. 읽는 작업이 없는지 먼저 봅니다(`fuser`, `ps`). 경로·크기를 result.md "삭제함" 줄에 적습니다. **미결이면 체크포인트를 남깁니다.** P0 체크포인트는 본 학습 판정 입력까지 남깁니다.
- **남김**: 최종 가중치(Stage 1, fold), OOF·로짓·로그·곡선·`eval/`, result.md. **`out/v15/H3/`, `out/v15/H4/`, 백본 세 개(`Qwen3-14B-Base`, `Qwen3-8B-Base`, `Qwen3-4B-Base`), 다른 가설 파일은 건드리지 않습니다.**
- 코드·문서 `analysis_v15/H6_qwen14b/`, 결과 `result.md`, 실험 기록 `EXPERIMENTS.md` "실험 15-H6".
- 보고(W팀장에게 worker_done): 판정 제안 → 핵심 숫자 표(Δ, 95% 구간, 고침·망침, f, 작은 묶음 경로 Δ) → design·결과 커밋 해시 → "판정 입력" 줄 원문 → 삭제함 줄 → 서버로 가져갈 경로와 md5 → GPU 사용 분 → `budget_ladder.md` 한 줄 → 외부 가중치 줄("Qwen/Qwen3-14B-Base 공식 원본만").
- GPU 승인: P0 **12시간 안**, 본 학습 **45시간 안**(끊긴 시간 제외). 넘으면 `H6_need_*`(기본값 위 4.1-4·6.1-4)로 계속하거나 멈춥니다.
