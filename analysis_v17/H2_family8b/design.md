# 실험 17-H2 설계: 다른 사전학습 계열 8B급 base 판독기 — OLMo-2-1124-7B 앞 24층, 풀 전체 Stage 1 + 5 fold (이 PC RTX 3060)

작성: S2 "실험 설계 v17-H2 (WSL)" (task task_307ecc22b461, dispatch ctx_e78f00d7efd6, 상위 W팀장 = 이 PC Orca 코디네이터, 그 위 서버 S1), 2026-12-07.
위임: `out/orchestration/wsl/inbox/H2v17_family8b.md`(S1, 12-07) + W팀장 추가 안내. v16-H2(Kaggle 14B 추론 실측)와 다른 실험입니다.
**실행 전에 쓴 문서입니다. 2장(고르기), 5장(시간 규칙), 6장(멈춤), 9장(판정)의 숫자는 결과를 본 뒤 바꾸지 않습니다.**

## 1. 가설과 바꾸는 요소

- 가설: 지금 판독기 앙상블(4B + H3m + H9, 모두 Qwen 계열; v17 기준 LB 0.621)에 **사전학습 데이터 계열이 다른** 8B급 판독기를 더하면 오류가 덜 겹쳐 앙상블 몫이 생깁니다(S8 반성 6회 3.3). 같은 목적의 v16-H5(Llama)·v16-H6(Mistral)과 나란한 셋째 계열입니다.
- 기대(위임, 근거 약함): 앙상블 안 +0.001 ~ +0.006 LB.
- **바꾸는 요소 하나: 백본 계열만** Llama-3.1-8B → OLMo-2-1124-7B base. 구조·설정·데이터는 v16-H5와 같습니다(3장 표). 멈춤 규칙만 v17 규칙(R17 곡선 기록만, 학습 EMA 묶은 발산, R1′ 출구)으로 바뀝니다(6장).
- **외부 가중치: `allenai/OLMo-2-1124-7B` base 공식 원본(revision `7df9a82518afdecae4e8c026b27adccc8c1f0032`)만.** LoRA·norm·머리는 우리 데이터로 처음부터 학습합니다. Instruct·SFT·DPO판·남의 어댑터·GGUF·남이 학습한 가중치·임베딩·모델 조각 없음(사용자 결정 12-03/04/05). H5·H3m 가중치도 초기값으로 쓰지 않습니다. 유료 자원 없음.

## 2. 백본 고르기 (위임 (a)(b)(c), 결과 전 고정)

규칙(고르기 전에 정함): (a) 동의 없이 받히지 않으면 버림(우회하지 않음). (a)를 통과한 후보 중 (c) 예상 합계가 40시간을 넘지 않는 것, 그중 (b) Kaggle Models 공식본이 있는 것, 그다음 (c)가 짧은 것.

| 기준 | 후보 A `ibm-granite/granite-3.1-8b-base` | 후보 B `allenai/OLMo-2-1124-7B` |
|---|---|---|
| 개발사·라이선스 | IBM, Apache-2.0 (HF 카드) | AllenAI, Apache-2.0 (HF 카드) |
| **(a) HF `gated`** (12-07 10:2x, `HfApi().model_info`, 이 PC HF 로그인) | **False** (rev `39975ba909950a1bad8fa1cb6981d4d048b75553`) | **False** (rev `7df9a82518afdecae4e8c026b27adccc8c1f0032`) |
| **(b) Kaggle Models 공식본** (공개 목록 API `models/list?search=`, 키 없이) | **없음.** IBM Research 공식 항목은 `ibm-research/granite-4.0`(4.0판만). granite-3.1 항목은 개인이 올린 instruct판뿐(쓸 수 없음) → 우리 비공개 데이터셋 safetensors 4개 **16.34GB** | **있음**: `allenai/olmo-2` (작성자 Allen Institute for Artificial Intelligence, Apache 2.0), 인스턴스 `transformers/1124-7b`(base). HF rev와 파일이 같은지는 **서버 S1 확인 필요**(sha256 대조). 없을 때 대안: 비공개 데이터셋 safetensors 6개 **29.20GB**(fp32 원본) |
| config | `granite`, 층 40, hidden 4,096, FFN 12,800, 헤드 32 / KV 8, 어휘 49,152, bf16, embedding·residual multiplier, attention_dropout 0.1 | `olmo2`, 층 32, hidden 4,096, FFN 11,008, 헤드 32 / **KV 32(MHA)**, q·k norm, 어휘 100,352, **fp32**, max_position 4,096 |
| 토큰 길이 (풀 무작위 20,000행 seed 0, `add_special_tokens=False`) | 지문 평균 178.4, 중앙 160, 99% 399, **383 넘음 1.680%**, echo 입력 평균 357.9 (Llama의 **1.228배**) | 지문 평균 144.8, 중앙 130, 99% 319, 383 넘음 0.005%, echo 입력 평균 291.6 (Llama의 **1.000배**) |
| 층당 선형 파라미터 (attention + FFN) | 41.9M + 157.3M = 199.2M (Llama 218.1M의 0.9135) | 67.1M + 135.3M = 202.4M (Llama의 0.9279) |
| **(c) 3060 nf4 앞 24층 풀 1 epoch 예상 합계** (v16-H5 탐침 P3 3.274초/스텝·예상 합계 33.90h × 층당 파라미터 비 × 토큰 비, 추정) | 24층: 3.672초/스텝(추정) → **38.0h** (40h에 붙음). 층 비율을 맞춘 30층: 4.590초/스텝 → 47.5h → 40시간 규칙 (b)로 Stage 1 75% | 24층(32층의 75%, H5와 같은 비율): **3.039초/스텝(추정) → 31.5h** |
| 받기 크기 | 16.34GB | 29.20GB (fp32) |

- 계산: Llama 층당 = 4,096×4,096×2 + 4,096×1,024×2 + 3×4,096×14,336 = 218,103,808. Granite = 41,943,040 + 3×4,096×12,800 = 199,229,440. OLMo-2 = 4×4,096² + 3×4,096×11,008 = 202,375,168. 시간은 선형층 계산량이 토큰 수와 층 파라미터에 비례한다고 본 근사입니다(SDPA는 헤드 32로 같음). 임베딩 조회·어휘 크기는 머리가 없어 무시합니다.
- 참고(실측, 판정과 무관): v16-H5 Stage 1 실측 805.4분 / 12,694스텝(곡선 3점 4.0분 뺌) = 3.807초/스텝, 탐침 P3 3.274의 1.163배.
- **고름: 후보 B `allenai/OLMo-2-1124-7B`.** (a) 둘 다 통과. (c) A는 24층이면 38.0h로 40h에 붙고 토큰이 23% 길어 train 잘림(T5)도 생길 수 있음(풀 1.68%); 층 비율을 맞추면 40h를 넘음. B는 31.5h. (b) B만 Kaggle 공식본이 있음. B의 단점은 받기 크기(fp32 29.2GB)뿐이고, 이 PC 디스크(734GB 여유)에는 문제가 없습니다.
- **층 수**: OLMo-2는 32층이라 "앞 24층"이 H5와 같은 수·같은 비율(75%)입니다. 따로 정할 것이 없습니다.

### 2.1 받기 (S2, `s2_download.py`, `logs/s2_download.log`, `logs/s2_sha256.log`)

| 항목 | 값 |
|---|---|
| 출처 | Hugging Face `allenai/OLMo-2-1124-7B` (AllenAI 공식, base, gated 아님) |
| revision | `7df9a82518afdecae4e8c026b27adccc8c1f0032` (`snapshot_download(revision=…)`로 고정) |
| 위치 | `/home/linux/jw/models/OLMo-2-1124-7B/` (저장소 밖). 받은 것: safetensors 6개, config.json, model.safetensors.index.json, tokenizer.json·tokenizer_config.json·special_tokens_map.json·vocab.json·merges.txt, README.md. generation_config.json 안 받음 |
| 라이선스 | 저장소에 LICENSE 파일이 없습니다. HF 카드 메타데이터 `license: apache-2.0`, README.md에 Apache 2.0 표기(받은 폴더에 있음) |
| 받기 전 디스크 | `/` 1007G 중 734G 여유 (12-07 10:27) |
| 받기 | 2026-12-07 10:27:49 ~ 10:36:28, 518.8초(`HF_HUB_DISABLE_XET=1`, 읽기 시간 초과 몇 번은 huggingface_hub가 이어 받음), 28G |
| **safetensors sha256 대조** (`logs/s2_sha256.log`, 10:37) | **6개 모두 HF LFS 값과 같음** (아래 표). 다르면 시작하지 않습니다 |
| 그 밖 파일 md5 (기록) | config.json `29225c5e4ac8201c4f7f776e8386cca3`, tokenizer.json `4518a10e2e4d6f939b19adcf880d9078`, tokenizer_config.json `317bbd40a30006587263885c08d595e0`, special_tokens_map.json `04c83a2dbeda36ad774575897bff87cc`, model.safetensors.index.json `558e1688430fb5f126daceddd1d2b03c` |

| 파일 | 크기(B) | HF LFS sha256 (기대값) |
|---|---|---|
| model-00001-of-00006.safetensors | 4,949,546,184 | `880c0d9bd7311ca020584a7304504918dfcf17bfa35b464b1ab8dc01a06138d3` |
| model-00002-of-00006.safetensors | 4,991,622,816 | `de0b6a357d03676c4986588aaf4dc96afc3f44a0498514961d2b2cfa1940655e` |
| model-00003-of-00006.safetensors | 4,924,546,896 | `c1038a7d346a681a8fb6949e054c2246f3f3c80e826855c1cec6af1155cc607d` |
| model-00004-of-00006.safetensors | 4,857,404,928 | `33c0a21146ace02d36928787ae7f34be868f7c81b894dea98ec7b0e5a3ea01b2` |
| model-00005-of-00006.safetensors | 4,857,404,928 | `e7f82a3014ccfc0f67208f63785ae4bc71f09aba86db48bf6139d18178abbfed` |
| model-00006-of-00006.safetensors | 4,613,984,792 | `2dda0bdc36c113e54909a798f8847f76f052b17a082ceaf1fa8b0fd30b0b3041` |

## 3. 구조와 설정 (바뀌는 것 표, 결과 전에 커밋)

코드: `analysis_v16/H5_llama8b_l24/train_h5.py`(커밋 08d7543판)를 **복사**해 `analysis_v17/H2_family8b/train_h2.py`, `run_h5_gpu.sh` → `run_h2_gpu.sh`, `smoke_cpu.py` → `smoke_cpu.py`. **v16-H5 원본은 고치지 않습니다.** 바꾼 줄에 `H2:` 주석. CFG 키 `h5_*` → `h2_*`, 표시 줄 `== H5 …` → `== H2 …` 같은 이름 바꿈은 동작이 같습니다.

| 항목 | v16-H5 (Llama-3.1-8B) | **v17-H2 (OLMo-2-1124-7B)** |
|---|---|---|
| 백본 | Llama-3.1-8B 32층 중 앞 24층 (`LlamaModel`) | **OLMo-2-1124-7B 32층 중 앞 24층** (`Olmo2Model`, config `num_hidden_layers=24`) |
| 원본 dtype | bf16 | **fp32** safetensors (읽으며 nf4·bf16으로 바꿈, 같은 `BitsAndBytesConfig`) |
| 양자화 | nf4 double quant, compute bf16, 임베딩 bf16 | 같음 |
| 풀링 깊이 | [2, 4, 6, 8, 12, 16, 20, 24] (깊이마다 LayerNorm + 평균) | 같음 |
| 머리 | Linear(4,096 × 8 → 18), dropout 0.1 | 같음 |
| LoRA | r16·α32·dropout 0.05, q·k·v·o 96개, A·B fp32 | 같음. 단 OLMo-2는 MHA(KV 32)라 k·v 출력이 4,096 → **층당 524,288** |
| 학습 파라미터 (T2) | 10,878,994 | **13,238,290** = 524,288 × 24 + 8,192 × 8 + 4,096 × 8 × 18 + 18 |
| 남는 키 (T2) | 73 (층 24~31 × 9 + lm_head) | **89** (층 24~31 × 11: q·k·v·o·gate·up·down + q_norm·k_norm + post_attention_layernorm·post_feedforward_layernorm, + lm_head) |
| 입력 | echo: BOS 128000 + 지문 + "\n\n" + 지문, 사본당 383토큰, 두 번째 사본만 풀링 | **echo: 접두 `<\|endoftext\|>` 100257 + 지문 + "\n\n"(271) + 지문**, 사본당 383토큰, 두 번째 사본만 풀링. OLMo-2 토크나이저는 기본 호출에 특수 토큰을 붙이지 않으므로 H3m(Qwen)처럼 bos·eos 토큰을 접두로 직접 붙임 |
| 패딩 | 128001, 오른쪽 | **100277 `<\|pad\|>`**(토크나이저 pad), 오른쪽, attention_mask로 가림 |
| Stage 1 데이터·lr·warmup·epoch | 풀 전체 230,950행, lr 1e-4(머리 5e-4), warmup 10%, 1 epoch | 같음 |
| Stage 2 | fold 0~4, seed 42, 2 epoch, lr 5e-5, warmup 5%, test = fold 5개 평균 | 같음 |
| 손실·최적화·정밀도 | CE ls 0.05, AdamW wd 0.01, clip 1.0, 라벨 균형 가중치, bf16 autocast, checkpointing, 상한 10.5GiB | 같음 |
| 탐침 | P1~P4, ≤ 10.0GiB, 5% 동률 P2 → P3 → P1 → P4 | 같음 |
| 40시간 규칙 | r 1.166, (a)(b)(c)(d) | 같음 (5장) |
| 곡선 | 8점, fold 0 540행, 멈춤 (a)(b)(c) | **8점 + 학습 EMA 구간 평균, 기록만(R17)**, 멈춤은 6장 |
| 체크포인트 | 30분, 판정 입력까지 남김 | 같음 (EMA 구간 합·개수도 저장) |
| 이름 | tag v16h5, `out/v16/H5/` | **tag v17h2**, 작업 `out/v17/H2/run_main/`, 산출 `out/v17/H2/` |

- T2 기대값: model_type olmo2, hidden 4,096, 원래 층 32, 남긴 층 24, Linear4bit 168, LoRA 96, 학습 파라미터 13,238,290, 누락 키 0, 남는 키 89, sdpa, 몸통 `Olmo2Model`.
- T5: train 2,699행 사본당 383 넘는 지문 0(사전 확인: OLMo-2 토큰 최대 381, test 최대 202), 첫 토큰 100257, 풀링 마스크 두 번째 사본만, 지문 안 100257·100277 개수(사전 확인 train 0·0, 기록만), 구분 [271].
- 토크나이저 확인: `bos_token_id == 100257`이고 그 토큰이 `<|endoftext|>`, `pad_token_id == 100277`이고 `<|pad|>`.
- 메모리(추정): nf4 몸통 24층 × 202.4M × 0.5B ≈ 2.4GB + 임베딩 bf16 100,352 × 4,096 × 2B ≈ 0.82GB ≈ 3.3GB (H5 약 3.7GB). MHA라 k·v 활성이 GQA보다 크지만 checkpointing으로 작습니다. 탐침이 잽니다.
- 패키지: 새로 설치하지 않습니다(venv-ntl transformers 5.24.1에 `Olmo2Model` 있음, smoke U1에서 확인).

## 4. 데이터 (H3m·H5와 같은 행)

- Stage 1: Open Pool 고정판 `data/open-pool/ntl_open_pool.parquet`(md5 `10d1c13b5a9f9a8c3c2cf64a1d4508b8`)에서 train 프롬프트 id 행을 뺀 **230,950행**, 18라벨, 라벨 균형 가중치. 백본에서 새로 시작, 1 epoch.
- **행 대조(T3)**: 행 md5·라벨 배열(`ntl_lora_v17h2_stage1_rows.npz`)이 H3m `out/v15/H3/run_main/ntl_lora_v15h3_stage1_rows.npz`와 배열 그대로 같고 묶음 md5가 `58d29eeda2a767fca6fe003c90a3df50`이어야 합니다(v16-H5도 같은 대조를 통과함). 다르면 학습 전에 멈춥니다.
- Stage 2: train 2,699행, fold = `analysis_v4/oof_v4.npz` `fold`, ids·y = `analysis_v10/oof_v10.npz`.

## 5. 탐침·시간·40시간 규칙 (결과 전 고정, H5 그대로)

- 첫 단계 탐침(Stage 1 실제 길이)으로 후보별 최대 메모리와 s/스텝을 재고 `run_main/probe.json`에 남깁니다.
- 예상 합계 = (Stage 1 × stage1_frac + Stage 2 5 fold + 예측·곡선) 탐침 값 × **r = 1.166**(H5와 같은 값; H5 실측 3.807 ÷ 탐침 3.274 = 1.163과 맞음).
- 사전 추정(2장 (c), 판정과 무관): 탐침 P3 약 3.04초/스텝 → 예상 합계 약 31.5h(× r 포함).
- 규칙 (GPU 승인 40시간): (a) ≤ 40h → stage1_frac 1.0. (b) > 40h → 코드가 0.75로 바꿔 다시 셈하고 계속(`H2 BUDGET 0.75` 줄), S2가 `H2v17_need_*`(기본값 "Stage 1 앞 75%에서 멈추고 Stage 2")를 씀. (c) 0.75로도 > 40h → 시작하지 않음(`== H2 FAIL ==`), `need`(기본값 "시작 안 함"). (d) Stage 1 시간 예산 = 40 − (탐침 기준 Stage 2·예측 + 0.5)h, 닿으면 체크포인트만 남기고 멈춤 → `need`(기본값 "미결(예산 부족)").

## 6. 곡선과 멈춤 (v17 R17·발산·R1′, 결과 전 고정)

- Stage 1 곡선: 스텝의 12.5%마다 8점, train fold 0 540행(Stage 1에 안 쓴 지문)의 검증 손실·BA(Stage-1만 fold 0 BA)와 **학습 EMA 구간 평균**(앞 점 < 스텝 ≤ 이 점의 모든 가중치 갱신에서 학습 손실 EMA(0.98) 값을 평균; v16-H6 5장은 로그 줄 평균이었고 여기는 갱신마다라 더 촘촘합니다). `run_main/ntl_lora_v17h2_stage1_val.jsonl`. **곡선 값만으로는 멈추지 않습니다(R17, 기록만).** 점마다 H3m 같은 점 값과, `out/v16/H5/run_main/ntl_lora_v16h5_stage1_val.jsonl`이 있으면 H5 같은 점 값(읽기만)을 함께 찍습니다.
- **발산 멈춤** (`== H2 DIVERGE STOP ==`, 종료 코드 6, 이어 하지 않음, 체크포인트 남김; 멈춘 자리는 체크포인트에 쓰지 않음):
  - (a) 손실 NaN·inf: 검증 손실 NaN·inf 또는 검증 로짓 NaN·inf 행. 학습 마이크로 배치 손실 비정상이 **연속 20개** 또는 Stage 1 전체의 **1%** 초과. (학습 EMA와 묶지 않음)
  - (b) 검증 손실 **두 점 연속 오름**(점 k−2 < k−1 < k) **이고** 학습 EMA 구간 평균도 점 k−2 → k에서 오름(EMA가 NaN·없음이면 오른 것으로 봄). 검증 손실만 오르고 EMA가 내려갔으면 "기록만 하고 계속" 줄.
  - H5의 "(c) 50% 점 > 25% 점"은 없습니다.
- **R1′ 곡선 출구** (`== H2 CURVE STOP ==`, 종료 코드 6, 이어 하지 않음): **50% 점(4) BA < 12.5% 점(1) BA + 0.04**(학습이 절반 동안 앞으로 가지 않음; v16-H6·v15-H11과 같은 식). 참고: H3m 0.2833 → 0.4741, H5 0.3056 → (진행 중).
- 멈추면 S3가 S2를 깨우고, S2가 W팀장에게 status "결정 요청: v17-H2 발산(또는 곡선) 멈춤"(첫 줄 기본값 "**멈춘 채로 둠, GPU 더 안 씀, 판정 입력 없음**")을 보냅니다.
- 25% 점(2)·50% 점(4)이 찍히면 S3가 S2를 깨우고, S2가 `out/orchestration/wsl/outbox/H2v17_curve_<YYYYMMDD-HHMM>.md`(곡선 점, EMA, H3m·H5 같은 점, 경과·남은 예상 시간, 멈춤 규칙 결과)를 씁니다.
- Stage 2 fold마다 epoch 1·2 끝 fold BA를 기록합니다.

## 7. 순서 (`train_h2.py --stage main`, `run_h2_gpu.sh`가 `nohup`, 같은 명령으로 이어 함)

0. CPU smoke(8장)가 통과한 커밋에서만, **v16-H5가 끝나 GPU가 빈 뒤에만** 띄웁니다(S3가 PID 925600 대기 → `out/v16/H5/h5_gpu_main.log`의 "run_h5_gpu.sh main 끝 (종료 코드 0)" 줄과 `nvidia-smi` 빈 것 확인. 종료 코드 ≠ 0이면 시작하지 않고 결정 요청, 기본값 "시작 안 함"). 받은 safetensors sha256이 2.1절 값과 같아야 합니다.
1. 백본·토크나이저 읽기(T2), 풀·행 대조(T3), 탐침(5장), 40시간 규칙.
2. **Stage 1**: 230,950행 1 epoch(또는 앞 75%), 30분마다 체크포인트 `run_main/ntl_lora_v17h2_stage1_ckpt.pt`, 곡선 8점과 멈춤 점검. 끝나면 `run_main/ntl_lora_v17h2_stage1.pt`, Stage-1만 fold 0 로짓 `run_main/ntl_lora_v17h2_stage1only_fold0.npz`.
3. **Stage 2**: fold 0~4, seed 42. `run_main/ntl_lora_v17h2_fold{k}_s42.pt`, `run_main/ntl_lora_v17h2_oof_fold{k}_s42.npz`.
4. 합친 OOF **`out/v17/H2/oof.npz`** — H3m·H5 oof.npz와 같은 키·모양·dtype(`oof` (2699, 18) fp32, `test` (3, 18), `y`, `fold`, `ids`, `test_ids`, `labels`).
5. 로그 `out/v17/H2/h2_gpu_main.log`(끝 `== H2 MAIN GPU DONE ==`, 실패 `== H2 FAIL ==`), 점검 `out/v17/H2/h2_gpu_main.json`(T1~T8, 시간, 탐침, 곡선).

## 8. CPU smoke (코드 경로만, GPU 학습 중이라 4스레드·RAM < 3GB)

작은 무작위 OLMo-2(32층, hidden 64, FFN 128, 헤드 4 / KV 4, 실제 OLMo-2 토크나이저, smoke 안에서 seed 0으로 새로 만듦, 남의 가중치 아님)로 `train_h2.py`를 돌려 경로만 봅니다. 8B 본 가중치는 CPU에 올리지 않습니다.

| 칸 | 보는 것 |
|---|---|
| U1~U3 | Olmo2Model 자르기(누락 0, 남는 키 89, 은닉 상태가 32층 전체와 같음), T2 식 13,238,290, 탐침·40시간 규칙 (a)(b)(c), 풀링 마스크(접두 100257, pad 100277) |
| A·A0 | 설정 줄, T1·T2·T3·T5·T6, 탐침 P3, 끊고 체크포인트 / T3 대조 실패면 학습 전 멈춤 |
| B·B2 | 이어 하기 → Stage 1 끝(곡선 8점) → Stage 2 fold 0~4 → oof.npz = H3m 키·모양·dtype, MAIN DONE / 다시 돌려도 다시 학습 안 함, ntl_eval.py가 읽음 |
| C | 40시간 규칙 (b) frac 0.75 끊고 이어 하기, (c) 시작 안 함 |
| D0 | H3m 모양(한 번 오름) → 멈추지 않음, 곡선에 학습 EMA 구간 평균 |
| D1·D1b | 검증 손실 두 점 연속 오름 + EMA 오름 → DIVERGE STOP, 멈춘 자리 체크포인트 안 씀, 다시 돌려도 안 이어 함 |
| D1n | 검증 손실 두 점 연속 오름 + EMA 내려감 → "기록만 하고 계속"; R1′ 경계 0.34 = 0.30 + 0.04 → 계속 |
| D2·D2b | R1′ 50% BA 0.32 < 0.30 + 0.04 → CURVE STOP, 다시 돌려도 안 이어 함 |
| D2c | H5 (c) 모양(50% 손실 > 25%, 한 번 오름) → H2에서는 계속 |
| D3·D4·D5 | 검증 손실 NaN / 학습 NaN 연속 20개 / 1% 초과 → 멈춤 |
| W | `run_h2_gpu.sh` 종료 코드 6 + DIVERGE·CURVE 줄이면 FAIL 안 덧붙임 |

끝 표시 `### H2 SMOKE 통과`, 로그 `logs/smoke_cpu.log`, 산출물 `out/v17/H2/smoke/`(판정 입력 뒤 삭제).

**결과(12-07 11:4x, 4스레드)**: `### H2 SMOKE 통과` — 점검 81개, 실패 0개, 49.9분, 하위 실행 최대 RSS 1.97GB. 첫 실행은 체크포인트 dict 안 주석 실수(`n_steps` 키 빠짐)로 A에서 멈춰 고쳤고, 둘째 실행은 D1n 점검 설계가 점 7·8에 가짜 값을 안 줘 작은 모델의 실제 값으로 (b)가 바르게 걸린 것이라 smoke만 고쳐 다시 돌렸습니다(코드 동작은 맞음).

## 9. 판정 (결과 전 고정, 판정은 서버 S1)

- **판정 입력은 서버 S1의 E1 판독기 앙상블**(`out/v17/H2/oof.npz:oof`를 판독기 하나로 더함, v17 기준 4B + H3m + H9 판독기 앙상블 위)입니다. 규칙은 S1의 v17 규칙(채택 후보 SK Δ ≥ +0.007·95% 구간 아래 끝 > 0, 묶음 후보 0 < Δ < +0.007, 기각 Δ ≤ 0)을 따릅니다. 이 PC는 E1을 돌리지 않습니다.
- **단독 OOF가 낮아도 기각하지 않습니다**(위임). 단독 OOF는 H3m s42 0.6164·v16-H5 값과 나란히 보고만 합니다.
- 실패 기준(위임, 결과 전): v16-H6·v16-H5 둘 다 앙상블 nested 이득이 +0.002 아래면 S1이 이 카드를 투입 전에 취소할 수 있습니다(W팀장이 알림).
- 발산·곡선 멈춤이면 판정 입력이 없고 그대로 보고합니다. 5장 (d)로 Stage 1을 못 끝내면 "미결(예산 부족)". 5장 (b)의 앞 75% 학습은 판정 입력을 냅니다("Stage 1 75%" 표기).
- 이 PC에서 내는 것: (1) 단독 OOF BA, fold별 BA, Stage-1만 fold 0 BA, 곡선 8점(대 H3m·H5). (2) 참고(판정에 안 씀): `$PY -I -W ignore tools/eval/ntl_eval.py --allow-mismatch --cand H2=out/v17/H2/oof.npz:oof --mode replace --slot lora` → `logs/h2_eval_replace.log`: SK Δ, 95% 구간, P(Δ>0), 고침·망침, f, 작은 묶음 경로 Δ, "판정 입력" 줄 원문. H3m 같은 자리(SK Δ +0.0052, 고침 140 / 망침 126, f 0.0986)와 H5 값과 나란히. (3) 단독 1순위가 H3m s42·H5와 다른 비율(기록만).
- `budget_ladder.md` 예산 B 표 한 줄(S1 몫): `| OLMo-2-1124-7B base 앞 24층 nf4 LoRA attention, echo, lr 1e-4·warmup 10% (L24A-OLMo2) | <Stage-1만 fold 0> | <단독 fold 0> | <단독 OOF> | v17-H2 (PC) |`.

## 10. 산출물·삭제·보고

- **서버로 가져갈 것**(`out/v17/H2/`, S1이 `wsl_sync.sh`): `oof.npz`, `run_main/ntl_lora_v17h2_fold{0..4}_s42.pt`, `run_main/ntl_lora_v17h2_oof_fold{k}_s42.npz`, `run_main/ntl_lora_v17h2_stage1.pt`, `run_main/ntl_lora_v17h2_stage1_val.jsonl`(곡선), `run_main/ntl_lora_v17h2_stage1only_fold0.npz`, `run_main/probe.json`, `h2_gpu_main.log`, `h2_gpu_main.json`. 경로와 md5를 result.md와 보고에 적습니다. 7B 몸통은 보내지 않습니다(Kaggle 반입은 2장 (b)).
- **삭제(판정 입력 뒤, 승인 없이, 이 가설이 만든 것만)**: `run_main/ntl_lora_v17h2_stage1_ckpt.pt`, `out/v17/H2/smoke/`. 지우기 전에 읽는 작업이 없는지(ps·fuser) 봅니다. **발산·곡선 멈춤·미결이면 체크포인트를 남깁니다.**
- **지우지 않음**: 최종 가중치·OOF·로짓·로그·곡선·result.md, 백본 `/home/linux/jw/models/OLMo-2-1124-7B`·Llama-3.1-8B·Qwen3 셋, `out/v15/*`·`out/v16/*`, `analysis_v16/H5_llama8b_l24/`, 다른 가설 파일, `out/orchestration/wsl/inbox_hold/`.
- 문서: `analysis_v17/H2_family8b/result.md`, `EXPERIMENTS.md` "실험 17-H2".
- 보고: outbox `H2v17_ready_*`(S2), `H2v17_curve_*`(25%·50%), 필요 시 `H2v17_need_*`. `started`·`verdict`·`idle`은 W팀장이 씁니다. 끝에 W팀장에게 worker_done(단독 OOF, 참고 Δ, 곡선, 커밋, 받을 파일·md5, 삭제함, GPU 사용 분, budget_ladder 줄, 외부 가중치 줄 "allenai/OLMo-2-1124-7B base 공식 원본(rev 7df9a825)만").

## 실행 기록 (실행 정보, 판정 기준과 무관; S2·S3가 덧붙임)
- **취소(12-08, S1 v18-H4 위임 `H4v18_pc_plan.md`, R20′) — GPU 0분, 결과 없음.** 12-07 22시 보류(S1 v18 가설표) 뒤 12-08 04시 취소. S3(ctx_dfd4fcd4760c)는 H5 PID 대기만 하다 멈춤, 탐침·학습 없음.
- 삭제함: `out/v17/H2/smoke/` 510M (빈 `out/v17/H2/`도). OLMo-2 가중치 `/home/linux/jw/models/OLMo-2-1124-7B`와 design·코드·로그는 남김.
