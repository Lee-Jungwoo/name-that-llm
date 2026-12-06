# 실험 v16-H1 설계: 8B 판독기를 앞 18층 → 앞 27층(L27A)으로, 풀 전체를 Kaggle T4×2에서 커널 여러 판으로 이어 학습

- 세션: T1 "실험 v16-H1" (task task_8a7c1be092b8, dispatch ctx_022513d48138), 상위 S1 ctx_e33261833b1a. 작성 2026-12-06.
- 규칙: `out/orchestration/spec_v16.md`(12-06 R1~R5 포함), `out/orchestration/PROTOCOL.md`. 구조는 옛 위임 `out/orchestration/wsl/inbox_hold/H7_8b_l27.md`(v15-H7, PC에서 돌리지 않음)의 L27A 그대로입니다.
- **이 문서는 결과 로그보다 먼저 커밋합니다. 6장(멈춤)과 7장(판정)의 숫자는 결과를 본 뒤 바꾸지 않습니다.** "(추정)"이 붙은 숫자는 실측이 아닙니다.
- **지금 단계는 CPU·설계까지입니다. GPU(Kaggle 커널)는 S1이 오케스트레이터 OK를 받아 "GPU 시작"을 보낸 뒤에만 push합니다.** 제출은 하지 않습니다.

## 1. 가설과 바꾸는 요소

- **가설**: Qwen3-8B-Base 판독기를 앞 18층(H3m, L18A) 대신 **앞 27층(L27A)** 으로 풀 전체에서 학습하면, 4B + H3m 두 시드 판독기 앙상블(v16 기준)에 더할 몫이 생깁니다.
- 근거: LB를 올린 것은 큰 판독기뿐이었습니다(S8 반성 1·2회). 공개 상위 판독기는 8B 앞 24층, 14B 앞 27층을 씁니다. 우리 8B는 36층 중 앞 18층(50%)만 썼고, 깊이만 바꾼 측정이 없습니다. H3 L24M(P0)은 깊이·MLP LoRA·echo 없음을 한꺼번에 바꿨고 예산 A라 미결이었습니다.
- **바꾸는 요소 하나 = 남기는 층 18 → 27.** 그에 따라 깊이 풀링 목록만 같은 비율로 늘립니다.
- **피할 수 없는 둘째 차이 = 계산 정밀도.** T4(capability 7.5)는 bf16 행렬곱 하드웨어가 없습니다. 그래서 H3m(PC 3060, nf4 몸통 + bf16 autocast, GradScaler 없음)과 달리 **nf4 몸통 + fp16 autocast + GradScaler**(QLoRA 표준)로 학습합니다. 근거: T4에서 nf4 계산 bf16은 fp16보다 약 8배 느립니다(v15-H3s 실측 1.04 대 0.12~0.13초/행·모델). 이 차이 때문에 결과를 "깊이만의 효과"로 읽을 때는 정밀도 차이를 함께 적습니다(7장 보고 (5)).
- 외부 가중치: **`Qwen/Qwen3-8B-Base` 공식 원본만**(Kaggle Models `qwen-lm/qwen-3/Transformers/8b-base/1`). 첫 커널이 safetensors 5개의 sha256을 v15-H3 설계 2.1절 값(revision `49e3418fbbbca6ecbdf9608b4d22e5a407081db4`)과 대조하고, 다르면 학습 전에 멈춥니다. LoRA·머리는 우리 데이터로 처음부터 학습합니다. 남이 학습한 가중치·어댑터·공개 노트북은 쓰지 않습니다(사용자 결정 12-03/04/05). bitsandbytes는 우리 데이터셋에 넣어 둔 PyPI 공식 wheel 0.50.2(코드, v15-H3s에서 T4 두 장 실측 통과)입니다.

### 1.1 구조 L27A (H3m L18A 대비)

| 항목 | H3m (L18A, 기준) | **H1 (L27A)** |
|---|---|---|
| 남긴 층 | Qwen3-8B-Base 36층 중 앞 18층 | **앞 27층** |
| 깊이 풀링 | [2, 4, 6, 9, 12, 15, 18] (7개) | **[3, 6, 9, 13, 18, 22, 27]** (7개, ×1.5 비율, 옛 H7 카드 그대로) |
| LoRA | r 16, α 32, dropout 0.05, q·k·v·o 72개 | 같은 값, **q·k·v·o 108개** |
| 학습 파라미터 | 8,241,170 | **12,075,026** = 425,984 × 27 + 8,192 × 7 + 4,096 × 7 × 18 + 18 |
| Linear4bit 수 / 남는 키 | 126 / 199 | **189 / 100** (= (36 − 27) × 11 + lm_head 1) |
| 정밀도 | nf4 + bf16 autocast, GradScaler 없음 (3060) | **nf4(compute fp16) + fp16 autocast + GradScaler** (T4) |
| GPU | 3060 한 장 | **T4 두 장, 데이터 병렬(DDP, 2.3절)** |
| 그 밖 | echo 입력(사본당 383토큰, 두 번째 사본만 풀링), 접두 151643, 손실(CE ls 0.05, 라벨 균형 가중치), AdamW wd 0.01, 머리·norm lr × 5, warmup 5% + cosine, clip 1.0, 실효 배치 8, Stage 1 lr 2e-4 1 epoch, Stage 2 lr 5e-5 2 epoch, fold = `analysis_v4/oof_v4.npz` | **같음** |

### 1.2 데이터·예산 (예산 B, H3m과 같음)

- Stage 1: Open Pool 고정판 전체 230,950행(md5 `10d1c13b5a9f9a8c3c2cf64a1d4508b8`, 행 md5 `58d29eeda2a767fca6fe003c90a3df50`, H3m·H9와 같음), 라벨 균형 가중치, 1 epoch, 28,869 갱신.
- **배치 순서**: 전역 배치 8행을 seed 42로 만든 순서(안정 정렬, H9와 같은 규칙). 기대 해시 `8b9c46e8121a`(v15-H11 설계 2장의 값, H9·H8b와 같은 데이터·순서)이며, 로그에 실제 해시를 적고 다르면 그 사실을 보고합니다(멈추지는 않음: H3m PC 판은 불안정 정렬이라 해시가 다를 수 있음).
- Stage 2: fold 0~4, seed 42, train(fold ≠ k) 2 epoch. test는 fold 5개 평균(공개 3행).
- 같은 예산 비교 대상: **H3m 시드 42**(L18A, 같은 Stage 1 행·순서·seed, 같은 Stage 2) — `budget_ladder.md` 2장: Stage-1만 fold 0 **0.5630**, 단독 fold 0 **0.6093**, 단독 OOF **0.6164**. H3m Stage 1 곡선(12.5%마다 8점)은 `out/v15/H3/h3_gpu_main.log`의 `[stage1-val]` 줄.

## 2. Kaggle T4×2 학습 틀

### 2.1 코드
- `train_h1.py` = `analysis_v15/H3_qwen8b_l24/train_h3.py`(H3m·H3m2 판, md5 `a5b905e57baf7d6596deee2fa08a9265`)의 **복사본**에 고친 줄마다 `H1:` 주석. 원본은 고치지 않습니다. 고치는 것: L27A 구조, fp16 + GradScaler, DDP, 커널 시간 멈춤·이어 하기(배치 해시 대조), 발산 멈춤(6장), fp16 넘침 점검(2.4), 메모리 상한(T4).
- `make_h1_kernel.py`가 커널 폴더 `kernel_k<n>/`(노트북 + `kernel-metadata.json`)를 만듭니다. 노트북은 wheel 설치 → 입력 연결 → (k1만) sha256 대조 → 앞 판 출력 복사 → `torchrun --nproc_per_node 2 train_h1.py --stage main --struct L27A` → 출력 정리.

### 2.2 fp16 + GradScaler (H3m과 다른 점)
- 몸통: `BitsAndBytesConfig(nf4, double quant, bnb_4bit_compute_dtype=float16)`, 임베딩·norm fp16(H3m은 bf16). LoRA A·B와 머리는 fp32 그대로.
- 순전파 `torch.autocast("cuda", dtype=float16)`, 역전파 `GradScaler("cuda")`(시작 스케일 65,536, 기본 증감). `unscale_` 뒤 clip 1.0, `scaler.step`. 스케일러 상태는 체크포인트에 넣고 이어 합니다.
- 손실 NaN·inf: 그 전역 배치를 **두 GPU 모두** 건너뜁니다(한쪽만 건너뛰면 기울기 합치기가 어긋남). 1%를 넘으면 FAIL(H3 4.1-4(c) 그대로).
- 기울기 넘침: GradScaler가 그 갱신을 건너뛰고 스케일을 줄입니다. 건너뛴 갱신 수와 지금 스케일을 로그 줄마다 적습니다.

### 2.3 두 GPU 쓰는 법: 데이터 병렬(손으로 기울기 합치기)
- `torchrun --nproc_per_node 2`, NCCL, 프로세스마다 GPU 하나(rank r → `cuda:r`), 각자 nf4 몸통을 올림.
- 전역 배치 8행을 rank마다 4행씩 나눕니다(rank 안에서 다시 마이크로 배치 × 누적, 탐침이 정함). 손실은 행 가중 손실 합 ÷ 전역 배치 행 수 × 2로 두고, 역전파 뒤 학습 파라미터 기울기를 `all_reduce(AVG)`합니다. 그러면 갱신은 H3m의 8행 평균 손실과 같은 식입니다(dropout 난수만 다름).
- `DistributedDataParallel` 대신 손으로 합치는 까닭: 몸통 4비트 파라미터(Params4bit)를 DDP가 방송하지 않게, gradient checkpointing·건너뛰기와 충돌하지 않게. 합치는 양은 fp32 12.1M개(48MB)로 갱신마다 한 번입니다.
- 두 rank의 LoRA·머리 초기값은 같은 seed로 같게 만들고, 시작 때 합계를 비교해 다르면 멈춥니다. 옵티마이저 상태는 두 rank에서 같은 값으로 움직입니다(같은 기울기·같은 식). 체크포인트는 rank 0만 씁니다.
- Stage 1 검증 곡선(540행)과 Stage 2 예측은 rank 0만 하고, rank 1은 기다립니다(점마다 약 2분, 추정).
- Stage 2도 같은 데이터 병렬로 fold를 차례로 돕니다(fold를 GPU에 나누는 것보다 단순, 시간은 거의 같음, 추정).
- **실측 전 추정과 근거**: 두 장이면 갱신당 시간이 한 장의 약 1/2 × 1.05입니다(기울기 합치기 48MB는 PCIe로 수십 ms, 한 갱신 약 2.6초의 수 %, 추정). 두 rank의 4행은 길이 정렬 묶음에서 나와 길이가 비슷해 서로 기다리는 시간이 작습니다(추정). 첫 커널의 탐침·로그가 실측을 줍니다.

### 2.4 fp16 넘침 점검 (첫 커널 k1, 학습 전, rank 0)
- 행: Stage 1 가장 긴 32행 + train fold 0 무작위 32행.
- (F1) nf4-fp16으로 순전파해 27층 모든 은닉 상태의 NaN·inf 수와 층별 최대 |h|를 적습니다.
- (F2) 같은 행을 nf4-bf16(같은 가중치, compute dtype만 바꿈)으로 순전파해 깊이 7개 풀링 값의 상대 차이(‖fp16 − bf16‖ / ‖bf16‖)를 적습니다(기록만).
- **멈춤**: F1에서 NaN·inf가 1개라도 있거나 최대 |h| ≥ 32,768(fp16 최댓값 65,504의 절반)이면 `== H1 FP16 STOP ==`(종료 코드 7). 그때는 bf16이 약 8배 느려 Kaggle로는 안 되므로 "결정 요청"(기본값: H1 멈춤)을 올립니다.
- 학습 중: 첫 200갱신 뒤 GradScaler가 건너뛴 갱신이 전체의 1%를 넘으면 발산으로 보고 멈춥니다(6장).

### 2.5 커널 여러 판으로 이어 하기
- Kaggle GPU 커널 한 번은 9시간 안입니다. 판 k<n>은 `blkbeansoymilk/ntl-v16h1-l27a-k<n>`(비공개, T4×2, 인터넷 끔)이고, **k<n>의 `kernel_sources` = [k<n−1>]**(우리 계정 커널)입니다. 앞 판의 출력(체크포인트, probe.json, 곡선, fold 가중치·조각, 로그)을 작업 폴더로 복사해 같은 명령으로 이어 합니다.
- 멈춤 시각 `NTL_STOP_AT` = 커널 시작 + **8.25시간**. Stage 1은 그 시각이 지난 첫 갱신 경계에서(rank 0이 정해 두 rank에 알림) 체크포인트를 쓰고 `== H1 STOP ==`(종료 코드 3)으로 끝냅니다. Stage 2는 남은 시간이 0.6시간보다 적으면 다음 fold를 시작하지 않습니다(fold 하나 약 0.4시간, 추정).
- 체크포인트 = 학습 파라미터 + AdamW 상태 + 스케줄러 + GradScaler + 난수 + 다음 배치 위치 + **배치 순서 해시**. 이어 할 때 지금 만든 배치 순서의 해시가 체크포인트의 해시와 다르면 멈춥니다(assert). 크기 약 0.15GB(추정).
- 각 판의 출력은 앞 판의 출력을 모두 이어 받아, 마지막 판의 출력에 전부 있게 합니다. 서버로는 expq가 판마다 `out/v16/H1/k<n>/`에 받습니다.
- 판마다 push 전에 `kaggle quota`로 남은 GPU 시간을 보고, **남은 시간 − R4 몫(3장) < 8.5시간이면 push하지 않고** 다음 주 갱신(토 09:00 KST)을 기다립니다.

### 2.6 커널 입력 (모두 우리 계정 또는 Qwen 공식)
| 종류 | 출처 | 쓰는 것 |
|---|---|---|
| model_sources | `qwen-lm/qwen-3/Transformers/8b-base/1` (Qwen 공식) | 몸통. sha256 대조(k1) |
| dataset_sources | `blkbeansoymilk/ntl-open-pool-20261118` | Open Pool 고정판(md5 대조) |
| dataset_sources | `blkbeansoymilk/ntl-v16h1-code` (새로 만듦, 비공개, `upload_code_ds.sh`) | `train_h1.py`, `analysis_v4/oof_v4.npz`, `analysis_v10/oof_v10.npz`(fold·라벨·id 점검) |
| dataset_sources | `blkbeansoymilk/ntl-v15-h3k-weights` (우리 계정, v15-H3s가 씀) | **bitsandbytes 0.50.2 wheel만**(PyPI 공식, md5 `7b70f79244bb1624ebb12936b760d54e`을 커널이 대조). 같은 데이터셋의 H3m 어댑터는 읽지 않음 (12-06 결과 전 고침: 서버의 wheel 사본이 지워져 있어 이미 올라간 사본을 씀) |
| competition_sources | `name-that-llm` | train.csv, test.csv |
| kernel_sources | k2부터 앞 판 `blkbeansoymilk/ntl-v16h1-l27a-k<n−1>` | 체크포인트·중간 산출물 |
- 남이 학습한 가중치는 없습니다. push 전에 생성기가 출처가 우리 계정·Qwen 공식뿐임을 assert합니다.

## 3. 시간·한도 셈

### 3.1 속도 근거 (실측)
| # | 실측 | 값 | 출처 |
|---|---|---|---|
| A1 | 3060, 8B L18A nf4-bf16, Stage 1 (8 × 1, checkpointing 켬) | 2.7379초/갱신 | `analysis_v15/H3_qwen8b_l24/result.md` 7장 |
| A2 | **Kaggle T4 한 장, 8B L18A fp16(양자화 없음), Stage 1 (1 × 8, checkpointing 끔)** | 탐침 2.709초/갱신, 실제 326.3분 / 5,623갱신 = 3.48초(검증 10점 포함), 검증을 빼면 약 3.36초(추정) | `analysis_v12/H6_qwen8b_lora/result.md` 6·7장 |
| A3 | T4, 8B L18A **nf4-fp16** 추론 (배치 16) | 0.12 ~ 0.13초/행·모델 (nf4-bf16은 1.04) | `analysis_v15/H3s_kernel/result.md` 3장 |
| A4 | T4, 8B L18A fp16(양자화 없음) 추론 | 0.1467초/행·모델 | `analysis_v15/H3k_kernel/result.md` |
| A5 | T4 Stage 2 (8B L18A fp16, fold 하나 540갱신 + 예측) | 26.9 ~ 29.6분 | v12-H6 7장 |
| A6 | 3060 → T4 추론 비 | 0.125 ÷ 0.1075(3060 9.30행/초) = 1.16 | A3, H3 설계 3장 |

- nf4-fp16 추론이 양자화 없는 fp16보다 느리지 않으므로(A3 ≤ A4), 학습도 A2(fp16)와 같은 속도로 봅니다(추정).
- L27A / L18A = 27 / 18 = **1.5배**(층 계산이 거의 전부, 임베딩·머리는 작음, 추정).
- T4×2 데이터 병렬 = 한 장 ÷ 2 × 1.05(추정, 2.3절).

### 3.2 L27A 추정 (Stage 1 28,869갱신 + Stage 2 5 × 540갱신)
| 경우 | T4 한 장 L18A 초/갱신 | **T4×2 L27A 초/갱신** | Stage 1 | Stage 2 | 곡선 8점 + 예측 | 고정(탐침·fp16 점검·준비) | 커널 판 수 (판당 8.25h) | **GPU 합** |
|---|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|
| 낙관 (A2 탐침) | 2.709 | 2.13 | 17.1h | 1.6h | 0.5h | 0.4h + 판당 0.2h | 3 | **약 20.2h** |
| **가운데 (A2 실측)** | 3.36 | **2.65** | **21.2h** | **2.0h** | 0.5h | 0.4h + 판당 0.2h | **3** | **약 24.7h** |
| 비관 (× 1.25: checkpointing 강제 등) | 4.20 | 3.31 | 26.5h | 2.5h | 0.5h | 0.4h + 판당 0.2h | 4 | **약 30.7h** |
- 곡선 8점: 540행 × 0.19초(A3 × 1.5) ≈ 1.7분/점, rank 0만. 예측: fold마다 epoch 1 + 최종 + test 1,083행.
- 메모리(추정): nf4 27층 몸통 약 3.8GiB(H3s L18A 2.87GiB + 9층 × 약 0.1GiB). checkpointing 없이 1행(769토큰) 활성값 약 4.5GiB(H9 A100 탐침 P5·P6에서 18층 1행 2.69GiB, v12 T4 P2에서 약 3.5GiB → 27층 × 1.5). 그래서 rank마다 **1 × 4(끔)** 은 들어가고 2 × 2(끔)는 경계(약 13GiB)입니다. 탐침 상한 = T4 전체 14.56GiB × 0.90 = 13.1GiB.
- 탐침 후보(rank당 4행 = 마이크로 × 누적): Q1 4 × 1 켬, Q2 2 × 2 켬, Q3 2 × 2 끔, Q4 1 × 4 끔, Q5 4 × 1 끔. 규칙: OOM 없고 최대 ≤ 13.1GiB인 것 중 초/갱신 최소, 5% 안 동률이면 Q4 → Q3 → Q5 → Q1 → Q2. rank 0 한 장에서 rank 몫(4행)을 재고 × 1.05로 셉니다.

### 3.3 Kaggle 주간 GPU 한도 (`kaggle quota`, 2026-12-06 14:56 KST)
```
resource  used   remaining  total   refreshAt
GPU       8.33h  21.67h     30.00h  2026-12-12T00:00:00+00:00
```
- 한도 주는 **토 09:00 KST(00:00 UTC)** 에 바뀝니다(다음 2026-12-12 09:00 KST).
- 참고: expq 표로 센 이번 주 커널 시간의 위쪽 어림(`analysis_v15/H3k_kernel/kaggle_gpu_usage.py`, Kaggle 대기 포함)은 17.6h로 실제 8.33h보다 큽니다. T4×2 커널이 한도를 두 배로 쓰지 않는다는 근거입니다(추정). 첫 커널 뒤 `kaggle quota`로 확인합니다.
- **R4 몫(주 판독기 제출 커널, 먼저 뗌)**: 스펙대로 (b″)·4B + 8B + 14B 앙상블 커밋 실행 약 3~6h × 2~3회 = **6 / 11 / 18h**(작음 / 가운데 /큼). 참고로 지금까지 제출 커널의 커밋 실행 실측은 0.6~0.7h((a) 42.7분, (b′) 37.6분)였으나 14B가 들어가면 길어집니다(v15-H11 설계 10.5, 추정 약 6h).

| R4 몫 | 이번 주 H1 몫 (21.67 − R4) | 다음 주 H1 몫 (30 − R4) | 두 주 합 | 가운데 필요 24.7h |
|---|:-:|:-:|:-:|:-:|
| 6h | 15.7h | 24h | 39.7h | 됨 |
| **11h (가운데)** | **10.7h** | **19h** | **29.7h** | **됨 (커널 1판은 이번 주, 2판은 다음 주)** |
| 18h | 3.7h | 12h | 15.7h | 안 됨 |

- **결론(추정)**: **이번 주 한도만으로는 안 됩니다**(필요 약 24.7h > 남은 21.67h, R4를 빼기 전에도). **두 주에 걸치면 가운데 경우 됩니다.** 기본 계획: k1(8.25h)을 이번 주에, k2·k3을 12-12 09:00 KST 뒤에. 끝 예상 12-13 새벽(Kaggle 대기 없을 때, 추정). R4 몫이 18h이면 "Kaggle로는 안 됨(이번 주 3.7h)"이고, 다음 주부터 시작해도 두 주가 더 걸립니다.

## 4. CPU smoke (expq, 1코어, 약 20~40분·2GB 아래, 추정)
작은 무작위 Qwen3(30층, hidden 64)를 `keep_layers` 27로, 공식 8B 토크나이저(가중치 없음)로 돌립니다. GPU·bitsandbytes가 없으므로 nf4는 fp32 nn.Linear로 대신하고, fp16 경로는 CPU autocast fp16 + `GradScaler("cpu")`로 탑니다.
| # | 점검 | 통과 조건 |
|---|---|---|
| S1 | 구조 | 남긴 층 27, 깊이 [3, 6, 9, 13, 18, 22, 27], LoRA 108, 작은 모델의 학습 파라미터 식 값과 같음 |
| S2 | fp16 경로 | autocast fp16, GradScaler 켬, 첫 갱신 LoRA B grad norm > 0, 스케일러 상태가 체크포인트에 있음 |
| S3 | 넘침 주입 | 손실에 inf를 넣은 전역 배치는 두 rank 모두 건너뜀, 기울기에 inf를 넣은 갱신은 GradScaler가 건너뛰고 스케일이 줄어듦 |
| S4 | 데이터 병렬 | gloo 2프로세스 결과 학습 파라미터 = 1프로세스(같은 전역 배치, dropout 0, fp32) 결과, 최대 차이 < 1e-5 |
| S5 | 이어 하기 | 멈춤 시각으로 끊고(종료 코드 3) 출력 폴더를 "앞 판 입력"으로 복사해 이어 한 결과 = 끊지 않은 결과(dropout 0, fp32, 최대 차이 < 1e-6), 배치 해시 같음. 해시를 일부러 바꾸면 멈춤 |
| S6 | 발산 멈춤 | 가짜 검증 손실(두 점 연속 오름 / NaN / 50% > 25%)에서 각각 `== H1 CURVE STOP ==`, 종료 코드 6 |
| S7 | fp16 점검 | F1·F2 줄이 나오고, 가짜 큰 값(≥ 32,768)을 넣으면 `== H1 FP16 STOP ==`, 종료 코드 7 |
| S8 | 끝까지 | Stage 1 → Stage 2(fold 0~4, 행 자른 판) → `oof.npz`(키 oof·test·y·fold·ids·test_ids·labels, (2699, 18)), `== H1 TRAIN DONE ==` |
| S9 | 커널 생성기 | 노트북·메타데이터: 비공개, GPU, 인터넷 끔, 출처가 2.6절 표뿐, k1은 kernel_sources 없음·k2는 k1 |

## 5. 단계 (GPU는 S1 "GPU 시작" 뒤)
1. (지금) design.md 커밋 → 코드 → smoke(expq) → S1에 status(시간 추정·한도·판 수·기대).
2. (OK 뒤) `ntl-v16h1-code` 데이터셋 올림 → k1 push(expq `kaggle_kernel`, timeout 9.5h) → 탐침·fp16 점검·Stage 1 약 37%(가운데 추정).
3. k2, k3(필요하면 k4): 2.5절 한도 확인 뒤 push. 판마다 S1에 한 줄.
4. 마지막 판 출력의 `oof.npz` → 7장 평가(expq cpu) → result.md, EXPERIMENTS.md "실험 16-H1" → worker_done.

## 6. 멈춤 규칙 (R1, 실행 전 고정)
- Stage 1 곡선(12.5%마다 8점, train fold 0 540행 검증 손실·BA)과 H3m 같은 점 비교는 **기록만** 합니다(낮아도 계속).
- 멈춤은 발산일 때만입니다(v15-H11 설계 10.3과 같음):
  1. 검증 손실 NaN·inf, 또는 비정상 로짓(0으로 바꾼 행) 1행 이상
  2. 검증 손실이 두 점 연속 오름(l[j−2] < l[j−1] < l[j])
  3. 50% 점 검증 손실 > 25% 점 검증 손실
  4. (fp16) 첫 200갱신 뒤 GradScaler가 건너뛴 갱신 > 1%, 또는 2.4 F1 멈춤
- 표시: `== H1 CURVE STOP == 발산 점 j: <이유>`(종료 코드 6), fp16은 `== H1 FP16 STOP ==`(7). 이어 하지 않습니다. 체크포인트는 S1 답까지 남깁니다.
- 손실 NaN 건너뜀 > 1%면 FAIL(H3 4.1-4(c)).

## 7. 판정 (S1이 함, 실행 전 고정)
기준은 v16 = (iv-ii) 4B + H3m 두 시드 평균 판독기 앙상블(게이트 mix) + clean3 X, OOF SK **0.659055**(`analysis_v15/E1_reader_ensemble/logs/e1_iv_ii.log`, `out/v15/E1/sk_iv_ii.npz`).

| 번호 | 명령 | 볼 값 |
|---|---|---|
| V1 | `ntl_eval.py --cand H1=out/v16/H1/oof.npz:oof --mode replace --slot lora` | 5 fold 단독 OOF BA, fold별 BA(H3m s42 0.6164와 나란히) |
| **V2** | `run_e1.sh one v16h1_add "4B=analysis_v10/oof_v10.npz:lora_logits,H3m2=out/v15/H3/s1042/oof_mean2.npz:oof,H1=out/v16/H1/oof.npz:oof" x mix` | **nested SK**, 고른 가중 |
| **V3** | `h1_pair.py v16h1_add iv_ii` (`pair_diff.py`와 같은 식: `ntl_eval.Base().delta`로 저장된 SK 예측 두 개를 paired 비교. `pair_diff.py`는 쌍이 고정이라 인자만 받는 얇은 판을 둠) | **H1을 더한 몫의 짝 차이 Δ, 95% 구간, P, 고침 / 망침** |
| V4 | `run_e1.sh one v16h1_rep "4B=…,H1=out/v16/H1/oof.npz:oof" x mix` + `h1_pair.py v16h1_rep iv_ii` | H3m 자리를 H1로 바꾼 판(보고만) |

- **채택 후보**: V3 Δ ≥ **+0.007** 이고 95% 구간 아래 끝 > 0 → S1이 커널·제출(T2)을 정함
- **묶음 후보**: 0 < V3 Δ < +0.007 ("잡음 안")
- **기각**: V3 Δ ≤ 0, 또는 6장 발산 멈춤
- S1이 판정 때 기준을 바꿔 두었으면(예: (b″)에 H9가 들어감) 같은 V2·V3을 그 기준 구성에 H1을 더해 다시 재고, 판정은 **판정 시점의 기준**으로 합니다. v16 (iv-ii) 대비 값도 함께 적습니다.
- 함께 보고(판정에 안 씀): (1) 고침·망침, f, 작은 묶음 경로 Δ(LB 제출의 필요 조건으로만). (2) 단독 OOF·fold별 BA와 H3m s42 짝 차이(같은 예산 비교). (3) Stage-1만 fold 0 BA 대 H3m 0.5630, 곡선 8점 대 H3m 같은 점. (4) `budget_ladder.md` 예산 B 표에 넣을 한 줄. (5) fp16 학습(T4) 대 bf16 학습(H3m)이라는 둘째 차이. (6) 실제 GPU 시간·판 수·Kaggle 대기.
- 기대(카드, 추정): 앙상블 안 +0.003 ~ +0.008, 근거 약함. `mde.py --f 0.05 --expect 0.0055`: OOF 차이 SD 0.0043, 가릴 수 있는 최소 이득 +0.0107, 유의하게 보일 확률 0.36 → **문턱 미달일 수 있습니다.** 그래서 GPU는 S1 OK 뒤에만 씁니다.
- 로그의 "판정 입력" 줄(`ntl_eval.py` 출력)을 그대로 result.md와 보고에 옮깁니다.

## 8. 삭제·산출물·보고
- **삭제(판정 입력 뒤, 승인 없이)**: Stage 1 이어 하기 체크포인트(`out/v16/H1/k*/run/*_ckpt*.pt`), smoke 산출물(`out/v16/H1/smoke/`). 경로·크기를 result.md "삭제함" 줄에. 미결·멈춤이면 체크포인트를 남깁니다. Kaggle 쪽 커널 출력은 남깁니다.
- **남김**: Stage 1 가중치, fold 0~4 가중치, `oof.npz`, 곡선, 로그, probe.json, 커널 출력, result.md.
- 코드·문서 `analysis_v16/H1_8b_l27_kaggle/`, 산출물 `out/v16/H1/`, 실험 기록 `EXPERIMENTS.md` "실험 16-H1".
- CPU: smoke 약 30분, 평가 V1~V4 약 1시간(expq).
