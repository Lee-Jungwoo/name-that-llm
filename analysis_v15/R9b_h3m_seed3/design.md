# 재는 일 v15-R9b 설계: H3m Stage 2 셋째 시드(seed 2042)를 Colab T4에서

T1 세션 "재는 일 v15-R9b" (dispatch ctx_feb888ad0288, task task_27d4c9e08511, 상위 S1 ctx_e33261833b1a). 2026-12-06 작성.
스펙: `out/orchestration/spec_T1_v15_R9b.md`. 공통 규칙: `out/orchestration/spec_v15.md`, `out/orchestration/PROTOCOL.md`.
**이 문서는 결과 로그보다 먼저 커밋합니다. 6장의 판정 규칙과 4.2절의 재현 점검 기준은 결과를 본 뒤 바꾸지 않습니다.** 제출은 없습니다.

## 1. 무엇을 재나

한 줄: H3m(Qwen3-8B-Base L18A, 풀 전체 Stage 1) LoRA 교체가 두 시드 평균으로는 SK Δ +0.0041(구간 0 포함)인데, **셋째 시드를 더한 세 시드 로짓 평균**이 문턱(+0.007)과 구간 조건(아래 끝 > 0)에 닿는지 잽니다.

| 항목 | 값 (서버 `analysis_v15/H3m_server/*.log`, `analysis_v15/R12_xenc_clean_s242/result.md`) |
|---|---|
| H3m seed 42 교체 | SK Δ +0.0052 [−0.0078, +0.0182] P 0.807, 고침 140 / 망침 126, f 0.0986, 작은 묶음 경로 +0.0120 P 0.989 |
| H3m2 seed 1042 교체 | SK Δ +0.0056 [−0.0063, +0.0178] P 0.833, 138 / 123, f 0.0967, 경로 +0.0126 P 0.996 |
| 두 시드 평균 교체 | SK Δ +0.0041 [−0.0089, +0.0160] P 0.771, 138 / 127, f 0.0982, 경로 +0.0122 P 0.993 → 묶음 후보 |
| 두 시드 평균 교체 + clean3 X | SK Δ +0.0085 [−0.0052, +0.0226] P 0.898, 156 / 133, f 0.1071, 경로 +0.0121 P 0.991 → 묶음 후보(구간 0 포함) |
| 바꾸는 요소 (하나) | Stage 2 seed **2042** (`lora_stage2_seeds [2042]`: Stage 2 배치 순서와 dropout 난수). 셋째 시드를 더해 평균 로짓을 만듦 |
| 그대로인 것 | 베이스, H3m Stage 1 어댑터, 구조 L18A, fold 분할(`oof_v4`), Stage 2 설정(2 epoch, lr 5e-5, 헤드 lr 5배, 마이크로 배치 8 × 누적 1, gradient checkpointing, label smoothing 0.05), test = fold 5개 평균 |
| 다른 것 (실행 자리) | 이 PC RTX 3060 bf16 → **Colab T4 fp16**(3장 표). 재현 점검(4.2절)으로 크기를 잽니다 |

## 2. 외부 가중치

| 칸 | 값 |
|---|---|
| 외부 가중치 | 베이스 사전학습 모델 `Qwen/Qwen3-8B-Base` (Qwen 공식 원본, revision `49e3418fbbbca6ecbdf9608b4d22e5a407081db4`). VM에서 받고 safetensors 5개 sha256과 config·tokenizer md5를 `out/v15/H3/s2_feas.json` 기록과 비교(다르면 멈춤, R3와 같은 값) |
| 우리 가중치 | H3m Stage 1 어댑터 `out/v15/H3/run_main/ntl_lora_v15h3_stage1.pt` (md5 `9087ff0e8b1426e67f1b6b1ba90b0a82` = PC 기록 `out/v15/H3/s1042/h3m2_gpu.log` 1행의 "Stage 1" md5), 탐침 결과 `out/v15/H3/run_main/probe.json` (md5 `6f79b94b4a0335446f67f5d786d7ab51`, P3 = 마이크로 배치 8 × 누적 1, checkpointing 켬). 읽기만 합니다 |
| 메모 | 스펙에 적힌 `out/v15/H3/s1042/ntl_lora_v15h3_stage1.pt`는 이 서버에서 PC 경로(`/home/linux/...`)를 가리키는 깨진 심볼릭 링크입니다. 같은 파일(같은 md5)인 `run_main/`의 원본을 씁니다 |
| 남이 학습한 가중치 | 없음 |

## 3. 코드와 H3m2와의 차이

R3(`analysis_v15/R3_8b_seed/`)의 틀(Colab 도구, 실행 사본을 만드는 스크립트, CPU smoke, 재현 점검)을 복사했습니다. 학습 코드는 R3의 v12-H6 노트북이 아니라 **H3m·H3m2가 쓴 `analysis_v15/H3_qwen8b_l24/train_h3.py`(커밋 087401f, md5 `a5b905e5…`)** 입니다(H3m 설계 11장: "학습 코드 `train_h3.py`는 고치지 않고 그대로 씀"). 원본은 고치지 않고, `make_r9b_run.py`가 문자열 치환(각 치환은 정확히 1번 맞아야 함)으로 Colab 실행 사본 `train_r9b_run.py`를 만듭니다. 치환한 줄에는 모두 `R9b:` 주석이 붙습니다.

| 파일 | 내용 |
|---|---|
| `make_r9b_run.py` | `train_h3.py` → 실행 사본 `train_r9b_run.py` (아래 표의 치환) |
| `colab/` | R3 `colab/` 복사. 세션 이름 `ntl-v15r9b`, 산출 `out/v15/R9b/`. papermill 대신 python 스크립트를 돌리고, 베이스 받기는 `vm_get_base.py`가 따로 함 |
| `smoke_cpu.py`, `run_smoke.sh` | CPU 점검(작은 가짜 Qwen3, 1코어) |
| `mean3.py` | 세 시드(42·1042·2042) OOF·test 로짓 평균 npz (`h3m2_mean.py` 틀) |
| `run_eval.sh` | 6장 평가 명령(E1~E5) |

### 3.1 H3m2(이 PC)와 R9b(Colab)의 차이

| 자리 | H3m2 (seed 1042, RTX 3060) | R9b (seed 2042, Colab T4) | 까닭·영향 |
|---|---|---|---|
| 정밀도 | bf16 autocast, GradScaler 없음, nf4 compute bf16, 임베딩 bf16 | **fp16 autocast + GradScaler**(torch 기본값), nf4 compute fp16, 임베딩 fp16 | T4(sm 7.5)는 bf16 연산 장치가 없고 `train_h3.py`가 `capability >= 8`을 assert합니다. fp16 + GradScaler 경로는 `train_stage`에 이미 있습니다(`use_scaler`). 그 밖의 학습 식은 그대로입니다. 차이의 크기는 4.2절 재현 점검으로 잽니다 |
| T6 점검 | `bf16_autocast`, `no_scaler` | 정밀도 맞음(sm ≥ 8이면 bf16·스케일러 없음, 아니면 fp16·스케일러 켬) | 위 줄에 맞춘 점검 이름 변경 |
| 배치 순서 | x86 numpy | x86 numpy | 같은 해시가 나와야 합니다(R3 REF42에서 Colab = Kaggle 확인) |
| dropout 난수 | 3060의 CUDA 난수 | T4의 CUDA 난수 | 같은 시드라도 GPU 종류에 따라 마스크가 다를 수 있습니다(추정) |
| 라이브러리 | torch 2.15.0, transformers 5.24.1, bitsandbytes 0.50.2 | Colab 기본(R3 기록 torch 2.14.1, transformers 5.24.0) + bitsandbytes는 VM에서 pip로 설치(0.50.2가 되면 그 판) | 로그에 판을 적음 |
| 프로세스 | 한 프로세스가 fold 0~4 | VM 1: 한 프로세스가 **재현 점검(seed 42 fold 0, 108스텝) → seed 2042 fold 0~4**. VM 2(있으면): seed 2042 남은 fold | 재현 점검을 같은 프로세스에서 해 모델 읽기를 한 번 아낌. fold마다 `stage1_state`를 다시 읽고 `train_stage`가 seed로 난수를 다시 정하므로 seed 2042 학습에 영향이 없습니다 |
| fold 시작 조건 | 없음 | fold를 학습하기 전에 `NTL_STOP_AT`(VM 시작 + `STOP_H`)까지 남은 분이 필요 분보다 적으면 `== R9b STOP ==`로 멈춤(종료 코드 3) | 필요 분 = 재현 점검에서 잰 초/스텝 × 540 ÷ 60 × 1.1 + 6분(없으면 기본 50분). 끝난 fold는 다음 VM에서 다시 학습하지 않습니다(`train_h3.py`의 이어 하기: fold 가중치·조각이 있으면 읽기만) |
| 파일 이름 | `oof.npz`, `h3_gpu_main.json` | `ntl_lora_v15r9b_s2042_oof.npz`, `r9b_gpu.json` | fold 가중치·조각 이름은 그대로(`ntl_lora_v15h3_fold<k>_s2042.pt`, `ntl_lora_v15h3_oof_fold<k>_s2042.npz`) |
| 끝 표시 | `== H3 MAIN GPU DONE ==` / `== H3 FAIL ==` | `== R9b TRAIN DONE ==` / `== R9b FAIL ==` | |
| 입력 확인 | 심볼릭 링크 | Stage 1 md5 `9087ff0e…`, probe.json md5 `6f79b94b…`를 실행 사본이 확인(T3b, 다르면 멈춤) | |
| GPU 메모리 상한 | 10.5GiB | 10.5GiB 그대로 | H3m 실측 최대 5.71GiB |

학습 식(`train_stage`의 손실·옵티마이저·스케줄·배치 만들기), 구조, 풀링, echo 입력, fold 분할, 예측은 한 글자도 바꾸지 않습니다. Stage 1은 다시 돌리지 않습니다(Stage 1 가중치 파일이 있으면 풀을 읽지도 않음).

## 4. 점검

### 4.1 CPU smoke (서버, 작은 가짜 Qwen3, 1코어)

| 점검 | 통과 조건 |
|---|---|
| 실행 사본 만들기 | 치환이 모두 정확히 1번씩 맞고, 실행 사본이 파이썬으로 읽힘 |
| A. 재현 점검 경로 + seed 2042 첫 실행 | 정한 스텝에서 재현 점검이 멈추고 비교 줄이 나옴. fold 2개를 학습한 뒤 `NTL_STOP_AT`이 가까우면 `== R9b STOP ==`(종료 코드 3) |
| B. 이어 하기 | 다시 돌리면 저장된 fold를 읽기만 하고 남은 fold만 학습, 합친 OOF(2,699 × 18, 키·ids·fold·y가 `oof_v4`·`oof_v10`·H3m `oof.npz`와 같음), 끝 표시 |
| C. 잘못된 Stage 1 md5 | 시작에서 멈춤 |
| D. 비교 규칙 | 같은 로그에 기대값만 바꿔 같음·가까움·다름이 맞게 나옴 |
| E. `mean3.py` | 같은 OOF 셋의 평균 = 그 OOF, 키·모양 |

CPU에서는 fp16·nf4 경로를 돌릴 수 없습니다(GPU 전용). 그 경로는 4.2절이 VM에서 봅니다. 서버(aarch64)의 배치 순서 해시는 x86과 다를 수 있어 CPU smoke는 해시 값을 비교하지 않습니다(R3 5.1 개정과 같음).

### 4.2 GPU 재현 점검 REF (VM 1에서 seed 2042 학습 전에, 약 8분)

H3m seed 42 fold 0을 **108스텝만** 돌려 PC 로그(`out/v15/H3/h3_gpu_main.log`, RTX 3060 bf16, torch 2.15.0)와 비교합니다.

| PC 로그 값 | 값 |
|---|---|
| 첫 epoch 배치 순서 해시 (seed 42) | `0738e837231b` |
| 첫 갱신 LoRA B grad norm | 4.423e+00 |
| 54/540 손실(지수 이동 평균) | 1.431 |
| 108/540 손실 | 1.356 |

| 결과 | 조건 (R3 5.2절과 같은 숫자) | 다음 |
|---|---|---|
| 같음 | 해시 같음, grad norm 차이 ≤ 1%, 두 손실 차이 ≤ 0.005 | seed 2042 학습 |
| 가까움 | 해시 같음, grad norm 차이 ≤ 10%, 두 손실 차이 ≤ 0.05 (bf16 → fp16, GPU 종류, 라이브러리 판 차이로 봄, 추정) | seed 2042 학습. result.md에 차이를 적음 |
| 다름 | 그 밖 | **멈춤**(`== R9b REF FAIL ==`, 종료 코드 1, seed 2042를 돌리지 않음). S1에 status "결정 요청"(기본값: R9b를 Colab에서 하지 않음) |

이 점검은 bf16 → fp16 차이를 포함하므로 "같음"이 나오지 않을 수 있습니다(추정). "가까움"까지 통과로 봅니다.
재현 점검이 끝나면 잰 초/스텝으로 fold 하나의 필요 분과 남은 fold 수, 전체 GPU 시간 예상(`R9b 시간 예상` 줄)을 로그에 적습니다.

## 5. 실행 (Colab T4)

| 항목 | 값 |
|---|---|
| 경로 | S4(`ctx_ea59e09f0ee3`)에 요청 + `out/orchestration/requests.md`. **R14 뒤 순차**(겹치지 않음). 세션 이름 `ntl-v15r9b`. `pgv4-*`는 건드리지 않음 |
| 체인 | VM 1 `CHAIN=REF,S2042` (`STOP_H` 3.7). VM 2(필요할 때만) `CHAIN=S2042`, `STOP_H` = min(3.7, 4.0 − VM 1 시간 − 0.1) |
| 시간 추정 | 준비(GPU 잡기·올리기·베이스 16GB 받기·sha256·nf4 읽기) 약 15~20분 + REF 108스텝 약 6~8분 + seed 2042 5 fold × (540스텝 × 3.0~4.0초 = 27~36분 + epoch 1 BA·최종 예측 약 3분) = 150~195분 → **합 약 2.9~3.7시간**(추정, T4 초/스텝은 아직 잰 적 없음: 3060 bf16 2.78초/스텝, R3 T4 fp16 비양자화 1 × 8 3.24초/스텝). VM 1에 다 들어가지 않으면 VM 2가 남은 fold(약 20분 준비 + fold당 30~39분) |
| GPU 승인 | **Colab 4시간 안**(스펙). REF 뒤 `R9b 시간 예상`이 4.0시간을 넘으면, VM 1은 그대로 두되(4시간 안) VM 2를 잡기 전에 S1에 status "결정 요청"(기본값: VM 2를 잡지 않음, R9b 미완료로 보고) |
| 서버로 받기 | fold가 끝날 때마다 fold 가중치(약 33MB)와 조각을 `out/v15/R9b/`로(fetcher) |
| CPU | smoke(1코어, 약 1GB 아래), 평가 5회(각 약 1.5분, 0.5GB) |
| 디스크 | 서버에 약 0.2GB |

## 6. 평가와 미리 적는 해석

```bash
bash analysis_v15/R9b_h3m_seed3/run_eval.sh   # mean3.py 뒤 E1~E5 (서버, .venv, ntl_eval.py 판 md5 3606383a…)
```

| # | 후보 | 명령 꼬리 (`tools/eval/ntl_eval.py`) | 쓰임 |
|:-:|---|---|---|
| E1 | seed 2042 | `--cand s2042=out/v15/R9b/ntl_lora_v15r9b_s2042_oof.npz:oof --mode replace --slot lora` | 시드 흔들림 참고 |
| E2 | seed 2042 | `--cand s2042=…:oof --mode add --take lora --w 0.1,0.2,0.3` | 참고 |
| **E3** | **세 시드 평균** | `--cand mean3=out/v15/R9b/ntl_lora_v15r9b_mean3_oof.npz:oof --mode replace --slot lora` | **판정 ①** |
| E4 | 세 시드 평균 | `--cand mean3=…:oof --mode add --take lora --w 0.1,0.2,0.3` | 보고(nested 줄) |
| **E5** | **세 시드 평균 + clean3 X** | `--cand mean3=…:oof --mode replace --slot lora --xslot clean3=out/v15/R12/s_avg3/xenc_scores_clean_avg3.parquet` | **판정 ②** |

세 시드 평균 = seed 42(`out/v15/H3/oof.npz`), 1042(`out/v15/H3/s1042/oof.npz`), 2042(이 실행)의 원 로짓(온도 1)을 행마다 단순 평균한 것(test도 같게). 키 y·fold·ids·test_ids·labels가 셋 모두 같아야 합니다.

### 6.1 판정 규칙 (spec_v15.md "판정" 그대로, 결과 뒤 바꾸지 않음)

| 범주 | 조건 (E3은 ①, E5는 ②에 각각) |
|---|---|
| 채택 후보 | SK Δ ≥ +0.007 이고 95% 구간 아래 끝 > 0 |
| 묶음 후보(잡음 안) | 0 < SK Δ < +0.007, 또는 SK Δ ≥ +0.007이지만 구간 아래 끝 ≤ 0 (도구의 "규칙 적용" 줄과 같음) |
| 기각 | SK Δ ≤ 0 |

- ① 세 시드 평균 교체(E3)의 범주를 적습니다.
- ② 세 시드 평균 교체 + clean3 X(E5)의 범주를 적습니다. **②가 채택 후보이고 작은 묶음 경로 Δ > 0이면** "S1이 H3k 커널(세 시드 판)로 제출 결정 요청"이라고 적습니다. 제출은 이 세션이 하지 않습니다.
- E4는 도구의 nested 줄(fold 밖 SK로 몫을 고름, 0 포함)의 Δ를 같은 문턱에 대어 함께 적습니다(보고만).
- 함께 보고(판정에 안 씀): 고침·망침, f, 작은 묶음 경로 Δ, seed 2042 단독 OOF BA와 fold별 값, 세 시드 단독 BA, 시드 짝별 1순위 불일치율, REF 차이, E1·E2.
- +0.007보다 작은 Δ에는 "잡음 안"이라고 적습니다. 판정은 S1이 합니다.

## 7. 삭제 (판정 입력이 나온 뒤)

| 지우는 것 | 남기는 것 |
|---|---|
| smoke 폴더 `out/v15/R9b/smoke/`, 작업 폴더 `out/v15/R9b/work/`(실행 사본·임시 파일. 안의 `logs/pings.log`는 `vmlogs/`로 옮김), fetcher 임시 폴더 `out/v15/R9b/.tmp/` | fold 가중치 5개, 조각 5개, 합친 OOF, 세 시드 평균 npz, `--save` npz, 로그(`S2042.log`, `vmlogs/`, `fetch.log`), `r9b_gpu.json`, result.md |

이 실험에는 fold 중간 체크포인트가 없습니다(Stage 2는 체크포인트를 쓰지 않음, 이어 하기 단위는 fold 가중치 = 최종 가중치). H3m의 파일(`out/v15/H3/`)은 읽기만 하고 지우지 않습니다.

## 8. 개정: A100 우선, 시드 셋 한 번에 (사용자 지시 12-06, S1 msg_96624dda229b, GPU 실행 전·결과 없음)

S1이 전한 사용자 지시(`out/orchestration/user_decisions.md` 맨 위)로 아래를 바꿉니다. 4.2절 재현 점검 기준과 6.1절 판정 규칙의 숫자는 그대로입니다.

| 자리 | 1~7장 | 개정 |
|---|---|---|
| GPU | Colab T4 | **A100 우선, 거절이면 L4, 둘 다 거절이면 T4**(`colab new --gpu A100` → `L4` → `T4`, 시도마다 출력 원문을 `out/v15/R9b/work/logs/gpu_tries.log`에 남김) |
| 정밀도 | T4 fp16 + GradScaler | 실행 사본이 GPU를 보고 정함: A100(sm 8.0)·L4(sm 8.9)는 **bf16, 스케일러 없음 = H3m2와 같은 경로**, T4만 fp16 + GradScaler(3.1절) |
| 시드 | 2042 하나 | **2042 → 3042 → 4042를 한 프로세스에서 차례로**(시드마다 fold 0~4를 끝내고 합친 OOF `ntl_lora_v15r9b_s<seed>_oof.npz`를 쓴 뒤 다음 시드). VM이 끊겨도 끝난 시드는 온전합니다 |
| 재현 점검 | seed 42 fold 0, 108스텝 | 그대로(GPU 종류가 바뀌어도 같은 PC 로그 값, 같은 같음·가까움·다름 숫자) |
| 이어 하기 단위 | fold 가중치 | 그대로(Stage 2에는 체크포인트가 없고 fold 가중치 = 최종 가중치). fold 하나는 A100 약 8~11분, L4 약 18~22분(추정)이라 "30분 체크포인트" 조건을 fold 단위로 채웁니다. T4는 fold 하나가 약 30~39분(추정)이라 30분을 조금 넘을 수 있습니다 |
| STOP_H | VM 1 3.7 | 모든 GPU 종류에서 VM마다 3.7 그대로(VM 수명 미확인). VM 2부터는 min(3.7, 6.0 − 앞 VM 합 − 0.1) |
| GPU 승인 | 4시간 | **VM 합 6시간 안**. 다음 VM을 잡기 전에 남은 승인 시간이 준비 0.35시간 + fold 하나보다 적으면 잡지 않고, 그때까지 끝난 시드로 평가합니다 |
| 판정 구성 | 세 시드 평균 | **끝난 시드 전부의 평균**(42·1042 + 2042·3042·4042 중 5 fold가 다 끝난 것, 최소 셋 = 2042가 끝나야 함). 이름 `ntl_lora_v15r9b_mean<N>_oof.npz`(N = 시드 수), 스크립트 `mean_seeds.py`(`mean3.py`를 바꿈) |
| 순서 | R14 뒤 | 그대로 R14 뒤 |

시간 추정(추정, 아직 잰 적 없음): 준비 약 0.3시간 + REF 약 0.05~0.15시간 + 15 fold.
A100 fold 약 8~11분 → 합 약 2.4~3.2시간(VM 1개). L4 fold 약 18~22분 → 합 약 5.0~6.0시간(VM 2개, 6시간에 닿으면 4042가 빠질 수 있음).
T4 fold 약 30~39분 → 6시간 안에는 2042와 3042 일부까지(평가는 셋: 42·1042·2042).

판정 ①은 "N시드 평균 교체"(E3), ②는 "N시드 평균 교체 + clean3 X"(E5)로 6.1절 규칙을 그대로 씁니다. E1·E2는 새 시드마다 하나씩. 평가는 `run_eval.sh`가 끝난 시드를 스스로 찾습니다.

## 9. 결과 뒤 예외: REF 해시 다름을 "가까움"으로 보고 SEEDS로 이어 감 (S1 승인 msg_466e3c0e4df4, 2026-12-06)

이 절은 **재현 점검 결과를 본 뒤** 적은 것입니다(결과 뒤 예외). 6.1절 판정 규칙과 8장은 그대로입니다.

- VM 1(Colab L4, VM_START 1796492531 = 02:42:11 KST, bf16 = H3m2와 같은 정밀도)의 REF 결과(`out/v15/R9b/SEEDS_vm1_ref.log`):
  배치 순서 해시 `6b1cc8e8b94b`(PC `0738e837231b`) **다름** | 첫 갱신 grad norm 4.270e+00(PC 4.423e+00, 차이 3.46%) | 54스텝 손실 1.426(PC 1.431, −0.005) | 108스텝 1.353(PC 1.356, −0.003).
  4.2절 규칙으로는 "다름"(해시 다름)이라 `== R9b REF FAIL ==`로 멈췄습니다(seed 2042 학습 전).
- 토큰화는 PC와 같습니다(train 2,699행, 잘림 0, 최대 764토큰). 원인(추정): `make_batches`가 50배치 묶음 안에서 길이순 `np.argsort`(안정 정렬 아님)를 써서, 길이가 같은 지문의 순서가 numpy 판(VM 2.4.6, PC 2.5.5)·CPU에 따라 달라집니다. 손실이 0.005 안에서 맞으므로 베이스·어댑터·토큰화는 맞게 읽혔다고 봅니다.
- S1 결정 (b): 해시만 다른 것을 "가까움"으로 보고, 새 VM에서 `bootstrap.sh SEEDS`(REF 없음)로 seed 2042 → 3042 → 4042. A100 > L4 > T4, GPU 합 6시간 안(VM 1 시간 포함). 새 시드에는 맞출 PC 순서가 없어 이 차이는 다른 난수 순서와 같은 몫입니다(추정).
- 한계(result.md에 적음): **Colab의 배치 순서 ≠ PC의 배치 순서.** 같은 시드 번호라도 PC에서 돌리면 다른 순서가 됩니다. 시드 사이 비교(흔들림)에는 영향이 없습니다(추정).
- 실행 변경: fold 시작 조건의 필요 분을 GPU에 맞춰 넘깁니다(`R9B_FOLD_MIN`, REF가 없으면 이 값만 씀). L4 실측 1.613초/스텝 → 22분(= 1.613 × 540 ÷ 60 × 1.1 + 6). A100도 22분(더 빠를 것이라 넉넉함), T4는 50분.
