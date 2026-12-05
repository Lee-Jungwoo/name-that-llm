# 재는 일 v15-R15 설계: H3m(8B L18A) 넓힌 대리 추론을 Colab에서 nf4로 (A100 > L4 > T4)

작성: T1 "재는 일 v15-R15" (dispatch ctx_6bc7b39be99f, task_5d7903a26e43, 상위 S1 ctx_e33261833b1a), 2026-12-06 02:45 KST.
**결과 전에 커밋합니다.** 1 ~ 9장은 Colab 실행과 대리 값을 보기 전에 적었고 뒤에 바꾸지 않습니다. 결과는 10장 "결과 칸"과 `result.md`에 적습니다.
학습은 없습니다. **제출하지 않습니다.**

## 1. 한 줄과 바꾸는 것

- 한 줄: **H3m 어댑터 10개(시드 42·1042 × fold 0 ~ 4)를 PC 학습과 같은 nf4 몸통(계산 bf16)으로 Colab GPU에서 추론해, 검증 행에서 PC OOF를 재현하면(fold 모델마다 1순위 일치 ≥ 98%) 넓힌 대리 6,295행에서 "H3m 경로 − v15 경로"를 판정 입력으로 낸다.**
- 왜: H3m + clean3 X의 OOF Δ는 +0.0085 [−0.0052, +0.0226], 경로 +0.0121입니다. 제출 판단의 마지막 빈칸은 "H3m 교체가 대리(풀 밖 행)로 넘어가는가"입니다.
  - Kaggle H3k의 fp16 판은 PC nf4 OOF와 1순위 일치 0.8783이라 쓸 수 없었습니다(`analysis_v15/H3k_kernel/result.md` 0장).
  - nf4 판 커널 H3n은 Kaggle GPU 대기열에서 12-06 02:43까지 QUEUED입니다(`out/v15/H3n/watch.log`).
  - Colab은 bitsandbytes를 설치할 수 있고, PC와 같은 nf4 설정으로 올릴 수 있습니다.
- **바꾸는 것 하나: H3m 대리 로짓을 만드는 곳 Kaggle(H3k fp16 / H3n nf4 대기) → Colab nf4-bf16.** 블렌드·게이트·묶음 중심화·Sinkhorn·bootstrap은 서버에서 기존 코드 원문으로 계산합니다(4장).
- 학습한 가중치, 블렌드 가중치, OOF는 그대로입니다. H3m2(두 시드 평균 교체)의 OOF 판정(묶음 후보, SK +0.0041)은 다시 하지 않습니다.

## 2. 외부 가중치와 입력

| 종류 | 이름 | 출처 |
|---|---|---|
| 베이스 사전학습 모델 | `Qwen/Qwen3-8B-Base` revision `49e3418fbbbca6ecbdf9608b4d22e5a407081db4` | Qwen 공식 원본. VM이 Hugging Face에서 받고 safetensors 5개 sha256·config·tokenizer md5를 확인(R9b `vm_get_base.py`와 같은 값) |
| 우리 학습 가중치 | H3m 어댑터 10개 `out/v15/H3/run_main/ntl_lora_v15h3_fold{k}_s42.pt`, `out/v15/H3/s1042/ntl_lora_v15h3_fold{k}_s1042.pt` | 우리가 PC에서 학습. md5는 올리기 전과 VM에서 비교 |
| 코드 | bitsandbytes 0.50.2 (PyPI, PC와 같은 판) | VM에서 pip 설치. 안 되면 최신판(판을 로그에 적음) |
| 데이터 | train.csv 검증 행, 대리 6,295행 본문(`out/v14/H41/proxy/h41_proxy.parquet` 2,700 + `out/v15/R7/proxy/r7_proxy.parquet` 3,595) | 우리 파일 |

- **남이 학습한 가중치는 없습니다.** 다른 가중치도 없습니다.
- 서버 평가의 저장 로짓(n-gram, DeBERTa, 4B fold, 4B OOF, v15 게이트 뒤 값, 묶음)은 R7·B3k·H41 우리 커널 출력입니다. `analysis_v15/H3n_kernel/make_proxy_saved.py`의 사본으로 `out/v15/R15/proxy_ds/h3k_proxy_saved.npz`를 다시 만들고, md5가 H3n·H3k가 쓴 파일(4bd31110…)과 같은지 봅니다.

## 3. Colab에서 하는 일 (VM 1개, GPU 승인 3시간)

### 3.1 코드: 원문 그대로

- 실행 파일 `r15_infer.py`는 **`analysis_v15/H3_qwen8b_l24/train_h3.py`의 원문을 VM에서 읽어 필요한 정의만 exec**합니다. 식을 새로 쓰지 않습니다.
  - 대입문: `STRUCTS`, `STAGE_CFG`(stage main), `CFG`, `LABELS`, `TOK_STATS`, `TOK_CACHE`, `BAD_LOGITS`, 그리고 `CFG.update(...)` 세 줄.
  - 정의: `LoRALinear`, `add_lora`, `StyleClassifier`, `load_trunk`, `build_classifier`, `check_backbone_config`, `set_grad_ckpt`, `make_batches`, `tokenize_all`, `collate`, `predict_logits`, `load_lora`.
- 그래서 **BitsAndBytesConfig(nf4, double quant, 계산 bf16), 몸통 dtype bf16, 앞 18층(L18A), 깊이 풀링 [2, 4, 6, 9, 12, 15, 18], echo 입력(접두 + 지문 + "\n\n" + 지문, 사본당 383토큰), max_len 384, 추론 배치 16(길이순), bf16 autocast, gradient checkpointing 켬**이 PC 학습과 같습니다.
- 원문에서 바꾸는 줄은 하나입니다(문자열 치환, 실행 로그에 적음).
  - `build_classifier`의 `assert torch.cuda.get_device_capability(0)[0] >= 8, "H3은 bf16 GPU(3060)를 전제로 합니다."` → 지움.
  - T4(sm 7.5)도 **PC와 같은 bf16**으로 돌리려는 것입니다(T4에는 bf16 연산 장치가 없어 느림). H3k에서 fp16은 재현하지 못했습니다.
  - A100·L4(sm ≥ 8)에서는 이 줄이 원래도 통과합니다.
- 어댑터 확인: `load_lora`(원문: echo·구조·풀 방식 assert, 학습 파라미터 수)에 더해, 저장된 `seed`·`fold`와 cfg의 `keep_layers`, `depths`, `lora_targets`, `lora_r`, `lora_alpha`, `max_len`, `bos_id`, `pad_id`가 지금 CFG와 같은지 봅니다.
- T2(원문 `check_backbone_config`): Qwen3Model, hidden 4,096, 원래 36층, 남긴 18층, Linear4bit 126, LoRA 72, 학습 파라미터 8,241,170, 누락 키 0.

### 3.2 순서

| 단계 | 하는 일 |
|---|---|
| 준비 | bitsandbytes 설치, 베이스 16GB 받기·sha256, 판독기 올리기(T2) |
| fold 모델마다 | 순서는 fold 0(시드 42, 1042) → fold 1 → … → fold 4(H3k와 같음). 어댑터 md5 확인 → **검증 행**(그 fold 행 539 ~ 540개) → **대리 행**(3.3에서 정한 표본) → 파일 하나로 저장 |
| 재현 점검 | 검증 행마다 VM 안에서 PC OOF와 1순위 일치율·BA·로짓 최대 차이를 찍음(값은 서버에서 다시 계산, 4.1) |

- PC OOF: 시드 42 `out/v15/H3/oof.npz`, 시드 1042 `out/v15/H3/s1042/oof.npz`. 키 `oof`, `fold`, `ids`, `y`.
- 산출: fold 모델마다 `out/v15/R15/r15_s{seed}_f{k}.npz` (검증 로짓, 대리 로짓, 행 번호, 초).
  - 함께: `r15_plan.json`(표본 정하기), `R15.log`, `vmlogs/`.

### 3.3 대리 표본 크기 정하기 (H3n 4장과 같은 사다리)

1. 첫 fold 모델(시드 42 fold 0)의 검증 540행에서 행당 초 **r**(토큰화 포함, GPU 동기화 뒤)을 잽니다.
2. 예상 끝 시각: `P(N) = 경과 + [남은 fold 모델 9개 × (540 × r + 읽기 초) + fold 모델 10개 × N × r] / 3600`.
   - 경과는 VM_START부터 잽니다. 읽기 초는 첫 모델의 어댑터 읽기 시간입니다.
3. 사다리 **B 6,295행 → B1 5,400행(H41 2,700 + 새 행 단 1) → H41 2,700행**에서 `P(N) ≤ 2.80시간`인 첫 표본을 씁니다.
4. 셋 다 넘으면 **대리를 끄고** 검증 행만 합니다. 이 실행에서는 대리 값이 없습니다(S1이 다음을 정함).
5. 고른 표본은 `r15_plan.json`에 적고, 이어 하기 VM도 같은 표본을 씁니다.

예상(추정, 잰 값 아님): PC 3060 nf4-bf16 예측은 543행에 약 0.95분(0.105초/행)이었습니다.
fold 모델 10개 × (540 + 6,295)행 = 68,350행입니다.

| GPU | r (추정) | 대리 B 전부 (준비 0.25시간 포함) |
|---|:-:|:-:|
| A100 | 0.03 ~ 0.05 | 0.8 ~ 1.2시간 |
| L4 | 0.06 ~ 0.10 | 1.4 ~ 2.15시간 |
| T4 (bf16 흉내) | 0.2 ~ 0.5 | 넘음 → H41 또는 끔 |

어림: B는 r ≤ 약 0.13, B1은 r ≤ 약 0.15, H41은 r ≤ 약 0.28일 때 들어갑니다(경과 0.3시간, 읽기 15초 가정).

### 3.4 멈춤과 VM 안 점검

- **VM 멈춤 시각 STOP_AT = VM_START + 2.9시간.** fold 모델을 시작하기 전에 "지금 + 앞 fold 모델 평균 시간 > STOP_AT"이면 `== R15 STOP ==`로 멈춥니다.
- 이어 하기는 GPU 합이 3.0시간을 넘지 않을 때만입니다. 끝난 fold 모델 파일을 되돌려 놓아 다시 하지 않습니다.
- **VM 안 재현 조건:** 어떤 fold 모델의 검증 행 1순위 일치율이 0.98 미만이면, 그 뒤 fold 모델은 **대리를 끄고 검증 행만** 합니다(`R15 RECHECK LOW` 줄). 그 경우 대리 값은 판정에 쓰지 않으므로 GPU를 아낍니다.
- 끝 표시: `== R15 INFER DONE ==`. 실패 표시: `== R15 FAIL ==`, `== R15 BASE FAIL ==`.

## 4. 서버 평가 (CPU, 모델 없음)

### 4.1 재현 점검 — 미리 적는 조건

- `r15_eval.py`가 fold 모델마다 Colab 검증 로짓과 PC OOF(그 시드, 그 fold 행)를 비교합니다.
  - 적는 값: 1순위 일치율, 다른 행 수, fold BA(Colab 대 PC), 로짓 최대·평균 차이.
- **조건: 10개 fold 모델 모두 1순위 일치율 ≥ 0.98.** 하나라도 미만이면 대리 값을 판정에 쓰지 않습니다(참고로만 적음).
- 비교 기준: H3k fp16 0.8783, R5 같은 정밀도 0.9963 ~ 1.0000.

### 4.2 대리 경로 (R7·H3k 경로 함수 원문)

- 경로 계산은 H3n 커널 노트북 `kernel/ntl-v15-h3n.ipynb`(사본을 `ref/`에 둠)의 셀 원문을 exec합니다(H3k `local_check.py` 방식).
  - 쓰는 셀: 설정, 블렌드, 회사 게이트, 묶음 중심화, Sinkhorn, 요약 셀의 `h3k_gate_path`·`h3k_final_path`·`h3k_proxy_eval`.
  - 이 함수들은 R7 커널의 test 경로(게이트 → G2 중심화 → Sinkhorn)와 같은 식이고, H3k L3 점검에서 R7 저장 v15 경로를 서버에서 재현했습니다(1순위 다른 행 1 / 6,295).
- lora 자리:
  - v15 경로 = 저장된 4B fold 평균(온도·게이트 특화 분류기는 v15 OOF).
  - H3m 경로 = **Colab nf4 로짓의 시드별 fold 평균의 평균**(커널 `h3k_seed_mean`과 같은 식). 온도·게이트는 PC 두 시드 평균 OOF `out/v15/H3/s1042/oof_mean2.npz`.
- n-gram·DeBERTa 대리 로짓, 묶음은 두 경로가 같은 저장값을 씁니다.
- 두 경로를 **같은 서버에서** 계산하므로 paired 비교입니다. Kaggle과 서버의 scikit-learn 차이(H3k 10.2)는 두 경로에 같이 들어갑니다.
- 서버 v15 경로가 R7 저장 1순위와 다른 행 수를 적습니다. 0.2%(13행)를 넘으면 "배선 의심"으로 판정에 쓰지 않습니다.

### 4.3 판정 입력 — 미리 적는 해석

- 비교: 대리 표본에서 **H3m 경로 − v15 경로 ΔBA**.
  - bootstrap: `tools/eval/proxy_boot.py` `paired_group_boot`, R7의 고친 프롬프트 키, 2,000회, R7·H3k와 같은 난수.

| P(Δ > 0) | 해석 |
|---|---|
| ≥ 0.90 | **"H3m 교체가 대리로 넘어감"** |
| ≤ 0.10 | **"안 넘어감"** |
| 그 사이 | **"못 가림"** |

- 3.3에서 표본을 줄였으면 줄인 표본에서 같은 문턱을 씁니다(표본 이름·행 수를 함께 적음).
- 해 문턱(H3k와 같음, 기록): ΔBA ≤ −0.010이고 P ≤ 0.05.
- 함께 적는 값(참고): 부분별(H41 / 새 행), 게이트 뒤(후처리 전), 원래 키 민감도, 고침·망침, f.
- **S1의 다음 규칙(미리 적음, S1 결정):** "넘어감"이면 S1이 "H3m + X" 제출을 규칙 예외로 오케스트레이터에 결정 요청합니다(기본값: 제출하지 않음).
  - 제출 커널은 nf4 판이 Kaggle에서 돌아야 하므로 H3n 결과와 함께 봅니다. 이 세션은 제출 요청을 내지 않습니다.

### 4.4 "H3m + clean3 X" 구성 (보고만, 문턱 없음)

- `r15_xeval.py` = `analysis_v15/H3n_kernel/h3n_xeval.py` 사본입니다(입력 경로만 `out/v15/R15/eval`).
- X 점수: R12 대리 순서쌍 점수 세 시드(R8 s42, R11 s142, R12 s242) 평균.
- T: H3m2 교체 바탕의 전체 OOF T(R12 `full_T`와 같은 식). B3k 상수 T도 함께 적습니다.
- 빠진 순서쌍은 점수 0입니다. 표에 있는 비율이 90% 미만이면 "근사"라고 적습니다.
- 보고하는 비교:
  - (H3m + X) − v15
  - (H3m + X) − (v15 + X[clean3])
  - (H3m + X) − H3m
  - (v15 + X[clean3]) − v15: R12 ③ +0.0027과 ±0.0005 안이어야 하는 재현 점검(표본 B일 때)
- 4.1 조건이 안 되면 이 절도 참고값입니다.

### 4.5 그 밖에 적는 것 (참고)

- 단독 대리 BA: H3m nf4 fold 평균 대 4B fold 평균(표본 B 0.5294), H3k fp16 판 0.5387.
- 대리 행에서 Colab nf4 대 H3k fp16 로짓(`out/v15/H3k/kernel_out/h3k_proxy_logits.npz`)의 1순위 일치율.
- GPU 종류, 행당 초, VM 시간.

## 5. 실행 전 점검 (미리 적는 통과 기준)

| # | 점검 | 통과 기준 |
|---|---|---|
| C1 | CPU smoke: 작은 가짜 Qwen3(무작위, 저장소 밖)과 그 구조의 가짜 어댑터 4개로 `r15_infer.py`를 CPU에서 | 원문 정의 exec, 치환 1줄 적용 확인, 대리·검증 로짓 파일 4개, 이어 하기(파일 있으면 건너뜀), 표본 정하기 B / B1 / H41 / 끔 함수 값이 3.3 식과 같음, 멈춤 표시, VM 안 RECHECK LOW 경로 |
| C2 | 서버 평가 배선: H3k 커널의 fp16 대리 로짓 10개(`h3k_proxy_logits.npz`)를 Colab 출력 자리에 넣고 `r15_eval.py`를 끝까지 | H3m − v15 ΔBA가 H3k 커널 값 +0.0022와 ±0.002 안, H3m 경로 1순위가 커널 `pred_h3m`과 다른 행 ≤ 1%, 서버 v15 경로가 R7 저장값과 다른 행 ≤ 13 |
| C3 | 평가 재현: 검증 로짓 자리에 PC OOF를 넣으면 일치율 1.0000 | 10개 모두 1.0000 |
| C4 | 대리 저장 로짓 다시 만들기 | md5 = H3n·H3k 파일(4bd31110…) |

C1·C2는 1GB·5분을 넘을 수 있어 expq `cpu`로 냅니다.

## 6. 자원

| 자원 | 예상 |
|---|---|
| Colab GPU | VM 1개, **3시간 안**(STOP_AT = VM_START + 2.9시간). A100 약 1시간, L4 약 1.5 ~ 2.2시간(추정). T4면 표본을 줄일 가능성 큼 |
| VM 메모리 | GPU 약 6GiB(PC 추론, 배치 16), RAM 약 10GB, 디스크 약 17GB(추정) |
| 서버 CPU | smoke 2개 약 15분, 평가 약 10분, X 평가 약 10분. 합 1시간 안 |
| 받는 양 | fold 모델 파일 10개 × 약 0.5MB, 로그 |

## 7. 보고와 삭제

- 결과 `result.md`, `EXPERIMENTS.md` "재는 일 15-R15". 판정 입력 줄은 `r15_eval.py` 로그의 "판정 입력" 원문입니다.
- 삭제(결과 뒤): `out/v15/R15/smoke/`(CPU 점검 산출물, 가짜 모델), `out/v15/R15/proxy_ds/`(다시 만든 저장 로짓; R7·B3k 출력에서 다시 만들 수 있음). Colab 로짓 npz, 평가 출력, 로그는 남깁니다.
- 끝나면 `worker_done`(`--to dispatch:ctx_e33261833b1a`). 결정은 status "결정 요청: …"(첫 줄 기본값). ask는 쓰지 않습니다.
- H3n이 먼저 끝나 일치율 ≥ 98%를 내면 S1이 R15를 멈출 수 있습니다(그 전까지 진행).

## 8. 판정 틀과의 관계

- 이 일은 새 OOF가 없는 재는 일입니다. SK Δ·P0 틀은 해당하지 않습니다(H3m2 OOF 판정 = 묶음 후보 그대로).
- spec_v15 "OOF가 기준과 같은 가설"처럼 대리 test 경로 Δ·고침·망침을 판정 입력으로 냅니다. 판정은 S1이 합니다.

## 9. 미리 정한 예외 처리

- A100이 Bad Gateway면 L4, L4도 거절이면 T4(거절 문구는 `gpu_tries.log`).
- bitsandbytes 0.50.2 설치가 안 되면 최신판으로 하고 판을 적습니다. 재현 조건(4.1)이 그대로 판단합니다.
- T4에서 bf16 계산이 실패하면(예외) `== R15 FAIL ==`로 멈추고 S1에 알립니다. fp16으로 바꾸지 않습니다(H3k에서 재현 실패).

## 10. 결과 칸 (결과가 나오면 채움)

1 ~ 9장은 그대로 두고 여기에만 적습니다.

- 12-06 05:30 마감 (자세한 값은 `result.md`). VM 1 Colab T4(0.4475h): bf16 0.93초/행 → 3.3 사다리로 대리 끔. fold 모델 2개 PC OOF 일치 **0.9963 (s42 f0) / 0.9926 (s1042 f0)**, 나머지 8개 재지 않음 → 4.1 조건(10개 모두)은 2/10만 확인.
- 9장 밖 바뀐 것: 둘째 VM을 위해 표본 상한을 min(2.80, STOP_H − 0.1)로 하는 한 줄(05d30c6, STOP_H 2.9에서는 같음). S1이 VM 2(L4/A100) 승인 → 사용자 결정 U2(H3m 대리 판정 없이 제출)로 거둠.
- **판정 입력 없음**(6장의 ΔBA·"H3m + X"를 재지 않음).
