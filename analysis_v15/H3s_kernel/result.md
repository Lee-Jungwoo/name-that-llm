# v15-H3s 결과: H3m 제출 커널 두 판 (커밋 실행)

- 설계: `design.md` (커밋 c3da7b9, 결과 전). 제출은 S1이 합니다. LB 한 번으로 기각하지 않습니다(U2).

## 1. push 전 출처 (kernel-metadata.json 원문)

### (a) `kernel_a/kernel-metadata.json`
```json
{
  "id": "blkbeansoymilk/ntl-v15-h3s-a",
  "title": "ntl-v15-h3s-a",
  "code_file": "ntl-v15-h3s-a.ipynb",
  "language": "python",
  "kernel_type": "notebook",
  "is_private": true,
  "enable_gpu": true,
  "enable_tpu": false,
  "enable_internet": false,
  "keywords": [
    "gpu"
  ],
  "dataset_sources": [
    "blkbeansoymilk/ntl-open-pool-20261118",
    "blkbeansoymilk/ntl-deberta-v11h4",
    "blkbeansoymilk/ntl-v15-h3k-weights",
    "blkbeansoymilk/ntl-v15-h3s-xenc"
  ],
  "kernel_sources": [],
  "competition_sources": [
    "name-that-llm"
  ],
  "model_sources": [
    "qwen-lm/qwen-3/Transformers/8b-base/1"
  ],
  "docker_image": "gcr.io/kaggle-private-byod/python@sha256:de153e6d303881930c51286216393d56f56b26458d0661350305a1e8144eea01",
  "machine_shape": "NvidiaTeslaT4"
}
```

### (b) `kernel_b/kernel-metadata.json`
```json
{
  "id": "blkbeansoymilk/ntl-v15-h3s-b",
  "title": "ntl-v15-h3s-b",
  "code_file": "ntl-v15-h3s-b.ipynb",
  "language": "python",
  "kernel_type": "notebook",
  "is_private": true,
  "enable_gpu": true,
  "enable_tpu": false,
  "enable_internet": false,
  "keywords": [
    "gpu"
  ],
  "dataset_sources": [
    "blkbeansoymilk/ntl-open-pool-20261118",
    "blkbeansoymilk/ntl-lora-weights-v9-fullpool",
    "blkbeansoymilk/ntl-deberta-v11h4",
    "blkbeansoymilk/ntl-v15-h3k-weights"
  ],
  "kernel_sources": [],
  "competition_sources": [
    "name-that-llm"
  ],
  "model_sources": [
    "qwen-lm/qwen-3/Transformers/4b-base/1",
    "qwen-lm/qwen-3/Transformers/8b-base/1"
  ],
  "docker_image": "gcr.io/kaggle-private-byod/python@sha256:de153e6d303881930c51286216393d56f56b26458d0661350305a1e8144eea01",
  "machine_shape": "NvidiaTeslaT4"
}
```

- 데이터셋은 모두 우리 계정(blkbeansoymilk)이고, 모델은 Qwen 공식 원본(8b-base, (b)는 4b-base도)뿐입니다. kernel_sources는 비어 있습니다. 남이 학습한 가중치는 없습니다.

## 2. push 전 점검 (design.md 5장)

- S1 `logs/make_h3s_kernel.log`: v15 대비 바뀐 코드 셀 (a) [8, 10, 16, 18, 19, 22] + 새 셀 4개(X 셀 3개 = B3k 셀 29·30·31 원문), (b) [8, 10, 16, 22, 24] + 새 셀 4개. assert 통과.
- S2 `logs/select_h3s.log`: 기준 v15 SK 0.644584 재현. (a) SK 0.653863 (Δ +0.0093), (b) SK 0.648675 (add.log w 0.3 줄과 같음).
- S3 ~ S5 CPU 점검: (a) `logs/smoke_cpu_a.log` 20개 PASS (17.6분), (b) `logs/smoke_cpu_b.log` 16개 PASS (23.2분), FAIL 0. (b′) 1회차 `logs/smoke_cpu_b2_run1.log` 15 / 16 (B2-1은 점검 조건 잘못: CPU에서 빌드 이름이 둘 다 cpu라 덮어써짐. 커널은 bf16으로 다시 올렸고 s42 로짓 = A와 같음을 확인), 2회차 `logs/smoke_cpu_b2.log` 16개 모두 PASS.
  - expq는 두 작업을 "failed"로 표시했습니다. 점검 F가 일부러 GPU 1 스레드를 실패시키고, 커널이 그 스레드의 추적(Traceback)을 로그에 찍기 때문입니다. 종료 코드 0, `== SMOKE a 끝 ==`·`== SMOKE b 끝 ==`.
  - (a) D3: 채점 재실행 길(240행)에서 X 슬롯 뒤 test_lp = 따로 계산한 세 시드 평균 점수를 h22lib에 넣은 값 (최대 차이 0.0, X 7개).
  - (a) 첫 실행 `v15_h3s_smoke_a`는 점검 도구의 준비 순서 잘못(DeBERTa 정의보다 판독기 셀을 먼저 실행해야 함)으로 14초 만에 멈췄고, 고쳐서 `v15_h3s_smoke_a-2`로 다시 돌렸습니다. 커널 노트북은 바뀌지 않았습니다.

## 3. 커밋 실행 결과

### (a) `blkbeansoymilk/ntl-v15-h3s-a` 버전 1 (expq `v15_h3s_commit_a`, 06:52 ~ 07:37, 출력 `out/v15/H3s/kernel_out_a/`)
- 끝: `== H3S DONE ==`, Traceback 0, 알림 0. 커밋 실행 42.7분(n-gram 28.8 + 모델 읽기 2.0 + H3m 9.7 + DeBERTa 0.5 + X 0.8 + 요약 0.9).
- nf4 사전 점검: cuda:0·cuda:1 모두 통과(bitsandbytes 0.50.2, torch 2.11.0+cu130, T4 capability 7.5, 계산 bf16, 풀어 곱한 값과 차이 0).
- 판독기: GPU마다 nf4-bf16, Linear4bit 126, 학습 파라미터 8,241,170, 누락 키 0, GPU 할당 2.87GiB. 최대 6.5 / 6.7GiB.
- fold 5개 모두(GPU 0: 0·2·4, GPU 1: 1·3), 건너뜀 0. 어댑터 md5는 로그에 있음.
- **검증 행 다시 계산** (GPU마다 첫 fold, 두 GPU 동시): fold 0(GPU 0) 1순위 일치 **0.9963**(다른 행 2, BA 0.6056, PC 0.6093), fold 1(GPU 1) **0.9963**(다른 행 2, BA 0.6148 = PC). 로짓 최대 차이 0.085. R15 Colab 값(0.9963)과 같음.
- **커널 안 OOF 점검**: 블렌드 0.646092 / 게이트 뒤 0.650167 (기대 0.649796) / SK(X 없이) 0.649796 / X 뒤 0.653490 (기대 0.653120) / SK **0.653863 (기대 0.653863)**. 차이 최대 0.00037 → 맞음(허용 0.0005). 커널 안 전체 OOF T = 설정 값.
- 교차 인코더 세 시드(42·142·242) 읽기 48초. 공개 test 3행이라 X 슬롯 0개.
- **숨은 test 시간 예상**: H3m 1.03 ~ 1.04초/행·모델(두 GPU 동시, 검증 행 실측) → H3m 4,000행 3.47시간, 6,000행 5.21시간. 커널 전체는 n-gram 0.48시간과 DeBERTa·X 약 0.3시간(추정)을 더해 약 4.3 / 6.0시간 < 9시간.
- submission.parquet (3, 2), md5 61550c3142fa8b51081b164fd5dceab0. 1순위 claude-sonnet-5 / gpt-5.5 / gemini-3.1-pro-preview.
- S1에 status msg_5b76fe486c17로 알림. 제출은 S1.

### (b) 더하기 판
- S1 msg_cc253b769be4로 거둠. expq `v15_h3s_commit_b`는 시작 전 취소, Kaggle push 없음.

### (b′) `blkbeansoymilk/ntl-v15-h3s-b2` 버전 1
- 끝: `== H3S DONE ==`, Traceback 0, 알림 0. 커밋 실행 37.6분(n-gram 28.6 + 4B·DeBERTa 4.7 + fp16 모델 읽기 1.5 + fp16 검증 1.2 + H3m 0.1 + X 0.7 + 요약 0.9). expq `v15_h3s_commit_b2` 07:31 ~ 08:11, 출력 `out/v15/H3s/kernel_out_b2/`.
- nf4 사전 점검 두 GPU 통과(bf16). 판독기 nf4-fp16 두 장(Linear4bit 126, 학습 파라미터 8,241,170, 누락 키 0, GPU 할당 2.87GiB, 최대 5.0GiB).
- **계산 dtype 고르기**: fp16 검증 행 540행씩(두 GPU 동시) PC 조각과 1순위 일치 GPU 0 s42 fold 0 **0.9944**(다른 행 3, BA 0.6093 = PC), GPU 1 s1042 fold 0 **0.9963**(다른 행 2, BA 0.6074 = PC), 로짓 최대 차이 0.079 → 기준 0.98 통과 → **fp16 구성 ii(두 시드 fold 10개)**. 기준과 여유 +0.014.
- 모델 10개 모두(GPU 0 = s42 다섯, GPU 1 = s1042 다섯), 건너뜀 0. H3m OOF `ntl_lora_v15h3m_mean2_oof.npz` md5 2cc4d44e (단독 BA 0.6172).
- LoRA 자리 = 판독기 앙상블 4B 0.2 / H3m 0.8 (온도 4B 1, H3m 1), 게이트 입력 mix.
- **커널 안 OOF 점검**: 블렌드 0.652023 / 게이트 뒤 0.652399 (기대 0.652028) / SK(X 없이) 0.653134 / X 뒤 0.658690 (기대 0.658320) / SK **0.659055 (기대 0.659055 = E1 (iv-ii))**. 차이 최대 0.00037 → 맞음. X T = 설정 값.
- **속도**: nf4 계산 fp16 0.12 ~ 0.13초/행·모델(두 GPU 동시) = bf16(1.04, (a) 실측)의 약 1/8. 숨은 test 예상: H3m(GPU마다 5모델) 4,000행 0.71시간 / 6,000행 1.07시간, 커널 전체 약 2.1 / 2.8시간(n-gram 0.48 + 4B 6모델 0.6 ~ 0.9 + DeBERTa·X, 추정).
- submission.parquet (3, 2), md5 61550c3142fa8b51081b164fd5dceab0 ((a)와 같은 1순위).
- S1에 status msg_b8c65b51367a로 알림. 제출은 S1(09:00 KST 뒤).
- 출처 원문(`kernel_b2/kernel-metadata.json`). push 전에 result.md에 옮기지 못했고 push 뒤에 옮깁니다(내용은 생성기가 우리 계정·Qwen 공식만 assert, expq 출처 대조 통과):
```json
{
  "id": "blkbeansoymilk/ntl-v15-h3s-b2",
  "title": "ntl-v15-h3s-b2",
  "code_file": "ntl-v15-h3s-b2.ipynb",
  "language": "python",
  "kernel_type": "notebook",
  "is_private": true,
  "enable_gpu": true,
  "enable_tpu": false,
  "enable_internet": false,
  "keywords": [
    "gpu"
  ],
  "dataset_sources": [
    "blkbeansoymilk/ntl-open-pool-20261118",
    "blkbeansoymilk/ntl-lora-weights-v9-fullpool",
    "blkbeansoymilk/ntl-deberta-v11h4",
    "blkbeansoymilk/ntl-v15-h3k-weights",
    "blkbeansoymilk/ntl-v15-h3s-xenc"
  ],
  "kernel_sources": [],
  "competition_sources": [
    "name-that-llm"
  ],
  "model_sources": [
    "qwen-lm/qwen-3/Transformers/4b-base/1",
    "qwen-lm/qwen-3/Transformers/8b-base/1"
  ],
  "docker_image": "gcr.io/kaggle-private-byod/python@sha256:de153e6d303881930c51286216393d56f56b26458d0661350305a1e8144eea01",
  "machine_shape": "NvidiaTeslaT4"
}
```

### (b″) `blkbeansoymilk/ntl-v15-h3s-b3` 버전 1 (expq `v15_h3s_commit_b3-3`, 12-06 23:2x ~ 12-07 00:01, 출력 `out/v15/H3s/kernel_out_b3/`)
- 앞의 두 번(`v15_h3s_commit_b3`, `-2`)은 고정 docker_image 때문에 Kaggle QUEUED에서 멈췄습니다. 출력이 없음을 확인하고 지웠고, 4b장에 적었습니다. 세 번째는 docker_image 없이(최신 기본 이미지) 돌았습니다. 환경은 torch 2.11.0+cu130, transformers 5.20.2로 (b′)와 같습니다.
- 끝: `== H3S DONE ==`. expq 기준 40분 25초, 커널 38.7분이 걸렸습니다.
  - 구간: n-gram 28.1 + 4B·DeBERTa 5.0 + H3m 읽기·검증 2.4 + H3m 0.1 + H9 읽기·검증 1.5 + H9 0.1 + 게이트·X 0.7 + 요약 0.9분.
- bitsandbytes 0.50.2 wheel은 설치 종료 코드 0이었습니다. nf4 사전 점검은 두 GPU 모두 통과했습니다(풀어 곱한 값과 최대 차이 0).
- **H3m fp16 검증** (540행씩): 결과가 (b′)와 같습니다. 기준 0.98을 통과해 fp16으로 갔고, H3m 모델 10개를 모두 썼습니다(건너뜀 0).
  - GPU 0 s42 fold 0: 일치 0.9944, BA 0.6093 = PC.
  - GPU 1 s1042 fold 0: 일치 0.9963, BA 0.6074 = PC.
- **H9 fp16 검증** (양자화 없음, 540행씩, Colab bf16 OOF 조각과 비교): 기준 0.98을 통과했고 여유는 +0.011입니다. 끝 예상은 0.87시간(예산 8.0)으로 → **H9 씀**. 5 fold 모두 썼고(GPU 0 = 0·2·4, GPU 1 = 1·3), 건너뜀 0입니다.
  - GPU 0 fold 0: 1순위 일치 **0.9926** (다른 행 4), BA 0.6296 (bf16 0.6259).
  - GPU 1 fold 1: 일치 **0.9907** (다른 행 5), BA 0.6278 (bf16 0.6222).
  - 로짓 최대 차이 0.088이고, 0으로 바꾼 행은 0입니다.
  - GPU 할당은 7.68GiB, 최대 9.8GiB였습니다.
  - H9 OOF `ntl_lora_v15h9_oof.npz` md5 4475e068 (단독 BA 0.6227). 어댑터 md5는 4b장의 데이터셋 표와 같습니다.
- **고른 구성 ii_h9**: LoRA 자리 = 4B / H3m 두 시드 fold 10개 평균 / H9 fold 5개 평균 = **같은 가중 1/3씩** (온도 모두 1), 게이트 입력 mix, clean3 X. X의 T {gem 1.5, glm 1.0, fg53 5.0, fgfl 2.0}은 설정 값과 같습니다.
- **커널 안 OOF 점검**:

  | | 커널 | 기대 |
  |---|---|---|
  | 블렌드 | 0.647194 | 0.647194 |
  | 게이트 뒤 | 0.652016 | 0.652386 |
  | SK(X 없이) | 0.653130 | 0.652759 |
  | X 뒤 | 0.660532 | 0.660902 |
  | SK | **0.662016** | 0.661646 = E1 같은 가중 + X 0.6616 |

  - 차이 최대 0.00037 ≤ 0.0005 → 맞음.
  - 차이 0.00037은 (a)·(b′)와 같은 크기입니다. 게이트 단계에서 생기는 알려진 한 행 차이로, 커널 게이트 구현이 서버 ntl_eval과 이 크기만큼 다릅니다.
  - X 슬롯: 389개 가운데 343개를 썼습니다.
- **숨은 test 예상**: H9 추론은 4,000행 0.46시간 / 6,000행 0.69시간(커널 측정)입니다. (b′) 약 2.1 / 2.8시간에 더하면 **약 2.6 / 3.5시간**(추정)으로, 9시간 한도 안입니다.
- 산출 md5: submission.parquet 61550c3142fa8b51081b164fd5dceab0 ((a)·(b′)와 같은 1순위, 3행), h3s_report.json 29927e09, h3s_test_logits.npz cde84a7b, h3s_h9_test_logits.npz 5bdcff75.
- 제출은 S1이 합니다(남은 횟수는 S1이 확인).

## 4. 제출과 LB (제출은 S1)
- (a) ref **59411119** (S1, 12-06 07:38): public LB **0.618**. 채점이 약 4.3시간 걸렸고, 숨은 test 예상 4.3 ~ 6.0시간 안입니다.
- (b′) ref **59413321** (S1, 12-06 09:01): public LB **0.619**. 채점은 2시간 안팎에 끝났습니다.
- 출처는 `kaggle competitions submissions name-that-llm`(12-06 11:59 KST)입니다.

| 판 | 커널 안 OOF SK (Δ v15) | public LB (Δ v15 0.615) |
|---|---|---|
| v15 (기준) | 0.6446 | 0.615 |
| B3k (8B budget-A 넷째 분기 + X) | — | 0.613 |
| (a) H3m 교체 + clean3 X | 0.6539 (+0.0093) | **0.618** (+0.003) |
| (b′) 4B 0.2 / H3m2 0.8 + clean3 X | 0.6591 (+0.0145) | **0.619** (+0.004) |
| (b″) 4B / H3m2 / H9 같은 가중 1/3 + clean3 X | 0.6620 (+0.0174; 서버 0.6616 +0.0171) | (S1 제출 대기) |

- 두 판 모두 v15보다 위이고, 순서는 OOF와 같습니다((b′) > (a)). 다만 LB 이득은 OOF Δ의 1/3 ~ 1/4입니다.
- 두 판의 차이 0.001은 public 행 수로 볼 때 noise 안입니다.
- 판정은 S1이 합니다. LB 한 번으로 기각하지 않습니다(U2).
- (b′)를 (b″)(+ H9, design.md 9장)의 바탕으로 씁니다.

## 4b. (b″) 4B + H3m2 + H9 같은 가중 1/3 + clean3 X (S1 msg_ad5f6b3e12bf)
### 가중을 고른 방식
- E1 next(`e1_next_4B_H3m2_H9_x.log`)의 nested 가중 + X는 SK 0.6550(+0.0104)이었습니다. 이 값은 (b′) 0.659055보다 낮습니다.
- 고르기가 없는 같은 가중 1/3 + X는 SK **0.6616**(+0.0171 [+0.0056, +0.0285] P 0.997, 작은 묶음 경로 +0.0176)이었습니다.
- S1이 같은 가중 1/3 판으로 정했습니다.
- `select_h3s_b3.py --w 1/3`(로그 `logs/select_h3s_b3.log`)으로 E1 같은 가중 줄 SK 0.6616과 같은 값을 다시 얻었습니다. 대체 구성 i_h9(H3m seed 42)는 0.6594입니다.

### 짝 차이 (`run_pair_b3.sh`, 두 구성 모두 `--readers-w` 고정, 프롬프트 150개 paired bootstrap)
| 비교 | Δ SK [95%] | P | fold | 고침 / 망침 |
|---|---|---|---|---|
| (b″) − (b′) | +0.0026 [−0.0067, +0.0119] | 0.701 | 4/5 | 63 / 56 (다른 지문 176) |
| (b″) − V11 | +0.0171 [+0.0056, +0.0285] | 0.997 | 4/5 | 133 / 87 |
| (b′) − V11 | +0.0145 [+0.0019, +0.0278] | 0.989 | 3/5 | 142 / 103 |

### H9 데이터셋 `blkbeansoymilk/ntl-v15-h9-weights` (비공개, 우리가 Colab에서 학습한 H9)
- 어댑터 5개 모두 키 160개, 파라미터 8,241,170, seed 42, fold가 맞았습니다. OOF는 ids·y·fold·labels를 대조했습니다(`logs/upload_h9_ds.log`).
- 처음 한 번은 `.venv`에 torch가 없어 0초에 실패했습니다. 점검 단계를 `out/v11/H4/smoke/venv`로 바꿔 다시 올렸습니다.

```
7f47df6b2c6cb3009bb5acc07819a4f3  ntl_lora_v15h9_fold0_s42.pt
897ece20bdc7022d65506e23ace52864  ntl_lora_v15h9_fold1_s42.pt
01615cfbae12c5ff1172ea9464e4c94b  ntl_lora_v15h9_fold2_s42.pt
5cf1ca61a2478485e5d7a6708d3a75b8  ntl_lora_v15h9_fold3_s42.pt
908089c46af6bb7df988991edb86605b  ntl_lora_v15h9_fold4_s42.pt
4475e068c1a13ede65f566b83f7c58fd  ntl_lora_v15h9_oof.npz
```

### push 전 출처 `kernel_b3/kernel-metadata.json` (원문)
```json
{
  "id": "blkbeansoymilk/ntl-v15-h3s-b3",
  "title": "ntl-v15-h3s-b3",
  "code_file": "ntl-v15-h3s-b3.ipynb",
  "language": "python",
  "kernel_type": "notebook",
  "is_private": true,
  "enable_gpu": true,
  "enable_tpu": false,
  "enable_internet": false,
  "keywords": [
    "gpu"
  ],
  "dataset_sources": [
    "blkbeansoymilk/ntl-open-pool-20261118",
    "blkbeansoymilk/ntl-lora-weights-v9-fullpool",
    "blkbeansoymilk/ntl-deberta-v11h4",
    "blkbeansoymilk/ntl-v15-h3k-weights",
    "blkbeansoymilk/ntl-v15-h3s-xenc",
    "blkbeansoymilk/ntl-v15-h9-weights"
  ],
  "kernel_sources": [],
  "competition_sources": [
    "name-that-llm"
  ],
  "model_sources": [
    "qwen-lm/qwen-3/Transformers/4b-base/1",
    "qwen-lm/qwen-3/Transformers/8b-base/1"
  ],
  "machine_shape": "NvidiaTeslaT4"
}
```
- dataset_sources는 모두 우리 계정(blkbeansoymilk)입니다. model_sources는 Kaggle 공식 Qwen3 4B·8B Base뿐이고, kernel_sources는 없습니다.
- **docker_image 줄을 뺐습니다(S1 msg_4388d18c34c4, 2026-12-06 23시).** 처음에는 (a)·(b′)와 같은 이미지(`gcr.io/kaggle-private-byod/python@sha256:de153e6d…`)를 고정해 push했습니다. 그런데 expq `v15_h3s_commit_b3`, `v15_h3s_commit_b3-2` 두 번 모두 Kaggle에서 QUEUED로 멈췄습니다.
  - R14 탐침 결과, 같은 이미지를 고정한 탐침은 7분 넘게 QUEUED였고, 고정하지 않은 탐침은 바로 RUNNING이었습니다.
  - 그래서 두 번 다 출력이 없는 것을 확인하고 취소한 뒤 `kaggle kernels delete`로 지웠습니다. 그다음 같은 코드(md5 fd956e59)를 최신 기본 이미지로 `v15_h3s_commit_b3-3`에 다시 넣었습니다.
  - 환경이 바뀐 영향은 커널 안 점검이 잡습니다: bitsandbytes wheel 설치·nf4 사전 점검, H3m·H9 fp16 검증 행 일치 ≥ 98%, 커널 안 OOF 재현.

### push 전 CPU 점검 (`logs/smoke_cpu_b3.log`, expq `v15_h3s_smoke_b3`, 24분 52초)
- W1~W4, A1~A6, H9-1~H9-5, F9, D1~D2 모두 PASS했습니다. W4는 진짜 H9 어댑터 5개를 커널이 보는 키·cfg·seed·fold와 대조했습니다.
- H9을 못 쓰는 다섯 길(일치 미달, 시간 초과, 어댑터 없음, H3m bf16 대체 뒤 i_h9, 몸통 올리기 실패)과 H9 GPU 1 스레드 실패 뒤 이어 돌리기도 확인했습니다.
- 커널 md5는 fd956e59b28c134e5afde9fd6f6fa12c입니다(`logs/make_h3s_b3.log`).

## 5. 배운 것
- **T4에서 nf4 계산 fp16이 bf16보다 약 8배 빠르고(0.12 대 1.04초/행·모델), PC bf16 학습 OOF와 1순위 일치는 0.994 ~ 0.996**입니다(bf16 0.9963과 거의 같음). T4 커널에서 nf4 어댑터를 쓸 때는 fp16 계산이 기본값이 될 만합니다. 양자화 없는 fp16(H3k)은 0.878이었으므로 일치를 만드는 것은 nf4 양자화입니다.
- T4 두 장에 fold 모델을 스레드로 나누면(GPU마다 모델 하나) 두 GPU가 동시에 같은 속도로 돕니다((a) 1.03 / 1.04초/행). bitsandbytes 0.50.2는 cuda:1에서도 문제없었습니다.

## 삭제함
- `out/v15/H3s/smoke_a`(70MB), `smoke_b`(49MB), `smoke_b2`(78MB), `out/v15/H3s/xds`(2.5GB, 교차 인코더 하드 링크 — 원본 `out/v15/R8·R11·R12/weights/`는 남김), H3n의 `out/v15/H3n/smoke`(56MB), `out/v15/H3n/proxy_ds`(4.4MB). 커널 출력 `kernel_out_a`·`kernel_out_b2`와 로그는 남김.
- (b″): `out/v15/H3s/smoke_b3`(86MB, 점검 통과 뒤), `out/v15/H3s/h9ds`(158MB, H9 데이터셋 하드 링크 — 데이터셋 ready 확인 뒤, 원본 `out/v15/H9/`는 남김).
