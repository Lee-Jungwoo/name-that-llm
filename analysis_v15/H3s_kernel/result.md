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
- S3 ~ S5 CPU 점검: (a) `logs/smoke_cpu_a.log` 20개 PASS (17.6분), (b) `logs/smoke_cpu_b.log` 16개 PASS (23.2분), FAIL 0.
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

### (b′) `blkbeansoymilk/ntl-v15-h3s-b2` 버전 1 (채움 예정)
