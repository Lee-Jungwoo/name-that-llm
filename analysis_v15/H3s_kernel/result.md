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

## 3. 커밋 실행 결과 (채움 예정)
