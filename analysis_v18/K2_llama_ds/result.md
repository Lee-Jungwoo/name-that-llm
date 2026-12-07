# 재는 일 v18-K2 결과: Llama-3.1-8B 공식 base를 우리 비공개 Kaggle 데이터셋으로

- 외부 가중치: `meta-llama/Llama-3.1-8B` Meta 공식 **base** 원본(HF revision `d04e592bb4f6aa9cfee91e2e20afa771667e1d4b`, v14-H46·v16-H5와 같음)만. 변환·양자화·남의 사본 없음. GPU 0, 제출 없음.
- 데이터셋: **`blkbeansoymilk/ntl-llama31-8b-base`** (비공개, `isPrivate: true` 확인, status ready 2026-12-07 16:52:29).
- 출처 사본: PC `/home/linux/jw/models/Llama-3.1-8B/` (v16-H5 `s2_download.py`가 12-06 19:27 받은 것). PC에서는 읽기만 했습니다(sha256은 `nice 19`·`ionice -c3`·코어 1개, 임시 폴더 `/home/linux/jw/tmp_k2`는 지움).

## 순서와 시간

| 단계 | 시각(12-07) | 내용 |
|---|---|---|
| PC sha256 | 16:26 ~ 16:3x | 13개 파일, `sha256_pc.txt` |
| rsync PC → 서버 | 16:27 ~ 약 16:39 | 15GB, `.cache/` 제외, `logs/rsync.log`. 시작 전 서버 디스크 남은 공간 29GB(문턱 25GB 위) |
| expq `q20261207-164027-874e` | 16:40:37 ~ 16:52:52 (12분 15초, RSS 0.05GB) | `upload_llama_ds.sh`: 대조 → NOTICE·메타데이터 → `kaggle datasets create`(파일 그대로, zip 없음) → ready → 파일 목록 → 서버 사본 지움. 로그 `logs/upload_llama_ds.log` |

## 대조 (로그 원문 "점검 통과: 13개 파일 HF 공식 etag·PC sha256과 같음")

- safetensors 4개: 서버 sha256 = HF LFS etag(PC `.cache/huggingface/download/*.metadata`, revision d04e592b) = PC sha256.
- 작은 파일 9개: git blob sha1 = HF etag, 서버 sha256 = PC sha256.
- Kaggle 파일 목록(`kaggle_files.txt`) 14개, 크기가 아래 표와 모두 같음.

| 파일 | 바이트 | sha256 |
|---|---:|---|
| model-00001-of-00004.safetensors | 4,976,698,672 | f8b9704ab09cdeb097aa4a0a24bca96f906eec36bad63ab495bc21475058601b |
| model-00002-of-00004.safetensors | 4,999,802,720 | c28b25e7541751056ee126627e007f8d4288319733285e9f7b17b9ff6eb313f0 |
| model-00003-of-00004.safetensors | 4,915,916,176 | d8e9504dd4e4a146d484c52a97584ec14dac92237c46b064934af67a85e7d383 |
| model-00004-of-00004.safetensors | 1,168,138,808 | e4486f35c040f683f7d790354f66c169c109eb9fa0954a4a35d7c458a108405d |
| model.safetensors.index.json | 23,950 | 146776fce3f6db1103aa6f249e65ee5544c5923ce6f971b092eee79aa6e5d37b |
| config.json | 826 | 54acfad3cffe057640904ca8a1e83525e6551c70c7a04c641f5a9eda0bbf64bd |
| generation_config.json | 185 | e645194d2dd27c86ed34a5a23f306c1a0fd79a42123c26551b7251c700a3379d |
| tokenizer.json | 9,085,658 | 76e48799b099d43365bd24ccd8ecc5aedac831718da780552f03b0a6eb4412aa |
| tokenizer_config.json | 50,500 | 8004530facf809ac432114de2a4dcc65fcb632da5ec16d666091aeb6a2ee444a |
| special_tokens_map.json | 73 | 462d91939dbc37178aa5a3eae7068d1990ccc92e09f288cc71f42cdf139d69cc |
| LICENSE | 7,627 | 64e1b2889b7892e6bbe7a7ed5bfe6ff793c61f9d584345f8f41cf9f5cb30a369 |
| USE_POLICY.md | 4,691 | a568f2ebc73cec3fd74ba2afd992d4e945a8c7a9d851f9b66163aac834b7b859 |
| README.md | 40,883 | 6615eaa410934067ed31834ab66285acb0dc2d0a36056771601dad47efce194a |
| NOTICE (우리가 씀) | 707 | f7ddf383cf3784907a8bf468f08c1d801d65151c03b6ac33395e3bd1d233430c |

## 라이선스 (Llama 3.1 Community License 1.b)

- i.A 라이선스 사본: 공식 `LICENSE` 그대로 동봉(+ `USE_POLICY.md`).
- i.B "Built with Llama": 데이터셋 부제("Built with Llama - official Meta Llama-3.1-8B base, unmodified")·설명 첫 줄·NOTICE.
- iii 귀속 문구: `NOTICE` 첫 줄 "Llama 3.1 is licensed under the Llama 3.1 Community License, Copyright © Meta Platforms, Inc. All Rights Reserved." 출처 revision과 "파일 바꾸지 않음"을 함께 적음.
- 비공개 데이터셋이라 공개 배포는 아닙니다. 이 데이터셋으로 학습한 모델을 배포하게 되면 1.b.i 끝 문장대로 이름 앞에 "Llama"를 붙여야 합니다(제출 커널 안 사용은 배포 아님, 추정).

## 남은 것 (R22·R9)

- Kaggle T4에서 이 데이터셋으로 Llama 앞 24층 nf4-fp16 추론이 되는지는 v16-H5 커널 카드에서 봅니다(여기서는 올리기까지). 커널 `dataset_sources`에 `blkbeansoymilk/ntl-llama31-8b-base` (우리 계정 것)를 넣으면 됩니다. 경로는 `/kaggle/input/ntl-llama31-8b-base/` 아래 파일 그대로(추정, Kaggle 새 마운트 규칙이면 `/kaggle/input/datasets/blkbeansoymilk/ntl-llama31-8b-base/`일 수 있음 — 커널에서 glob으로 찾을 것).

## 삭제함

- 서버 `out/v18/K2_llama_ds/llama31_8b_base/` 15GB(rsync 사본, ready 확인 뒤 스크립트가 지움), 빈 폴더 `out/v18/K2_llama_ds/`. 지운 뒤 서버 디스크 86%(남은 28GB).
- PC `/home/linux/jw/tmp_k2/`(sha256 임시 파일). PC 원본 `/home/linux/jw/models/Llama-3.1-8B`는 그대로(v16-H5가 씀).
