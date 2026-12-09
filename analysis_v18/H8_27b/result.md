# 실험 v18-H8 결과 (CPU 단계): Qwen3.8-27B 앞 32층 판독기 — 메타데이터·셈·코드·smoke. GPU 학습 전(S1 OK 대기)

- 설계: `design.md` **c8b7301**(결과 전, 셈 포함). S1 승인: msg_58b21b4b9578(post-trained 판으로 진행, GPU 상한 16h, N 32).
- GPU 0분. 판정 입력 없음(학습 전). 이 문서는 CPU 단계 결과만 적습니다. "(추정)"은 실측이 아닙니다.

## 1. 공식 가중치 확인 (`logs/hf_meta.log`, `hf_meta/meta.json`)

| 항목 | 값 |
|---|---|
| 판 | `Qwen/Qwen3.8-27B` **post-trained만**(Base 판 없음), revision 37561816e66b…, Apache-2.0, gated 아님, BF16 55.56GB(조각 18개), 11-07 |
| 구조 | Qwen3.5 VLM(`qwen3_5`), 언어 64층 = 16 x (Gated DeltaNet 3 + gated 전체 어텐션 1), hidden 5,120, FFN 17,408, KV 4헤드 x 256, 선형 QK 16 / V 48 헤드 x 128, 어휘 248,320 |
| 파라미터 (머리에서 셈) | 합 27,781,427,952 = 언어 층 24,353,196,544 + 임베딩 1.271B + lm_head 1.271B + 시각 0.461B + MTP 0.425B |
| 토크나이저 | pad `<|endoftext|>` 248044, BOS 없음, "\n\n" [271]. 토큰 길이 Qwen3과 거의 같음(train 최대 378, 풀 383 넘음 0.020%) |

## 2. 셈 (`logs/calc.log`, 추정) — design 4장 그대로

- **N 32(50%)**: A100 bf16 P3 최대 약 30.3GiB(한도 35.54), GPU 합 12.8 ~ 13.9h(fla 빠른 길) / 18.0h(torch 대체 길), VM 4개. 상한 16h(코드 14.0h).
- Kaggle T4 x 2 fp16: N 32만 들어감(임베딩 CPU + 토큰 예산 5,120, 장당 13.5 / 13.0GiB), 0.48 ~ 0.66초/행·fold, fold 3 x 4,000행 1.6 ~ 2.2h → q14v5 칸과 바꾸면 a 시간 중립 / b +0.4 ~ +0.95h.
- N 36은 A100 들어감(33.4) / T4 안 들어감, N 40은 P3 OOM. nf4 64층 Stage 1 25h+, L4 불가(N ≤ 20만).

## 3. 코드·smoke

| 파일 | 내용 |
|---|---|
| `make_h8x_run.py` → `train_h8x_run.py` | H11 2판(md5 b50e700c…)에서 문자열 바꾸기 15곳. 사본 md5 **188aa2364785d499ceea0036dac3172f** |
| `prep_text_ckpt.py` | 공식 VLM 조각 → 앞 N층 텍스트 몸통(키 접두 뗌, 텐서 바이트 md5 대조) |
| `colab/` | `make_colab.py`가 H11 도구에서 경로·이름만 바꿈 + `vm_get_base.py`(조각 1~9번만, sha256, prep) + `vm_setup.py`(transformers ≥ 5.24, fla, causal-conv1d) |
| `req/s4_request_main.md` | Colab 요청서(커밋만, 보내지 않음). `req/smoke_cpu.json`(expq) |

**CPU smoke 통과** (expq `v18_h8_smoke_cpu`, `logs/smoke_cpu.log`): PASS 18 / FAIL 0, 66.6분, 최대 RSS 2.16GB, 1코어.

| 경우 | 결과 |
|---|---|
| K | 작은 VLM 언어 키 꼴 = 공식 index 키 꼴(22종, 차이 없음), prep: 앞 32층·embed·norm만 426키, 텐서 바이트 md5 모두 같음, tokenizer.json sha256 = LFS |
| E | 예산 0.1h → BUDGET STOP(5). T2 Qwen3_5TextModel / qwen3_5_text / 원래 64 / 남김 32 / LoRA 104(q·k·v·o 각 8, in_proj_qkv·in_proj_z·out_proj 각 24) / 누락 0·남는 키 0 → True. T3 230,950행 md5 = H3m. 접두 248044·구분 [271]. 빠른 길 기록(서버 CPU: fla·causal_conv1d 없음 → torch 대체 길로 학습 경로가 돎) |
| P | R1′ 점 4 0.20 ≥ 0.14 계속, R23 점 5 0.60 ≥ 0.5307 계속, 발산 5번 계속, 5스텝 체크포인트 5/8 |
| X1 | R1′ 점 4 0.32 < 0.34 → CURVE STOP(6), gpu json(tag v18h8, keep 32, lr 1e-4, warmup 10%, 예산 14.0, given 없음) |
| X2 | R1′ 계속 뒤 R23 점 5 0.52 < 0.5307 → CURVE STOP(6) |
| D | 두 점 연속 오름 + 50% > 25%, 학습 EMA 오름 → 발산 CURVE STOP(6) |
| 공통 | P·X1·X2·D 배치 순서 해시 같음 a0f1ca360fbc, 재생성 사본 = 저장소 `train_h8x_run.py` |

## 4. 남은 일 (S1)

- GPU: R27(12-10 B0 Δ) 뒤 S1 OK면 `req/s4_request_main.md`를 S4에. 학습과 같은 때 R9 Kaggle 실측 커널(공식 가중치 + 무작위 머리, T4 x 2, 임베딩 CPU·예산 5,120)을 따로 만듦.
- 끝나면 design 7장 V1~V4로 판정 입력.

삭제함: out/v18/H8/smoke/ (259M, smoke 산출: 작은 모델·작업 폴더·실행 로그). 남김: out/v18/H8/tok/(공식 토크나이저 파일 23MB, smoke 재실행용)

## 5. R30 Kaggle 읽기 탐침 (12-08, T1 task_b02cb20cb227) — 통과

- 설계: design 11장 **b274c5c**(결과 전). GPU 0분. 로그: `logs/build_kds*.log`, `logs/upload_p3*.log`, 커널 출력 `out/v18/H8/probe_read_out/`(ntl-v18h8-probe-read v1, expq q20261208-182008-6fee).
- (a) 공식 Kaggle Models: qwen-lm 아래 Qwen3.8 없음(12-08 재조회). 개인 사본(dangkhoa2016 등)은 12-10 전 쓰지 않음.
- (b) 우리 비공개 몸통(공식 텐서 바이트 그대로, 원본 조각 sha256 = HF LFS, 텐서마다 쓴 뒤 다시 읽어 md5 같음):

| 조각 | 키 | 크기 | 올린 곳 | 올리기 |
|---|---|---|---|---|
| p1 | 107 (embed + 층 0~7, config·토크나이저) | 8.631GB | 데이터셋 blkbeansoymilk/ntl-qwen38-27b-t32-p1 | 13.5분(받기·뽑기 포함), ready |
| p2 | 159 (층 8~19) | 9.132GB | 데이터셋 blkbeansoymilk/ntl-qwen38-27b-t32-p2 | 12.8분, ready, 9파일 |
| p3 | 160 (층 20~31 + norm) | 9.132GB | Model blkbeansoymilk/ntl-qwen38-27b-t32/transformers/p3 v1 (READY 17:49, 9파일) → expq 허용 목록 밖이라 데이터셋 ntl-qwen38-27b-t32-p3로 다시 올림(S1 답) | — |

- 탐침 1차(CPU 커널, p1·p2 데이터셋 17.76GB, 커널 전체 252초). 입력은 gcsfuse(`/kaggle/input/datasets/<owner>/<slug>`), 컨테이너 시작 → 스크립트 1초.

| 파일 | 길 | MB/s (첫 읽기) | 첫 바이트 |
|---|---|---|---|
| p1-00001 2.121GB | safetensors mmap(get_tensor 전부) | 188.8 | 0.85초 |
| p1-00002 2.099GB | 64MB 순차 | 100.5 | 2.27초 |
| p1-00003 4.410GB | 4줄기 병렬(파일 하나) | 44.4 | — |
| p2-00001 2.099GB | safetensors mmap | 191.9 | 1.04초 |
| p2-00002 2.068GB | 64MB 순차 | 111.4 | 1.94초 |
| p2-00003~5 4.965GB | 4줄기 병렬 | 합 106.5 (벽시계 46.6초) | — |
| 같은 커널 두 번째 읽기 | 순차 | 110.8 / 111.2 (캐시 효과 없음) | — |

- **추정 첫 읽기 26.90GB: mmap 190.3MB/s → 2.4분, 순차 105.6MB/s → 4.2분, 병렬 64.2MB/s → 7.0분. 기준 ≤ 30분 통과**(design 11.4). 커널 경로 = 비공개 데이터셋 세 개(p1·p2·p3), `index_p*.json`을 합쳐 한 폴더(심볼릭 링크)로 from_pretrained.
- **탐침 2차(확인, 커널 입력 그대로: 데이터셋 p1·p2·p3 26.90GB 전부, ntl-v18h8-probe-read v2, expq q20261208-183929-1326)**: 스크립트가 26.90GB를 실제로 다 읽는 데 **2.4분**(143.4초). 처음 읽힌 p3: mmap 1238.7MB/s, 순차 166.3MB/s, 4줄기 병렬 합 201.9MB/s. p1·p2(두 번째 커널): mmap 1370.7·1578.0, 순차 245.9·321.6, 병렬 합 144.1·304.4MB/s. 추정 26.90GB: mmap 0.3분, 순차 2.0분, 병렬 2.2분. (로그의 "model (['p3'])" 줄은 이름표 잘못입니다. p3는 데이터셋입니다.)
- 붙는 경로가 둘로 갈립니다: p1·p2 `/kaggle/input/datasets/blkbeansoymilk/<slug>/`, p3 `/kaggle/input/<slug>/`. 추론 커널은 `/kaggle/input/**/index_p*.json`을 재귀로 찾아야 합니다(경로 고정 금지).
- 앞 기록(Mistral 14.5GB 73.6분, Llama 16GB 4.82h)과 크게 다른 까닭은 모릅니다. 그 둘은 GPU 커널 안에서 잰 값이었습니다(추정: 머신·마운트 차이). T4 추론 커널에서 첫 읽기를 다시 기록합니다.
- 고친 것(결과 전): `colab/vm_get_base.py`에 norm.weight가 든 16번 조각 추가(b274c5c). 없었으면 VM T0에서 prep 실패.
- 운영 기록: Kaggle CLI OAuth access token 12시간 만료 + kagglesdk 2.2.5가 만료 30분 뒤에야 갱신 → 16:52~ p2 올리기 실패, SDK refresh로 갱신(새 만료 12-09 04:54 KST). Model 인스턴스는 `externalBaseModelUrl`을 주면 `modelInstanceType` ExternalVariant여야 함(Unspecified면 종료 코드 0으로 거절), 파일 확인은 `models instances versions files <ref>/1`.

## 6. R9 Kaggle T4 추론 실측 (12-09) — 됨 (design 4.4·4.5)

- 1회(v1, 2.79h): GPU 커널에서 gcsfuse 위 from_pretrained가 2.49h 걸렸고, 임베딩 CPU 오프로드 탓에 OOM이 났습니다. 초/행은 없습니다.
- R30 GPU판 탐침: 같은 데이터셋 26.90GB 첫 읽기 1.9분(mmap 870MB/s). 따라서 원인은 읽기 방식입니다.
- 2회(v2, 20분): 지역 복사 131.7초 + 올리기 104.9초. fla 0.6705초/행·fold → test 4,000 x fold3 2.23h(6,000 3.35h). 장당 최대 할당 13.33/13.75GiB. 풀링 |h| 94.8(fp16 한계의 0.0014). NaN·inf 0. torch 대체 길 1.4245초/행.

## 7. 멈춤 상태 (12-09 10:3x, S1 msg_1ad0475e192c R20‴) — 학습 시작 전

**멈춤 R20‴**: Colab GPU가 08:55부터 거절(A100 13번 "Backend rejected … quota or entitlement")해 A100 본 학습은 **한 번도 시작하지 못했습니다**. S1이 다시 고를 때까지 멈춥니다.

- **체크포인트**: 없음. Colab에서 학습 단계까지 간 VM이 없어 서버 `out/v18/H8/work/`는 비어 있고, 이어 할 ckpt도 없습니다(처음부터 시작). 그래서 "삭제함"도 없습니다.
- **남은 GPU 셈**: 본 학습 A100 16h 예산(design 4·s4_request_main.md)을 한 시간도 쓰지 않았습니다. Kaggle 쿼터는 이번 주 R9에 약 3.2h를 썼습니다(1회 2.79h + GPU 탐침 0.05h + 2회 0.34h).
- **준비된 것 (그대로 다시 씀)**:
  - 학습 코드 `train_h8x_run.py` md5 188aa2364785d499ceea0036dac3172f. 요청서 `req/s4_request_main.md` md5 b638dc7ba232e2bb4cc63118f324ee57. Colab 도구 `colab/`(vm_get_base.py md5 67b6bab0c9121cfbfc66fdf5e28c83ad: 공식 rev 37561816 10조각 31.8GB, shard 16 포함).
  - Kaggle 몸통: 비공개 데이터셋 `blkbeansoymilk/ntl-qwen38-27b-t32-p1`·`-p2`·`-p3`(앞 32층 + embed + norm, 26.90GB). Model `blkbeansoymilk/ntl-qwen38-27b-t32/transformers/p3` v1은 안 씀(12-10 Model 경로 탐침용).
  - 추론 커널 원형: `kernel_r9/probe_r9.py`(v2, md5 2247ba24c7abbbf33e3131688f433db8). 제출 판에서 고칠 것은 design 4.5의 "메모리 남은 일".
- **이어 할 명령 (다시 고르면)**:
  1. 학습: S4에 `req/s4_request_main.md` 그대로 다시 줄 세움(A100만, 세션 이름 ntl-v18h8). VM 쪽은 그 파일의 "명령" 1)~3)(get_gpu.sh → fetcher.sh·pinger.sh → `bootstrap.sh main`, STOP_H 3.7)을 쓰고, VM이 바뀌면 `colab/README.md` 5장대로 같은 명령으로 잇습니다. 감시 줄: `out/v18/H8/main.log`, `vmlogs/chain.log`.
  2. 곡선 보고: 50%(R1′), 62.5%(R23 BA < 0.5307이면 멈춤), 끝.
  3. 평가: design 12장(R18 v19 기준; `analysis_v15/R6_8b_seed3/pair2.py`, 판독기 경로 H8=`out/v18/H8/oof.npz:oof`).
  4. 커널: design 4.5 경로(데이터셋 → `/kaggle/tmp` 복사 → from_pretrained, fla, fold 3). B′·C″ 묶음 제안은 12-10 뒤 S1에게.
