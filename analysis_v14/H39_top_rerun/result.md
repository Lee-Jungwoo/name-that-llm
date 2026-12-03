# 실험 14-H39 결과: 공개 0.730 노트북을 그대로 다시 돌려 같은 LB에서 잼

작성: S3 "v14 실험 H39"(ctx_a99a915a8150), 2026-12-04. 설계 `design.md`(7장 판정 기준, 7.5 해석 띠는 채점 전 커밋 4245c23). 조사 `p00.md`, 요소 비교 `p1_elements.md`.

## 1. 판정 (design 7장)

| 항목 | 값 |
|---|---|
| L (재실행 Public LB) | **0.726** (제출 ref 59301878) |
| C (주장 점수) | 0.730 (R1 제목 "0.730", 그 점수를 낸 것은 작성자의 V22) |
| v11 Public LB | 0.610 |
| v15 Public LB (지금 기준, 1회 값) | 0.615 (ref 59304215) |
| L − 0.610 (v11 대비) | **+0.116** |
| L − 0.615 (v15 대비) | **+0.111** |
| \|L − C\| | 0.004 |

- **7.1 거리 실재 여부: "거리 실재"** (L 0.726 ≥ 0.640, v11과의 차 L − 0.610 = +0.116).
- **7.2 공개 점수 재현 여부: "재현됨"** (|L − C| = 0.004 ≤ 0.005).
  - 받은 버전은 v34이고 0.730은 V22의 값입니다. v34는 GPT 형제 보정을 더한 판이며, 같은 작성자의 V25는 0.723, V26은 0.725였습니다(p00.md 4장). 0.004 차이는 이 버전 차이와 계정 차이 안에 있습니다. 공개 기록에서 다른 계정 사본은 −0.002가 두 번, 같은 코드를 다시 돌리면 ±0.002였습니다(goodpjw2008). 이 설명은 추정입니다.
- **7.3 후보 요소**: `p1_elements.md` 5.3 표와 5.4(v15 개정 반영). 아래 4장에 요약했습니다.

### 7.5 해석 띠 (v15 개정, 채점 전 커밋 4245c23)
`tools/workflow/mde.py --f <f> --run-sd 0.002 --lb-delta 0.111` (출력 `out/v14/H39/mde_lb.txt`). f는 추정이고, 재실행 OOF가 없어서 고침·망침을 셀 수 없습니다.

| f (추정) | LB 차이 SD | +2 SD | L − 0.615 = +0.111은 |
|---|---|---|---|
| 0.15 | 0.0099 | +0.020 | +11.2 SD |
| 0.25 | 0.0127 | +0.025 | +8.8 SD |
| 0.35 | 0.0149 | +0.030 | +7.4 SD |

- 띠 판정: L − 0.615 = +0.111 ≥ +0.030 → **"v15와 차이 있음"**. 가장 넓은 f에서도 +7.4 SD입니다. 7.1의 D-실재 문턱(0.640)은 미리 정한 대로 썼습니다.

## 2. 실행 기록

| 항목 | 값 |
|---|---|
| 다시 돌린 노트북 (R1) | `lightningv08/0-730-qwen3-8-27b-pb115-54-feature-glm-vote` v34 (작성자 lightningv08, 투표 209) |
| 우리 비공개 사본 | `blkbeansoymilk/ntl-v14-h39-rerun` **v1** (is_private true, 공개하지 않음) |
| 바꾼 것 | 셀 0개(`logs/check_copy.log`: 37 → 38셀, 앞 코드 셀 sha256 같음). 끝에 정리·완료 표시 셀 1개만 붙임. 메타데이터는 id·title·code_file·is_private를 바꾸고 id_no를 뺌. 입력·가속기(T4×2)·인터넷(끔)·docker_image는 원본 그대로 |
| 대체(R2) 사용 | 안 함(R1 성공) |
| expq 작업 | 커널 `v14-H39-rerun-R1`: 접수 12-03 16:59, push 18:24, 끝 21:29(done). 제출 `v14-H39-submit`: 21:31 |
| 저장(commit) 실행 | 노트북 실행 약 28초(커널 로그 마지막 시각 27.8s). `FAST_COMMIT` 짧은 경로(입력 36개 장착 확인 + CPU SVC 미리보기)로 submission.parquet 3행을 씀. Traceback 없음 |
| push → 완료 확인 사이 3시간 5분 | 노트북은 28초였으므로 나머지는 Kaggle 쪽 대기와 상태 조회로 봄(추정). 20:24~20:49에 `kernels status` 조회가 6번 실패했고("…It can also occur if the notebook is private."), 그 뒤 다시 조회되어 COMPLETE를 확인함 |
| 채점(숨은 test 전체 파이프라인) 실행 | 제출 12-03 21:31 KST → 12-04 05:02 KST 점검에서 COMPLETE. 10분 간격으로 확인했으므로 **7시간 31분 이하**. 노트북 자체 마감은 8.8시간(`V1_DEADLINE_H`) |
| GPU 시간 | 우리 주간 할당에서 쓴 것은 저장 실행 1회(수 분 이하, 추정)와 채점 실행 1회(≤ 7.5시간, Kaggle 채점 실행이 주간 할당에 들어가는지는 미확인). 9시간 승인 범위 안 |
| 제출 | **1회**, ref **59301878**, 메시지 "v14-H39 diagnostic rerun of lightningv08/0-730-qwen3-8-27b-pb115-54-feature-glm-vote (unmodified, private copy)". 그날 남은 제출 3회 |
| 제출 전 확인 | 커널 COMPLETE, 두 로그에 Traceback 0, submission 3행·열 `id`,`model`, 18개 라벨 안, id가 test.csv와 같음, check_copy 바뀐 셀 0 |

## 3. 출처와 라이선스

- 노트북: lightningv08 "0.730 Qwen3-8/27B PB115 54-feature GLM vote" v34, https://www.kaggle.com/code/lightningv08/0-730-qwen3-8-27b-pb115-54-feature-glm-vote . 라이선스는 Kaggle 노트북 기본 Apache 2.0이고, 노트북에 다른 표기는 없습니다. 원문은 `out/v14/H39/pull/`, `out/v14/H39/kernel/`에만 두었고 커밋하지 않았습니다.
- 입력: 데이터셋 27개, 커널 출력 10개, 모델 9개. 목록과 라이선스는 `p00.md` 3장(E2)과 6장에 있습니다.
  - 커널 출력 버전: lucasboesen 7개 v1, `vnton37nguyn/ntl-train-lora-qwen25-instyle` v2, `estopadilla/ntl-glm-likelihood-train` v6, `estopadilla/ntl-glm-prefix-ab` v2.
  - 대부분 Apache 2.0 / MIT / CC BY 4.0 / CC BY-SA 4.0 / CC0입니다. unknown·other인 것: `jinghengwu/ntl-*-iq3xxs-segs` 3개(GLM 가중치 조각), `bbucxi/qwen35-9b-safetensors`, `lightningv08/ntl-olmo2-native24-final-inference-assets`, `dhruvtibarewal/nlm-enc-v5`·`nlm-offline-wheels`, `josephadamski91/ntl-atlas-qwen3-8b-v1`, `nuridudak/ntl-q14-lora(-v4)`, `kirilltym/ntl-spectral-style-heads-paired-4404`.
  - 모델: Qwen 계열 Apache 2.0, `alexchilton/llama-3-1-8b-base` "Other"(Llama 3.1 Community License로 추정).
  - 명시적으로 금지하는 라이선스는 없었습니다.
- 공개 분해 LB Δ의 출처: goodpjw2008 'Paired LB Ablations' v12, alexchilton 'What Moved the Board' v12, dhananjayk2609 'Style Fingerprints' v31, mzishran v22 (p00.md 5장).

## 4. P1 요약 (`p1_elements.md`)

- 5.1 같은 지표로 맞추기: **해당 없음.** R1은 train OOF를 내지 않습니다(셀 8 검증 코드는 어느 실행에서도 돌지 않음).
- 0.726과 우리 0.615의 차(+0.111)는 한 요소가 아니라 **분기 수와 크기**에서 옵니다. R1은 우리 3분기 대신 분기가 약 10개입니다.
  - L24 판독기 5개: Qwen3-14B/8B, Llama-3.1-8B, Qwen2.5-14B LoRA.
  - DeBERTa-v3-large.
  - Qwen3-Embedding-8B native 전문가 몫 0.40.
  - Qwen3.8-27B GSQ.
  - GLM-5.3·Flash 토큰 우도.
  - 후처리는 형제 잔차, Sibling Odds, 타이포그래피 불변식, 임베딩 묶음 twin 중심화, Sinkhorn입니다.
  - 공개 계단 Δ: Teach More +0.033, two-stage LoRA +0.023, nlm-v27 +0.012, GLM 우도 +0.010, native +0.007, 타이포그래피 +0.006, 형제 잔차 +0.005.
- **v14-H28 판정과 어긋나는 사실**: `jinghengwu/ntl-glm53-iq3xxs-segs`는 GLM-5.3 IQ3_XXS 가중치 조각(합 396 GB)입니다. 공개 노트북은 층 조각을 차례로 GPU에 올려 T4×2에서 실제로 우도를 셉니다. 그래서 "제출 경로 없음"이라는 근거는 기술적으로 틀렸습니다. 다만 사용자 결정(공개 가중치 불허) 때문에 결론(쓰지 않음)은 그대로입니다.
- 버그·조건 차이: 코드 비교로 v11 버그라 할 만한 것은 찾지 못했습니다.
- **H40 후보 상위 3개 (v15 개정 반영, 공개 가중치 없이, p1_elements.md 5.4)**:
  1. Qwen3-8B 기본 가중치를 앞 24층만 남긴 L24 LoRA 판독기를 우리가 5-fold 학습. 공개 판독기 앙상블의 대안이고 공개 Δ는 +0.012입니다. WSL 긴 학습 줄 대상입니다.
  2. 후처리 묶음 후보: 타이포그래피 불변식 + 형제 잔차·Sibling Odds + 임베딩 묶음 twin 중심화. 공개 Δ 합은 약 +0.011이고 CPU로 됩니다. 하나씩은 문턱 +0.007 아래입니다.
  3. Qwen3-Embedding-8B 기본 가중치 위에 우리 5-fold 헤드. 공개 Δ는 +0.007(경계)입니다.
  - 공개 가중치가 필요한 후보는 "공개 가중치 필요 — 사용자 불허"로 표시했습니다: 공개 L24 어댑터, GLM GGUF 우도, native 전문가 가중치, GSQ 27B.
  - "원 사전학습 모델을 받아 우리가 학습"을 허용으로 본 것은 v11(Qwen3-4B)과 같은 방식이라는 해석입니다. S1이 확인해 주세요.

## 5. S1에게 넘길 것 (7.4, 판정에 쓰지 않음)

- L > 0.610이므로 "R1 출력과 v11(v15)을 섞는 판"을 **별도 가설로 제안만** 합니다(S1이 정함). 다만 R1은 공개 가중치(어댑터·GLM 조각·native·GSQ)에 기대고 있어, 사용자 결정(공개 가중치 불허) 아래에서는 띄울 수 없다고 봅니다.
- 이 제출 0.726이 우리 계정의 최고 Public LB가 되었습니다. **최종 제출 두 개 고르기(Private LB용)는 이 가설 밖**이며 S1·사용자가 정할 일입니다. 남의 노트북을 그대로 돌린 것이므로, 최종 선택에 넣을지는 대회 규칙(공개 노트북 사용 허용 여부)과 사용자 결정(공개 가중치 불허)을 함께 놓고 판단해야 합니다.
- v14 LB 후보 규칙(G2 test 경로 Δ̄ > 0, P7 ≥ −0.003)은 이 제출에 적용하지 않았습니다. 진단 목적의 S1 사전 승인 제출입니다.
- `analysis_v15/lb_calibration.md`에 넣을 한 줄입니다(다른 세션 파일이라 직접 쓰지 않았습니다):
  `59301878 | 기준 v15 0.615 (v11 0.610) | 공개 노트북 R1 v34를 그대로(우리 파이프라인 아님) | 검증 Δ 없음(OOF 없음) | 작은 묶음 경로 Δ 없음 | 고침·망침 알 수 없음 | f 0.15~0.35 추정 | 예상 SD 0.0099~0.0149 | 띠 +2 SD = +0.020~+0.030 (design 7.5, 4245c23) | LB Δ +0.111 | +7.4~+11.2 SD`

## 6. 디스크

`du -sh out/v14/H39/*` (판정 뒤, 2026-12-04):

| 경로 | 크기 | 처리 |
|---|---|---|
| `out/v14/H39/pull/` | 8.3M | 남김(공개 노트북 원문 26개. p1_elements.md 셀 번호의 근거이고, `tools/workflow/mde.py` 설명이 이 폴더를 인용함). 삭제 후보 |
| `out/v14/H39/kernel/` | 328K | 남김(제출한 사본 그대로). 삭제 후보 |
| `out/v14/H39/rerun_out/` | 244K | 남김(커널 출력, 규칙상 남김) |
| `out/v14/H39/p00_list.txt`, `p00_survey.json`, `p00_table.md`, `p00_versions.tsv`, `mde_lb.txt` | 80K·96K·8K·4K·4K | 남김(조사 결과 기록) |

- **삭제함** (spec_v15 "삭제", 이 구조가 만든 캐시·임시 파일):
  - `out/v14/H39/meta/`: 417,375 B, 파일 188개(데이터셋·커널 메타데이터 내려받은 캐시. 다시 받을 수 있음).
  - `out/v14/H39/union_ds.txt` 1,502 B, `union_k.txt` 427 B, `union_m.txt` 388 B.
  - `out/v14/H39/pull_refs.txt` 1,127 B, `version_refs.txt` 1,554 B.
  - 합 약 0.42 MB. 지우기 전에 이 폴더를 읽는 프로세스가 없음을 확인했습니다.
- 데이터셋·모델 파일은 받지 않았습니다. 디스크 여유는 25 GB로 그대로입니다.
