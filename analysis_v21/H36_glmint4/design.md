# v21-H36 design: GLM-5.3 INT4 층 스트리밍으로 V1 바꾸기 — CPU P0(결과 전 커밋)

- **R75 (실행 중 무게 · 바뀐 행)**: A(Av734p20) V1은 켜져 있습니다. 셀 31 `--hybrid-alpha 0.50` · `--max-cover 0.40`, ll_model W 1.5 · entropy_ref 0.5692, PB-115 머리(LR 0.55 + LGBM 셋 0.45), 실효 덮개 **0.243**(v21-H8 빠른 노드). 채점 런에서 V1이 바꾼 test 행 수는 볼 수 없습니다. 대신 ll_model `train_changed_in_sample` 0.156을 적습니다. 무게 0 · 바뀐 행 0이 아니므로 카드를 짓습니다.
- **R73 (닫힌 길 grep, HEAD 4f0e439)**: v21-H2(IQ4_XS **GGUF**를 A ntl-segrun에 넣기)는 `ntl.layer_start` 열쇠 i32로 막혀 닫힘(a66723e). 이 카드는 GGUF · ntl-segrun을 쓰지 않는 **PyTorch safetensors 층 스트림**(`glm_reader.py`)이라 같은 길이 아닙니다. v18-H7 #4(320토큰, 근거 엇갈림)와도 다릅니다(512토큰 + train · test 토큰 구간 일치). hypotheses_v20 · v21에서 "INT4 · 512 · 층 스트림" 닫힌 줄은 없습니다. 겹침: v21-H29 K1 대리(`proxy_k1_int4.py`, 0d97283)가 같은 공개 특징표로 대리를 잽니다. 이 카드는 (i) A의 실제 V1 손잡이(α 0.50) · 실제 덮개(장부로 정한 팔별 덮개), (ii) GLM 이진 BA, (iii) R76 형식 표 · V1 시간 장부, (iv) 본판 설계를 더합니다. H29 파일은 읽기만 합니다.
- **R76**: 형식 대조 표는 3장(결과 전에 채울 수 있는 칸은 이 커밋에, API 목록 결과는 result.md).
- T1 task_cac9cd453ff3, dispatch ctx_996a4aab6921, 12-13 05:2x KST. 근거 카드: R1 ② · R1-03(`out/orchestration/research/`).
- 비교 기준 줄(R18): **v21 = Av734p20(`ntl-v20-h19-av734p20` v1, LB 0.734)**. 대리 바탕 = B0 A 근사 OOF 2,699행(`analysis_v20/H20_sibclm/judge_h20.py` load_base, mean3, BA 0.6402).

## 1. 가설 한 줄

A의 V1(GLM-5.3 · Flash IQ3_XXS GGUF, ntl-segrun, test 160토큰 읽기인데 train 115열 중 61열은 384토큰)을 **GLM-5.3 INT4 g64 층 스트림 + Flash IQ3 512토큰(같은 29토큰 chat prefix · 같은 토큰 열)** 으로 바꾸면, PB-115 머리의 GLM 판별이 좋아지고(공개 3-way log loss 0.2096 → 0.1808) train · test 토큰 구간이 맞으며, V1 시간이 줄어 덮개가 늘어난다.

## 2. 바꾸는 요소 하나

V1 단계의 **우도 판독기와 그 train 특징표**만 바꿉니다(R51: 같은 PB-115 머리 · 같은 115열 · 같은 `compute_hybrid_delta` · 같은 출력 꼴 = 선택 행 18열 로그 확률 Δ). S10 · CLM · 결정 층은 그대로입니다.

## 3. P0 (서버 CPU, `nice -n 10`, 2코어, 약 30 ~ 40분)

스크립트 `analysis_v21/H36_glmint4/p0_int4.py`. A의 V1 모듈(`prefix_variant_stage.py`, A 셀 29를 그대로 `out/v21/H36/amods/`에 풀어 씀)의 `build_54_matrix` · `marginal_logodds` · `compute_hybrid_delta` · `match_temperature`를 부르고, PB-115 맞춤은 A `fit_and_predict_pb115`의 맞춤 부분(LR C 0.025 · LGBM 셋 seed 42 · 1042 · 2042, 0.55/0.45)을 같은 숫자로 옮깁니다. ramp(0.30 ~ 0.40 구간 +0.10)도 A 그대로입니다.

팔(모두 B0 5 fold로 PB-115를 다른 fold에 맞추고 남긴 fold를 읽음):

| 팔 | 맞춤 특징 | 읽기 특징 | 덮개(train 행 비율, GLM 질량 순) |
|---|---|---|---|
| **IQ3-A** (지금 A 흉내) | lumibee 115열(`out/v20/H5/pb115_public`) | teddybrown 160토큰 흔적으로 만든 115열(`paired_matrix`, H29와 같은 재료) | **0.243**(A 실효, H8) |
| **INT4** (이 카드) | `pb_train_int4_d9.parquet` 115열 | 같은 표(맞춤 = 읽기, 512토큰) | **c_int4**(아래 장부 규칙으로 결과 전에 계산) |
| 참고 IQ3-full | lumibee | lumibee | 0.243 |
| 참고 같은 덮개 | 위 두 주 팔을 덮개 0.243 · 0.40으로도 | | |
| 대조 섞음 | INT4 특징 행을 섞음(seed 1) | 같음 | c_int4 |

**c_int4 규칙(결과 전 고정)**: kirilltym 판 상수 그대로 `TOKEN_LIMIT 184,000`, 행 토큰 = min(n_tok, 512) + 1. test 행 수 N_te = 4,053(A 985글 / 0.243). train GLM 질량 순서로 행을 쌓아 (n_tok + 1)의 누적 × (N_te / 2,699) ≤ 184,000인 가장 큰 비율, 그리고 `--max-cover 0.40`과 9h 장부(4장)로 자름. 이 값은 특징표의 n_tok 열과 A 근사 질량으로만 정해지고 라벨을 보지 않습니다.

## 4. 판정 기준 (결과 전 숫자)

주 비교 = **INT4 팔 − IQ3-A 팔**의 18-way BA(A 근사 OOF 위에 V1 갱신 뒤 argmax), `judge_h20.paired`(프롬프트 묶음 bootstrap 2,000, f = (고침 + 망침) / 2,699, SD = √(f/2,699)).

- **교정 관문**(대리 유효성): IQ3-full 팔 3-way log loss(비GLM · glm-5.3 · flash, 18열 확률을 셋으로 합침) 0.2096 ± 0.010 **그리고** INT4 팔 0.1808 ± 0.010. 둘 중 하나라도 벗어나면 "대리 무효(미결)"로 적고 판정 입력을 내지 않습니다. 섞음 대조 Δ(vs 바탕) ≤ 0 이어야 합니다(아니면 무효).
- **P0 PASS**: 주 비교 Δ ≥ 2 SD ∧ 95 % 구간 아래 > 0 ∧ 고침 > 망침 × 1.3 ∧ **GLM 이진 BA Δ > 0**(참 라벨이 glm-5.3 · flash인 행에서 두 열 중 큰 쪽 argmax의 2-class BA, V1 갱신 전 PB-115 머리 출력 기준) ∧ 장부의 V1 덮개 c_int4 ≥ 0.20(R43).
- **묶음 후보**: 0 < Δ < 2 SD (관문 통과 시). R74대로 단독 LB 탐침 없음, "시간 카드"(H35 Kimi 자리)로만 남김.
- **기각**: Δ ≤ 0, 또는 c_int4 < 0.20.
- 보고만: 3-way log loss 둘, GLM 가족 AUC, 쌍 AUC, 덮개 같게 둔 Δ(0.243 · 0.40), GLM 두 클래스 재현율, 바뀐 행 수.
- 사후 선택 없음: W · α · 덮개 · 문턱은 이 문서 값 그대로.

## 5. R43 V1 시간 장부 (지금 iq3xxs 대비)

- 지금 A: V1 창 2.10h, 실효 덮개 0.243(985글), 상수 `V1_COST` Flash 638.4 s + 0.01172 s/행, GLM-5.3 1,325.7 s + 0.019489 s/행(160토큰).
- INT4 판(kirilltym 상수, 우리 노드 실측 없음 → (추정)): INT4 한 패스 `STREAM_PLAN` 1,450 s(토큰 184k, T4×2) + 맞춤 `FIT_RESERVE` 145 s + Flash IQ3 512토큰 1.25 × (638.4 + 0.01172 × Σ(n + 29)). P0 스크립트가 train 길이 분포로 이 합과 c_int4를 계산해 result.md에 적습니다. 창 2.10h보다 짧으면 남는 시간 = H35(Kimi) 자리.
- 덮개 R43 관문: c_int4 ≥ 0.20(위 4장).

## 6. R76 형식 대조 표 (A ntl-segrun 대 INT4 층 스트림)

| 항목 | A(지금 V1) | INT4 판 | 출처 |
|---|---|---|---|
| 가중치 | `tbn12321` GLM-5.3 · Flash IQ3_XXS GGUF 층 조각(segs) | `rameshln/ntl-glm53-int4-store` Kaggle Model, PyTorch, 변형 `int4-g64-p1..p6` 판 1, 405GB | R1 카드 · kirilltym `assets()` |
| 형식 | GGUF(`ntl.layer_start/end` u32 열쇠) | 층마다 `layer_XX.safetensors` 78개 + `top.safetensors`; routed expert int4 비대칭 g64(두 코드 1바이트, `::q` U8 · `::scale` F16 · `::zp` U8), router F32, 나머지 F16 | `glm_reader.py` 머리 주석 |
| 로더 | C++ `ntl-segrun`(llama.cpp 갈래) | 순수 PyTorch `glm_reader.py`(+ `stream_author.py`), transformers `modeling_glm_moe_dsa` 수식 | sidd pipeline-code v1 |
| 토크나이저 | GGUF 안 | `tokenizer.json` sha256 19e77364…(kirilltym 검사값) | sidd `glm53__tokenizer.json` 대조(이 커밋 전 확인: 일치) |
| prefix | A 판 prefix | 29토큰 chat prefix `glm_prefix_ids.txt` sha256 540e0987… | kirilltym DIGESTS(확인: 일치) |
| train 특징 | lumibee 115열(61열 384토큰) | `pb_train_int4_d9.parquet` 2,699 × 116, sha256 472a3a7b…(kirilltym DIGESTS와 일치), n_tok ≤ 512, `glm53:top5` 모두 1(top-1 표시) | 이 커밋 전 확인 |
| Flash | IQ3 GGUF 160토큰 | IQ3 GGUF(A와 같은 조각) 512토큰, INT4와 같은 토큰 열(`--locked-tokens`) — ntl-segrun에 `--locked-tokens` 인자가 A 판에 있는지는 확인 필요(본판 설계 몫) | kirilltym `flash_command` |

- CPU로 더 볼 것(P0와 함께, 받기 ≤ 2GB): `kaggle models instances versions files`로 6변형 파일 목록 · 크기(78층 + top 확인). 가중치 조각은 받지 않습니다(층 하나도 수 GB).

## 7. PASS면 본판 설계(이번 T1 몫, 코드 · push는 S1 판정 뒤)

Av734p20 사본에서 셀 28 ~ 31(V1)만 kirilltym `paired_read` 꼴로 바꾼 판을 설계합니다(R51 같은 출력 꼴 점검: 선택 행 집합 · 18열 Δ · `report.json` 키). 입력 슬롯: rameshln 6변형 + siddhant pipeline-code 1 = +7, A 47 → 54 > 50이라 죽은 입력 정리(R1-15) 또는 IQ3 GLM-5.3 조각 2개 제거가 같이 필요합니다(설계에서 셈).

## 8. 자원 · 외부 자료

- 서버 CPU ≤ 1h(`nice -n 10`, 2코어), GPU 0(P0), 받기 ≤ 2GB(파일 목록 API만), 제출 0. LightGBM은 H29 scratch에 깐 것을 PYTHONPATH로 읽기만 함(없으면 스크래치에 따로).
- 외부 자료: `siddhantrajhans/name-that-llm-pipeline-code` v1(Siddhant Rajhans, Apache-2.0, `pb_train_int4_d9.parquet` sha256 472a3a7b…, H29가 받은 사본 `out/v21/H29/ext/sidd/`), teddybrown414 `glm53-user-prefix-likelihood-ntl-train`(CC BY 4.0, H29 사본), lumibee PB-115(`out/v20/H5/pb115_public`, v20-H5 기록), kirilltym `lora-glm-exact-prompt-matching-in-2-18-sets`(Kirill Tymchishin, Apache-2.0, 12-12 17:01, 코드 읽기만). 본판 가중치: `rameshln/ntl-glm53-int4-store`(Ramesh Arvind, GLM-5.3 License, 판 1).
- 외부 가중치 칸: P0 없음(공개 특징표만). 본판 rameshln INT4.
