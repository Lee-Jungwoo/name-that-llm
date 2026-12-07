# v18-H6 목록: 공개 0.730 계열 구성 요소·입력·라이선스 (12-08 06 ~ 07시 조회)

작성: T1 "실험 v18-H6". 조회만 했습니다(`kaggle kernels pull -m`, `datasets metadata`·`files`, `kernels files`·`status`, `models instances get`). 가중치·데이터 파일은 받지 않았습니다. 원자료 `out/v18/H6/`(커밋 안 함): `list_date.txt`(최근 실행 60개), `pull/`(노트북 18판, 코드+메타데이터), `sources.json`(입력 49개 메타데이터), `assets_listing.txt`(lightningv08 assets·L24 어댑터 파일 목록). 도구 `survey_sources.py`, `sources_table.py`, 로그 `logs/survey_sources.log`.

## 1. 어떤 노트북을 봤나

| 노트북 | 받은 판 | 주장 점수(제목·첫 셀) | 바꾼 것(0.730 원본 대비) | 메모 |
|---|---|---|---|---|
| **lightningv08/0-730-qwen3-8-27b-pb115-54-feature-glm-vote** | 최신 + **CLI 버전 22** | 0.730 = V22(작성자) | V22 = mathleteutd V8 + 독립 GLM 형제 투표 | **후보 A 원본**(design 6.1). 투표 333. 최신판 = V22 + GPT 형제 보정(Qwen 동의 조건, H39가 돌린 v34 계열 → 0.726) |
| mathleteutd/name-that-llm-glm-queue-ramp-from-alpha-0-50 | 버전 8 | 0.730 | dennis6886 GLM 큐 램프 + alpha 0.50 | 대부분 포크의 줄기. 메타데이터에 빈 slug 3개(철회된 jamesliebel mirror) → 그대로 못 돌림 |
| kozykappa/0-730-glm-queue-ramp-curly-free-glm-queue | 최신 + 버전 25 | 0.730 | v25: 굽은 따옴표 없는 글은 GLM 큐에서 뺌 / 최신: Sinkhorn 0.30 → 0.35 | **대체 A′**. jinghengwu 원본 GLM 조각 |
| areebbb/0-730-the-model-lineup | 최신 | 0.730 | mathleteutd V8 + 입력 점검 셀(jinghengwu 원본으로 바꿈) | 대조군 노트북. goodpjw2008: 0.728 코드 → 다른 계정 사본 0.726 |
| ozertuu/0-730-residual-sibling-gating-pb115-hybrid | 최신(v114) | 0.731+(목표치, 검증 문구 없음) | PB-115 C 0.020, LGB5, alpha 0.50→0.62, Sinkhorn 0.35 | 첫 셀에 시간 몫: GSQ-27B 5400초 먼저, native Q8 7.15h 가드 |
| dennis6886/glm-user-prefix-guarded-fable-return · name-that-llm-glm-review-and-sibling-odds | 최신 | 0.730(보조 GLM 투표 0.15판, 같은 계정 기준 0.729) | 형제 odds 상한 ±2.5, 보조 GLM 형제 투표 0.20(탐침) | 고정 docker 이미지 |
| flexonafft/ntl-kiro-reproduction-residual-after-glm | 최신(v57) | 0.730(v49) | Gemini 프롬프트 이웃 투표 | |
| haomingyang0629/ntl-0734-verbatim-20261207 · jane96ss/ntl734-compens | 최신 | 제목 "0734"·"734"(본문은 0.730 램프 + 따옴표 마스크, 첫 실행 0.729라는 areebbb 메모) | 따옴표 마스크 둘째 판 | 0.734 근거 없음 |
| shoryakumarmishra/ntl-rebuild-kozykappa-0-731exp-credited | 최신 | "0.731exp" | 형제 odds 문턱 0.8 → 0.6 | |
| mzishran/name-that-llm-the-actual-challenger | 최신 | V11 0.730, V4 목표 0.731 | 타이포그래피 충돌 보정 | |
| zangty/ntl724a-nshare25-a50 | 최신 | 0.724 | native 몫 0.25, PB-115 18-class marginal | |
| dhruvtibarewal/nlm-v27 · name-that-llm-fully-reproducible, lucasboesen/name-that-llm-train-lora24-s7 | 최신 | nlm-v27 계열 0.651(alexchilton 표) | — | L24 어댑터 학습 코드: fold = 프롬프트 정렬 → `RandomState(0)` 섞기 → i % 5 (B0 근거, 3장) |

- 12개 최신판 모두 **같은 입력 46개**(데이터셋 27 + 커널 출력 10 + 모델 9)를 씁니다. GLM 조각만 jinghengwu 원본(7개) 또는 tbn12321 mirror2(5개)로 갈립니다. 공개 노트북 중 검증된 최고 점수는 0.730이고, 0.731 ~ 0.734는 제목·목표치뿐입니다. 비공개 LB 상위는 0.78 ~ 0.83(12-08 07시 `competitions leaderboard`)입니다.

## 2. 구성 요소 표 (후보 A = lightningv08 V22 기준, 셀 번호는 그 노트북)

| 단계 | 요소 | 공개 slug (Kaggle) | 크기 | 라이선스 | 커널 시간 몫 | 공개 단독 점수·몫 | 우리와 겹침 |
|---|---|---|---|---|---|---|---|
| Stage 1 판독기 | q14v5: Qwen3-14B-Base 앞 27층 L24 LoRA, fold 5 + 전체 어댑터, w 3.0 | `dhruvtibarewal/nlm-l24-adapters-v5` (+ 모델 `qwen-lm/qwen-3/Transformers/14b-base/1`) | 2.59 GB(어댑터 셋 합) | MIT | Stage 1 전체 ≤ 7.0h(`RUN_LIMIT_S`, native까지) | 몫 = 가중 3.0 / 합 10.5. 단독 미공개. nlm-v27 계열 도입 +0.012(0.639 → 0.651, AC 36) | **겹침: 우리 H11 = 같은 백본 앞 27층**(풀링·머리·데이터 다름). H11 단독 OOF 0.6376 |
| | q8v5: Qwen3-8B-Base 앞 24층, w 2.0 | 같은 데이터셋 (+ `qwen-3/…/8b-base/1`) | (위에 포함) | MIT | | 가중 2.0 | **겹침: 우리 H9 = 같은 백본 앞 18층**. H9 단독 0.6227 |
| | ll8v5: Llama-3.1-8B 앞 24층, w 1.0 | 같은 데이터셋 (+ `alexchilton/llama-3-1-8b-base/Transformers/default/1`) | (위에 포함) | MIT / 모델 Llama 3.1 Community | | 가중 1.0 | 우리 v16-H5 Llama(PC) 계열 |
| | n14b_clean: Qwen3-14B 어댑터 둘(nuridudak v4 0.72 + nishantdahal lora_qwen3_14b 0.28), w 2.5 | `nuridudak/ntl-q14-lora-v4`, `nishantdahal/ntl-handwriting-blend` | 0.18 + 1.28 GB | other / CC BY-SA 4.0 | | nishantdahal 14B 앞 27층 **단독 0.611**(5-fold, 프롬프트 나눔, 데이터셋 설명) | 같은 백본·같은 27층 |
| | q25_14: Qwen2.5-14B 앞 32층, w 1.0 | `nishantdahal/ntl-handwriting-blend` (+ `qwen-lm/qwen2.5/Transformers/14b/1`) | (위에 포함) | CC BY-SA 4.0 | | 단독 0.569 | 없음 |
| | DeBERTa-v3-large(전체 미세조정), w 1.0 | `nishantdahal/ntl-handwriting-blend` | (위에 포함) | CC BY-SA 4.0 | | 단독 0.546 | 우리 v11-H4 DeBERTa(단독 비슷, 추정) |
| | prefit 코어(SVC4·TF-IDF·distort, 가중 0), Open Pool v13 190,588행 | `lightningv08/ntl-olmo2-native24-final-inference-assets`(ntl666-prefit 조각), `crtproduction/name-that-llm-open-pool`, `dhruvtibarewal/nlm-matched-clean` | assets 106.2 GB 안 / 0.14 / 0.08 GB | other(구성 요소별 Apache·CC BY-SA·Llama) / CC BY-SA 4.0 / MIT | 압축 풀기 수 분(추정) | 블렌드 가중 0(svc·tfidf·distort w 0) | Open Pool은 우리도 씀 |
| Stage 1 후처리 | twin 0.35(프롬프트 평균 빼기), 적응 중심화(adapt_w 1.0, thr 0.15), 임베딩 묶음(group_sim 0.70), Sinkhorn 0.30·target mix 0.35 | 코드(셀 22 `infer.py`) | — | Apache 2.0(노트북) | 작음 | Adaptive Centering 계열 +0.007(AC 4) | 우리 묶음 중심화·Sinkhorn과 비슷 |
| 전문가 | GSQ-27B: Qwen3.8-27B NF4 LoRA(끝 8층), 몫 0.0325 | assets 안 `gsq3-base`·`gsq120k-trained` | (assets 안) | Apache 2.0 | **상한 5400초**, 마감 7.0h − 2.5h | 몫 0.0325. 끄면 −0.007, 12% → 3% −0.010(DK, 0.693 기준) | 없음 |
| 전문가 | Qwen3-Embedding-8B native Q8 5-fold(`ntl-native-q8-multidepth-fivefold-0679`), 몫 0.40, 중심화 | assets 안 + 모델 `qwen-lm/qwen-3-embedding/Transformers/8b/1` | (assets 안) | Apache 2.0 | 마감 7.0h(ozertuu: 7.15h 가드) | 몫 0.40 도입 +0.007(0.673 → 0.680, AC 80). 폴더 이름 0679 = 5-fold 단독 0.679로 봄(추정) | 우리 v18-H5(같은 베이스, 우리 머리, 설계만) |
| 우도 V1 | GLM-5.3 IQ3_XXS 19조각 + GLM-5.3-Flash 6조각, `ntl-segrun`(llama.cpp + CUDA 13) 층 조각 스트리밍, 앞 160토큰 + user prefix, GLM일 법한 test 40%까지 | `jinghengwu/ntl-glm53-iq3xxs-segs-a`·`-b`, `ntl-flash-iq3xxs-segs` (또는 `tbn12321/*-mirror2`), 커널 출력 `estopadilla/ntl-glm-prefix-ab`·`ntl-glm-likelihood-train` | 145.1 + 133.0 + 117.6 = **395.7 GB** | unknown(jinghengwu) / other(mirror2 설명: Z.AI 원 가중치 MIT 계열, LICENSE 포함) | 마감 **8.8h**(`V1_DEADLINE_H`), Stage 1 뒤 약 1.8h. 비용 상수 fixed 638 + 1326초, 행당 0.0117 + 0.0195초(셀 27) | GLM 우도 +0.010(0.684 → 0.694, AC 95), user prefix +0.005(AC 123) | 없음(12-06 사용자: 우리 양자화 안 함) |
| 우도 헤드 | PB-115(토큰 특징 115개, LR C 0.025 + LGB 3-seed) → GLM-5.3 / Flash / 기타 3-way 로그 오즈, hybrid alpha 0.50 + 큐 램프 | `lumibee/ntl-prefixb-full-115` | 0.003 GB | CC0 | CPU | 램프 +0.003(AC 149) | 없음 |
| 결정 | 형제 잔차(`pngy_residual`), sibling odds(×0.55, 차 < 0.8), fable_return, 타이포그래피 마스크 3개, (V22) 독립 GLM 형제 투표 | 코드 | — | Apache 2.0 | CPU | 형제 잔차 + 타이포 +0.005(AC 106), sibling odds +0.001(GP) | 없음(우리 회사 게이트와 다른 방식) |
| 그 밖 입력(장착만, 블렌드 가중 0 또는 미사용 추정) | 생성 데이터 5개, ATLAS Qwen3-8B, spectral heads, ultrabert, qwen35-9b, two-stage encoders/LoRA, offline wheels, lucasboesen 커널 출력 7개, vnton37nguyn | 부록 표 | 부록 | 부록 | 장착만 | — | — |

### 커널 시간 (V22 코드 상수 + H39 실측)

| 구간 | 마감·상한 | 근거 |
|---|---|---|
| Stage 1 판독기 6개 + prefit | 정해진 상한 없음, GSQ 시작 전 | 셀 25 |
| GSQ-27B | 5400초 상한, 시작 마감 = 시작 + 7.0h − 9000초 | 셀 25 `--gsq_deadline`, `--gsq_timeout` |
| native Q8 | 마감 시작 + 7.0h(1500초 전이면 건너뜀) | 셀 7 `RUN_LIMIT_S`, 셀 22 |
| V1 GLM 우도 | 시작 + 8.8h까지, 40% 커버리지 상한, 느리면 위 순위부터 | 셀 27·30 |
| 합(H39 사본 채점 실행) | **≤ 7시간 31분**(10분 간격 확인) | H39 result 2장 |

## 3. B0 근거: 공개 L24 어댑터의 fold 분할

- `lucasboesen/name-that-llm-train-lora24-s7`(L24 LoRA 학습 노트북, 커널 출력이 V22 입력)의 fold: `prompts = sorted(train.prompt_id.unique())`, `np.random.RandomState(0).shuffle(prompts)`, `fold = prompt_id → i % 5` — 주석 "== scripts/common.py folds()". dhruvtibarewal 노트북 본문: "folds are `GroupKFold` by `prompt_id`". 같은 공용 분할을 nlm-l24-adapters-v5의 `*_f0..f4`도 썼을 가능성이 큽니다(추정, 데이터셋 설명에 분할 기록 없음).
- 확인 방법(12-10 00:00 뒤, B0 커널): fold k 어댑터로 train 전체를 추론해 fold k 행 BA와 나머지 행 BA를 비교합니다. 위 분할이 맞으면 fold k 행만 낮고(학습에 안 쓴 행) 나머지는 높습니다(학습한 행). 맞으면 fold 밖 예측을 모아 공개 판독기 OOF를 만들고 `ntl_eval.py` 판독기 앙상블 모드로 nested(공개 + H11) − nested(공개)를 잽니다.
- 공개 OOF 묶음도 있습니다: assets 안 `ntl-oof-validation-cache`(182파일, deberta outer/inner 등)·`ntl-oof-q35-heads`(`fold_plan.json` 0.71 MB, `oof_predictions.npz` 44 MB). 어느 판독기 OOF인지는 00:00 뒤 받아 봅니다(지금은 이름·크기만 봄).

## 4. 라이선스 요약

- 대부분 Apache 2.0 / MIT / CC BY 4.0 / CC BY-SA 4.0 / CC0. 금지 문구가 있는 라이선스는 없었습니다(H39와 같음).
- **unknown**: `jinghengwu/ntl-*-iq3xxs-segs` 3개(GLM 조각), `bbucxi/qwen35-9b-safetensors`, `kirilltym/ntl-spectral-style-heads-paired-4404`. **other**: `lightningv08/…-assets`(구성 요소별 표기, Llama 부분은 Llama 3.1 Community License), `dhruvtibarewal/nlm-enc-v5`·`nlm-offline-wheels`, `josephadamski91/ntl-atlas-qwen3-8b-v1`(파일에 코드 Apache 2.0·가중치 CC BY-SA 4.0), `nuridudak/ntl-q14-lora(-v4)`, `tbn12321/*-mirror2`(Z.AI 원 가중치 라이선스 파일 포함). 모델 `alexchilton/llama-3-1-8b-base`는 "Other (specified in description)".
- 대회 사용: 대회 규칙의 외부 자료 조건(공개·무료)은 이 입력들이 모두 공개 Kaggle 자료라 맞는다고 봅니다(추정, 규칙 원문은 다시 보지 않음). 우리 비공개 사본은 재배포가 아니므로 CC BY-SA의 같은 조건 공유 의무는 생기지 않습니다(추정). 노트북을 공개할 일은 없습니다.

## 부록: 입력 49개 메타데이터 (`sources_table.py` 출력)

| 종류 | slug | 쓰는 판 수(받은 15판 = 최신 12 + 지정 버전 3 중) | 파일 수 | 크기 GB | 라이선스 | 비고 |
|---|---|---|---|---|---|---|
| 데이터셋 | `abdullah1afify/ntl-generations` | 15 | 6 | 0.01 | Attribution 4.0 International (CC BY 4.0) |  |
| 데이터셋 | `bbucxi/qwen35-9b-safetensors` | 15 | 10 | 19.33 | unknown |  |
| 데이터셋 | `crtproduction/name-that-llm-open-pool` | 15 | 36 | 0.14 | CC-BY-SA-4.0 |  |
| 데이터셋 | `dhruvtibarewal/nlm-enc-v5` | 15 | 6 | 0.79 | other |  |
| 데이터셋 | `dhruvtibarewal/nlm-l24-adapters` | 15 | 88 | 3.73 | MIT |  |
| 데이터셋 | `dhruvtibarewal/nlm-l24-adapters-v5` | 15 | 54 | 2.59 | MIT |  |
| 데이터셋 | `dhruvtibarewal/nlm-matched-clean` | 15 | 3 | 0.08 | MIT |  |
| 데이터셋 | `dhruvtibarewal/nlm-offline-wheels` | 15 | 4 | 0.05 | other |  |
| 데이터셋 | `dophuchung/ntl-proxy-generations` | 15 | 2 | 0.00 | Attribution 4.0 International (CC BY 4.0) |  |
| 데이터셋 | `jinghengwu/ntl-flash-iq3xxs-segs` | 9 | 6 | 117.61 | unknown |  |
| 데이터셋 | `jinghengwu/ntl-glm53-iq3xxs-segs-a` | 9 | 10 | 145.07 | unknown |  |
| 데이터셋 | `jinghengwu/ntl-glm53-iq3xxs-segs-b` | 9 | 9 | 133.01 | unknown |  |
| 데이터셋 | `josephadamski91/ntl-atlas-qwen3-8b-v1` | 15 | 15 | 0.46 | other |  |
| 데이터셋 | `kirilltym/ntl-spectral-style-heads-paired-4404` | 15 | 4 | 0.03 | unknown |  |
| 데이터셋 | `lightningv08/ntl-olmo2-native24-final-inference-assets` | 15 | 1076 | 106.18 | other |  |
| 데이터셋 | `lucasboesen/ntl-free-proxy-generations` | 15 | 2 | 0.01 | Attribution 4.0 International (CC BY 4.0) |  |
| 데이터셋 | `lumibee/ntl-prefixb-full-115` | 15 | 4 | 0.00 | CC0-1.0 |  |
| 데이터셋 | `nishantdahal/ntl-handwriting-blend` | 15 | 15 | 1.28 | CC-BY-SA-4.0 |  |
| 데이터셋 | `nishantdahal/ntl-two-stage-lora` | 15 | 11 | 0.32 | CC-BY-SA-4.0 |  |
| 데이터셋 | `nuridudak/ntl-q14-lora` | 15 | 4 | 0.18 | other |  |
| 데이터셋 | `nuridudak/ntl-q14-lora-v4` | 15 | 4 | 0.18 | other |  |
| 데이터셋 | `nuridudak/ntl-svc-prefit-pool-v4n` | 15 | 38 | 0.21 | CC-BY-SA-4.0 |  |
| 데이터셋 | `nuridudak/ntl-two-stage-encoders` | 15 | 14 | 1.81 | apache-2.0 |  |
| 데이터셋 | `pjmathematician/ultrabert-380m-ntl` | 15 | 56 | 3.82 | apache-2.0 |  |
| 데이터셋 | `prvsiyan/prvsiyans-extended-name-that-llm-dataset` | 15 | 15 | 0.16 | Attribution 4.0 International (CC BY 4.0) |  |
| 데이터셋 | `seyitkaangunes/ntl-extra-api-passages` | 15 | 3 | 0.00 | Attribution 4.0 International (CC BY 4.0) |  |
| 데이터셋 | `tbn12321/glm53-flash-iq3xxs-segs-mirror2` | 5 | 7 | 117.61 | other |  |
| 데이터셋 | `tbn12321/glm53-iq3xxs-segs-a-mirror2` | 5 | 11 | 145.07 | other |  |
| 데이터셋 | `tbn12321/glm53-iq3xxs-segs-b-mirror2` | 5 | 10 | 133.01 | other |  |
| 데이터셋 | `zbigniewkirchner/ntl-qwen3-8b-lora-claude-head` | 15 | 17 | 0.32 | apache-2.0 |  |
| 커널 출력 | `estopadilla/ntl-glm-likelihood-train` | 15 | 7 |  |  | COMPLETE |
| 커널 출력 | `estopadilla/ntl-glm-prefix-ab` | 15 | 14 |  |  | COMPLETE |
| 커널 출력 | `lucasboesen/name-that-llm-desklib-weights` | 15 | 5 |  |  | COMPLETE |
| 커널 출력 | `lucasboesen/name-that-llm-electra-large-weights` | 15 | 5 |  |  | COMPLETE |
| 커널 출력 | `lucasboesen/name-that-llm-extract-encoders2` | 15 | 10 |  |  | COMPLETE |
| 커널 출력 | `lucasboesen/name-that-llm-glm4-9b-trunc25` | 15 | 7 |  |  | COMPLETE |
| 커널 출력 | `lucasboesen/name-that-llm-train-lora24-s7` | 15 | 29 |  |  | COMPLETE |
| 커널 출력 | `lucasboesen/name-that-llm-train-tokattn` | 15 | 3 |  |  | COMPLETE |
| 커널 출력 | `lucasboesen/name-that-llm-train-tokattn2` | 15 | 5 |  |  | COMPLETE |
| 커널 출력 | `vnton37nguyn/ntl-train-lora-qwen25-instyle` | 15 | 23 |  |  | COMPLETE |
| 모델 | `alexchilton/llama-3-1-8b-base/Transformers/default/1` | 15 |  |  | Other (specified in description) |  |
| 모델 | `qwen-lm/qwen-3-embedding/Transformers/8b/1` | 15 |  |  | Apache 2.0 |  |
| 모델 | `qwen-lm/qwen-3/Transformers/14b-base/1` | 15 |  |  | Apache 2.0 |  |
| 모델 | `qwen-lm/qwen-3/Transformers/14b/1` | 15 |  |  | Apache 2.0 |  |
| 모델 | `qwen-lm/qwen-3/Transformers/4b-base/1` | 15 |  |  | Apache 2.0 |  |
| 모델 | `qwen-lm/qwen-3/Transformers/8b-base/1` | 15 |  |  | Apache 2.0 |  |
| 모델 | `qwen-lm/qwen-3/Transformers/8b/1` | 15 |  |  | Apache 2.0 |  |
| 모델 | `qwen-lm/qwen2.5/Transformers/14b/1` | 15 |  |  | Apache 2.0 |  |
| 모델 | `qwen-lm/qwen2.5/Transformers/7b/1` | 15 |  |  | Apache 2.0 |  |

데이터셋 크기 합 933.1 GB (GLM 조각 원본·mirror2 둘 다 센 값; 한 노트북은 둘 중 하나만 씀). 커널 출력 크기는 API가 주지 않아 비움.
