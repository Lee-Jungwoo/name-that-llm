# v21-H52 결과: 라이선스 깨끗한 판 Av734clean — 표기 없는 입력 6개, 예측에 닿는 것은 q14-lora-v4 하나 · 대리 Δ ≈ 0(LB 띠보다 가벼움) · 빌드 CPU 점검 PASS, push · 제출 안 함

- 2026-12-13 09:5x ~ 10:xx KST. T1 v21-H52 (task task_12f5aa099ef6, dispatch ctx_a85802670a96). design `27b0ac1` + 덧붙임 `2ac1a3b`(wheel, 빌드 전 · 코드 일치 탐침).
- 비교 기준: v21 = Av734p20(`ntl-v20-h19-av734p20` v1, LB 0.734).
- 자원: 서버 CPU 약 3분(`nice -n 10`, 2스레드; 대리 약 70 s), 받기 = 메타 조회 + wheel 두 벌 83MB(sha 비교 뒤 지움), GPU 0, push 0, 제출 0.

## 판정 입력

판정 입력: 표기 없는 입력 6개(nuridudak/ntl-q14-lora · ntl-q14-lora-v4 · kirilltym/ntl-spectral-style-heads-paired-4404 · bbucxi/qwen35-9b-safetensors · dhruvtibarewal/nlm-enc-v5 · nlm-offline-wheels), 비상업 0개(A가 읽는 곳 기준) | 예측에 닿는 것 = q14-lora-v4(n14b_clean 안 0.72, 리더 plain 1.8/10.5) 하나 | 대리(대역, H34 B 틀) 주 Δ **+0.0011 [−0.0041, +0.0063]** 고침 24 / 망침 21, 바뀐 행 61 → "R1c-09 띠(−0.006 ~ −0.017)보다 가벼움"; 민감도 s1042 −0.0019 [−0.0063, +0.0030]; spine만 −0.0082 [−0.0152, −0.0011] | LB 기대(design 결과 전) **0.717 ~ 0.728, 중심 0.725** — 토론 763824 실측 17판이 우리 대리보다 무거운 쪽이라 이 기대를 그대로 둠 | 빌드 `analysis_v21/H52_clean/kernel_Av734clean`(`blkbeansoymilk/ntl-v21-h52-av734clean`) CPU 점검 34줄 PASS | 요청서 `req/av734clean.json` validate 0 · 넣지 않음

## 1. A 입력 전수 라이선스 표 (`logs/survey_lic.json`, 12-13 10시 Kaggle API 메타 조회)

### 1.1 전수 (47개)
| 라이선스 표기 | 입력 |
|---|---|
| Apache 2.0 | 데이터셋 `zbigniewkirchner/ntl-qwen3-8b-lora-claude-head`, `sanpier/ntl-classlm-gpt4`, `nuridudak/ntl-two-stage-encoders`, `pjmathematician/ultrabert-380m-ntl`; 모델 `qwen-lm/qwen-3/Transformers/{8b, 8b-base, 14b-base, 14b, 4b-base}/1`, `qwen-lm/qwen-3-embedding/Transformers/8b/1`, `qwen-lm/qwen2.5/Transformers/{14b, 7b}/1` |
| MIT | `dhruvtibarewal/nlm-l24-adapters`, `nlm-l24-adapters-v5`, `nlm-matched-clean` |
| CC BY 4.0 | `seyitkaangunes/ntl-extra-api-passages`, `abdullah1afify/ntl-generations`, `dophuchung/ntl-proxy-generations`, `lucasboesen/ntl-free-proxy-generations`, `prvsiyan/prvsiyans-extended-name-that-llm-dataset` |
| CC BY-SA 4.0 | `blkbeansoymilk/ntl-open-pool-v20`(우리, 원본 crtproduction), `nuridudak/ntl-svc-prefit-pool-v4n`, `nishantdahal/ntl-two-stage-lora`, `nishantdahal/ntl-handwriting-blend`(**N14B `lora_qwen3_14b`**, q25_14, deberta) |
| CC0 | `lumibee/ntl-prefixb-full-115` |
| other + 설명에 구성품 라이선스 | `tbn12321/glm53-iq3xxs-segs-{a,b}-mirror2` · `glm53-flash-iq3xxs-segs-mirror2`(Z.AI 원 가중치 MIT 계열, LICENSE 파일 포함), `lightningv08/ntl-olmo2-native24-final-inference-assets`(구성품별 Apache 2.0 · CC BY-SA 4.0 · BSD · Llama 3.1 Community · **PriorLabs 비상업**), `josephadamski91/ntl-atlas-qwen3-8b-v1`(가중치 CC BY-SA 4.0 · 코드 Apache 2.0) |
| Other (설명: Llama 3.1 Community License) | 모델 `alexchilton/llama-3-1-8b-base/Transformers/default/1` |
| 커널 출력(라이선스 칸 API에 없음, Kaggle 공개 노트북 기본 Apache 2.0, 추정) | `lucasboesen/name-that-llm-{glm4-9b-trunc25, extract-encoders2, electra-large-weights, desklib-weights, train-lora24-s7, train-tokattn, train-tokattn2}`, `vnton37nguyn/ntl-train-lora-qwen25-instyle`, `estopadilla/ntl-glm-likelihood-train`, `estopadilla/ntl-glm-prefix-ab` |
| **표기 없음** | 아래 1.2의 6개 |

### 1.2 표기 없음 · 비상업만 (A에서의 쓰임, 노트북 바이트에서 읽음)
| 입력 | 라이선스 칸 · 설명 · LICENSE 파일 | A에서 읽는 곳 | A 무게 | 바뀐 행 | Av734clean |
|---|---|---|---|---|---|
| `nuridudak/ntl-q14-lora-v4` | other · 설명 없음 · 파일 4개(adapter · heads · meta)에 LICENSE 없음 | 셀 9 `OQ4 = first(…)` → 셀 27 `n14b_clean` adapters [OQ4, N14B] | **adapter_weights 0.72 × member w 2.5 = 1.8**(리더 plain 합 10.5) | test 못 잼(미리보기 3행); 대리 61행(2,699 중); 763824 LB −0.006 ~ −0.017 | 뺌, n14b_clean = N14B 단독 [1.0] |
| `nuridudak/ntl-q14-lora` | other · 설명 없음 · LICENSE 없음 | 셀 9 `OQ1 = first(…)`(assert만) | 0(OQ1 안 씀) | 0 | 뺌, `OQ1 = None` |
| `kirilltym/ntl-spectral-style-heads-paired-4404` | unknown · 설명 있음(라이선스 글 없음) | 장착 점검 `_SLUGS`, glob 정렬 키 dict뿐 | 0 | 0 | 뺌 |
| `bbucxi/qwen35-9b-safetensors` | unknown · 설명 없음 | `comp_stack.py` tokattn qwen3_5 백본(셀 25) — 셀 26 `COMP_SEC = 0.0` · `--comp_w 0.0`, 부르는 셀 0 → 실행 안 됨 | 0 | 0 | 뺌 |
| `dhruvtibarewal/nlm-enc-v5` | other · 설명 없음 | 장착 점검뿐(deb 칸은 `**/deberta_v3_large/meta.json` = nishantdahal 판) | 0 | 0 | 뺌 |
| `dhruvtibarewal/nlm-offline-wheels` | other · 설명 없음(wheel 안에 bitsandbytes 자체 LICENSE) | 셀 9 `**/bitsandbytes-*.whl` pip install(capture_output) | 0 | 0(아래 W) | 뺌, 같은 바이트 두 경로 유지 |
| lightningv08 assets 안 `ntl-tabicl-offline-assets`(PriorLabs 비상업) · `ntl-tabular-offline-assets`(Other) | 묶음 설명에 표기 | **A 노트북 grep 0**(tabicl · tabpfn · tabular · ntl611 · llama31-prefix24 모두 0) | 0 | 0 | 묶음 데이터셋은 그대로(native q8 · GSQ · prefit · GSQ wheel · 문체 LM이 들어 있음), 비상업 구성품은 읽지 않음 |

- 6개 목록은 토론 763820(HALX2158, 12-01 조회)과 같습니다. 12-13 다시 조회해도 표기가 그대로입니다.
- **W(wheel)**: 두 wheel sha256 같음(`55348a9a…`, 43,139,553 B). pip 26.3에서 같은 바이트 두 경로 → `ResolutionImpossible`(아무것도 설치 안 함), 한 경로 → 설치(`logs/wheel_sha.log`). 곧 A 셀 9는 아마 bitsandbytes를 설치하지 않습니다(capture_output라 조용함). 그냥 빼면 '설치함'으로 바뀌므로, Av734clean은 남은 한 벌(lightningv08 assets)을 `/kaggle/temp/h52-whl/`에 복사해 두 경로로 넘깁니다 → pip 버전과 무관하게 A와 같은 결과. 주 프로세스에 bnb 사용처는 없고(GSQ는 자기 `--target`에 따로 설치), 763824의 "wheel을 빼니 재실행 오류"는 그쪽 노트북 판 이야기입니다(우리 판의 glob은 경로 무관).

## 2. 대리 (`proxy_h52.py`, `logs/proxy_h52.log`, `proxy_h52.json`)
- 틀: H34 B(B0 A 근사, H5 M1b) — 재현 B_D BA **0.7109**(관문 ±0.001 PASS). n14b 칸 = 2.5 × (0.72 · lsm(OQ4 대역) + 0.28 · lsm(N14B 대역)), 대역 OQ4 = v15-H11 OOF(단독 0.6376), N14B = v15-H3m s42(단독 0.6164). 대역 섞음 단독 0.6454(s42) · 0.6432(s1042).

| 줄 | BA 전 → 후 | Δ | 95 % 구간 | 고침 / 망침 | 2SD |
|---|---|---|---|---|---|
| spine만(nested 전) clean − base | 0.6572 → 0.6491 | −0.0082 | [−0.0152, −0.0011] | 41 / 63 | 0.0076 |
| **주: B_clean − B_base (s42)** | 0.7072 → 0.7083 | **+0.0011** | **[−0.0041, +0.0063]** | 24 / 21 | 0.0050 |
| 민감도 s1042 | 0.7143 → 0.7124 | −0.0019 | [−0.0063, +0.0030] | 20 / 25 | 0.0050 |
| (D) 칸 통째로 뺌 − base (s42 · s1042) | 0.7072 → 0.7109 · 0.7143 → 0.7109 | +0.0037 · −0.0033 | [−0.0022, +0.0093] · [−0.0089, +0.0015] | | |
| clean − D (s42 · s1042) | | −0.0026 · +0.0015 | | | |

- nested 몫(nq8 · PB): base [1.1 ~ 1.2] · [1.0 ~ 1.7], clean [0.9 ~ 1.1] · [1.0 ~ 1.5].
- 읽기(추정): 리더 층(spine)에서는 −0.008(띠 안)이지만 nq8 · PB-115 층을 얹으면 n14b 칸의 몫이 묻혀 ±0.002로 줄어듭니다. 대역 seed만 바꿔도 부호가 바뀌므로 **대리는 '작다'까지만 말합니다**. 대리에는 A의 GSQ · GLM V1 · CLM · 결정 층 · q25_14 · deb가 없고, 대역은 진짜 어댑터가 아닙니다.
- **LB 기대는 design(결과 전) 그대로 0.717 ~ 0.728, 중심 0.725**: 763824는 같은 6개를 뺀 실제 LB 17판(0.716 ~ 0.730 바탕)에서 둘 다 낸 판의 손실 0.006 ~ 0.010, Code 탭 대비 0.010 ~ 0.017, clean 판이 0.713 ~ 0.718에 모임을 적었습니다. N14B 단독이 칸 통째로 뺌보다 같거나 나았음(0.710 = 0.710, 0.715 = 0.715, 0.717 > 0.708)도 우리 규칙(N14B 단독)을 지지합니다. 우리 대리(≈ 0)는 그 실측보다 가볍습니다 → 대리 쪽을 덜 믿습니다(추정).

## 3. 빌드 · 점검 (`make_av734clean.py` · `check_av734clean.py`, `logs/make_av734clean.log` · `logs/check_av734clean.log`)
- `analysis_v21/H52_clean/kernel_Av734clean/ntl-v21-h52-av734clean.ipynb`(sha256 `870ddd55e080…`), 슬러그 `blkbeansoymilk/ntl-v21-h52-av734clean`(비공개 · T4 · 인터넷 끔 · docker 없음), 41셀, 데이터셋 28 → 22.
- 바뀐 것: kernel-metadata dataset_sources − 6 · 셀 3 · 6 · 7 `_SLUGS` − 6 · 셀 9 `OQ1 = OQ4 = None` + wheel 두 경로 블록 · 셀 27 n14b_clean `[N14B]` `[1.0]` · ipynb `metadata.kaggle` 5키.
- 점검 34줄 모두 PASS: N1 ~ N9(바뀐 셀 = {3, 6, 7, 9, 27}, 줄 차이 지정 줄뿐, pool 판 20 assert 셀 8 그대로, 바탕 sha `ce234b4f`), M1 ~ M7, L1 ~ L4(뺀 이름이 남은 곳 = 셀 9 · 25 · 31 glob 정렬 키 dict · 셀 9 주석 · 마크다운 40 감사 글; comp_stack 실행 0), C1(모든 코드 셀 compile), S1 ~ S5(OQ 참조 0, 다른 칸 5개 그대로), W1 ~ W3, R1 ~ R3(요청자 ctx_a85802670a96, validate 0, 대기열에 안 넣음).
- 요청서 `req/av734clean.json`(kaggle_kernel, FAST_COMMIT, hard 1.0h, done_marker `rows: [245586] (v20 = 245,586)`). **push · 제출 안 함**(S1 · 사용자 몫). 제출 요청서는 짓지 않음.
- R43 장부: n14b_clean 어댑터 2 → 1이라 그 칸 GPU 시간 약 절반(−0.2 ~ −0.4h, 추정), V1 덮개는 같거나 조금 늚(추정).

## 4. R77 쪽 (S1 · 사용자 결정)
- design 2.3대로: clean LB가 0.732 이상이면 (ii)안 후보로 둘 만함. 기대 0.717 ~ 0.728은 그 아래라 '실격 위험 대비 LB −0.006 ~ −0.017 비용'의 사용자 결정 거리입니다(기본값 = 넣지 않음, 주최 답 대기). 확인하려면 마감 전 커밋 0.1h + 제출 1칸.
- B안(R1c-09 원 제안: OQ4 자리에 우리 V17H1 14B 2 epoch 어댑터) — 머리 · 층 꼴이 n14b(`N14BC` keep/layers, `no_final_norm`)와 같아야 하고 R51 밖이며 GPU가 듭니다. 이번에는 적기만.
- 토론 762971 · 767122 주최 답: 12-13 다시 받은 본문(`out/v21/H52/topic_*.txt`, 762971 댓글 2개는 참가자 후속 질문 · 767122 댓글 0)에도 주최 답 없음.

## 삭제함
- `out/v21/H52/whl/`(bitsandbytes wheel 두 벌, 83MB) — sha 비교 뒤 지움. scratch 가짜 wheel. 체크포인트 · 캐시 없음.
