# v24-H4 R101 E1 첫 단계: GLM-5.3 V1 덮개 33 → 50 %를 den42pin 위로 옮겨 LB 한 칸 — design (결과 전)

- T1 v24-H4(task_5defa7d322c2, dispatch ctx_05ef5f927c2d), 2026-12-17 23:5x KST. 근거: S8 40회 `out/orchestration/reflection_20261217-2350.md` 3.3 · `out/orchestration/spec_v24.md` 덧붙임 1 R101.
- 비교 기준(R18): **v24 = den42pin**(커널 `blkbeansoymilk/ntl-v23-h4-den42pin` v1, 빌드 `analysis_v23/H4_pinned/make_h4.py`, ipynb sha 10eb5a53…, 제출 59953643 **LB 0.744**).
- 가설 한 줄: den42pin의 V1(GLM-5.3 INT4 + Flash IQ3 쌍 우도, PB-115 머리)이 읽는 행을 33 %에서 50 %로 늘리면 LB가 오른다. **바꾸는 요소는 하나**(V1 덮개 상수 3줄), 다른 단계 바꿈 0(R94 한 판 한 손잡이).
- 외부 가중치: den42pin과 같은 입력(데이터셋 13 · 모델 20 · 커널 1, 판 고정 그대로). 새 입력 0. 라이선스 표기는 den42pin과 같음(표기 없음).
- 예산(승인): 서버 CPU ≤ 1.5h, Kaggle GPU 커밋 런 ≤ 0.3h(FAST_COMMIT, 1판, 실패 시 같은 바이트 1번), 제출 1칸(R101 직접 제출), 받기 ≤ 2GB.

## 0. den42pin에 v23-H2의 상수 3줄이 있나

`analysis_v23/H2_e1glm/kernel_H2`(koz51 + 3줄)와 den42pin 셀을 모듈 이름으로 맞춰 diff했습니다.

| 줄 | 셀(den42pin code 번호) | koz51 | den42pin | v23-H2 S1 = 이 카드 |
|---|---|---|---|---|
| `stream_author.score(..., group_limit=…)` | 26 `stream_author.py` | 100_000 | **100_000** | **145_000** |
| `TOKEN_LIMIT = …` | 28 `paired_reader.py` | 184_000 | **184_000** | **280_000** |
| `"--max-cover", "0.40"` | 32 V1 실행 셀 | 0.40 | **0.40** | **0.50** |

- **세 줄 모두 있고 값도 koz51과 같습니다.** 그래서 옮기는 것은 같은 세 줄 그대로입니다(값 표 위).
- V1 단계 구조: `glm_reader.py` · `features.py` · `segio.py` · `v1_token_features.py`는 koz51과 바이트가 같습니다. 덮개를 정하는 길(`order[: max_cover × N]` → `queue_size` → Kimi 몫 `GLM_POSITIONS_FOR_KIMI` 20,000 떼기 → INT4 한 패스 → Flash)도 같습니다.
- **다른 점 하나(중요)**: den42pin은 koz51에 있던 **시간 문을 모두 뺐습니다.** `paired_reader.queue_size`는 TOKEN_LIMIT만 보고(Flash 시간 예산 · `GPT_RESERVE` · `STREAM_PLAN` 없음), `run_pipeline`에 `--budget-s` · `--shrink-min` · timeout이 없고, `v1_stage`에 `--deadline-mono` · IQ3 fallback이 없고, `kimi_plan`에 `PROBE_SECONDS` · `FULL_SECONDS`가 없습니다(Kimi는 언제나 full).
  - 뜻: 덮개를 늘리면 늘린 행이 **잘리지 않고 다 읽힙니다**(koz51에서는 Flash 예산이 줄일 수 있었음). 대신 **9h를 넘으면 안전망이 없습니다** → Notebook Timeout(제출 오류, 점수 없음).
  - 예외(OOM 등)는 V1 셀의 `try/except` → `fallback_s10`(V1 없이 기본 예측) → 점수는 나오되 V1 없는 판이 됩니다.

## 0.2 R97 시간 장부 (`r97_tracker.py` → `logs/r97_tracker.log`, 추적기 12-17 14:48Z)

출처: 공개 추적기 `shirvani-jr/name-that-llm-leaderboard`(v23-H2 꼴, 난독화 최대 30분). 버전 페이지 run time은 FAST_COMMIT 커밋 런이라 채점 런 시간이 아닙니다(v23-H2 0.1).

| 무엇 | 런 시간(분) | 근거 |
|---|---|---|
| **우리 den42pin 채점 런 59953643**(12-16 06:21Z 시작, new best 0.744) | **428** | 추적기(같은 분에 낸 kalv5pin 59953616은 따로 안 보임) |
| 우리 그 앞 런(12-15) | 440 · 485 | 추적기 |
| 공개 new best 0.744 런(12-15 ~, 759) | 중앙 450(IQR 435 ~ 473, 최대 544) | 추적기 |
| 공개 new best 0.745 ~ 0.749 런(77) | 중앙 468(IQR 439 ~ 495) | 추적기 |

늘어나는 시간(v23-H2 `ledger_h2.py` 실측 맞춤식, 같은 `glm_reader` · 같은 Flash IQ3 세그먼트):

| 항 | S0(33 %) | S1(50 %) | 늘어남 |
|---|---|---|---|
| V1 행(장부) | 1,350 | 2,026 | +676 |
| INT4 s(468.1 + 0.002627 s/위치) | 948 | 1,188 | **+240** |
| Flash IQ3 s(0.996 × (638.4 + 0.01172 s/위치)) | 3,226 | 4,522 | **+1,296** |
| 합 | | | **+1,536 s ≈ +26분** |

- 지시서 꼴(INT4 약 0.70 s/행 × 676행)만 세면 +473 s ≈ +8분입니다. **Flash가 빠진 값이라 쓰지 않습니다**(v23-H2 1장: S8 3.3의 '전 행' 값은 INT4만 셈. den42pin은 Flash 예산 줄이기가 없어 늘어난 행을 Flash도 다 읽음).
- 장부: 428 + 26 = **454분**(난독화 띠 424 ~ 484). 9h = 540분.
- **R97 여유: 중앙 86분, 띠 위 끝 56분 ≥ 30분 → 50 % 그대로 갑니다**(40 %로 낮추지 않음).
- 꼬리(참고): 공개 0.744 런에 +26분을 더하면 540분을 넘는 몫은 56 / 759 = **7.4 %**입니다(여러 노트북이 섞인 분포라 우리 판보다 넓음, 추정). 우리 지난 런 최대 498분(12-14, 다른 판) + 26 = 524분으로 여유 16분. **시간 넘김 확률을 약 5 ~ 10 %로 잡습니다(추정).** 넘기면 제출 오류(점수 없음)이고 칸 하나를 잃습니다. 다시 내지 않고 S1에 알립니다.

## 0.3 남는 위험 (커밋 런으로 못 잼)

- FAST_COMMIT 커밋 런은 V1을 돌리지 않습니다. 그래서 **INT4 한 패스 기기당 약 140k 위치(지금 약 92k)의 VRAM은 이 카드에서 재지 않습니다**(v23-H2 P0는 R84로 안 띄움). OOM이면 `fallback_s10`으로 V1 없는 판이 채점됩니다(LB가 0.744보다 낮게 나올 것, 추정).
- 그래서 **LB ≤ 0.742는 'E1이 해롭다'와 'OOM fallback'을 가를 수 없습니다.** 둘 다 이 카드에서는 'E1 첫 단계 닫음'으로 적습니다. 다시 열려면 P0(v23-H2 `kernel_P0` 꼴)이 먼저입니다.

## 1. 빌드 (R100 고정, make_h4 꼴)

- `make_h4e.py`: den42pin ipynb 원문 바이트에서 위 세 줄만 문자열로 바꿉니다(각 대상이 원문에 정확히 한 번). 그 밖의 바이트는 그대로입니다.
- `kernel-metadata.json` = den42pin 것 그대로(docker `2757e0c7…` · `docker_image_pinning_type: original` · 입력 판 고정 · T4 · 인터넷 끔). 바꾸는 키는 `id` · `title` · `code_file`뿐입니다. 슬러그 `blkbeansoymilk/ntl-v24-h4-e1cover50`.
- R80 CPU 점검: 코드 diff = 정확히 −3 +3, markdown · metadata 같음, 파이썬 셀 파싱, `FAST_COMMIT` 있음, 덮개 길 CPU 리허설(den42pin `paired_reader.queue_size` · `stream_author` 기기 나눔을 가짜 길이로 돌려 280k · 145k가 서로 맞는지). diff는 result.md에 넣습니다.

## 2. 실행 · 제출

- Kaggle 동시 실행 이 카드 몫 1개. expq `kaggle_kernel`(timeout_h 0.3). 커밋 런 > 0.3h면 멈추고 status.
- COMPLETE · `submission.parquet` 있음 · pull -m의 docker_image에 `2757e0c7` → 제출 1칸(메시지 'R101 E1 GLM cover 50% on den42pin').
- 제출 직전 그 UTC 날 우리 제출 수를 셉니다. 5 이상이면 다음 UTC 날로 미룹니다.

## 3. 판정 (결과 전, R101 · 지시서, 고치지 않음)

| LB | 판정 |
|---|---|
| **≤ 0.744** | **E1 닫음**(결정으로 적음: GLM 덮개 늘리기는 den42pin 위에서 LB를 못 올림, '사본 + 손잡이'로 감). ≤ 0.742는 OOM fallback과 못 가름(0.3) |
| **= 0.745** | 순위 이득(0.744 동점 약 829팀 위). 75 % 판은 S1이 정함 |
| **≥ 0.746** | 75 % 판 제안(v23-H2 1장 S2는 Flash IQ3 그대로면 9h에 안 듦 → Flash 엔진 교체 또는 덮개 60 % 같은 중간 판으로 다시 장부) |
| 제출 오류(Notebook Timeout) | 시간 넘김. E1 50 %는 '시간 안 됨'으로 닫고 40 % 판을 S1에 제안. 다시 내지 않음 |

- 카드 값은 점수 Δ와 순위로 함께 적습니다(R102). 기대(S8 3.3): p(≥ 0.745) ≈ 0.15(추정), 순위 기대 약 +60위.
- R74 잡음 0.002: 0.745 한 번은 잡음 안입니다. 두 번 읽기는 이 카드 승인(제출 1) 밖이라 S1 몫입니다.

## 4. 시간 추정
- 서버 CPU: 빌드 · 점검 약 5분, 감시 sleep 루프. Kaggle 커밋 런 약 5분(den42pin v23-H4 커밋 런 약 6분). 채점 런 약 7.6h(장부 454분) — 그동안 감시만.

## 덧붙임 1 (12-18 00:0x, 결과 전) — 공개 `zehaozhao/ntl-v37-cover50` 확인 (S1 msg_da67293759c1)

S1 지시: 이 공개 fork(공개 실측 0.744, v1 run 12-17 03:32Z)가 이 카드와 같은 손잡이면 그 실측으로 대신 읽고 칸을 쓰지 않는다. 다른 손잡이면 진행하고 diff를 적는다.
`kaggle kernels pull -m`(00:01) → `diff_pub_cover50.py` → `logs/diff_pub_cover50.log`. 입력(데이터셋 13 · 모델 20 · 커널 1)은 den42pin과 같습니다.

| 줄 | den42pin | 공개 cover50 | 이 카드 |
|---|---|---|---|
| `--max-cover` | 0.40 | **0.50** | **0.50** |
| `TOKEN_LIMIT`(paired_reader) | 184_000 | **184_000(그대로)** | **280_000** |
| `group_limit`(stream_author) | 100_000 | 100_000 | **145_000** |
| ATLAS `WEIGHT` | 0.44 | **0.48** | 0.44 |
| 첫 셀 `CUDA_VISIBLE_DEVICES='0,1'` | 없음 | 더함 | 없음 |
| variant-proof · _proof_doc 태그 문자열 | — | 바뀜(출력 무관) | 같음 |
| docker | 2757e0c7 고정(original) | …953a4f32, pinning 없음 | 2757e0c7 고정 |

- **판정: 다른 손잡이입니다.** den42pin의 V1 행 수는 `TOKEN_LIMIT` 184k가 정합니다(v23-H2 0.2: 0.40 후보 1,621행 중 184k가 1,350행 33.3 %에서 묶음). `queue_size`는 후보 앞부분 중 184k에 드는 행만 받습니다. `--max-cover`만 0.50으로 올리면 후보는 늘지만 앞 1,350행은 같습니다(`shared_priority`도 순서를 바꾸지 않음). 그래서 **공개 cover50의 V1 읽기 행은 den42pin과 같습니다(덮개 33 % 그대로, 추정 아닌 코드 읽기)**. 공개 0.744는 사실상 'ATLAS 0.48 + 환경 다름' 한 점입니다(R1k-12 ATLAS 노브 축과 같은 값).
- 따라서 **이 카드(덮개 실제 50 %, TOKEN_LIMIT 280k)는 아직 잰 적이 없고**, 스펙대로 진행합니다. 3장 판정 · 0.2 장부는 그대로입니다.
