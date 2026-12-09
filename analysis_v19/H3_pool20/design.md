# v19-H3 설계: A·D의 Open Pool을 v20으로 고정한 예비판 (Av20·Dv20, push 없음)

작성: T1 "실험 v19-H3" (task_9b463fff6358, dispatch ctx_8a612cd6d47b), 2026-12-09 15시대 KST. 근거: 카드 `analysis_v19/hypotheses_v19.md` v19-H3 줄, S1 조사(12-09 15시, `leoprovorov/score-to-gemma-4` 노트북 읽기).

## 0. 한 줄

- **가설**: 공개 0.730(lightningv08 V22)은 Open Pool **Kaggle 판 20**(245,586행)으로 계산됐습니다. 우리 A(`blkbeansoymilk/ntl-v18-h6-a` v1, 12-09 14:34 push)는 같은 데이터셋을 판 없이 붙여 **판 22**(348,023행, 12-08 갱신)를 씁니다. pool을 판 20으로 되돌리면 A가 공개 0.730을 더 가깝게 재현합니다.
- **바꾸는 요소 하나**: Open Pool 입력. `crtproduction/name-that-llm-open-pool`(판 없음 = 최신) → 우리 비공개 사본 `blkbeansoymilk/ntl-open-pool-v20`(판 20 파일 그대로). 그 밖의 셀·입력은 A·D와 같습니다.
- **학습 GPU 0.** 이 카드에서는 push하지 않습니다. 쓰면 Kaggle 쿼터만 A·D 커밋과 같은 만큼 씁니다(FAST_COMMIT 짧은 경로, 몇 분, 추정).

## 1. 왜 판을 고정해야 하나

- Kaggle은 `kernel-metadata.json`의 `owner/slug/20` 판 표기를 무시하고 최신 판을 붙입니다(S1 조사: leoprovorov는 판 20 비공개 사본을 붙이고 행 수 245,586을 assert. 그 노트북 셀 0의 기록 "a push with `crtproduction/name-that-llm-open-pool/20` mounted version 22").
- 그래서 판 20 파일을 받아 **우리 계정 비공개 데이터셋**으로 올리고 그것을 붙입니다.
- 주의: 저자 설명 글의 "v20"은 저자 자신의 판 번호이고 Kaggle 판 번호가 아닙니다. 지금(Kaggle 판 22) 설명 글 제목이 "Open Pool v20: 348,023 clean passages"입니다. 여기서 "v20"은 늘 **Kaggle 판 20 = 245,586행(2026-11-30 03:39 UTC 파일)**을 뜻합니다.

## 2. pool이 A 안에서 쓰이는 곳 (A 노트북 코드 읽기)

| 셀 | 쓰임 | 판 20 → 22 차이가 닿는 곳 |
|---|---|---|
| 7 | `open_pool`(regen 아닌 행) → `/kaggle/working/open_pool.parquet`(POOL). 모델별 `matched_counts`만큼 `match_weight` 가중 draw → `extra_matched.parquet`(EXTRA) | draw 수는 matched_counts로 묶임. 뽑히는 행은 바뀜(판 22는 옛 행의 match_weight를 다시 계산함) |
| 22 | svc4: `EXTRA_DF`(셀 7의 EXTRA)로 LinearSVC | 위 draw가 바뀐 만큼 |
| 23 | comp_stack `load_extra_passages()`: pool **모든** 파일·행 → 30~300단어, 중복 제거, 한 프롬프트에 라벨 ≥ 12개인 것만, 몫 `EXTRA_SHARE` 0.5 | 판 22에 더해진 102,437행 중 라벨 ≥ 12 프롬프트에 드는 행(예: prvsiyan perfect panel 4,317행)이 더해짐 |
| 2·5·6 | 입력 장착 점검(슬러그 이름 `name-that-llm-open-pool`) | v20판에서는 슬러그 이름만 `ntl-open-pool-v20`으로 바꿈 |

## 3. 무엇을 만드나

| 산출물 | 내용 |
|---|---|
| `blkbeansoymilk/ntl-open-pool-v20` | 비공개 데이터셋. 파일 `ntl_open_pool.parquet` 하나(판 20 바이트 그대로). 라이선스 CC BY-SA 4.0(원본과 같음), 설명에 출처 |
| `kernel_Av20/` (슬러그 `ntl-v19-h3-av20`) | `analysis_v18/H6_public/kernel_A` 그대로 + (1) `dataset_sources`의 `crtproduction/name-that-llm-open-pool` → `blkbeansoymilk/ntl-open-pool-v20`(같은 자리), (2) 셀 2·5·6의 슬러그 이름 한 단어, (3) 셀 7 앞에 행 수 assert 셀 하나(`**/ntl_open_pool.parquet`가 정확히 1개이고 그 행 수가 245,586). docker_image 고정 없음 |
| `kernel_Dv20/` (슬러그 `ntl-v19-h3-dv20`) | `analysis_v19/H2_D/kernel_D`(읽기만)에 같은 세 가지 바꿈. D 폴더 파일은 건드리지 않음 |
| `make_v20.py` | 위 두 판을 A·D 폴더에서 만들고, 요청서 둘을 쓰고, `expq.validate`를 돌림 |
| `check_v20.py` | 바뀐 셀 diff가 open-pool 줄과 assert 셀뿐인지, 메타 차이가 id·title·code_file·dataset_sources의 pool 한 칸뿐인지 점검. 로그 `logs/check_v20.log` |
| `req/commit_Av20.json`, `req/commit_Dv20.json` | expq 요청서. requester S1(`ctx_e33261833b1a`), 알림 S1. **이 카드는 submit하지 않음** |

assert 셀은 커밋 실행(FAST_COMMIT)에서도 돕니다. 그래서 커밋만으로 "붙은 pool이 판 20 하나뿐"을 확인합니다(행 수는 parquet 메타데이터만 읽음, 몇 초 추정).

## 4. A 대비 기대 (추정)

- LB Δ(Av20 − A) **−0.003 ~ +0.005 (추정)**. 근거: pool은 svc4의 draw(수는 matched_counts로 묶임)와 comp_stack의 extra 몫(0.5)에만 들어가고, 주 판독기(LoRA·GLM 우도)는 pool을 안 씁니다.
- 공개 0.730과의 차이: Av20이 공개 노트북 계산에 더 가깝습니다(pool 판까지 같음). 남는 차이는 GLM 거울 데이터셋 판·도커 이미지 판입니다(추정).
- D 대비 Dv20도 같은 폭(추정). 27B 칸은 pool을 쓰지 않습니다.

## 5. 쓰는 조건 (결과 전 고정, S1 기본값)

| A 의 LB | 할 일 |
|---|---|
| **< 0.725** | Av20을 다음 제출로(S1이 expq에 `commit_Av20.json` → 제출) |
| ≥ 0.725 | Av20·Dv20은 보관. 제출 칸을 쓰지 않음 |

- D를 낼 차례이고 A가 0.725 아래였으면 D 대신 Dv20을 냅니다(S1 결정).
- 판정은 LB 띠로만 합니다(A 스택 OOF 없음, R31′). Av20 − A의 차이는 `tools/workflow/mde.py` 예상 SD와 함께 적고, +2 SD 아래는 "잡음 안"입니다.
- 실패하면 배우는 것: A 재현이 0.730에 못 미친 까닭이 pool 판인지 아닌지.

## 6. 외부 자료 기록 줄 (R34)

| 입력 | 올린 사람 | 라이선스 | 판 | 쓰는 것 |
|---|---|---|---|---|
| `crtproduction/name-that-llm-open-pool` | crtproduction | **CC BY-SA 4.0** (Kaggle 라이선스 칸, 12-09 조회) | **Kaggle 판 20**: `ntl_open_pool.parquet` 122,298,391 B, 2026-11-30 03:39 UTC, 245,586행, 30열 (받기 `kaggle datasets download crtproduction/name-that-llm-open-pool/20 -f ntl_open_pool.parquet`) | 데이터만(학습 가중치 아님). 행마다 원 출처·라이선스(`source_dataset`, `source_license`) 있음 |
| `blkbeansoymilk/ntl-open-pool-v20` | 우리 계정(비공개) | CC BY-SA 4.0 (원본 그대로, 같은 조건으로 나눔) | 위 파일 바이트 그대로 | Av20·Dv20의 pool 입력 |

- 받은 파일 sha256 `135ab360b3791ac776d051f2705d516d77bf98c6ebe792041ca601a4a76780ec`.
- 그 밖의 외부 가중치·자료는 A·D와 같습니다(`analysis_v18/H6_public/sources.md`, `analysis_v19/H2_D/design.md` 1절). 이 카드가 더하는 남의 가중치는 **없음**.

## 7. 시간

- CPU: 받기·올리기·만들기·점검 합쳐 30분 안(추정). GPU 0.
- push·제출하지 않습니다(S1 몫).
