# v24-H8 R101 Kimi 덮개: den42pin Kimi-K3 한 패스 104k → **140k** + kirilltym V54 VRAM 패치, LB 한 칸 — design (결과 전)

- T1 v24-H8(task_6bb4eef7c299, dispatch ctx_13bb93519ee2), 2026-12-18 01:2x KST. 근거: agy R1 `out/orchestration/research/R1_kaggle_public_agy_20261218-0005.md` P0-3 · `out/orchestration/spec_v24.md` 덧붙임 1 R101 · R102 · 지시서 `out/orchestration/spec_T1_v24_H8.md`.
- 비교 기준(R18): **v24 = den42pin**(커널 `blkbeansoymilk/ntl-v23-h4-den42pin` v1, 빌드 `analysis_v23/H4_pinned/make_h4.py`, ipynb sha 10eb5a53…, 제출 59953643 **LB 0.744**, 채점 런 428분).
- 가설 한 줄: den42pin의 Kimi-K3 한 패스가 읽는 행(지금 약 17 %)을 늘리면 LB가 오른다. 바꾸는 손잡이는 **Kimi 덮개 하나**(상수 1줄)이고, VRAM 패치는 그 덮개를 받치는 짝으로 함께 옮긴다(지시서: 한 묶음). 다른 단계 바꿈 0(R94).
- 외부 가중치: den42pin과 같은 입력(데이터셋 · 모델 · 커널 판 고정 그대로). 새 입력 0. 옮기는 코드: kirilltym `glm-kimi-atlas-which-vote-changed-the-score` **V54**(Apache-2.0 표기, `out/v24/H3/pull_kir54/` ipynb sha 6fa16b69…, v24-H3가 `/54` 고정 재pull로 sha 일치 확인), `kimi_reader.py` `final()` 한 덩어리.
- 예산(승인): 서버 CPU ≤ 1.5h, Kaggle GPU 커밋 런 ≤ 0.3h(FAST_COMMIT, 1판, 실패 시 같은 바이트 1번), 제출 1칸(R101 직접 제출), 받기 ≤ 2GB.

## 0. 옮기는 줄 (den42pin에 있는지, 값)

| 무엇 | den42pin 자리(code 셀) | den42pin 값 | 이 카드 |
|---|---|---|---|
| Kimi 한 패스 위치 한도 `KIMI_POSITIONS` | 27 `kimi_plan.py` | **104_000** | **140_000** (지시서 250_000에서 낮춤, 0.2) |
| `kimi_reader.GState.final()` 출력 버퍼 | 35 `kimi_reader.py` | `logp` · `ent` · `m2` · `top1` 넷, 1024행 청크마다 `p = lp.exp()` · `pl = p * lp` 만듦 | V54 그대로: `logp` 하나, `p` · `pl` 안 만듦(+ V54 설명 주석 1줄) |

- 쓰는 길: `kimi_worker.compute` → `prepare_pass(..., plan.KIMI_POSITIONS)`가 Kimi 큐(`kimi_plan.candidates`: Kimi 근처 `near` 먼저, 그다음 작은 여백 `extra`) 앞에서부터 **통째 글**을 한도까지 담습니다. 두 카드 나눔 검사(`max(카드 몫) ≤ 한도 // 2`)도 같은 상수를 씁니다. **이 상수 말고 Kimi 행 수를 묶는 다른 상수는 없습니다**(공개 cover50이 `--max-cover`만 바꾸고 `TOKEN_LIMIT`에 묶여 NO-OP였던 꼴이 여기는 없음: `GLM_POSITIONS_FOR_KIMI` 20k는 GLM 대조표 행만 정하고 Kimi 읽기 행은 안 묶음).
- V54 패치가 지우는 `ent` · `m2` · `top1`은 Kimi 쪽에서 아무도 안 읽습니다(`kimi_worker.restore`는 `logp` · `pooled`만 씀; den42pin 셀 22 · 25 · 26 · 30의 `ent`/`top1`은 GLM 읽기 쪽 다른 코드). `logp`는 같은 식(`lp.gather`) 그대로라 비트 같음.
- 구조 같음: V54와 den42pin의 Kimi 모듈 diff는 이 `final()` 덩어리 + `kimi_apply`의 ntl_budget(옮기지 않음, v24-H3와 같은 결정) + 끝 빈 줄뿐입니다. **V54도 KIMI_POSITIONS는 104_000**입니다(덮개를 늘린 공개 판은 없음 — 받아 둔 공개 판 28개 모두 104_000).

## 0.1 VRAM — 왜 250k가 아니라 140k인가

- V54 패치가 줄이는 것은 **마지막 lm-head 단계의 청크 버퍼**입니다: `p`, `pl` 두 개 × 1024행 × 어휘 163,840 × 4 B = 1.34 GB(1.25 GiB) ≈ 저자 표기 −1.28 GB/GPU. 이 단계는 이미 `self.h` · banks를 놓은 뒤라 정점이 아닙니다.
- 정점은 **층 반복(MoE 층)** 입니다. 위치 하나당 카드에 같이 살아 있는 것(코드 읽기, Kimi H 7,168 · 잠재 3,584): `h` fp32 28.7 KB + GPU banks 3개(`gpu_banks=3`, bf16) 43.0 KB + `x2` fp16 14.3 KB + MoE `xl` 7.2 KB · `y` fp32 14.3 KB + `finish`의 임시(up proj · shared MLP · 합) 약 43 KB ≈ **위치당 약 150 KB**, 고정 몫(층 가중치 fp16 약 1.3 GB + 전문가 역양자화 · CUDA 문맥) 약 2.2 GB (추정).
  - 카드당 69k 위치(v22-H5 실측 한 패스 137,828 토큰, OOM 없음, `out/v22/H5/kernel_out_kimi3/h5k/kimi_stage.log`): 약 12.6 GB → T4(약 14.6 GiB) 안. 원저자 siddhant `kimi_stage.py`의 카드당 묶음 기본값도 `--group_tokens 70000`입니다.
  - **250k = 카드당 125k**: 약 21 GB → **OOM이 거의 확실**(추정). V54 패치는 이 층 반복 정점을 줄이지 않습니다. 80k/카드(160k)도 약 14.2 GB로 여유가 0.5 GB 아래라 고르지 않습니다.
- OOM이면 `kimi_apply.run`의 `subprocess.run(check=True)`가 예외 → `report["reason"]`만 남고 **Kimi 투표도, 그것이 주는 ATLAS `PAIR_HINT`도 빠진 판**이 채점됩니다(den42pin보다 낮을 것, 추정). 칸 하나를 잃고 아무것도 못 배웁니다.
- 그래서 **140k(카드당 70k, 실측 69k에서 +1.3 %)** 로 갑니다. V54 패치는 지시서대로 함께 옮기되 그 몫은 '마지막 단계 정점 여유'로만 적습니다(250k를 열어 주지 않음).

## 0.2 덮개 행 수 (CPU 리허설, `rehearse_h8.py` → `logs/rehearse_h8.log`)

den42pin의 `prepare_pass` · `balanced_splits` · `kimi_reader.Tok`(진짜 Kimi tiktoken.model)을 train 2,699글에 돌렸습니다(숨은 test 큐 대신, 무작위 순서). 글당 Kimi 토큰 중앙 130 · 평균 147.1.

| KIMI_POSITIONS | 읽는 글 | test 4,052행 대비 | 위치 | 카드 몫(검사 한도) |
|---|---|---|---|---|
| 104,000 (den42pin) | 695 | 17.2 % | 103,292 | 51,671 / 51,621 (≤ 52,000) |
| **140,000 (이 카드)** | **937** | **23.1 %** | 139,478 | 69,764 / 69,714 (≤ 70,000) |
| 160,000 | 1,068 | 26.4 % | 159,440 | 79,720 / 79,720 |
| 250,000 (지시서) | 1,678 | 41.4 % | 249,307 | 124,656 / 124,651 |

- 104k 값은 R1의 '약 672행 = 16.6 %'와 맞습니다. 140k는 **+242글(+35 %)**.
- 늘어나는 것은 **큐가 그만큼 길 때만**입니다(큐 = near + extra, 숨은 test에서 길이를 못 잼). extra는 '위 두 반 차 < 1.0'인 GLM 아닌 행 전부라 937글을 넘을 것으로 봅니다(추정).

## 0.3 NO-OP 점검 (agy R3 12-18: 공개 cover50 교훈)

- **FAST_COMMIT 커밋 런은 Kimi 셀을 돌리지 않습니다**(셀 38 `if not FAST_COMMIT:`; 보이는 test 3행). 숨은 test 채점 런 로그는 볼 수 없습니다(v24-H4 result.md와 같은 사정). 그래서 '커밋 런 로그에서 Kimi 행 수가 는 것'은 **이 카드로 잴 수 없고**, 대신 아래 셋을 제출 전 문으로 둡니다. 하나라도 어긋나면 제출하지 않고 status.
  1. 빌드 점검(R80): code diff가 정확히 이 두 덩어리, `kimi_plan.KIMI_POSITIONS == 140_000`, 그리고 **Kimi 행 수를 묶는 다른 상수가 바뀌지 않았고 따로 없음**(0장 코드 읽기 — `prepare_pass`가 `plan.KIMI_POSITIONS` 하나만 씀).
  2. 커밋 런 출력(`kernel_out`)의 `kimi_plan.py`에 `KIMI_POSITIONS = 140_000`, `kimi_reader.py`의 `final()`이 V54 꼴(실제로 Kaggle이 쓴 파일)인지.
  3. CPU 리허설: 같은 코드 · 진짜 토크나이저로 140k가 104k보다 글을 더 담고(695 → 937) 두 카드 검사에 안 걸림(위 표).
- 남는 NO-OP 위험: 숨은 test 큐가 695글보다 짧으면 두 판이 같음(추정 확률 낮음). 이는 LB로만 보입니다(= 0.744). 결과 해석에 적습니다.

## 0.4 R97 시간 장부

- Kimi 한 패스 시간 맞춤(v22-H5 두 점, 584행 2,180 s · 926행 137,828토큰 2,852 s): **T ≈ 994 s + 0.0135 s/위치**(추정, 두 점; 같은 siddhant 읽기 코드).

| | 위치 | Kimi 한 패스 | 늘어남 |
|---|---|---|---|
| den42pin 104k | 103,292 | 2,388 s | — |
| **이 카드 140k** | 139,478 | 2,877 s | **+489 s ≈ +8.2분** |
| (지시서 250k) | 249,307 | 4,360 s | +1,972 s ≈ +32.9분 (시간은 45분 안이나 VRAM으로 버림) |

- 장부: 428 + 8.2 = **436분**, 9h(540분)까지 **여유 약 104분**(추적기 난독화 띠 ±30분 위 끝으로 74분). **늘어나는 시간 ≤ 45분 문 안**.
- V54 패치는 `ent` · `m2` · `top1` 계산을 빼서 마지막 단계가 조금 빨라짐(몇 초, 무시).
- v24-H4(GLM 덮개 +26분)와 합치지 않습니다(R94, 따로 판).

## 0.5 남는 위험

- **바꿈 상한**: `kimi_plan.update`는 `바뀐 행 > 0.25 × 읽은 행` 또는 `> 0.08 × n`(n 4,052 → 324행)이면 예외 → Kimi 전체가 빠짐. 937글이면 0.25 × 937 = 234행이 먼저 걸리고, 이는 104k 때(0.25 × 695)와 같은 비율 상한이라 새 위험은 작습니다(추정). 손대지 않습니다(한 손잡이).
- VRAM: 카드당 70k는 실측 69k의 1.3 % 위입니다. 정점 추정 오차가 크면 OOM → Kimi 빠진 판(0.1). 확률 약 10 %(추정).
- 호스트 RAM: host banks 5개 × 70k × 14.3 KB × 2카드 ≈ 10 GB, v22-H5와 같은 수준.

## 1. 빌드 (R100 고정, make_h4 꼴)

- `make_h8.py`: den42pin ipynb 원문 바이트(sha 10eb5a53 확인)에서 두 덩어리만 원문 문자열로 바꿉니다(각 대상이 원문에 정확히 한 번; `final()` 덩어리는 GLM 읽기에도 비슷한 줄이 있어 Kimi 쪽 이름 `lp`로 고유하게 잡음). 그 밖의 바이트는 그대로.
- `kernel-metadata.json` = den42pin 것 그대로(docker `2757e0c7…` · `docker_image_pinning_type: original` · 입력 판 고정 · T4 · 인터넷 끔). 바꾸는 키는 `id` · `title` · `code_file`뿐. 슬러그 `blkbeansoymilk/ntl-v24-h8-kimicov`.
- R80 CPU 점검: code diff = 이 두 덩어리뿐(KIMI_POSITIONS −1 +1, final() V54 hunk), V54 `final()`과 문자열이 같음, markdown · notebook metadata 같음, 파이썬 셀 파싱, `FAST_COMMIT` 있음, 0.2 리허설을 빌드 결과물 모듈로 다시 돌려 937글 · 검사 통과. diff는 result.md에.

## 2. 실행 · 제출

- Kaggle 동시 실행 이 카드 몫 1개. expq `kaggle_kernel`(timeout_h 0.3). 커밋 런 > 0.3h면 멈추고 status.
- COMPLETE · `submission.parquet` 있음 · pull -m docker_image에 `2757e0c7` · 0.3 문 ①②③ 통과 → 제출 1칸(메시지 'R101 Kimi cover 104k->140k + V54 VRAM patch on den42pin'). 지시서 메시지의 250k를 실제 값 140k로 적습니다.
- **제출은 UTC 12-18 00:00(KST 12-18 09:00) 이후**. 제출 직전 그 UTC 날 우리 제출 수를 세어 5 이상이면 다음 UTC 날로 미룹니다.

## 3. 판정 (결과 전, R101 · 지시서, 고치지 않음)

| LB | 판정 |
|---|---|
| **≥ 0.745** | 새 기준(Kimi 140k 고정, 다음 손잡이를 그 위에). 다음 한 걸음은 VRAM을 실측하는 P0(카드당 80k ~ 125k) 또는 gpu_banks · 2패스로 250k(S1) |
| **= 0.744** | 같은 방향 한 걸음 더(S1이 정함). 단 0.3의 NO-OP(큐 < 695글)와 못 가름 |
| **≤ 0.742** | Kimi 덮개 방향 닫음. 단 OOM fallback(Kimi · PAIR_HINT 빠짐)과 못 가름 — 다시 열려면 VRAM P0 먼저 |
| 0.743 | 잡음 안(R74 0.002) — '= 0.744'처럼 읽고 S1이 정함 |
| 제출 오류(Timeout) | 장부 밖. 다시 내지 않고 S1에 알림 |

- R102 순위: 지금 우리 **597위**(0.744 동점 무리). **0.745면 약 400계단 위**(약 197위 근처, 지시서 값). 0.744면 순위 그대로.
- 기대(추정): 행 +35 %는 R1이 본 +140 %(250k)의 약 1/4 → R1 기대 +0.0020의 약 1/4 ≈ +0.0005. **p(≥ 0.745) ≈ 0.15**(추정). R74 잡음 0.002라 0.745 한 번은 잡음 안이며, 두 번 읽기는 이 카드 승인 밖(S1 몫).

## 4. 시간 추정
- 서버 CPU: 리허설 약 2분 · 빌드 · 점검 약 5분, 감시 sleep 루프. Kaggle 커밋 런 약 5 ~ 6분(v24-H4 5분 23초). 제출은 UTC 12-18 00:00 뒤, 채점 런 약 7.3h(장부 436분) — 그동안 감시만.
