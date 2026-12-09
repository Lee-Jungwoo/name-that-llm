# v19-H3 결과: Av20·Dv20 예비판 준비 끝 (push·제출 없음)

설계 커밋 `6f266d5`(design.md). 로그: `logs/make_v20.log`, `logs/check_v20.log`, `logs/dataset_create.log`.

## 판 20 받기

| 항목 | 값 |
|---|---|
| 받은 길 | `kaggle datasets download crtproduction/name-that-llm-open-pool/20 -f ntl_open_pool.parquet` (Kaggle CLI 2.2.5는 `owner/slug/<판>`을 받음) |
| 파일 | `ntl_open_pool.parquet` 122,298,391 B, 2026-11-30 03:39 UTC (판 20 파일 목록과 같은 크기·시각) |
| 행·열 | **245,586행**, 30열. A가 읽는 열 `text`, `model`, `flag_train_prompt_regen`, `match_weight`, `prompt_group` 모두 있음 |
| 라벨 | 18개 모두 있음(가장 많은 gemini-3.8-flash 27,019, 가장 적은 qwen3.8-max 4,566). `flag_train_prompt_regen` 참 0행, `match_weight` 빈 값 0 |
| sha256 | `135ab360b3791ac776d051f2705d516d77bf98c6ebe792041ca601a4a76780ec` |
| 라이선스 | CC BY-SA 4.0 (Kaggle 라이선스 칸) |

## 우리 사본

- `blkbeansoymilk/ntl-open-pool-v20`: 비공개, ready, 파일 `ntl_open_pool.parquet` 하나 122,298,391 B, 라이선스 CC BY-SA 4.0, 설명에 원본 slug·판·행 수·sha256·라이선스.
- 다른 입력에 `ntl_open_pool.parquet`가 없는지 API로 봄: A·D의 다른 dataset_sources 32개, kernel_sources 10개 파일 목록에 0개. 그러니 v20판은 pool 파일을 하나만 붙입니다.

## 커널 틀 (make_v20.py)

| 판 | 슬러그 | 원본 | 셀 | 바꾼 것 |
|---|---|---|---|---|
| Av20 | `blkbeansoymilk/ntl-v19-h3-av20` | `analysis_v18/H6_public/kernel_A` (sha256 3f2917ce…) | 37 → 38 | dataset_sources 칸 2: pool → 우리 사본; 셀 2·5·6 슬러그 이름 한 줄씩; 셀 7 앞 assert 셀 |
| Dv20 | `blkbeansoymilk/ntl-v19-h3-dv20` | `analysis_v19/H2_D/kernel_D` (sha256 86207cb2…) | 40 → 41 | 같음 |

## 점검 (check_v20.py --online)

- `== CHECK V20 PASS ==`: 판마다 N1~N8(바뀐 셀 = 2·5·6, 바뀐 줄 3개 = 슬러그 이름뿐, 마크다운 0, 새 셀 = assert 셀 하나), M1~M5(메타 차이 = id·title·code_file·dataset_sources 한 칸, 비공개·인터넷 끔·T4·docker_image 없음), R1~R4(요청서 차이 키, download_dir 없음, **expq.validate 오류 0**), assert 셀 selftest S1~S3(하나 통과, 둘이면 실패, 행 수 다르면 실패), 온라인 O1~O3.
- `make_v20.py`: `== Av20 VALIDATE PASS ==`, `== Dv20 VALIDATE PASS ==` (남의 출처는 해제 시각 12-09 14:20 KST 뒤라 경고로만 나옴).

## 요청서 (submit하지 않음)

- `req/commit_Av20.json` (job `v19_h3_av20_commit`), `req/commit_Dv20.json` (job `v19_h3_dv20_commit`). requester S1 `ctx_e33261833b1a`. 쓰는 조건은 design.md 5절(A LB < 0.725이면 Av20을 다음 제출).

## 삭제함

- `out/v19/H3/dl20/` (받은 파일의 하드링크, 공간 0 B). 남김: `out/v19/H3/upload20/`(올린 사본 117 MB, check_v20 S·O 점검이 씀; 이 카드 판정이 끝나면 지워도 됨), `out/v19/H3/src_metadata_latest.json`(원본 데이터셋 메타, 출처 기록).

## LB 판정 (S1, 12-10 00:29)

- Av20c(`blkbeansoymilk/ntl-v19-h3-av20c` v1) 제출 59590262 → **LB 0.729**.
- A 띠(결과 전): ≥ 0.685 확실한 개선, < 0.700 재현 실패, ≤ 0.655 A 계열 멈춤 → **재현 성공·확실한 개선**. v19-H3 쓰는 조건 LB < 0.720 아님 → A v22 다시 만들지 않음.
- v19 기준 0.659 대비 +0.070. 공개 0.730과 0.001 차이(LB 흔들림 ±0.002 안).
- 이후 A 위 판(D″·A′·ApackD·ApackDc3·AS27)의 비교 기준은 Av20c 0.729(또는 max(A′, Av20c)).
