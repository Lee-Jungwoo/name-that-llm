# v18-H6 결과: 12-10 00:00 KST 공개 자료·외부 가중치 해제 대비 준비 (12-08, push·실행·제출 0, GPU 0분)

- 설계: `design.md` 492faa6(결과 전), 10장 덧붙임(구현 메모, 결과 전). 목록 `sources.md` 88906b3.
- **준비만 했습니다.** 12-10 00:00 전에는 외부 가중치가 든 커널을 push·실행·제출하지 않았고, 남의 가중치·OOF 파일을 받지 않았습니다(받은 것: 공개 노트북 코드·메타데이터 18판, 입력 49개의 메타데이터).

## 1. 판정 입력 (준비 끝 여부, design 9장)

| 항목 | 결과 | 근거 |
|---|---|---|
| 목록 `sources.md` | 끝: 상위 12개 노트북 모두 같은 입력 46개, 검증 최고 0.730, 구성 요소 표·라이선스·시간 구조·B0 근거 | `logs/survey_sources.log` |
| 커널 틀 A·A′·B | `check_kernel.py` 3판 모두 PASS(원본 셀 바뀜 0, 비공개, docker_image·id_no 없음, 출처 = 원본(+ B는 우리 H11 데이터셋), 지금 가드로는 push 막힘) | `logs/check_kernel.log` |
| B 우리 코드 경로 CPU smoke | **19/19 PASS**(1분 58초, 최대 0.75 GB): 작은 무작위 Qwen3 40층 + 가짜 어댑터·OOF, 정상·검증 불일치·마감·fold 상한·어댑터 없음 경로, 섞기 라벨 이름 맞추기·정규화·공식 값·id 불일치, 노트북 실행 셀 채점·커밋·실패 경로 | `logs/smoke_b.log` |
| expq 해제 패치 | `apply_open.sh --check` 적용 가능(적용 안 함). 패치한 사본에서 시험 60개 OK(새 시험 `test_sources_open_after_time`: 시각 전 거절, 뒤 허용, 시간대 없는 값·키 없음은 닫힘, 대회 출처·제출 계정 규칙 그대로) | `logs/apply_open_check.log`, `logs/allowlist_patch_test.log` |
| expq 요청서 | `req/commit_{A,Ap,B}.json`: 지금 가드로는 출처 오류 1건, 패치 + 해제 시각 뒤 오류 0 | `logs/req_validate.log` |
| 00:00 점검 예행 | `at_open_check.py`(12-08): 원본 sha256 같음, 입력 46/46·47/47 열림 → A·A′·B GO | `logs/at_open_check_rehearsal_1208.log` |
| B0 받기 | `b0_fetch.sh`: 지금은 거절(종료 3) 확인 | design 10.1 |

판정 입력: **준비 끝(A 바로 push 가능, B 틀·smoke 끝, 패치 준비, B0는 00:00 뒤 CPU)**. 결과 LB는 12-10 제출 뒤 S1이 design 7장 띠로 판정합니다(A: ≥ 0.685 확실한 개선, < 0.700 재현 실패 표시, ≤ 0.655 A 계열 멈춤).

## 2. 알게 된 것

- 공개 상위는 여전히 한 계열 포크입니다. 12-08 공개 최고 검증 점수는 0.730이고, "0.731+"·"0734"는 제목뿐입니다. 비공개 LB 상위는 0.78 ~ 0.83입니다.
- 공개 n14b_clean의 한 구성원(nishantdahal `lora_qwen3_14b`, Qwen3-14B-Base 앞 27층)은 단독 0.611(공개 설명)로, 같은 백본·같은 층의 우리 H11 단독 OOF 0.6376보다 낮습니다(분할·지표 정의가 다를 수 있음, 추정). B의 양수 근거가 될 수 있지만 공개 분해 근거(자체 LoRA 15 ~ 25% 섞기 −0.004 ~ −0.006)는 음수입니다.
- 공개 V22는 Stage 1(판독기 6 + GSQ + native)을 7.0시간 안에, V1 GLM 우도를 8.8시간까지 씁니다. B의 H11 fold 3은 숨은 test 4,000 / 6,000행에서 1.07 / 1.61시간(추정)이고 V1 몫에서 빠집니다. 가드(7.3시간)로 V1에 1.5시간 이상을 남깁니다.
- expq 데몬은 출처 가드 코드를 메모리에 들고 있습니다. 패치를 적용한 뒤 **데몬 재시작이 한 번 필요**합니다(재시작 전 접수 단계 `load_kernel_meta`가 옛 가드로 거절). 패치는 시각 잠금이라 00:00 전에 적용·재시작해도 안전합니다.
- 공개 라벨 순서는 `sorted`, 우리는 gpt 먼저입니다. 섞기는 이름으로 맞춥니다.

## 3. 파일

- 설계·목록: `design.md`, `sources.md`. 도구: `survey_sources.py`, `sources_table.py`, `at_open_check.py`, `b0_fetch.sh`.
- 커널: `make_kernel.py`, `check_kernel.py`, `kernel_A/`, `kernel_Ap/`, `kernel_B/`(각 `make_record.json`), B 코드 `make_h11_reader.py` → `h6_h11.py`(v16-H7 커널 원문 함수 20개 + main), `h6_mix.py`, smoke `smoke_b.py`.
- expq: `allowlist_open.patch`, `apply_open.sh`, 요청서 `req/`.
- 원자료(커밋 안 함): `out/v18/H6/pull/`(노트북 18판), `sources.json`, `assets_listing.txt`, `list_date.txt`.
- 공개 노트북 코드(kernel_A·Ap·B 안)는 Kaggle 기본 Apache 2.0이고, 출처는 끝 셀 주석과 `sources.md` 1장에 적었습니다.
- 삭제함: `out/v18/H6/smoke_b` 39M(smoke 산출물), `out/v18/H6/at_open` 636K(00:00 점검 예행 출력).
