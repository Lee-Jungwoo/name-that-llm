# v20-H21 design: Av734b = lightningv08 0.734 최신 판(V51) 사본, Open Pool 칸만 우리 판 20 (결과 전 커밋)

- 날짜: 2026-12-12 12:4x KST. T1 v20-H21 (task task_518f4f0a0555, dispatch ctx_33cde716b42e). 상위 S1 ctx_e33261833b1a. 근거 R64(ops_check WARN pub, ≥0.731 팀 288 → 321 / 2h).
- **가설 한 줄**: 공개 0.734 노트북의 V46 다음 판(V51: GPT reader에 실제 결정 점수 넘기기 + Luna · Sol · Terra 빈도 교정)을 그대로 쓰면 우리 LB가 Av734(V46 사본) 위로 0.001 이상 오릅니다.
- **바꾸는 요소 하나**: 공개 노트북 판 V46 → V51(공개 저자의 판 바꿈). 우리 쪽 변경은 Av734p20과 같은 규칙: pool 입력 칸(`crtproduction/name-that-llm-open-pool` → `blkbeansoymilk/ntl-open-pool-v20`) + `make_v20.ASSERT_CELL` 한 셀.
- **외부 가중치**: 있음, V46과 같은 입력(아래 2장). 12-09 14:2x 외부 자료 해제 아래. 공개 사본이라 R47 대상 아님.

## 1. 받은 것 (실행 안 함)

| 무엇 | 판 | 받은 시각 | 자리 |
|---|---|---|---|
| `lightningv08/0-734-qwen3-8-27b-glm-gpt-style-pairs` (id 138888739) 코드 + 메타 | **CLI 판 51**(`current_version_number`), scriptVersionId 381553919, 커밋 실행 2026-12-12 02:40:29Z(34 s, COMPLETE) | 2026-12-12 03:23:52Z (12:23 KST) | `src/` (노트북 258,467 B, sha256 `beaf5e73…124ae6`, 38셀) |

- 웹 판 목록(ListKernelVersions): V46 12-11 15:31Z → V47 · 48 · 49 · 50 · 51이 12-12 02:36 ~ 02:40Z에 잇달아 커밋(모두 COMPLETE, 29 ~ 34 s = FAST_COMMIT). 판별 공개 점수는 API에 없음. 제목은 그대로 "0.734"(R64 dateRun 40에 0.734 넘는 제목 없음). → **V51의 LB는 모름.** 노트북 첫 마크다운의 표에도 V51 점수는 없음(V46 0.734까지만).

## 2. 입력 diff (V46 `analysis_v20/H19_av734/src/` → V51)

| 칸 | 차이 |
|---|---|
| dataset_sources (28개) | **같음**(순서까지) |
| kernel_sources (10개) | 같음 |
| model_sources (9개) | 같은 집합, 순서만 다름 |
| competition_sources · docker_image · machine_shape · enable_* | 같음(docker_image는 우리 판에서 뺌, R45) |

- 입력이 V46과 같으므로 새 입력 표는 없습니다. 출처 · 라이선스는 `analysis_v20/H19_av734/design.md` 6장 그대로.
- 판 없이 최신을 붙이는 `lightningv08/ntl-olmo2-native24-final-inference-assets`(prefit core · GSQ · native · 문체 LM)는 V46 때와 같이 Kaggle이 커밋 때의 최신을 고정합니다.

## 3. 셀 diff (V46 40셀 → V51 38셀)

| V46 셀 | V51 셀 | 한 줄 요약 |
|---|---|---|
| 0 · 1 (md) | 0 · 1 (md) | 글 새로: "When does the ensemble predict Luna too often?" — V46의 GPT reader가 결정 뒤 라벨로 행을 고르고 결정 전 점수를 씀(515행 중 6행 + 쌍 규칙 1행 뒤바뀜) → 고침; Luna · Sol · Terra 빈도 교정. 저자 개발 대조: 5,004행 3,405 → 3,423(고침 38 · 망침 20, 18클래스 재현율 68.02 → 68.38%), 공식 2,699행 두 대조 Δ 0 |
| 2 | 2 | 설정: `V1_TEST_CSV` 정의가 여기로, 줄 정리(같은 FAST_COMMIT 규칙, STYLE_FILE 점검 같음) |
| 3 · 5 · 6 · 7 (장착 점검 · 그림) · 4 (그림) | 3 | **입력 점검 하나로 합침**: 모델 · 데이터셋을 ref로 찾는 `mounted()`, GLM 조각 19 + 6개 이름 · 바이트 크기 표 대조, GLM runner 확인. FAST_COMMIT에서도 돎. pool 이름은 코드에서 사라짐 |
| 8 (메인 시작: **Open Pool 읽기**, SVC pool · extra draw) · 9 (커밋 감사) | 4 | **pool을 읽지 않음**: 자산 데이터셋의 `ntl666-prefit`(provenance `pool_rows 190588, dataset_version 13` assert)을 풀어 씀. `--svc_w 0 --tfidf_w 0 --distort_w 0`, `--pool`·`--extra` 인자 없음 |
| 10 · 12 · 15 ~ 20 · 22 | 5 · 7 · 9 ~ 14 · 16 | 같음(바이트) |
| 11 (pipe.py) · 21 (gsq_stage.py) | 6 · 15 | deadline · timeout 빠짐(끝까지 기다림) |
| 13 (`atlas_infer.py`) | — | 빠짐 |
| 14 (native_q8.py) | 8 | 작은 고침(260 B 줄어듦) |
| 23 (infer.py) | 17 | 211줄 바뀜(정리; pool · extra 코드는 남았으나 인자 없이 꺼짐) |
| 24 (`comp_stack.py`, 50 KB) · 25 | 18 | comp stack 빠짐, `run()`만 남음 |
| 26 (실행 인자) | 19 | 같은 인자, FAST_COMMIT smoke 갈래 빠짐, 실패 시 raise |
| 27 | 20 | 지울 파일 목록에서 `open_pool.parquet` · `extra_matched.parquet` 빠짐 |
| 28 ~ 31 (V1 GLM 우도: 우리 설치 · 점검 · 단계 셀) | 21 ~ 29 | V1 단계를 파이썬 파일로 새로 씀(`segio.py` · `features.py` · `run_pipeline.py` · `ll_model.json` · `v1_token_features.py` · `prefix_variant_stage.py`), 고정 GLM 대기열 |
| 32 | 30 | 같음 |
| 33 (Sibling Odds · 타이포) | 31 | 결정에 실제로 쓴 점수(`_handoff_lp`)를 `_gpt_prior`로 다음 셀에 넘김; 입력 정렬 점검 raise로 |
| 34 · 35 (clm_member.py · gpt_writing_style.py) | 32 · 33 | clm_member 작은 고침 / 문체 같음 |
| 36 (class LM 셀) | 34 | `correct_crowding()` 새로(셋의 확률 합이 n/3에서 2√(2n/9) 넘게 벗어난 만큼만 odds 1/(1+3r/n), 한 번, 두 읽기 일치 때만), prior = `_gpt_prior`, `STYLE_SCALE 0.50` 따로, head sha 고정 줄 빠짐. `CLM_W 0.50` 같음, `if … not FAST_COMMIT` 같음 |
| 37 (FAST_COMMIT 미리보기) | 35 | 같음 |
| 38 (감사) | 36 | variant 이름 `calibration` → `crowding` |
| 39 (md 감사 글) | 37 (md) | 글 바뀜 |

**중요한 사실**: V51 코드는 `ntl_open_pool.parquet`를 어디서도 읽지 않습니다(pool 데이터셋은 메타에 붙어만 있음). 그래서 pool 판(20 / 22)은 V51 점수에 영향이 없습니다(코드 읽기로 확인; Av22c −0.100 걱정이 이 판에는 해당 없음). 그래도 브리프대로 칸을 판 20 사본으로 바꾸고 assert 셀을 넣습니다 — 커밋 로그로 장착을 확인하는 표시(`rows: [245586]`)일 뿐 점수 경로는 바뀌지 않습니다.

## 4. 만들 판

| 판 | 슬러그 | 원본 | 우리 변경 |
|---|---|---|---|
| **Av734b** | `blkbeansoymilk/ntl-v20-h21-av734b` | `src/` (V51) | pool 칸 1개 + assert 셀 1개(위치: V51에는 첫 pool 읽기 셀이 없으므로 **입력 점검 셀(셀 3) 바로 뒤 = 새 셀 4**). 이름 바꾼 코드 셀 0개(코드에 pool 이름 없음) |

- 비공개 · 인터넷 끔 · GPU T4 · docker_image 없음 · id_no 없음.
- 빌드 `make_av734b.py` = H19 `make_av734.py`의 build 규칙 그대로 + assert 자리 대체 규칙(첫 pool 읽기 셀이 없으면 `Model inputs checked` 셀 뒤). 점검 `check_av734b.py` = H19 `check_av734.py`의 N1 ~ N8 · M1 ~ M6 · R · S 그대로, 바뀐 것은 N2(assert 자리 규칙) · N5(바뀐 코드 셀 0개 허용) · N8(mirror2 이름이 한 셀의 GLM_FILES 표에 3개) · R1(요청자 · timeout 1.0)뿐.
- 실행: expq `kaggle_kernel` `req/av734b.json`(요청자 T1 v20-H21 ctx_33cde716b42e), timeout_h 1.0(stop 1.0h). FAST_COMMIT 짧은 경로(입력 점검 + pool assert + CPU 미리보기, 약 5 ~ 10분 추정).
- 커밋 점검(제출 전 필수): 커널 COMPLETE, 로그에 `rows: [245586] (v20 = 245,586)`, `Model inputs checked`, `Traceback` 0, `H3 FAIL` 없음, `variant-proof.json`(variant `crowding`, rows 3) · `submission.parquet`(id · model 2열, 3행) 있음. 노트북 바이트에 `correct_crowding` · `CLM_W, STYLE_SCALE = True, 0.50, 0.50`이 그대로 있음을 점검 스크립트로 확인.
- 제출 요청서 `req/submit_av734b.json`(`s1_decision: true`, H19 꼴)만 만듭니다. **제출하지 않습니다**(S1이 Av734 LB 뒤).

## 5. 판정 (결과 전 고정, LB 기준)

- 비교 대상(R18): Av734p20(v20-H19, 제출 59727891) LB — 아직 PENDING. Av734 LB가 나온 뒤 S1이 Av734b를 냅니다.
- **Av734b LB ≥ Av734 LB + 0.001 → Av734b를 기준으로**(v21 기준 교체 제안). **아니면 Av734 유지.**
- 기대(추정): 저자 개발 대조 +18 / 5,004 = +0.0036 BA(같은 ID 개발 값, 공식 2,699행 Δ 0) → LB +0.000 ~ +0.002. 성공 확률(+0.001 이상) 약 40%(추정).
- Av734b 커밋이 FAIL(입력 점검 · Traceback)이면 제출 요청서를 만들지 않고 S1에 보고합니다.

## 6. R43 시간 장부 · V1 덮개

- 칸 더하기 없음(공개 판 그대로). 시간: V51은 comp stack · atlas를 빼고 pipe · GSQ deadline을 뺐습니다(끝까지 기다림). 공개 V51의 채점 런 시간은 볼 수 없음. V46이 9h 안에 0.734를 낸 것과 같은 GPU 단계(reader · native · GSQ 3.25% · V1 40% 대기열 · class LM)이므로 9h 안이라고 봅니다(추정). 9h를 넘으면 LB 칸이 오류로 나오며 그때 Av734 유지.
- V1 덮개: 노트북 글 "highest-priority 40% of passages"(V46과 같음). 20% 아래 근거 없음.

## 7. 삭제 계획

- 받은 소스(`src/`)는 노트북 · 메타 · 작은 파일뿐이라 남깁니다. 커널 출력 `out/v20/H21/kernel_out_Av734b/`(작음) 남깁니다. 체크포인트 · 캐시 없음.
