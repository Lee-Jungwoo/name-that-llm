# v20-H21 result: Av734b 커밋 실행 (LB는 S1 제출 뒤 덧붙임)

- design 커밋 `439d43a`(결과 전) · 빌드 커밋 `d6ca308`(check_av734b PASS). T1 v20-H21, dispatch ctx_33cde716b42e.
- 판정 제안: **커밋 PASS, 제출 준비 됨(미제출).** LB 판정(design 5장, 결과 전 고정): Av734b LB ≥ Av734 LB + 0.001이면 Av734b를 기준으로, 아니면 Av734 유지. 제출은 S1이 Av734(59727891) LB를 본 뒤.

## 받은 판 · diff 요약

- `lightningv08/0-734-qwen3-8-27b-glm-gpt-style-pairs` **CLI 판 51**(scriptVersionId 381553919, 커밋 12-12 02:40:29Z), 받은 시각 2026-12-12 03:23:52Z. V47 ~ 50도 02:36 ~ 02:40Z 커밋. 판별 LB는 API에 없음(제목 0.734 그대로).
- 입력: dataset · kernel sources V46과 같음, model sources 같은 집합(순서만). 새 입력 없음.
- 셀: GPT 4-tag reader에 결정에 쓴 점수를 넘김(`_gpt_prior`) + `correct_crowding`(Luna · Sol · Terra, n/3 ± 2√(2n/9) 밖만) · comp_stack · atlas 빠짐 · V1 GLM 단계 파이썬 파일로 새로 · pipe · GSQ deadline 빠짐 · 입력 점검 한 셀로 합침. **Open Pool을 코드에서 읽지 않음**(prefit core = pool v13 190,588행 고정) → pool 칸 바꿈은 점수에 영향 없음. 표는 design.md 2 · 3장.

## 커밋 실행

| 항목 | 값 |
|---|---|
| expq job | `v20_h21_av734b`, 12:27:30 접수 → push v1 → QUEUED 약 10분 → RUNNING → done, 걸린 시간 15분 21초 |
| 커널 | `blkbeansoymilk/ntl-v20-h21-av734b` **v1**, 상태 COMPLETE |
| 로그 | `out/v20/H21/kernel_out_Av734b/ntl-v20-h21-av734b.log` — `Model inputs checked. GLM segment counts {'flash': 6, 'glm53': 19}`, `H3 Open Pool files: ['/kaggle/input/datasets/blkbeansoymilk/ntl-open-pool-v20/ntl_open_pool.parquet'] rows: [245586] (v20 = 245,586)`(28.6 s), Traceback 0, `H3 FAIL` 0, 마지막 줄 46.8 s |
| submission.parquet | FAST_COMMIT CPU 미리보기 3행, 열 `['id', 'model']`, sha256 `8ec476c35b6824a1dbb7745ec4bc2308cd40d2d4d758e82ef4e69042159dbed3`(Av734p20 미리보기와 같음, 같은 CPU SVM 셀) |
| variant-proof.json | `{"variant": "crowding", "visible_preview": true, "rows": 3, "sha256": "8ec476c3…"}` |
| 노트북 sha256 | `2978773d2dda8161732ef4dc8ddc1d616e1c6182acd9494e3444b2ef978b2b5e`(39셀 = V51 38셀 + assert 셀 4) |

- class LM · crowding 셀은 `if CLM_ENABLED and not FAST_COMMIT`라 채점 런에서만 돕니다. 노트북 바이트에 그대로 있음은 check_av734b N8로 확인(`CLM_W, STYLE_SCALE = True, 0.50, 0.50`, `correct_crowding` 1).

## 제출 명령 (S1이 함; 워커는 내지 않음)

- `req/submit_av734b.json` → `.venv/bin/python tools/exp_queue/expq.py submit --file analysis_v20/H21_av734b/req/submit_av734b.json`

## LB

- 제출 59731403(12-12 12:53 KST) = **0.732**(12-12 20:2x 확인). Av734p20 0.734 − 0.002라 **FAIL**입니다. 기준은 Av734p20 그대로입니다.
- 읽기: V51의 GPT reader 결정 점수 넘기기 · Luna/Sol/Terra 빈도 교정이 공개 LB 기준으로는 이득이 아니었습니다(차 0.002는 잡음 폭 안일 수 있음, 추정).

## 삭제함

- 없음. 받은 소스 `src/`(노트북 · 메타), 커널 출력 `out/v20/H21/kernel_out_Av734b/`(약 180KB) 남김. 체크포인트 · 캐시 없음.
