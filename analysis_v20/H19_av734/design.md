# v20-H19 design: Av734 = 공개 0.734 사본, Open Pool만 우리 판 20 사본 (결과 전 커밋)

- 날짜: 2026-12-12 10:4x KST. T1 v20-H19 (task task_d550b2fed024, dispatch ctx_fc6939dedd10). 상위 S1 ctx_e33261833b1a.
- 근거: `out/orchestration/reflection_20261212-1020.md` 1.2 · 3.1 (S8 반성 26회).
- **가설 한 줄**: lightningv08 "0.734 | Qwen3.8-27B + GLM + GPT Style & Pairs"(A와 같은 저자, A 다음 판)의 노트북 바이트를 그대로 쓰고 Open Pool만 우리 판 20 고정 사본으로 바꾸면, 우리 LB가 Av20c 0.729에서 0.733 ~ 0.734(추정)로 오릅니다.
- **바꾸는 요소 하나**: A(Av20c) → 0.734 노트북 판(공개 저자의 판 바꿈). 우리 쪽 변경은 Av20c와 같은 두 가지뿐입니다: pool 입력 칸 · 장착 점검 이름(`name-that-llm-open-pool` → `ntl-open-pool-v20`)과 assert 셀 하나(`make_v20.ASSERT_CELL` 바이트 그대로).
- **외부 가중치**: 있음(아래 표). 12-09 14:2x 외부 자료 해제 아래. 공개 사본이므로 R47 대상 아님.

## 1. 받은 것 (실행 안 함)

| 무엇 | 판 | 받은 시각 | 자리 |
|---|---|---|---|
| `lightningv08/0-734-qwen3-8-27b-glm-gpt-style-pairs` (id 138888739) 코드 + 메타 | **CLI 판 46**(`current_version_number`), 마지막 실행 2026-12-11 15:31:35Z, scriptVersionId 381349801(출력 목록 토큰) | 2026-12-12 01:23:47Z (10:23 KST) | `src/` (노트북 347,469 B, sha256은 make_record.json) |
| 같은 커널 커밋 출력(로그 · 작은 파일) | 같은 판 | 10:24 KST | `src_out/` (로그, 스크립트 .py 19개, 미리보기 submission.parquet 3행) |
| `sanpier/0-734-glm-ramp-class-tagged-gpt-sibling-lm` (id 151170550; 브리프의 `0-733-…` 슬러그는 이름이 바뀌어 404, 지금 제목 "🏆 0.734 \| GLM Ramp + Class-Tagged GPT Sibling LM") 코드 + 메타 | **CLI 판 2** | 10:24 KST | `src_sanpier/` (B안 · 대안용) |

## 2. 먼저 확인 (CPU)

### (a) 0.734 판의 Open Pool 판 → **판 20 (추정, 직접 확인 불가)**

- 메타 `dataset_sources`에 `crtproduction/name-that-llm-open-pool`이 판 표기 없이 있습니다. Kaggle API(`get_kernel`)는 입력 데이터셋의 판 번호를 주지 않습니다.
- 공개 커밋 로그(`src_out/*.log`)는 FAST_COMMIT 짧은 경로라 pool을 읽지 않습니다. 찍힌 것은 `inputs checked: 36 absent: []`뿐이고 행 수가 없습니다. 출력 `variant-proof.json`도 `rows: 3`(보이는 test 3행)입니다.
- 데이터셋 최신 판(22, 348,023행)은 2026-12-08 04:44Z부터 그대로입니다(`datasets files`: `ntl_open_pool.parquet` 169,394,683 B, 12-08 04:44:24). 그래서 0.734 실행(12-11 15:31Z)이 "최신"을 붙였다면 판 22입니다.
- 그런데 pool을 읽는 코드(셀 8 SVC pool · extra draw, 셀 24 `load_extra_passages`)는 A(V22)와 **한 글자도 다르지 않습니다**(셀 24의 차이는 GLM 정렬 키 이름뿐). v19-H9 Av22c(같은 코드 + 판 22)는 **LB 0.629(−0.100)**였습니다. 같은 코드가 판 22로 0.734를 낼 수 없으므로, 0.734 채점 런은 웹 UI에서 고정된 옛 판(판 20)을 붙였다고 봅니다(추정; Kaggle 웹 편집기는 붙인 때의 판을 고정함).
- 결론: **판 20으로 보고 p20 판만 빌드합니다.** 원문 그대로 판(raw = crtproduction 최신 = 판 22)은 Av22c가 이미 −0.100을 보였으므로 짓지 않습니다. 대신 B안은 아래 3장의 sanpier 사본입니다.

### (b) GLM 조각 데이터셋 → **이름 · 바이트 크기 같음, sha는 못 봄 → 노트북 것(tbn12321 mirror2)을 씀**

| 묶음 | tbn12321 mirror2 (0.734가 씀) | jinghengwu (A · Av20c가 씀) | 비교 |
|---|---|---|---|
| GLM-5.3 a (seg00 ~ 09) | `glm53-iq3xxs-segs-a-mirror2`, 2026-11-25 | `ntl-glm53-iq3xxs-segs-a`, 2026-11-01 | gguf 10개 이름 · 바이트 크기 모두 같음(12,753,355,264 / 15,651,714,688 / 14,583,346,912 × 8). mirror2에만 LICENSE 4,263 B |
| GLM-5.3 b (seg10 ~ 18) | `glm53-iq3xxs-segs-b-mirror2`, 11-25 | `ntl-glm53-iq3xxs-segs-b`, 11-01 | gguf 9개 이름 · 크기 같음(14,583,346,912 × 8, 16,345,433,920). mirror2에만 LICENSE |
| GLM-5.3-Flash (seg00 ~ 05) | `glm53-flash-iq3xxs-segs-mirror2`, 11-25 | `ntl-flash-iq3xxs-segs`, 11-01 | gguf 6개 이름 · 크기 같음. mirror2에만 LICENSE 1,070 B |

- sha256은 파일이 약 470GB라 받지 않았습니다(`df -h .` 여유 30GB). Kaggle API는 파일 sha를 주지 않습니다.
- 그래서 "sha가 같음"은 확인되지 않았습니다. 브리프 규칙(다르면 노트북 것)을 따르고, 그러면 노트북 바이트도 바꿀 필요가 없습니다(장착 점검 셀 3 · 6 · 7과 정렬 키가 mirror2 이름을 씀). 두 데이터셋 모두 지금 공개로 조회됩니다(12-12 10:3x KST).

### (c) `sanpier/ntl-classlm-gpt4`

| 항목 | 값 |
|---|---|
| 올린 이 | sanpier (Saner Turhaner) |
| 제목 | NTL Class-Tagged GPT Sibling LM — "Tells gpt-5.5 / 5.6-luna / sol / terra apart by tag-conditioned likelihood" |
| 라이선스 | **Apache 2.0** (Kaggle 라이선스 칸) |
| 판 | 0.734 노트북 끝 마크다운이 `versions/1`을 가리킴. 파일 날짜 2026-12-11 |
| 파일 · 크기 | `ntl_classlm_adapter.safetensors` 132,175,832 B, `ntl_classlm_head.json` 9,225 B, `ntl_classlm_reference.json` 13,892 B, `dataset-metadata.json` 678 B |
| 무결성 | 노트북 셀 36이 head sha256 `42f0b984…ff3f4`를 고정하고, 실제 행 전에 공식 train 참조 행으로 토큰 · 특징 · head 출력 어긋남을 보면 exit 5로 멈춤 |
| 베이스 | `qwen-lm/qwen-3/Transformers/4b-base/1` (A에도 이미 붙어 있음) |

### (d) 노트북 셀 diff: Av20c(`analysis_v19/H3_pool20/kernel_Av20c`, 38셀) vs 0.734 판 46(40셀)

| Av20c 셀 | 0.734 셀 | 한 줄 요약 |
|---|---|---|
| 0 (md) | 0 (md) | 제목 · 설명 글 바뀜("GPT author styles and same-prompt evidence", sanpier 0.733 reader를 0.50 그대로 둠) |
| — | 1 (md) | 새 마크다운: 라벨 패널 2,160행 1,295 → 1,298, 916행 631 → 633 |
| 1 | 2 | 설정 셀(DATA · OUT · FAST_COMMIT) 같음 + `STYLE_FILE`(assets 데이터셋의 `gpt56-writing-style/style-language-model.npz`, 4,088,221 B) 없으면 멈춤 |
| 2 | 3 | 입력 장착 점검 `_SLUGS`: GLM 이름 jinghengwu → mirror2, pool `ntl-open-pool-v20` → `name-that-llm-open-pool`, `ntl-classlm-gpt4` 더함 |
| 3 | 4 | 그림 셀(점수 무관), 막대 이름만 |
| 4 | 5 | 같음 |
| 5 | 6 | 입력 목록: GLM 이름 mirror2, pool 이름 원본 |
| 6 | 7 | `_SLUGS` 점검: GLM 이름 mirror2, pool 이름 원본 |
| 7 | — | (우리) v19-H3 pool 판 20 assert 셀 — 0.734에는 없음 → 이번 빌드에서 같은 자리(셀 8 앞)에 다시 넣음 |
| 8 | 8 | 메인 파이프라인 시작(pool 읽기): 정렬 키 GLM 이름만 mirror2 |
| 9 ~ 22 | 9 ~ 22 | 같음 |
| 23 | 23 | 추론 스크립트: 그룹 정확 추론 `n_exact` 3 → **5**, native 실패 시 조용한 대체 대신 submission을 지우고 raise |
| 24 | 24 | comp_stack: 정렬 키 GLM 이름만 mirror2 |
| 25 | 25 | 같음 |
| 26 | 26 | 실행 인자: `--native_deadline`, `--gsq_deadline` · `--gsq_timeout` 빠짐(gsq_share 0.0325 그대로) |
| 27 ~ 28 | 27 ~ 28 | 같음 |
| 29 | 29 | GLM 결정: `conditional_glm_vote`(V22의 독립 GLM 형제 투표) 빠짐 |
| 30 | 30 | 정렬 키 GLM 이름만 mirror2 |
| 31 ~ 33 | 31 ~ 33 | 같음 |
| — | 34 | 새 `%%writefile clm_member.py`: sanpier 4-tag class LM(Qwen3-4B-Base + LoRA r16, 54 특징 → 다항 로지스틱) |
| — | 35 | 새 `%%writefile gpt_writing_style.py`: GPT-5.6 Luna · Sol · Terra 문체 LM 추론 |
| — | 36 | 새 class LM 셀: `CLM_ENABLED, CLM_W, CLM_MAX_CHANGED, CLM_BS = True, 0.5, 0.25, 8`, GPT 4종 행만 다시 결정 + 문체 · 같은 프롬프트 쌍. `if CLM_ENABLED and not FAST_COMMIT` — **커밋(FAST_COMMIT)에서는 돌지 않음** |
| 34 | 37 | FAST_COMMIT CPU 미리보기 같음 |
| 35 | 38 | 감사 셀: variant 이름 `dual` → `calibration` |
| 36 (md) | 39 (md) | 감사 글 바뀜 |
| 37 | — | (우리) v18-H6 /kaggle/working 정리 셀(> 200MB 지움, `== H6 KERNEL DONE ==`) — 0.734에는 없음, 이번 빌드에 넣지 않음(바이트 그대로 원칙; 공개 판이 이 셀 없이 채점됨) |

메타 차이(Av20c → 0.734): dataset_sources jinghengwu 3개 → tbn12321 mirror2 3개, `blkbeansoymilk/ntl-open-pool-v20` → `crtproduction/name-that-llm-open-pool`, `sanpier/ntl-classlm-gpt4` 더함(28개). kernel_sources · model_sources 같음(model 순서만 다름). 0.734는 docker_image를 고정함 → 우리 판은 핀 없음(R45 · Kaggle QUEUED 교훈).

## 3. 만들 판

| 판 | 슬러그 | 원본 | 우리 변경 | 쓰임 |
|---|---|---|---|---|
| **Av734p20** | `blkbeansoymilk/ntl-v20-h19-av734p20` | `src/` (0.734 판 46) | pool 칸 1개 + 장착 점검 이름(셀 3 · 6 · 7) + assert 셀(셀 8 앞) | **커밋 → S1 제출 1순위** |
| S734p20 (B안) | `blkbeansoymilk/ntl-v20-h19-s734p20` | `src_sanpier/` (sanpier 판 2) | 같은 규칙 | 빌드 · 요청서만. Av734p20 두 번이 ≤ 0.730일 때 S1이 커밋 · 제출 |
| (raw) | — | — | — | 짓지 않음: (a)가 판 20 추정이고, raw = 판 22는 Av22c −0.100으로 이미 기각된 꼴 |

- 비공개 · 인터넷 끔 · GPU T4 · docker_image 없음 · id_no 없음.
- 빌드 `make_av734.py`, 점검 `check_av734.py`(make_v20/check_v20의 N1 ~ N8 · M1 ~ M5 · R · S 방식): 바뀐 셀 · 줄이 pool 슬러그와 assert 셀뿐인지, 메타 차이는 id · title · code_file · dataset_sources(pool 한 칸) · docker_image · id_no 빠짐뿐인지.
- 실행: expq `kaggle_kernel` `req/av734p20.json`(요청자 T1 v20-H19 ctx_fc6939dedd10), timeout_h 1.2(hard). 커밋은 FAST_COMMIT 짧은 경로(입력 점검 + pool assert + CPU 미리보기, 약 5 ~ 15분 추정). expq는 FIFO이고 GPU 칸 2개(native P0, K2-s2)가 차 있으므로 칸이 나면 바로 시작합니다. 지금 대기열에 다른 job이 없어 맨 앞입니다. K2-s2 · native P0는 멈추지 않습니다.

## 4. 판정 (결과 전 고정, LB 기준)

- 비교 대상(R18 판정 시점 기준 구성): v20 기준 Av20c `59590262` **LB 0.729**.
- **PASS**: LB ≥ **0.731** → v21 기준 교체 제안(S1). 기대 0.733 ~ 0.734(추정).
- **≤ 0.730**: pool 판 · 입력 차이를 한 번 고쳐 다시 냄(예: pool을 판 22 아닌 다른 고정 판으로, 또는 GLM 조각을 jinghengwu로). 그래도 ≤ 0.730이면 B안 S734p20(sanpier 원판 사본)으로 바꿈. 세 번째는 내지 않음.
- 0.731 미만 · 0.730 초과(= 0.7305 근처 반올림)는 없음(LB 셋째 자리).
- 커밋 점검(제출 전 필수): 커널 COMPLETE, 로그에 `rows: [245586] (v20 = 245,586)`, `H3 FAIL` 없음, `inputs checked: … absent: []`(공개 판 36개), `variant-proof.json`(rows 3) · `submission.parquet`(id · model 2열, 3행) 있음. **커밋은 FAST_COMMIT라 18열 확률 · class LM 실행 줄은 커밋 로그에 나오지 않습니다**(그 셀은 채점 런에서만 돎). 대신 노트북 바이트에 CLM 셀 `CLM_W 0.5`가 그대로 있음을 점검 스크립트로 확인합니다. 출력 sha256을 result.md에 적습니다.

## 5. R43 시간 장부 · V1 덮개

- 칸 더하기: class LM(Qwen3-4B 4태그, GPT 4종 행만) + 문체 LM(CPU). 시간 장부는 공개 판과 같습니다(같은 바이트 · 같은 T4×2). 공개 판은 9h 안에 채점됐습니다(점수 0.734가 나옴).
- `--native_deadline` · `--gsq_deadline`이 빠진 것은 공개 저자의 선택입니다. 우리 pool은 공개와 같은 판 20(추정)이므로 SVC · draw 시간도 같습니다(추정).
- V1 덮개: 채점 런 로그를 볼 수 없어 측정 불가. 공개와 같다고 봅니다(추정). 20% 아래로 갈 근거 없음.

## 6. 외부 자료 표 (A · Av20c에 없던 것만; 나머지는 `analysis_v19/H3_pool20/design.md` · `analysis_v18/H6_public/sources.md`)

| slug | 올린 이 | 라이선스 | 판 |
|---|---|---|---|
| `lightningv08/0-734-qwen3-8-27b-glm-gpt-style-pairs` (노트북 코드) | lightningv08 (Vladislav Lavrentev) | Kaggle 노트북(Apache 2.0, 공개 노트북 기본) | CLI 판 46, 12-11 15:31Z 실행 |
| `sanpier/ntl-classlm-gpt4` | sanpier | Apache 2.0 | 판 1(노트북 링크), 파일 12-11 |
| `tbn12321/glm53-iq3xxs-segs-a-mirror2` · `-b-mirror2` · `glm53-flash-iq3xxs-segs-mirror2` | tbn12321 | 데이터셋 안 LICENSE 파일(GLM 원 라이선스 사본, 추정) | 판 1(노트북 링크), 파일 11-25 |
| `lightningv08/ntl-olmo2-native24-final-inference-assets` (A에도 있음, 판 없이 최신) | lightningv08 | other | 최신(파일 마지막 12-11 15:09Z, `gpt56-writing-style/` 새로 들어옴; 노트북 링크 versions/33) |
| `blkbeansoymilk/ntl-open-pool-v20` (우리) | 우리 | CC BY-SA 4.0(원본 crtproduction과 같음) | 원본 Kaggle 판 20, 245,586행, sha256 135ab360… |
| (B안) `sanpier/0-734-glm-ramp-class-tagged-gpt-sibling-lm` (노트북 코드) | sanpier | Kaggle 노트북 | CLI 판 2 |

- 남의 커널을 직접 제출하지 않습니다. 우리 슬러그 사본만 씁니다. train 글 외부 전송 · 키 출력 없음.

## 7. 삭제 계획

- 판정 뒤 `src_out/`의 큰 파일은 없습니다(모두 < 60KB). 받은 소스 사본은 커널 메타 · 노트북만이라 남깁니다. 커널 출력 `out/v20/H19/`은 남깁니다.
