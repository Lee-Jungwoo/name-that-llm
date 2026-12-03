# 실험 14-H41 결과: v11 + LoRA test 로짓 = fold 모델 5개 평균 (S3 "v14 실험 H41")

작성: S3 "v14 실험 H41" (dispatch ctx_7577e1473311), 2026-12-03. 설계: `design.md` (S2, 커밋 ea10c6d), 스펙: `spec_S3.md`.
코드 커밋: 510962d (노트북·대리 집합·로컬 점검), 18af95b (R1~R5·P0-b 스크립트). 둘 다 커널 결과를 보기 전에 커밋했습니다.
숫자는 모두 로그(`logs/make_proxy.log`, `logs/make_v14_H41.log`, `logs/check_cell.log`, `logs/r_checks.log`, `logs/p0b.log`, 커널 로그 `out/v14/H41/kernel_out/name-that-llm-v14-h41.log`)와 `kaggle competitions submissions`에서 그대로 옮겼습니다. **판정은 S2가 합니다.**

## 요약

- 커널 `blkbeansoymilk/name-that-llm-v14-h41` v1 (GPU): expq `h41_kernel`, 2026-12-03 17:38:20 push, 1시간 0분 29초 (커널 로그 `총 58.1분`; v11은 `총 32.0분`, 늘어난 26분은 대리 2,700행 로짓 계산(추정)).
- 제출 전 점검 **R1~R5 모두 맞음**, 로그의 FAILED·Traceback 줄 0개.
- P0-b (대리 test 2,700행): **D_path 0.0300 (81 / 2700)**, **ΔBA_path +0.0026**, 95% 구간 [−0.0025, +0.0080], P(Δ > 0) 0.838 → 6.2 문턱 기계 적용 결과 `제출 1회 (4번)`.
- 제출: expq `h41_submit`, **Submission ref 59304215** (2026-12-03 22:33:27 KST), 메시지 `v14-H41 v11 + LoRA test = fold mean`.
- **Public LB 0.615** (v11 0.610 대비 +0.005, 2026-12-03 23:58:59 KST 확인, 채점 80~85분, 5분 간격 확인) → 6.3 판정 제안: **채택 후보** (기준 ≥ 0.615에 딱 닿음).
- 공개 test 3행은 LoRA 단독·경로 끝 모두 v11과 1순위 같음(0 / 3). 3행 LoRA 로짓은 fold 평균 − full 최대 차이 0.399.

## 1. 대리 test 집합 (`make_proxy.py`, `logs/make_proxy.log`)

- expq cpu `h41_proxy`, 2026-12-03 17:33:49 시작, 16초, 최대 RSS 1.63 GB.
- 후보: 갱신 풀 중 고정 풀에 없는 id 14,550행 + union `pool_origin` nlm_pool_v5·claude_code_gen 37,697행 = 52,247행.
- 제외: 단어 수 36~274 밖 170행 (nlm_pool_v5 141, claude_code_gen 29). 18라벨 밖·gap_fill source·고정 풀/train sha1·train 프롬프트·flag·중복 sha1은 0행. 정제 뒤 52,077행, 프롬프트 14,405개.
- 뽑기: `default_rng(crc32(b"h41_proxy"))` = 1185497330, 프롬프트 통째, 라벨당 최대 150행.
- 결과: **2,700행, 라벨 18개 × 150행, 프롬프트 978개** (프롬프트당 평균 2.76, 중앙 1, 최대 23행), 1.23MB.
- 출처: nlm_pool_v5 1,728 / open_pool_20261130_new 486 / claude_code_gen 486.
- Kaggle 비공개 데이터셋 `blkbeansoymilk/ntl-h41-proxy` v1 (`h41_proxy.parquet`, 1,286,134 bytes, md5 5a71a9e42639fd1796724cf6651f3c60).

## 2. 노트북 (`make_v14_H41.py`, `logs/make_v14_H41.log`)

- `name_that_llm_v14_H41.ipynb` = 커널 사본, md5 919346cc6064e2c2268305978a2468b1. v11 노트북 md5 364593b3664b88d9b0c8a5db81422a2b (바꾸지 않음).
- `== 바뀐 코드 셀 [8, 10, 16, 18, 19, 22], 코드에서 바뀐 줄 72개(+/- 합), 바뀐 마크다운 셀 [0], 셀 수 36 -> 36`.
- 셀 8 `lora_test="folds"`. 셀 10·16·18·19·22는 4.2 저장(대리 로짓 `h41_proxy_logits.npz`, test 로짓 `h41_test_logits.npz`). 대리 계산은 `KAGGLE_IS_COMPETITION_RERUN`이 없고 test < 200행일 때만, 실패해도 제출 경로는 진행.
- 로컬 점검 `check_cell.py`: 시나리오 A~G 모두 통과 (`logs/check_cell.log`; 로컬 게이트 0.6420은 알려진 환경 차이, H24·H29와 같음).

## 3. 제출 전 점검 R1~R5 (design 6.1, `logs/r_checks.log`)

| 점검 | 결과 | 값 |
|---|---|---|
| R1 | 맞음 | n-gram 0.5016, LoRA 0.6072, DeBERTa 0.5972, 블렌드 0.6342, 게이트 0.6427, Sinkhorn ρ 0.35 0.6446 (v11 커널 로그와 모두 같음) |
| R2 | 맞음 | 로그 `테스트 로짓: fold 모델 5개 평균` 있음, lora_folds (5, 3, 18), 저장 lora_test − lora_folds.mean(0) 최대 차이 0, ntl_lora_v9_oof.npz test − fold 평균 최대 차이 0 |
| R3 | 맞음 | 3행 lora_full − v11 저장 test 로짓 최대 절대 차이 0 (기준 ≤ 0.05), ids 같음 |
| R4 | 맞음 | 바뀐 코드 셀 [8, 10, 16, 18, 19, 22], 마크다운 [0], 커널 노트북 = 저장소 노트북 md5 |
| R5 | 맞음 | (3, 2) ['id', 'model'] — 00353fb1c541 claude-sonnet-5, 005f5a9a6139 gpt-5.5, 0062a53d5487 gemini-3.1-pro-preview |

- 커널 로그의 대리 계산 줄: `H41 대리 ng: (2700, 18) (8초)`, `lora_folds` 5번 (228초, 241초 ×4), `lora_full` (241초), `deb` (36초), `H41 대리 저장: h41_proxy_logits.npz | 2,700행, lora_folds (5, 2700, 18) | 58.1분`.
- 로그의 Sinkhorn 두 번째 묶음(`rho=0.35: BA 0.5034 … <- 사용`)은 n-gram 단독 진단으로 v11 로그에도 같은 줄이 있습니다.

## 4. P0-b 대리 test 경로 비교 (`p0b.py`, `logs/p0b.log`, 표 `out/v14/H41/p0b/`)

expq cpu `h41_p0b`, 2026-12-03 22:30:55 ~ 22:32:47, 1분 52초, 최대 RSS 0.92 GB(963,508 kB). V11 = LoRA test `lora_full`, H41 = `lora_folds.mean(0)`, 나머지(ng·deb·OOF·경로 셀 24·26·30·32)는 같음. 대리 묶음 746개, 중심화 대상 2,149행.

### 4.1 핵심

| 값 | V11 | H41 | H41 − V11 |
|---|---|---|---|
| 대리 BA (경로 끝) | 0.5681 | 0.5707 | **+0.0026**, 95% [−0.0025, +0.0080], P(Δ > 0) 0.838 |
| D_path (경로 끝 1순위 다름) | | | **0.0300 (81 / 2700)** |
| D_lora (LoRA 단독 1순위 다름) | | | 0.0544 (147 / 2700) |
| 바뀐 행 | | | 고침 29 / 망침 22 / 둘 다 틀림 30 |

제출 문턱 줄: `대리 행 2,700 (≥ 1,000), D_path 0.0300 (문턱 0.010), ΔBA_path +0.0026 (해 문턱 −0.010), P(Δ>0) 0.838 (해 문턱 0.05)` → `결과: 제출 1회 (4번)`.

### 4.2 단계별 (대리 행)

| stage | D | BA V11 | BA H41 | dBA |
|---|---|---|---|---|
| lora | 0.0544 | 0.5170 | 0.5230 | +0.0059 |
| blend | 0.0378 | 0.5485 | 0.5500 | +0.0015 |
| gate | 0.0359 | 0.5456 | 0.5456 | 0.0000 |
| g2 | 0.0230 | 0.5659 | 0.5641 | −0.0019 |
| final | 0.0300 | 0.5681 | 0.5707 | +0.0026 |

### 4.3 보정 (LoRA 단독, T=1)

| 집합 | 모델 | n | entropy | maxprob | nll | ba |
|---|---|---|---|---|---|---|
| 대리 | fold 0~4 모델 | 2700 | 1.1820~1.2004 | 0.5873~0.5934 | 1.3209~1.3271 | 0.5170~0.5237 |
| 대리 | fold 모델 하나 (5개 평균값) | 2700 | 1.1923 | 0.5896 | 1.3249 | 0.5211 |
| 대리 | fold 평균 로짓 (H41) | 2700 | 1.1940 | 0.5889 | 1.3183 | 0.5230 |
| 대리 | full (V11) | 2700 | 1.1822 | 0.5938 | 1.3320 | 0.5170 |
| OOF | fold 모델 OOF 전체 | 2699 | 1.1694 | 0.5911 | 1.0699 | 0.6072 |

- 평균 로짓 노름: OOF 9.342, 대리 fold 모델 하나 9.289, fold 평균 9.271, full 9.340.
- 1순위 일치: fold 하나 vs fold 평균 0.9413, fold 둘씩 0.9065, full vs fold 하나 0.9219.
- 대리 nll은 fold 평균(1.3183)이 full(1.3320)과 fold 하나(1.3249)보다 낮습니다. 대리 BA는 full이 fold 5개 중 가장 낮은 것(0.5170)과 같습니다.

### 4.4 라벨·출처

- 경로 끝 예측 수 (정답 라벨당 150): V11 최소 50 / 최대 204, 균등 대비 KL 0.0563; H41 최소 50 / 최대 208, KL 0.0551. 라벨별 recall 차이는 −0.013 ~ +0.020 (`per_label.csv`).
- 출처별 BA: claude_code_gen 486행 D 0.0226, 0.7542 → 0.7536 / nlm_pool_v5 1728행 D 0.0336, 0.5716 → 0.5764 / open_pool_20261130_new 486행 D 0.0247, 0.6617 → 0.6595.

## 5. 제출과 Public LB

- expq `h41_submit` (kaggle_submit, `"s1_decision": true`), 2026-12-03 22:33:26 ~ 22:33:29, `Submission ref: 59304215`, `2 submissions remaining today.`
- 커널 `blkbeansoymilk/name-that-llm-v14-h41` v1, 파일 `submission.parquet`, 메시지 `v14-H41 v11 + LoRA test = fold mean`.
- `kaggle competitions submissions -c name-that-llm`: `59304215  submission.parquet  2026-12-03 13:33:27.827000  v14-H41 v11 + LoRA test = fold mean  SubmissionStatus.COMPLETE  0.615`
- **Public LB 0.615** (v11 0.610, v14-H29 0.606).

## 6. 판정 제안 (design 6.3, 판정은 S2)

- Public LB 0.615 ≥ 0.615 → 표 그대로 **채택 후보** — v15 기준 후보로 S1이 결정.
- 함께 적는 것(판정에 쓰지 않음, design 6.3): 대리 test D_path 0.0300, ΔBA_path +0.0026 (95% [−0.0025, +0.0080], P(Δ > 0) 0.838), 고침 29 / 망침 22. 대리 경로 끝 BA도 같은 방향(+)입니다.
- 기준선에 딱 닿은 값이고, 설계가 적은 대로 공개 LB 잡음이 큽니다(H29 경로 Δ̄ +0.0038 → LB −0.004, v4 folds/full 차이 0.002). 공개 test 3행의 경로 끝 1순위는 v11과 같으므로(0 / 3), LB 차이는 숨은 test 행에서 나온 것입니다(추정: 숨은 행에서 1순위가 바뀐 비율은 대리 D_path 3.0% 근처).

## 7. 지울 후보 (지우지 않았습니다)

| 경로 | 크기 | 내용 |
|---|---|---|
| `out/v14/H41/check/` | 9.9M | 로컬 점검(가짜 모델·로짓) 산출물 |
| `out/v14/H41/kernel_out/` | 2.9M | 커널 출력 (submission, 로그, npz) |
| `out/v14/H41/p0b/` | 1.9M | P0-b 표·경로 계산 작업 폴더(work_V11, work_H41) |
| `out/v14/H41/proxy/` | 1.3M | 대리 집합 parquet·dataset-metadata.json |
| Kaggle `blkbeansoymilk/ntl-h41-proxy` | 1.29MB | 비공개 데이터셋 (커널 재실행 시 필요) |
| Kaggle 커널 `blkbeansoymilk/name-that-llm-v14-h41` | - | 비공개 커널 v1 (제출 59304215의 출처) |
