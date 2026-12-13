# v21-H84 design: Avkir R88 리허설 — Kimi 문 · ATLAS 결투가 우리 노드에서 실제로 도는 행 수 (결과 전)

- **R84**: (a) LB 판이 아닙니다. 채점 중인 Avkir(제출 59807275, V27 바이트 사본)의 LB가 나왔을 때 그 숫자를 어떻게 읽을지(3장 표)와 다음 수(v22 · 가드 고친 판 · A로 돌아감)를 정하는 측정입니다. (b) 검정력 줄은 해당 없습니다(행 수 · 시간 · 문 열림을 재는 탐침).
- 2026-12-13 23:3x KST. T1 v21-H84(task_4132ee3a1a21, dispatch ctx_623114b2e727). 상위 S1. 근거: S8 32회 `out/orchestration/reflection_20261213-2220.md` 3.1 결정 나무 · spec_v21 R83 · R88 · R90.
- 비교 기준(R18): v21 = Av734p20(LB 0.734). 대상 판: **Avkir** = `analysis_v21/H41_kirilltym/kernel_Avkir/ntl-v21-h41-avkir.ipynb`(sha `af2b6d0aad7b0f15…`, 92셀 = kirilltym V27 바이트, metadata.kaggle 5열쇠 꼴).
- 외부 가중치: 새것 없음. Avkir의 입력 35개 그대로(H41 2장 표: slug · 올린 사람 · 라이선스 · 판). S10 대역 로짓은 우리 대리 B(v21-H34 `measure_h34.py`, BA 0.7109, 우리 OOF)입니다.
- 승인: Kaggle GPU ≤ 1.2h(push 하나, T4×2), 서버 CPU ≤ 0.5h, 제출 0.

## 0. 왜 필요한가
- Avkir 커밋은 FAST_COMMIT 짧은 경로(3행)라 V1 · Kimi · CLM · ATLAS 셀이 돌지 않았습니다. 채점 런 로그는 볼 수 없습니다. 그래서 "Kimi 문이 열렸는가 · ATLAS가 몇 행을 읽었는가"의 증거가 없습니다.
- H41 장부(추정): 우리 S10 6.7h이면 Kimi 남은 시간 1,073 s < 3,000 s → 문 닫힘, ATLAS 833 ~ 1,373 s. 이 장부의 V1 시간(1.472h)은 저자 계획 상수이고, 우리 노드 실측이 아닙니다(H74 실측: INT4 한 패스 686 s / 83k 토큰, Flash 배율 1.053).

## 1. 리허설 판 `ntl-v21-h84-avkirrehearsal`(제출 안 함)
- 바탕: Avkir ipynb 그대로. 입력 35 · `kernel-metadata.json`(id · title · code_file만 새 슬러그) · ipynb metadata 그대로. **바탕 셀 92개는 바이트 그대로**이고 새 셀만 끼웁니다(H83 꼴, 이번에는 바탕 셀 한 줄 고침도 없음).
- 스위치: R0의 `H84_REHEARSAL_N = 600`. 0이거나 `KAGGLE_IS_COMPETITION_RERUN`이 있거나 공개 3행 미리보기가 아니면 새 셀은 아무것도 하지 않습니다(CPU 점검으로 확인).

| 자리 | 무엇 | 채점 때와 같은가 |
|---|---|---|
| R0(셀 2 뒤) | 커밋 런(FAST_COMMIT = True) ∧ N > 0이면: 대리 B 행(2,699행 중 `random_state=0`로 600행)의 id · text를 `/kaggle/temp/h84_data/test.csv`로, 나머지 파일(train.csv 등)은 symlink. `DATA` · `TEST_CSV` · `V1_TEST_CSV` · `EXPECTED_IDS`를 그 폴더로, `FAST_COMMIT = False` | 셀 13(입력 점검) · 15(준비: llama `/tmp` 복사 · prefit · deberta 복사)가 채점 길 |
| R1(셀 33 앞) | `FAST_COMMIT = True` → 셀 33(S10 infer.py, 4,053행 약 6.7h)을 건너뜀 | **다름**(예산). S10 대신 R2 |
| R2(셀 33 뒤) | **S10 대역** = 노트북에 박은 대리 B 로그확률(600 × 18, 정렬 라벨, float32 gzip base64)을 `FINAL_LOGITS`(ids · labels · logits) · `OUT`(argmax) · `base_predictions` · `base_class_order`로 씀, deberta 복사본 지움(셀 33 끝과 같음). `FAST_COMMIT = False`. **시계: `NB_T0 = 지금 − S10_PROJ`**(S10_PROJ = 6.70h, H41 장부) | V1이 보는 파일 꼴 · 경과 시각을 채점 때로 맞춤 |
| 셀 35 ~ 61 | **바이트 그대로**(V1: INT4 스트림 + Flash, `--streamed --priority-order --shrink`, 마감 8.8h, max-cover 0.40) | 같음(행만 600) |
| R3(셀 61 뒤) | V1 report → 실측(INT4 초 · 토큰 · Flash 초 · 행) → **채점 4,053행 V1 시간 추정**(2장 식) → `NB_T0 = 지금 − (S10_PROJ + V1_full)` | 경과 = 채점 추정 |
| 셀 63 · 64 | 바이트 그대로(형제 잔차 · 활자) | 같음 |
| R4(셀 71 앞) | 경과 = S10_PROJ + V1_full + 형제 실측. Kimi 문 근거 숫자(`9h − 1,800 − 경과` vs 3,000 / 4,000), Kimi 후보 큐 수(CPU, `kimi_plan.candidates`) 기록. **문이 닫히면 셀 71 바이트 그대로 → 저자 코드가 TimeoutError로 skipped.** 문이 열리면(추정 경과가 짧을 때) 리허설 예산 때문에 이 런에서는 `USE_KIMI = False`로 건너뛰고 "열림(추정) · 안 돌림"으로 적음(R6에서 되돌림) | 닫힘이면 같음 |
| 셀 73 · 74 | 바이트 그대로(GPT 4종 class LM, Qwen3-4B) | 같음(행만 600) |
| R5(셀 74 앞) | 경과 = 앞 + Kimi(닫힘 0 / 열림 3,000 ~ 4,000 s 추정). CLM 근거 숫자(`9h − 300 − 경과` vs 1,200 s) 기록, `NB_T0` 맞춤 | 같음 |
| R6(셀 86 앞) | CLM 실측 → 채점 CLM 시간 추정(warm + load + s/글 × GPT 행 4,053 환산 / 카드 수) → 경과. ATLAS 근거 숫자(`9h − 600 − 경과` vs 780, 예산 min(1,800, ·)) 기록, `NB_T0` 맞춤, `USE_KIMI` 되돌림 | 같음 |
| 셀 86 | **바이트 그대로**(ATLAS 4B 결투: 차 < 1.75 쌍, ≥ 48쌍, ≤ 500k position, 늦으면 전부 버림) | 같음(행만 600) |
| R7(셀 86 뒤) | (예산이 남으면) ATLAS `atlas_duel.load` 한 번 따로 재서 고정 비용 분리 → 채점 ATLAS 시간 추정 · 완주 여부 → **리허설 기록** `/kaggle/working/h84_rehearsal/report.json` + 마지막 줄 → 커밋 상태로 되돌림(DATA 진짜, `FAST_COMMIT = True`, 공개 3행 OUT) | — |
| 셀 88 ~ | 바이트 그대로(커밋 짧은 경로: 3행 확인) | — |

- 600행인 이유: 과제 범위 600 ~ 1,000의 아래 끝. V1은 600 × 0.40 = 240행을 읽고, H74 실측(INT4 686 s · Flash 배율 1.053)으로 V1 약 30분(추정), 전체 약 50분(추정)이라 1.2h 안입니다. 1,000행이면 Flash가 약 +13분이라 넘을 수 있습니다.
- 대리 B를 쓰는 이유: Kimi 후보(차 < 2) · ATLAS 쌍(차 < 1.75)의 수는 S10 로짓의 확신도 분포에 달립니다. H83처럼 in-sample prefit(정확도 0.999)을 쓰면 근소 차 행이 거의 없어 행 수가 0 쪽으로 틀어집니다. 대리 B는 A를 흉내 낸 우리 OOF(BA 0.7109, Avkir S10과 같은 읽기 판독기 계열)라 확신도 분포가 더 가깝습니다(추정, 차이는 결과에 적음).
- train.csv는 그대로 둡니다(600행이 train에도 있음). 형제 잔차 · ATLAS `fit_pairs` · V1 PB-115 맞춤이 in-sample이 되어 **바뀐 행 수는 해석하지 않습니다**. 행 수 · 시간 · 문 결정만 봅니다.

## 2. 채점 4,053행 장부 식 (R3 ~ R7과 `ledger_h84.py`가 같은 함수를 씀)
- S10_PROJ: 6.70h(H41 · v21-H11 추정). `ledger_h84.py`는 5.5 ~ 7.0h를 훑습니다.
- **V1_full** = INT4_full + Flash_full + fit + 여유 15 s, 상한 8.8h − S10_PROJ.
  - 채점 V1 큐: 후보 = 0.40 × 4,053 = 1,621행, 글당 토큰 = 리허설 평균(text_tokens / requested), 저자 `queue_size` 식 그대로(누적 토큰 ≤ 184k ∧ 1,450 + 145 + 1.25 × (638.4 + 0.01172 × Σ(n + plen)) ≤ remaining). plen = GLM prefix 길이(입력 파일에서 셈).
  - INT4_full: 두 점(H74 82,996 토큰 → 686.1 s, 이번 리허설 점)으로 a + b × 토큰 맞춤(두 점 토큰 차 < 20k면 비례). 
  - Flash_full = k × (638.4 + 0.01172 × Σ_full), k = 리허설 Flash 초 / 같은 식(리허설 Σ).
- 형제 잔차: 리허설 실측 그대로(train 맞춤이 대부분, 추정).
- Kimi: 닫힘 0 s. 열림이면 probe 3,000 s / full 4,000 s(저자 상수, 추정).
- CLM: warm_s + max(load_s) + s_per_text × (GPT 행 × 4,053 / 600) / 카드 수, 문(남음 ≥ 1,200 s)이 닫히면 0.
- ATLAS: 고정 = R7 load 실측(없으면 60 s 가정), 위치당 = (리허설 초 − 고정) / 리허설 위치, 위치_full = min(500k, 리허설 위치 × 4,053 / 600). 채점 예산 = min(1,800, 9h − 600 − 경과). **ATLAS 완주 = 추정 시간 ≤ 예산** (늦으면 저자 코드가 결과를 전부 버림 → 덮개 0). ATLAS 덮개 % = 읽은 행_full / 4,053.

## 3. 판정 틀(결과 전)

### 3.1 리허설 PASS(R88 꼴 증거가 나왔는가)
| # | 조건 |
|---|---|
| ① | V1 report status `applied`(또는 paired_complete 뒤 적용) ∧ INT4 행 > 0 ∧ Flash 행 > 0 |
| ② | Kimi 셀이 결정을 남김(skipped + 이유 문자열, 또는 R4 "열림(추정)") — 근거 숫자 기록 |
| ③ | ATLAS 셀 status `applied` ∧ read > 0(리허설 600행에서 쌍 ≥ 48일 때). 쌍 < 48이면 "Too few close pairs"를 그대로 적고 ③은 '해당 없음' |
| ④ | R7 report.json · 마지막 줄 `H84 REHEARSAL: …` 있음, 커밋 꼬리(셀 88) 통과 |
- report가 없으면(중간 셀 사망) FAIL, 죽은 셀 · 로그 원문을 적고 남은 GPU 승인 안에서 한 번 고쳐 돌릴지 결정 요청.

### 3.2 결과 첫 줄 = 'Kimi 문 열림?/ATLAS 덮개 %' + Avkir LB 해석 표(결과 전 고정, S8 32회 3.1 나무에 얹음)

| Avkir LB | 리허설이 "Kimi 닫힘 · ATLAS 0 %"면 | 리허설이 "Kimi 닫힘 · ATLAS 완주(> 0 %)"면 | 리허설이 "Kimi 열림"이면 |
|---|---|---|---|
| **≥ 0.736** | 점수는 V1 INT4 + DP 몫. 두 번째 읽기 1칸 → 평균 ≥ 0.735면 v22 기준. 가드 고친 판(Kimi 문을 여는 판)은 Kimi 몫이 0.737에 안 들어 있으니 **올리지 않음**(E 불명) | 두 번째 읽기 → v22. 다음 칸 후보 = q38r을 Avkir 위에(런 시간 남을 때만, 3.2) | 두 번째 읽기 → v22 |
| **0.734 ~ 0.735** | 무승부 → q38b 먼저(3.2). Avkir 줄은 두 번째 읽기 없이 대기 | 같음 | 같음 |
| **≤ 0.733** | R83 가정 '같은 바이트, 런 시간 차로 Kimi · ATLAS 건너뜀'이 **우리 노드 장부와 맞음** → 사본 계열 닫고 A로. 저자 0.737은 더 빠른 노드(S10 ≤ 6.16h)였을 가능성(추정) | ATLAS는 돌았으니 '런 시간 차' 가정은 반쪽만 맞음 → 원인 미확정, 사본 계열 닫고 A로 | '런 시간 차' 가정 틀림 → 같은 바이트 잡음(V27 0.737 vs V31 0.728 차 0.009 안)으로 읽고 A로 |

- 결과 뒤 문턱 · 표는 고치지 않습니다(R55).

## 4. 실행 · 시간
- `dump_standin_h84.py`(서버 CPU, H34 대리 B 재현 assert 0.7109 ± 0.001) → `out/v21/H84/standin_B600.npz`(id 600 · 정렬 라벨 · 로그확률).
- `make_h84.py`: 바탕 sha 확인 → 새 셀 8개 끼움 → compile → 바탕 셀 92개 바이트 같음 확인 → kernel 폴더 · `req/rehearsal.json`(expq kaggle_kernel, requester 이 T1, timeout 1.2h) → `expq.validate` 0.
- **R80 CPU dry-run** `dryrun_h84.py`(scratch 가짜 /kaggle 나무, 진짜 train.csv · 공개 3행 test): 셀 2 → R0 → R1 → (셀 33 건너뜀 확인) → R2 → R3(가짜 V1 report) → R4(닫힘 · 열림 두 길) → R5 → R6(가짜 CLM report) → R7(가짜 ATLAS report) → 셀 88(진짜 바이트, 3행 확인). 스위치 0 길: 새 셀 무동작. 무거운 셀(13 · 15 · 59 · 61 · 64 · 71 · 74 · 86)은 대역 함수로 바꿔 흐름만 봅니다.
- Kaggle GPU: 셀 13 · 15 약 6분 + V1 약 30분 + 형제 2 ~ 5분 + CLM 약 5분 + ATLAS 약 5분 + 꼬리 ≈ **0.8 ~ 0.9h(추정)**, expq timeout 1.2h. R45: QUEUED 10분(우리 다른 커널 RUNNING이면 5분)이면 같은 바이트 새 슬러그.
- 서버 CPU: dump · make · dry-run 약 10 ~ 15분.

## 5. 삭제 계획
- dry-run 가짜 나무(scratch)는 점검 뒤 지움. 커널 출력(report · v1 report · clm report)은 근거로 남김. 체크포인트 · 캐시 없음.
