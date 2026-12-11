# v20-H18 design: 새 데이터 warm-start 판(TPU) — H16 코드 그대로, q8v5 추가 행 5,004 → adisak 새 데이터 약 109k

작성: T1 "실험 v20-H18"(task_f65c146f1517, 자기 dispatch ctx_37dd80b63712), 2026-12-12 06:xx KST. **결과 전 커밋**(관문 G1 ~ G3 셈 · 빌드 · CPU 시험 전).
상위: S1 "가설 제안"(ctx_e33261833b1a). 근거: v20-H17 PASS 제안(e79b758, `analysis_v20/H17_datasurvey/result.md` 1 ~ 4장, `survey.md`), S8 반성 25회 3.4, R59 고침 · R61 · R62.
바탕: v20-H16(design c0f05d1, 빌드 23681b8, result 035011d). **H16 src는 복사하지 않고** 빌드가 H16 `src/*.py`를 읽어 문자열 바꿈(각 바꿈 한 번만 맞는지 assert)으로 노트북을 짓습니다. 바뀐 바이트는 result에 diff로 적습니다.
비교 기준 줄(R18): 판정 시점 v 기준 구성 = v20(Av20c, LB 0.729). 이 카드는 A 칸 q8v5 단독 비교이고 기준은 같은 칸의 공개 정직 B0 OOF(0.6142)입니다.

## 1. 가설 한 줄
A의 L24 칸 q8v5 fold 어댑터를 공개 `q8v5_fk`에서 이어 학습할 때, 추가 행을 Open Pool 판 20의 5,004행(H16) 대신 **Open Pool 밖 새 데이터 adisak 약 109k행**으로 바꾸면(#4 레시피: 추가 행 × 1 epoch → B0 fold ≠ k 대회 행 × 1), B0 5 fold OOF 단독 BA(A `l24_predict` fp16 꼴)가 공개 정직 OOF 0.6142보다 +0.010 이상 오른다.
- **바꾸는 요소 하나**: stage 1 추가 행 파일(5,004 → 약 109k). 레시피 · 구조 · 출력 꼴 · K0 문 · 묶음 · lr · 손실 · class weight(없음) 모두 H16 그대로(R51).
- 칸: q8v5만, 일 6개(f0..f4 + full), 칩 하나에 일 하나(6칩 동시). ll8v5 · q14v5 · x2 변형은 이 판에 없음(브리프 범위; 데이터 효과를 한 칸에서 먼저 잼).

## 2. 외부 자료 칸
| 자산 | slug | 올린 이 | 라이선스 | 판 |
|---|---|---|---|---|
| 추가 행(새) | `adisak/name-that-llm-generated-passages-18-models` 파일 `name_that_llm_generated_passages.parquet` | adisak | **CC BY 4.0** | 2026-12-03 16:05 UTC 판, 111,480행 23열, sha256 `38013e04d8509fc2…`(12-12 받음, 39,986,035 B). 올린 이가 2026-10 ~ 11월 API로 생성(우리 유료 API 사용 아님) |
| 행 고르기 | 우리 `out/v20/H17/strict_new_rows.parquet`(v20-H17 엄격 셈 145,235행 중 adisak 110,836) | 우리 | — | H17 e79b758 |
| 시작 가중치 | `dhruvtibarewal/nlm-l24-adapters-v5` (q8v5, q8v5_f0..f4) | Dhruv Tibarewal | MIT | 2026-10-25 판(A가 붙이는 판, H16과 같음) |
| 베이스 | `qwen-lm/qwen-3/Transformers/8b-base/1` (Qwen/Qwen3-8B-Base) | Qwen | Apache 2.0 | 1 |
| fold · 기준 OOF | `blkbeansoymilk/ntl-v20h16-data`(우리, 비공개; `fold_B0.csv` · `pub_oof_B0.npz`) — 다시 올리지 않고 붙여 씀 | 우리(원 bank amanatar CC BY-SA 4.0) | — | H16 12-12 02:44 판 |
| 코드 바탕 | v20-H16 src(H11 ~ H13 경유 `aikhmelnytskyy/name-that-llm-cl6-llama3b-lora24-tpu-public`) | aikhmelnytskyy | apache-2.0 | 12-08 판 |

- 새 비공개 데이터셋 **`blkbeansoymilk/ntl-v20h18-data`**: `rows_h18_adisak.parquet` 하나(열 `text` · `model` · `prompt_group` · `key` · `n_words`, 공개 데이터 글만; train 글 0행 — 빌드가 키 · 글 겹침 0을 assert). 파일 이름이 H16의 `rows_nq8_p0.parquet`와 달라 두 데이터셋을 함께 붙여도 `one()` glob이 섞이지 않습니다.
- 행: strict의 adisak 110,836행(키 = H17 `scan.key`) ∩ 원본, 원본 `possible_reroute_to_gemini_3_8 == True` 행을 뺌. `prompt_group` = 원본 `prompt_id`(9,012개, 행 대부분 12 ~ 15개 모델이 같은 프롬프트 → H10 micro(같은 프롬프트 3행)가 거의 다 참).

## 3. 관문 (결과 전 고정)

### G1 출처 닮음 (CPU, 띄우기 전) — `g1_auc.py`
- 출처마다 train-vs-source 분류: 양성 = train 2,699행 전부, 음성 = 그 출처 행에서 `RandomState(0)`으로 min(n, 8,000)행. 출처 = strict 파일 `origin` 9개(adisak는 2장의 H18 행 = reroute 뺀 뒤). 보조 참고(판정 밖): H16 추가 행 `rows_nq8_p0`(5,004, Open Pool 판 20).
- 특징 · 모델: `TfidfVectorizer(analyzer='word', ngram_range=(1,2), min_df=2, max_features=200000, sublinear_tf=True)`를 fold 학습 행에만 맞춤 → `LogisticRegression(C=1.0, solver='liblinear', class_weight='balanced', max_iter=2000)`.
- CV: `StratifiedGroupKFold(5, shuffle=True, random_state=0)`, 묶음 = train `prompt_id` / adisak · rows_nq8_p0 `prompt_id` · `prompt_group` / 프롬프트 열이 없는 출처는 행마다 따로(AUC가 높게 나오는 쪽 = 빼는 쪽으로 보수적). OOF 점수로 AUC 하나.
- **규칙**: AUC > 0.9인 출처는 이 판에서 뺍니다. **adisak AUC > 0.9면 이 판은 FAIL로 닫고** result에 적습니다(나머지 출처로 ≥ 50,000행이 남으면 그 판으로 다시 설계; strict 나머지는 다 합쳐도 34,399행이라 남지 않음). adisak ≤ 0.9면 adisak만으로 짓습니다(다른 출처의 AUC는 두 번째 판 재료 정보).
- 정보(판정 밖): 같은 틀의 `char_wb` 3 ~ 5gram AUC(문체 쪽 신호), adisak 라벨별 AUC(라벨 하나씩 음성).

### G2 라벨 분포
- H18 행의 라벨별 행 수 표(A LABELS 순서)와 train 비(train은 라벨마다 149 ~ 150행). 적은 라벨(adisak gemini-3.8-flash 130행 등)은 그대로 둡니다(대회 행 단계가 맞춤). **class weight는 H16 그대로 없음**(바꾸지 않음). result에 표를 적습니다.

### G3 시간 — `g3_time.py`
- H16과 같은 셈: 일 하나의 칸 수 = 3 × micro 수(H10 `micro_batches`: 프롬프트 묶음마다 3행씩, micro는 3칸으로 덧댐) — 추가 행(× 1) + 대회 행(fold 일 B0 fold ≠ k, full은 전부). 시간 = 칸 / **7.3 rows/s/칩(H11 실측)** + 적재 · 컴파일 0.15h + 점검 6 × 540행(추론 3배 빠름) + 내보내기 0.01h. 6일이 칩 6개에서 동시이므로 세션 시간 = 준비 0.25h(shard 복사 · 109k 토큰화) + 가장 긴 일 + 결과 0.15h.
- **문턱**: (a) 세션 예상 ≤ 8.3 × 0.9 = **7.47h**(브리프). (b) 큐 시작 규칙(H16 `main_queue`: 남은 시간 − 0.15 ≥ 예상 × 1.2 + 0.1)이 준비 뒤에 통과: 일 예상 × 1.2 + 0.1 + 0.15 ≤ 8.3 − 0.25 → **일 예상 ≤ 6.5h**. 둘 중 하나라도 넘으면 adisak 행을 **프롬프트 묶음째** `RandomState(0)`으로 줄여(라벨 비는 그대로 둠) 둘 다 맞을 때까지 자릅니다(브리프 우선순위 f0 → f1..f4 → full은 칩이 남아 6일이 동시에 돌므로 일을 빼도 벽시계가 줄지 않음 → 행 줄이기만 씀). 큐 예상값(`est_h`)은 이 셈 값을 굽습니다(H16 0.60 그대로 두면 큐 잘림 · 시간 맞춤이 틀림).
- **R58**: 세션 채움 = 예상 / 8.3(약 75 ~ 80 % 예상). 칩 2개는 놉니다 — 브리프가 q8v5 한 칸만 정함(데이터 효과를 한 칸에서 먼저 재고, ll8v5 · q14v5는 그 판정 뒤). 
- **R56 · 쿼터**: S1 04:22 기록 TPU 남은 12.23h − H16 8.3h ≈ 3.9h → 이번 주 안에는 이 판이 못 돎(추정). push 때 `TL = min(8.3, 남은 TPU − 0.3)`이 세션 예상 + 0.3h보다 작으면 push하지 않고 주 갱신 뒤에 냅니다(그 TL로 지으면 큐가 일을 건너뛰거나 일이 "부분"으로 끝나 내보내기 0).

## 4. 판정 (결과 전 고정, R55: 성능 문턱은 결과 뒤 안 고침)
- **실행 판정(먼저)**: 6일 중 ≥ 5 done(K0 PASS + 끝까지). f0..f4 중 빠진 fold는 그 fold를 뺀 행에서만 재고 "부분"으로 적음(문턱 같음).
- **주 입력 = A 꼴 fp16 OOF(R61)**: H16 A 꼴 확인 커널 꼴(`build_astyle` 산출 노트북을 slug · 입력만 바꿔 재사용) `ntl-v20-h18-astyle`(T4, `<칸>_fk` × B0 fold k 행). 1차 읽기는 TPU 학습 꼴 OOF(`oof.npz`), 둘이 판정 칸을 가르면 fp16이 이김.
- 판정 셈: H16 `judge_h16.py q8v5`(ntl_eval `Base.delta`, 프롬프트 paired bootstrap 1,000회; 새 bootstrap 안 씀)를 `judge_h18.py`가 부름.

| 칸 | 기준(공개 B0 OOF 전체 / fold 0) | **후보**(A 칸 q8v5 바꾸기 후보) | 묶음 | FAIL |
|---|---|---|---|---|
| q8v5 | **0.6142** / 0.6241 | 5-fold 단독 BA Δ ≥ **+0.010**이고 paired bootstrap 95 % 구간 아래 > 0 | 0 < Δ < +0.010 | Δ ≤ 0 |
- 덧붙여(판정 밖, 데이터 양 효과): H16 q8v5(추가 5,004행) A 꼴 OOF가 있으면 H18 vs H16 Δ(같은 `Base.delta`, 같은 행)를 적습니다. H16 결과가 아직 없으면 "H16 대기"로 적음.
- fold 0 줄(R60 꼴, 정보): fold 0만 Δ vs 0.6241.
- 후보면 다음은 A 칸 바꾸기 판(check_swap + R54 분포 가드 (i) ≤ 0.05 (ii) ≤ 0.08 (iii) ≤ 0.02, 넘으면 온도 하나만) — 이 카드 밖. 값은 judge가 찍음.
- 보조(판정 밖): fold별 BA, 곡선 6점(시작 = K0, 추가 단계 2, 대회 단계 3), K0 cos · argmax, 고침 · 망침.

## 5. 빌드 · 점검 (결과 전 고정)
- `make_data.py` → `out/v20/H18/ds/rows_h18_adisak.parquet` + G2 표. `upload_data.sh` → 비공개 `blkbeansoymilk/ntl-v20h18-data`(`isPrivate` assert).
- `build_kernel.py` → `kernel_tpuws/ntl-v20-h18-tpunew.ipynb` + `kernel-metadata.json`: slug `blkbeansoymilk/ntl-v20-h18-tpunew`, TpuV5E8, internet 켬, 비공개, 입력 = 대회 + `blkbeansoymilk/ntl-v20h16-data` + `blkbeansoymilk/ntl-v20h18-data` + `dhruvtibarewal/nlm-l24-adapters-v5` + `qwen-lm/qwen-3/Transformers/8b-base/1`, `kernel_sources` 없음. H16 src 바꿈: 추가 행 파일 이름 · 데이터셋 이름, q8v5 `est_h`(G3 값), runs = q8v5(굽기), 머리 markdown. 출력 폴더 이름(`ntl_h16_tpu` · `ntl_h16_weights`)은 H16 그대로(바이트 차이 최소; 다른 커널 출력이라 섞이지 않음).
- `build_astyle.py` → `kernel_astyle/`: H16 빌드된 astyle 노트북 바이트에서 slug · 입력 커널 · runs(q8v5)만 바꿈.
- **CPU 시험 길(H16 `cpu_test.py` 꼴, `cpu_test_h18.py`가 H16 `cpu_test` 함수를 import)**: 작은 Qwen3 · 진짜 토크나이저 · 가짜 공개 어댑터 · 가짜 공개 OOF, 입력 폴더에 `ntl-v20h16-data`(H16 파일 3개 그대로) + `ntl-v20h18-data`(H18 parquet 실물) 두 데이터셋을 커널과 같은 꼴로 둠, 노트북 셀 전부(H18 빌드가 만든 바꾼 src, QUICK). 확인: (a) q8v5 6일 done, (k) K0 PASS, (e) 파일 셋 = 공개, (b) A `l24_predict` fp32 최대 |Δlog p| < 1e-3 · argmax 같음, (c) fp16 < 0.05, **(d) 추가 행이 H18 파일에서 왔음**(로그의 extra rows 줄 · 라벨 집합 · 프롬프트 묶음 수), (n) 음성 대조(라벨 굴린 공개 OOF → K0 FAIL · 내보내기 없음). 모두 PASS여야 빌드 PASS.
- Kaggle CPU 점검(x)·(r)은 H16 chk2가 같은 코드 길을 봄(H18은 데이터 경로만 다름) → 이 판에서는 다시 내지 않음.
- **push 안 함(R59 고침)**: H16(`ntl-v20-h16-tpuws`, 04:22 push, 대기)이 "TPU 위 warm-start 길"을 처음 잽니다. 이 판은 같은 전제 위의 카드이므로 S1이 H16 첫 결과(K0 · q8v5 1차 읽기) 뒤 push합니다. **장부 E = 미정.** push 한 줄과 판정 명령은 result 4장.

## 6. R43 · R50 장부 · 기대 · 예산
- R43: A 칸 q8v5를 **바꾸는** 판으로만 갑니다(구조 · max_len · bs · dp 같음) → S10 · L24 · V1 시간 차 0, V1 덮개 A와 같음(H16 7장과 같음).
- 기대: **E 미정**(R59 고침: 전제 = TPU warm-start 길이 H16에서 아직 안 잼). 근거 쪽: 토론 764822(생성 글 29k → 250k에서 27B fold 0 0.596 → 0.711), v5 저자 38k → 120k에서 8B 0.57 → 0.614. 반대 쪽: 766982 답(AUC > 0.9 출처 LB 무효 → G1), 0.737 팀 "cleaned public sibling dataset … no LB change", v18-H7 #7, 753177(다시 학습한 칸 교체 LB −0.004).
- 성공 확률(추정, 판정 칸 후보): 약 0.25(H16 결과 전).
- 예산: TPU 0 / GPU 0 / 제출 0(이 T1). push 뒤 TPU 1세션(예상 G3 값, ≤ 7.47h) + astyle GPU T4 약 0.3h(q8v5만, 추정). CPU: 로컬 약 1 ~ 2h(G1 · 빌드 · CPU 시험).
- **B안(R50, FAIL · 묶음일 때)**: (i) G1이 0.9 근처(0.8 ~ 0.9)였고 FAIL이면 "train 닮은 쪽 절반"(G1 OOF 점수 상위 50 % 프롬프트 묶음)으로 같은 커널(`--rows` 다른 파일) 한 번 — 행 파일만 다름, 문턱 같음. (ii) 아니면 새 데이터 warm-start 줄을 닫고 TPU 칸은 H16 결과의 다음 칸(ll8v5 · q14v5 x2 등)으로.

## 7. 삭제
판정 입력이 나오면: CPU 시험 산출물(scratchpad), `out/v20/H18/src_adisak/`(원본 40 MB; 데이터셋에 고른 행이 있음), TPU 출력 중 FAIL이면 A 꼴 폴더. 남김: `out/v20/H18/ds/`(올린 parquet), OOF npz, 로그, 곡선, K0 json.
