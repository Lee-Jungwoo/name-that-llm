원인: H56 tpkim 0.684 = **V1(GLM 우도) 몫이 통째로 빠진 점수**입니다(공개 V1 끔 0.684 · 대리 B0 "V1 없음" 0.689 맞음). 채점 때 V27 `--streamed` INT4+Flash 길이 V1 창(약 7,980 s)을 다 쓰고 끝에서 실패해 A IQ3 대체에 ≤ 2,965 s만 남았거나(덮개 0 ~ 3 %), 끝까지 돌았지만 test INT4 특징이 train 표와 어긋나 투표를 망쳤습니다(대리 0.677). 둘 다 같은 셀(31 ~ 50) 바이트를 쓰는 **Av734q38kim에도 있습니다 → 내지 않음.** 커밋이 FAST_COMMIT 3행이라 둘 중 어느 쪽인지는 못 가릅니다.

# v21-H73 result: H56 Av734tpkim LB 0.684(−0.050) 원인 찾기

- 2026-12-13 17:3x ~ 18:1x KST. T1 v21-H73(task_413adaa640ec, dispatch ctx_ba9fbb2e7992). design **`0d4cbaa`**(결과 전).
- 비교 기준 줄(R18): v21 = Av734p20(LB 0.734). 대상: 제출 59786511 = `ntl-v21-h56-av734tpkim` v2.
- 쓴 것: 서버 CPU 약 6분(`nice -n 10`, 1코어), Kaggle 커널 v2 출력 받기 1회(push 0), 제출 0, GPU 0.

## 1. 커밋 산출에서 본 것(할 일 1 · 4(d))

- v2 로그(`out/v21/H56/kernel_out_av734tpkim/ntl-v21-h56-av734tpkim.log`, 이번에 받음): `H56 inputs PASS: GLM INT4 roots 6 | Kimi parts 8 | contrast 7c45de4811b7 | PROBE/FULL 2000 2700 | reserve 1860`. 그 뒤 V1 · APEX · Kimi · CLM 셀은 `if not FAST_COMMIT`라 **돌지 않음**. `variant-proof.json` = `calibration`, 3행(q38kim 커밋도 같은 3행 · 같은 sha `8ec476c3…`).
- 그래서 GLM V1 덮개 행 수 · Kimi 덮개 · R43 가드 결정 · 시간은 **커밋 산출에 없습니다**(채점 런 로그는 볼 수 없음). 행마다 비교(4(d))는 공개 3행뿐이라 정보가 없습니다.
- v1(err1)은 이미 고친 `Unexpected contrast weights`(줄바꿈 sha)로 40 s에 멈춘 판입니다. v2는 그 고침 뒤 판입니다.

## 2. 코드로 따라간 것(할 일 2)

### (a) 라벨 순서 — **문제 없음**
- `paired_reader.prepare`: y = train 라벨 → `labels`(FINAL_LOGITS 순) 번호. `predict_pb115`의 `predict_proba` 열 = y 번호 순 = `labels` 순(18 라벨 모두 있음 검사). `v1_stage.compute_hybrid_delta` · `marginal_logodds`도 같은 `labels`. post-logits는 `labels`와 함께 저장 → APEX가 정렬 라벨로 다시 고름.
- Kimi 셀: `labels`(정렬) · `base_lp` · `refined_lp` · `_post` 모두 정렬 순. `kimi_worker`는 probe 열을 `spec['labels']`로 옮김. 우리 `kint3_fusion_h56.json` labels = 공개 `kint3_fusion_d9i_top3_kp69.json` labels = 정렬 순(코드로 확인, 같음). W는 `kimi-k3` 열(16)만 0 아님.

### (b) 덮개 0 · 전부 분기 — **NaN · 균등 · 0 가중 없음**
- IQ3 길 `n_sel < 50` → `fallback_s10`(OUT은 S10 그대로, 종료 0) → APEX `_report.status != applied` → `_post` 없이 진행, Kimi `posterior=None` → `locked = GLM 바탕 1위`. Kimi 기준 캐시가 없으면 `load_reference`가 NaN을 돌려주지만 `contrast`가 거짓이 되어 shift 0. 상한은 `--max-cover 0.40`.
- A V1 셀은 `assert _code == 0`이라 v1_stage가 예외로 죽으면 노트북이 실패합니다(채점 오류, 점수 없음). **점수가 나왔으므로 v1_stage는 0으로 끝났습니다** → `applied`(투표 붙음) 아니면 `fallback_s10`(아무것도 안 붙음) 둘 중 하나입니다.

### (c) 시간 가드 — streamed 실패 시각별로 A IQ3 대체에 남는 시간(`logs/diag_h73.log`, A `prefix_variant_stage` 장부 식, V1 시작 6.533h)

| 실패 시각 | IQ3에 남는 left | IQ3 덮개(장부 식) |
|---|---|---|
| A 그대로(streamed 없음) | 7,981 s | 0.2831 |
| F1 이른 실패(자산 · 토큰 수 · `queue_size` 0) | 7,921 s | 0.2801 |
| F2 INT4 `stream_command` 2,200 s 시간 초과 | 5,661 s | 0.1664 |
| F3 Flash 끝 실패(exit 3 · 검사), Kimi 예약 켜짐 | 2,965 s | 0.0330 |
| F3 Flash 끝 실패, 예약 꺼짐 | 1,105 s | **0**(`fallback_s10`) |
| F4 맞춤 · 예측 실패(Flash 뒤), 예약 켜짐 | 2,820 s | 0.0263 |

- 장부 식은 A 실제 덮개(0.243)보다 약 1.16배 낙관적입니다(A 그대로 칸 0.283). 순서만 봅니다.
- streamed 길의 Flash 단계는 `subprocess.run(check=True)`에 timeout이 없고 `--budget-s = remaining() − 160`입니다. 이 단계에서 실패하면 V1 창이 거의 다 쓰인 뒤입니다. IQ3 대체가 덮개 0.20을 내려면 left ≈ 6,300 s가 필요합니다(`logs/iq3_window.log`). 창 7,980 s에서 streamed에 쓸 수 있는 시간은 약 1,700 s뿐이고, INT4 한 패스(계획 1,450 s, 타임아웃 2,200 s)도 안 됩니다. **우리 노드 시간에서는 "streamed 시도 + A 대체 보장"이 함께 들어가지 않습니다.**
- 참고(추정): GLM INT4 저장소는 433.8 GB(v21-H36 r76)입니다. A IQ3 상수(278.1 GB / 1,325.7 s ≈ 210 MB/s)로 읽으면 INT4 한 패스가 약 2,070 s로, 계획 1,450 s를 넘고 타임아웃 2,200 s에 가깝습니다. 우리 노드에서 INT4 스트림을 실제로 잰 적은 없습니다(H35 P0는 Kimi만, H36은 CPU 대리).

### (d) 그 밖에 확인한 것
- H56 셀 46은 A tar의 `run_pipeline · features · segio · v1_token_features`를 V27 판으로 덮어씁니다. AST로 비교하면 features · segio는 같습니다. v1_token_features는 `allow_pickle` 하나가 다르고(npz ids가 str이라 무해), run_pipeline은 `--locked-tokens` · id str · 점수 검사가 다릅니다. v1_stage는 main()만 다릅니다. `ll_model.json`(A)은 V27과 같습니다.
- V27 코드 · 입력과의 차이: V1 모듈 6개는 바이트가 같습니다(stream_author · glm_reader · run_pipeline · features · segio · v1_token_features). 바뀐 것은 H56 표시 줄뿐입니다. Flash 조각은 V27 `jinghengwu/ntl-flash-iq3xxs-segs`, 우리는 `tbn12321/…-mirror2`인데, 이름 · 바이트 크기가 같습니다(v20-H19 design (b)). 다만 V27도 INT4 길의 LB를 확인한 적이 없습니다(커널 bestPublicScore 0.706, v21-H41). **INT4 test 특징이 train 표(siddhant `pb_train_int4_d9`)와 같은 분포인지는 아무도 재지 않았습니다**(V27 `check_glm.py`는 train 표만 다시 셈).

## 3. 숫자로 가름(할 일 3)

### 3.1 design 주 입력(Bn · Cq) — **눈금 무효**(`logs/diag_h73.log`)
- Bn 0.7109 → X_A 0.7057, Cq 0.7302 → X_A 0.7272. 이 바탕들은 PB-115 머리를 이미 담고 있어서, V1을 붙이면 대리 BA가 내려갑니다(k < 0). 그래서 design의 LB 눈금 k = 0.045 / (X_A − 바탕)을 잴 수 없습니다. 이 바탕에서 나온 MATCH · excluded 표시는 쓰지 않습니다.
- 눈금 없이 볼 수 있는 Δ(X_A 대비): 쓰레기 INT4(행 섞음) −0.035 · glm 열 뒤바뀜 −0.066(Bn). Kimi 최악(큐 앞 117행을 2위로) 0.000 ~ −0.003 → **Kimi로는 −0.050이 안 나옵니다.**

### 3.2 결과 뒤 참고 바탕 B0(판정 밖; design에 없음, `diag_h73_b0.py` → `logs/diag_h73_b0.log`)
- v21-H36 바탕 B0(A 근사 OOF, PB-115 없음): 0.6402 → X_A(IQ3@0.243) 0.6861, **V1 몫 +0.0459**(공개 V1 끔 −0.045와 맞음, k 0.980).

| 시나리오 | 대리 BA | Δ vs X_A [95 %] | 예측 LB | 판정(design 창 [0.674, 0.694]) |
|---|---|---|---|---|
| S0 V1 없음(`fallback_s10`) | 0.6402 | −0.0459 [−0.0544, −0.0378] | **0.689** | **맞음** |
| S1 IQ3 대체 0.0263(F4) | 0.6502 | −0.0359 | 0.699 | 경계(창 밖, 배제 아님) |
| S1 IQ3 대체 0.033(F3 예약 켜짐) | 0.6516 | −0.0344 | 0.700 | 경계 |
| S1 IQ3 대체 0.08 | 0.6661 | −0.0200 | 0.714 | 배제 |
| S1 IQ3 대체 0.1356 · 0.1664(F2) | 0.6772 · 0.6794 | −0.009 · −0.007 | 0.725 · 0.728 | 배제 |
| S2 INT4 정상 0.2946 | 0.6931 | +0.0071 [+0.0007, +0.0134] | 0.741 | 배제 |
| S3 INT4 투표 쓰레기(행 섞음) 0.2946 | 0.6283 | −0.0578 [−0.0678, −0.0481] | **0.677** | **맞음** |
| S4 INT4 glm-5.3 ↔ flash 뒤바뀜 | 0.6054 | −0.0807 | 0.655 | 창 밖 |

- **남는 길 둘**: (i) V1이 아무것도 안 붙음(F3 예약 꺼짐 = 덮개 0, 또는 F3 · F4 = 덮개 ≤ 3 %). (ii) INT4가 끝까지 돌았지만 test 특징이 어긋나 투표가 망침. 코드에서 찾은 길은 (i)뿐입니다(시간 가드 · `check=True`). (ii)는 코드 결함을 찾지 못했지만, test 특징이 train 표와 같은지 잰 적이 없어서 배제하지 못합니다.
- 배제한 것: INT4 정상(0.741), 이른 실패 → A IQ3(≈ 0.734), INT4 타임아웃 → IQ3 0.14 ~ 0.17(0.725 ~ 0.728), 라벨 뒤바뀜(0.655, 코드로도 없음), Kimi(최대 −0.003).

## 4. Av734q38kim 영향
- tpkim 셀 31 ~ 50과 q38kim 셀 32 ~ 51은 **바이트가 같습니다**(V1 설정 · 실행 · Kimi · 입력 점검 · `%%writefile` 13개).
- q38r이 돌면 V1 시작이 6.82 ~ 6.91h로 늦어지고 장부상 Kimi 예약은 꺼집니다. 그래도 `--streamed` 길은 그대로 돕니다. (i)이면 F3 실패 때 left ≈ 1,105 s → 덮개 0이 되어 같은 손실이 납니다(q38r 몫만 남음). (ii)이면 같은 투표 손실이 납니다. → **원인을 가르기 전까지 제출하지 않습니다**(S1 결정 유지 권고).

## 5. 다음 수 — 설계만(빌드 · push · 제출은 S1)

1. **가르는 탐침 P(GPU 약 1h, T4×2, 제출 없음)**: H56 셀 46과 같은 V1 파일로 `v1_stage --streamed`만 돌리는 작은 커널. test 자리에 train 600행을 넣고(A `V1_REHEARSAL` 꼴), 마감은 채점과 같게 V1 창 7,980 s로 둡니다. 산출: `report.json`의 상태 차례(`reading_int4` → `reading_flash` → `paired_complete` / `use_iq3_fallback` + 이유), `int4_seconds` · Flash 초, INT4 · Flash 점수 npz. **문턱(결과 전에 적을 것)**:
   - ① INT4 한 패스 ≤ 1,800 s
   - ② Flash가 exit 0이고 shrink 뒤 ≥ 50행
   - ③ 같은 train id의 115열 특징 vs siddhant `pb_train_int4_d9`: 열마다 Spearman ≥ 0.98, `glm53:*` 평균 차 ≤ 0.1 SD
   - ④ 600행 PB-115 투표의 GLM 이진 BA ≥ 0.90

   ①②가 깨지면 (i), ③④가 깨지면 (ii)입니다.
2. **고친 판(탐침 PASS일 때만)** `Av734tpkim2`: (a) INT4 · Flash 점수 행 앞에 train 기준 글 24개를 함께 넣고, ③과 같은 동치 검사를 통과할 때만 streamed 투표를 붙입니다(실패하면 `use_iq3_fallback`). (b) streamed 길에 벽시계 상한 `V1 시작 + 3,300 s`를 둡니다(넘으면 죽이고 IQ3로; 남는 left ≈ 4,700 s → 장부 덮개 약 0.11, A의 약 40 %). (c) Flash 호출에 timeout = 예산 + 60 s. 손실 상한은 "V1 몫 −0.045" 대신 약 −0.02가 됩니다(추정).
3. **탐침 FAIL 또는 시간 없음**: INT4 streamed V1 줄은 닫습니다. Kimi는 GLM INT4 기준 없이 probe만 쓰게 됩니다(대리에서 잰 적 없음) → H56 계열을 닫습니다. q38kim은 `--streamed`를 뺀 같은 바이트(= Av734q38 + Kimi probe만) 판 말고는 내지 않습니다.
- R83(design: ≤ 0.730이면 Kimi 끈 INT4만 판)은 이 진단으로 대체합니다. Kimi로는 −0.050이 안 나오므로(3.1), 그 판은 같은 V1 위험을 그대로 지고 1칸을 씁니다.

## 판정 입력
`판정 입력: v21-H73 진단 | 0.684 = V1 몫 빠짐(B0 대리 V1 없음 0.689 · INT4 쓰레기 투표 0.677만 창 [0.674, 0.694] 안; INT4 정상 0.741 · 이른 실패 0.734 · INT4 타임아웃 0.725~0.728 · Kimi 최악 −0.003 배제) | 코드 결함 길 = streamed 늦은 실패 → IQ3 대체 left ≤ 2,965 s(덮개 0~3 %); 라벨 순서 · NaN 분기 문제 없음 | q38kim 같은 셀 바이트 → 제출 보류 | 다음: 탐침 P(1h GPU) | design 0d4cbaa`

## 삭제함
- 없음. 만든 것은 로그 · json(`logs/diag_h73*.{log,json}`, `logs/iq3_window.log`)과 받은 v2 출력(`out/v21/H56/kernel_out_av734tpkim/`, 약 270 KB, 진단 근거라 남김)뿐입니다. scratch(노트북 셀 추출 · A V1 tar 풀이)는 저장소 밖에 있어 세션이 끝나면 사라집니다.
