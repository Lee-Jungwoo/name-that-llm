# v21-H56 result: Av734kim = INT4 GLM V1 + Kimi-K3 단계 빌드 — R78 대리 PASS(Bn +0.0126 · Cq +0.0134, 둘 다 R81), 빌드 둘 · R80 dry-run PASS, 입력 45

- 2026-12-13 12:1x KST. T1 v21-H56(task_5680281b46a2, ctx_e7f55469e569). design `92944f7` + 덧붙임 1 `78de36f`(둘 다 결과 전).
- 비교 기준 줄(R18): v21 = Av734p20(LB 0.734). 바탕: **B안 `Av734tpkim` = Av734tp**, **A안 `Av734q38kim` = Av734q38**(q38r LB 59782111 아직 채점 중, `ops_lb_seen` 11:52).
- 쓴 것: 서버 CPU 약 25분(`nice -n 10`), 받기 Flash INT4 머리 99,650 B + lightgbm 휠 8.8 MB(scratch, 저장소 밖; 처음 받은 numpy · scipy 딸린 227 MB는 곧바로 지움), GPU 0, 제출 0.

## 1. 판정 입력 (R78 대리, `logs/proxy_h56.log`)

| 바탕 | 합친(INT4@0.2946 + Kimi KN) − A V1(IQ3@0.243) | 2SD | 고침/망침 | INT4만 | Kimi만(X_A 위) | KB(빌드 꼴, in-sample) | 판정 |
|---|---|---|---|---|---|---|---|
| **Bn**(B안) | **+0.0126 [+0.0059, +0.0200]** | 0.0071 | 63 / 29 | +0.0067 [+0.0000, +0.0137] | +0.0063 [+0.0030, +0.0100] | +0.0067(가드에 걸려 Kimi 0행) | **PASS · R81** |
| **Cq**(A안 꼴) | **+0.0134 [+0.0071, +0.0200]** | 0.0070 | 62 / 26 | +0.0082 [+0.0019, +0.0148] | +0.0056 [+0.0026, +0.0089] | +0.0148 [+0.0085, +0.0215] | **PASS · R81** |

- `판정 입력: v21-H56 R78 대리(Bn) 합친(INT4@0.2946+Kimi KN) − A V1(IQ3@0.243) Δ +0.0126 [+0.0059, +0.0200] (2SD 0.0071, 고침 63 망침 29, f 0.0341) | INT4만 +0.0067 | Kimi만 +0.0063 | KB(빌드 꼴, in-sample) +0.0067 | PASS · R81 | design 92944f7`
- `판정 입력: v21-H56 R78 대리(Cq) 합친(INT4@0.2946+Kimi KN) − A V1(IQ3@0.243) Δ +0.0134 [+0.0071, +0.0200] (2SD 0.007, 고침 62 망침 26, f 0.0326) | INT4만 +0.0082 | Kimi만 +0.0056 | KB(빌드 꼴, in-sample) +0.0148 | PASS · R81 | design 92944f7`
- BA: Bn 0.7109 → X_A 0.7057 → X_I 0.7124; Cq 0.7302 → X_A 0.7272 → X_I 0.7354(V1 갱신이 PB-115 머리를 두 번 셈 — design 2장 한계, 두 팔 같은 겹침).
- Kimi 팔: 읽은 큐 Bn 162행(contrast 143, 바뀜 36) · Cq 122행(contrast 114, 바뀜 25), 가드 ok. fold W(Bn) 다섯 = [0.99, 2.10, −1.50, −0.74] … [1.16, 2.14, −1.38, −0.84](H35 A_w 위 W와 같은 부호).
- R74 참고 줄: 합친 ≥ max(단독) + 2SD는 둘 다 아님(Bn 0.0126 < 0.0067 + 0.0071) — 판정 밖, 기록만.
- **A안이 q38r을 돌리는 판**: 장부(3장)상 Kimi는 가드로 빠지고 V1 덮개 0.3264 → A안 주 값은 Cq "INT4@0.3272" 줄 **+0.0071 [+0.0011, +0.0133], 2SD 0.0063 → PASS(R81 아님)**. q38r을 건너뛰면 B안과 같은 장부(Kimi 돎).
- H35 A_w 판(+0.0171 [+0.0100, +0.0245])보다 작습니다. A 눈금 바탕은 A의 V1 몫을 이미 더 담고 있음(추정).

### 1.1 결과 뒤 진단(판정 밖, `guard_diag_h56.py` → `logs/guard_diag_h56.log`)
- KB(빌드 꼴: W 전체 맞춤 + 공개 probe 0.10)가 Bn에서 V27 가드(바뀐 행 > 읽은 행의 25 %)에 걸렸습니다: 가드 없이 바뀜 46 / 읽은 162 = 0.284 > 0.25(probe 0이면 33 / 162 = 0.204). Cq는 27 / 122 = 0.221로 통과.
- 커널에서 분모는 Kimi가 실제로 읽은 행 전체입니다. 104k position 상한 큐는 train 눈금 Bn 521행인데, 대리가 읽은 행(H35 584행 ∩ 큐)은 그중 157행뿐입니다. 덜 가까운 행이 더해지면 비율이 내려갈 것(추정). 가드에 걸리면 Kimi는 아무것도 안 바꾸고 판은 INT4만이 됩니다(안전 쪽).
- design대로 공개 probe 0.10 · V27 가드는 그대로 두었습니다(결과 뒤 바꾸지 않음).

## 2. R43 9h 장부 (`logs/ledger_h56.log`, 라벨 안 씀)

| 칸 | V1 시작 | 덮개(예약 없음 → 실제) | V1 끝 | Kimi 남은 초 · 모드 | Kimi 끝 |
|---|---|---|---|---|---|
| B nominal(S10 6.533h) | 6.533h | 0.3264 → **0.2946** | 8.001h | 2,757 · full | 8.650h |
| B 느린 노드(6.70h) | 6.700h | 0.3264 → 0.2349 | 8.016h | 2,703 · full | 8.665h |
| A q38r 건너뜀 | 6.533h | 0.3264 → 0.2946 | 8.001h | 2,757 · full | 8.650h |
| A q38r 0.289h | 6.822h | 0.3264 → 0.3264 | 8.385h | 건너뜀(예약 덮개 0.093 < 0.20) | 8.419h |
| A q38r 0.38h | 6.913h | 0.3264 → 0.3264 | 8.476h | 건너뜀(0.059) | 8.510h |
| A 느린 + q38r 0.289h | 6.989h | 0.319 → 0.319 | 8.533h | 건너뜀(0.036) | 8.567h |

- 모든 칸 V1 덮개 ≥ 0.20, CLM 시작 ≤ 8.8h(A와 같거나 이름). 장부는 v1_stage `reserve_s` 180 s를 빼지 않았습니다(실제 덮개는 조금 작음, 추정).
- B nominal의 Kimi 남은 시간 2,757 s는 FULL 2,700 s와 가깝습니다. 실제 V1은 Flash 1.25배 여유로 더 일찍 끝나는 일이 많을 것(추정). 모자라면 probe만 도는 판(contrast 없음)이 되고, 이 판은 대리에서 재지 않았습니다.

## 3. 빌드 (`make_h56.py` → `logs/make_h56.log`, MAKE PASS)

| | A안 `ntl-v21-h56-av734q38kim` | B안 `ntl-v21-h56-av734tpkim` |
|---|---|---|
| 바탕 sha | d0724c3e7d34e58f | 1a7a4139b77e1410 |
| ipynb sha | 6c91fd9b42c5b3e5 | 17638194bc5eeeade |
| 셀 | 58(바뀐 셀 5, 새 셀 16, 나머지 37 바이트 같음) | 57(바뀐 5, 새 16, 같음 36) |
| 입력 | **45** = 데이터셋 23 · 노트북 1 · 모델 20 · 대회 1 | **45** |

- 새 셀: `/kaggle/working/h56/`에 V27 파일 12개 + `kint3_fusion_h56.json`(sha b1fdc0ce3908…) `%%writefile`; **H56 입력 점검 셀**: `paired_reader.assets` · `kimi_plan.verify_inputs` · `contrast_spec`. FAST_COMMIT에서도 돌고, 실패하면 commit을 멈춥니다(fail_marker `H56 inputs FAIL`). 그리고 APEX 뒤 **Kimi 셀** 하나.
- 바뀐 셀: 3 · 6 · 7(입력 목록: 죽은 17 slug · 모델 3 빼기, 셀 7에 siddhant 둘 더함), V1 설정 셀(h56 파일을 V1_DIR로 덮어씀, `NTL_KIMI` · `NTL_KIMI_RES 1860` · `NTL_ORIGINAL_LIBS`), V1 실행 셀(`--streamed` 한 줄).
- **v1_stage**: V27 그대로 쓰면 IQ3 대체 길도 18클래스 marginal 3항으로 바뀝니다. A의 `fit_and_predict_pb115`(직접 LR3 + LGB3)를 되돌려 넣었습니다. AST 점검: A의 모든 함수가 main()을 빼고 같고, 새 함수는 `predict_pb115` 하나, main()에서 빠진 A 줄은 시작 · 적용 기록 두 줄뿐입니다. → INT4 실패 때 V1은 A 그대로이고, INT4 길은 V27 marginal 3항(대리가 잰 꼴)입니다.
- 바뀐 V27 줄(모두 `ours v21-H56` 표시): paired_reader R43 가드 · 예약 · 예약 반납, kimi_plan PROBE 2,000 / FULL 2,700 · `contrast_spec`, kimi_worker spec 읽기, kimi_apply 창 끝 `NB_T0 + 8.8h`.
- 셀 9가 glob 첫 결과로 고르는 모델 · 자산(`model_dir('/qwen-3/', '/8b-base/')` 등)은 뺀 입력과 겹치지 않습니다. V27은 같은 S10 길을 우리가 남긴 입력의 부분집합으로 찾습니다.

## 4. R80 CPU dry-run (`dryrun_h56.py` → `logs/dryrun_h56.log`, **DRYRUN PASS**, 194 s)

- 가짜 /kaggle/input: 두 가중치 저장소의 모든 파일을 실제 크기의 희소 파일로 만듦(디스크 41.4 MB). 실제 작은 파일(GLM tokenizer · config, Kimi manifest 8 · config · tiktoken), 실제 safetensors 머리(GLM 79개 중 4: layer 0 · 3 · 77 · top, Kimi 94개 전부), siddhant 공개 파일. 끝나고 지움.
- 1 휠 · import: mods 12개(torch 2.15 CPU · tokenizers 0.23.3 · lightgbm 4.7.0). tiktoken은 서버에 없어 kimi_reader `Tok` 순수 Python 길로 돎(Kaggle 이미지는 H35 P0에서 tiktoken).
- 2 locate · 열쇠: `assets`(6 root · 78층 + top · tokenizer sha · siddhant sha) PASS, `verify_inputs`(manifest 8 sha · 94조각 크기 · config/tiktoken sha · 산출물 3 sha) PASS, `contrast_spec`(sha 고정, 공개 json과 같은 특징/라벨/tail/target/topk) PASS. 반대 시험: Kimi 조각이 1바이트 짧으면 거부 PASS.
- 3 키: GLM 실머리 층 [0, 3, 77] `layer_plan` 텐서 모두 있음(60) · top 3 · forward 문자열 8개 빠짐 0; Kimi 93층 전부 `layer_plan` 텐서 모두 있음(3,180), cfg (93, 7168, 896).
- 4 V1 `--streamed`(실제 train · tokenizer · PB-115 맞춤, GPU 프로그램 둘만 가짜, 가짜 test 4,000행):
  - (a) B nominal 시간 → 예약 1,860 s, Kimi 기준 143행, INT4 1,259행 · 182,710 토큰, 덮개 0.279, 적용 PASS.
  - (a2) 공유 켰지만 기준 < 24 → 예약 반납, 큐 1,116 → 1,247 PASS.
  - (b) q38r 0.289h → 가드 거부("744 of 4000 rows"), 예약 0, 덮개 0.313 PASS.
  - (c) INT4 예외 → `use_iq3_fallback` → A IQ3 길 PASS.
  - (d) `NTL_KIMI=0` PASS.
- 5 Kimi(실제 verify · tokenizer prefix 37 · 큐 · update, GPU 층 계산만 가짜):
  - k1 full: 709행 · 103,429 position, contrast 133, 바뀜 106(큐 안 · GLM 잠금 행 0 · ≤ 25 %).
  - k2 probe만(남은 0.65h).
  - k3 시간 부족 → 건너뜀, OUT 바이트 같음.
  - k4 일꾼 실패 → OUT 같음.
  - k5 가드(probe 무게 1,000) → OUT 같음.
  - 모두 PASS.
- 6 노트북: 두 판 `%%writefile` 13개가 mods와 바이트 같음, 입력 점검 셀 가짜 입력 PASS(FAST_COMMIT 참/거짓), 가중치 없으면 commit에서 멈춤, Kimi 셀 exec 적용 · 보고서 PASS.

## 5. 요청서 (expq.validate 0)
- FAST_COMMIT: `req/av734tpkim.json` · `req/av734q38kim.json`(T4×2, timeout 4.0h, done_marker pool 245,586, fail_marker `H56 inputs FAIL`, requester T1 v21-H56 ctx_e7f55469e569).
- 제출: `req/submit_av734tpkim.json` · `req/submit_av734q38kim.json`(s1_decision true).
- **LB 문턱(결과 전)**: ≥ 0.736 채택 · > 0.734 v22 · 0.733 ~ 0.734 묶음 · ≤ 0.732 닫음. **R83(≤ 0.730)**: 같은 바이트에 `H56_USE_KIMI = False` 한 줄만 바꾼 INT4만 판 한 번으로 V1 · Kimi 몫을 가름.
- 고르기: q38r LB > 0.734면 A안(장부상 Kimi는 빠지고 q38r + INT4), 아니면 B안(INT4 + Kimi). 대리 R81은 B안(+0.0126)에 해당합니다.

## 6. 외부 자료
design 8장 표 그대로입니다(V27 코드 Apache-2.0 · rameshln GLM INT4 GLM-5.3 License 판 1 · andy2709 Kimi K3 License p0–p6 판 1 / p7 판 2 · siddhant code · weights Apache-2.0). Flash INT4(rameshln, MIT)는 머리만 봤고 쓰지 않았습니다(판독기 없음, design 0.1).

## 7. 남은 위험 (추정)
- INT4 스트림 · Kimi 층 계산 · Flash locked-tokens는 GPU에서 처음 돕니다(V27 공개 런에서는 돎). 실패하면 V1은 A IQ3, Kimi는 그대로라 A 판으로 떨어짐.
- Kimi 남은 시간이 FULL 2,700 s 근처라 probe만 판이 될 수 있습니다(2장).
- 우리 contrast W의 GLM 꼬리는 t ≥ 32 근사입니다(커널은 t ≥ 16, 평균 차 약 0.02).

## 삭제함
- 가짜 /kaggle/input(`h56fake`, 희소 파일 · 41 MB) · GLM 머리 부분 폴더 — dry-run 끝에 지움. scratch numpy · scipy 딸린 lightgbm(227 MB) 지움. 남긴 것: lightgbm 8.8 MB(scratch, 저장소 밖), `out/v21/H56/ext/flash_meta`(R76 근거 100 KB). 체크포인트 · 캐시 없음.
