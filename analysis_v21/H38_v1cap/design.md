# v21-H38 design: A V1 GLM 우도 읽기 캡 160 → 384 (결과 전 커밋)

- T1 task_9a01291249ff, dispatch ctx_5e71940ad8b9, 12-13 06:1x KST. 근거: v21-H29 K5. 같은 토큰 예산 대리에서 +0.0067 [+0.0030, +0.0104](26 / 8) PASS였습니다(design `718f692`, result `bf9edad`).
- 기준(R18): v21 = Av734p20(LB 0.734). 사본 판은 Av734tp(= Av734p20 + TRPRE, H15)에 캡 384만 더합니다.
- 가설 한 줄: V1의 GLM-5.3 · Flash 우도를 글 앞 160토큰이 아니라 384토큰(= 글 전체, train 최대 381)까지 읽으면 GLM 3-way 판별이 오릅니다. 같은 시간 안에서는 덮개가 0.40 → 약 0.35로 줄지만 이득이 더 큽니다.
- 바꾸는 요소 하나: V1 `max_text_tokens` 160 → 384. 이에 맞춰 따라 바뀌는 것은 셋입니다: train 특징(PB-115 115열 + 54열 ll_model 머리)을 384 캡으로 다시 만든 것, 시간 예측식(코드 그대로 `min(len·tpc·1.05, 384)`), test 읽기 캡. 조각 · 바이너리 · prefix · 머리 꼴 · α · ramp · max-cover 0.40은 그대로입니다(R51).
- R75: A V1은 켜져 있습니다(`--max-text-tokens 160` = ll_model.json, 셀 30 · 31). 대리에서 바뀐 행은 34 / 2,699입니다.
- R73: H2(조각 정밀도, 막힘) · H8(prefetch FAIL) · H11/H15(train 패스)와 다른 칸입니다. H36(INT4 + 512 캡)은 가중치를 바꾸는 카드이고, 이 카드는 같은 IQ3에서 캡만 바꿉니다.
- R52 · R76: teddybrown414 `glm53-user-prefix-likelihood-ntl-train` v1(CC BY 4.0, 11-23)의 run_info를 A payload ll_model.json과 대조했습니다. prefix `[gMASK]<sop><|system|>Reasoning Effort: Low<|user|>{user}<|assistant|><think></think>`와 user_template "Write a single paragraph of about {n_words} words, with no title or headings."가 **글자 그대로 같습니다**. ntl-segrun pin `a9e071e1529b…`도 A와 같습니다. 다른 점은 둘입니다: A는 `--pack`을 쓰고 teddy는 쓰지 않았습니다(→ P0a ①이 잡음). teddy의 `n_words`는 글 전체 단어 수이고, A 쪽 계산은 P0a에서 코드로 확인합니다.

## P0a (서버 CPU ≤ 20분 목표, nice 10, 1 ~ 2 코어)
① **형식 · prefix 일치**: teddy 160캡 특징을 A가 맞추는 lumibee PB-115 train 특징과 비교합니다(54열 = features_csv에서 바로, 61 paired 열 = teddy 흔적 160캡을 kirilltym `paired_matrix`로 다시 만듦). **열별 Pearson 상관이 모든 열에서 ≥ 0.98이면 PASS**입니다. 하나라도 < 0.98이면 그 열 목록과 값을 적고 FAIL로 둡니다(→ lumibee 꼴 384 특징을 GPU로 직접 만드는 카드로 바뀜, S1 결정).
② **115열 대리**: H29 K5 틀과 같습니다(A 근사 OOF mean3, B0 5 fold, A `fit_and_predict_pb115`와 같은 머리 = LR C 0.025 55 % + LGBM 셋 45 %, compute_hybrid_delta W 1.5 · entropy_ref 0.5692 · α 0.55 · ramp, 덮개 160 = 0.40, 384 = 같은 토큰 예산(prefix 30)).
   - 두 팔 모두 맞춤 = 읽기입니다(teddy 160 · 384 흔적에서 만든 115열).
   - **주: 384 − 160 Δ ≥ 2√(f/2699) ∧ 묶음 bootstrap 아래 > 0 ∧ 고침 > 망침 × 1.3 ∧ 섞은 대조(384 행 섞음) base 대비 Δ ≤ 0 → PASS**.
   - 참고 팔(판정 밖): 맞춤 lumibee + 읽기 teddy 160(A 지금 꼴).

## P0b (Kaggle T4×2, ≤ 0.6h, P0a PASS일 때만)
- 같은 노드에서 test 꼴 400글(train 글, GLM 질량 순서와 무관한 무작위 400)을 V1 파이프라인(A 셀 30 · 31과 같은 바이너리 · 조각 · `--pack` · seq-batch)으로 160캡과 384캡 각각 Flash + GLM-5.3로 읽습니다.
- **PASS = 글당 V1 시간(Flash + GLM 합) 384 / 160 ≤ 1.25 ∧ 그 노드 시간으로 v1_stage 예측식이 내는 예정 덮개(test 4,000행 꼴, A V1 시간 창) ≥ 0.30**. 메타는 trimmed(accelerator · isInternetEnabled · language · sourceType · isGpuEnabled), timeout ≥ 1.5h입니다. 칸이 Kaggle 쪽에서 대기 중이면 기다리고, 지우기는 S1이 합니다.
- 덤(판정 밖): 400글의 384 특징이 teddy 384 특징과 열별로 맞는지(pack 영향) 확인합니다.

## 빌드 (P0b PASS 뒤)
- Av734cap = Av734tp(H15 커널 바이트) + payload ll_model.json(54열 머리를 teddy 384 특징으로 다시 맞춤, max_text_tokens 384) + PB-115 dir을 384 train 특징 데이터셋(우리 계정, teddy 파생 CC BY 4.0 표기)으로 바꿈. FAST_COMMIT 통과, 제출 요청서는 S1에 냅니다.
- LB 문턱(결과 전): **≥ 0.736 채택 · > 0.734면 v22 · 0.733 ~ 0.734 묶음 · ≤ 0.732 닫음**.
- R43 시간 장부: V1 창은 그대로이고 글당 비용이 약 1.16 ~ 1.25배라 덮개 0.40 → 약 0.32 ~ 0.35입니다. S10 · CLM · GSQ는 바뀌지 않습니다. V1 덮개 ≥ 20 %는 지킵니다.
- **R74**: 기대 LB +0.002(조건부, 추정)이고 단독 판을 먼저 냅니다. 같은 날 다른 묶음 후보(H19 무리 안 셀 09:02 제출)와 합친 판은 H19 LB가 나온 뒤에만 짓습니다(R48). H25 합친 대리가 FAIL이었으므로 묶음 셋에 기계적으로 더하지 않습니다.
- 외부 가중치: 없음. 쓰는 조각은 A와 같은 jinghengwu IQ3이고, 외부 자료는 teddybrown414 train 우도 흔적(CC BY 4.0, 글 아님)입니다.

## 덧붙임 1 (06:2x, ① 결과 뒤 · ② 결과 전; R55 K0류 코드 일치 탐침, 문턱 안 바꿈)
- ① 결과는 **쓴 문턱 그대로 FAIL**입니다(115열 중 49열 < 0.98, 최소 0.656 `p:dlp_tail32`). 그러나 원인을 찾았습니다(`diag_lumibee_cap.py`).
  - lumibee 54 단일 열은 teddy 160캡과 최대 차 5.5e-6로 같습니다. teddy `features_160.csv` 48열도 상관 1.000입니다.
  - lumibee **61 paired 열은 teddy 384캡(= 글 전체)과 61열 모두 상관 1.000**입니다. 160캡과는 중앙값 0.971입니다.
  - 따라서 prefix · 형식 · 바이너리는 같습니다(①이 보려던 것). 다른 점은 **A가 지금 61열을 전체 길이 train으로 맞추고 test는 160으로 읽는다**는 것입니다(A 안의 train/test 어긋남).
- 결정: S1에 결정 요청을 보냈습니다. 기본값은 "형식 일치가 증명되었으므로 ②로 계속"입니다. ②의 주 비교와 문턱은 그대로 둡니다. 참고 팔 lum160(맞춤 lumibee, 읽기 teddy 160)이 바로 A 지금 꼴이므로, t384 − lum160도 함께 적습니다(판정 밖).

## 덧붙임 2 (06:3x, ② · P0b 결과 전): A의 실제 V1 덮개는 0.40이 아님
- v21-H4 · H8에 따르면 A의 V1 덮개는 `max-cover` 0.40이 아니라 V1_COST 계획 **0.247**입니다(빠른 노드 실효 0.243). 그래서 P0b의 "예정 덮개 ≥ 0.30"은 지금 A(160)도 못 넘는 문턱이었습니다(덧붙임 이전 문구의 착오).
- **P0b 문턱 고침(결과 전)**: 같은 노드에서 글당 V1 시간 384 / 160 ≤ 1.25 ∧ 384 예정 덮개 ≥ 0.80 × 160 예정 덮개 ∧ 384 예정 덮개 ≥ 0.20(R43). 예정 덮개는 v1_stage 예측식에 노드 실측 고정 · 행당 초와 A V1 시간 창을 넣어 셉니다.
- **② 참고 팔 추가(판정 밖)**: 160 덮개 0.247 · 384 같은 토큰 예산 판(A 실제 꼴). 주 비교(0.40 기준)는 그대로입니다.
