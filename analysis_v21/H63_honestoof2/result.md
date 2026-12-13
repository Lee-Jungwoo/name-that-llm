# v21-H63 결과: 공개 정직 OOF · 단계 14장(R1 agy R82 2차) Cq 거르기 — 주 줄 44 중 PASS 0 · BUNDLE 3 · E14v2 재현 FAIL(출처 불명으로 닫음)

- T1 v21-H63 (task task_d620a7c7eb0b, dispatch ctx_e239a5cab05d), 12-13 13:3x ~ 14:1x KST. design **de44d9a**(결과 전) · 덧붙임 1 **c4cdbcc**(결과 전: 받은 파일 꼴 · R1D-04 15줄 확정 · 측정 코드).
- 비교 기준: v21 = Av734p20(LB 0.734). 대리 바탕 R78 **Cq 0.7302**, 가드 **Cql 0.7283**(lora24 nested 몫 0 · 0 · 0.05 · 0 · 0.1 — H62와 같음). 틀 · 문턱은 v21-H62 그대로.
- 자원: 서버 CPU 약 16분(`nice -n 10`, 2스레드: 거르기 2분 × 2회 · 540행 참고 10초 · E14 재현 5분 40초 × 2회), 받기 약 23MB(가중치 0; OOF · 메타 · 특징 + lora24 OOF 다시 받기 6.7MB), GPU 0, 제출 0. 받은 코드 실행 0, joblib · pt · cbm 안 엶.
- 출처 · 라이선스 · 판: `sources_h63.json`. 로그: `logs/measure_h63.log`(관문 + 판정) · `logs/supp_nv_h63.log`(R1D-01 540행 참고) · `logs/e14repro_h63.log`(E14v2 재현).
- 사고 기록: 실행 중(13:53) 다른 세션이 `out/v21/H44/dl/`을 지워 Cql 가드 입력 `lora24_oof.npz`가 사라짐 → 같은 파일을 `out/v21/H63/dl/lv/`로 다시 받음(sha256 앞 16자리 fad74341c7416927). 다시 받은 파일로 Cql 0.7283 · 몫 같음을 확인(같은 파일). 남의 폴더는 되살리지 않음.

판정 입력: 주 줄 44 중 **PASS 0** | BUNDLE 3: **sd_q14_seth** Cq 위 +0.0063 [−0.0004, +0.0133] 57/40 (2SD 0.0073), Cql +0.0070 · am_d_mt_lgb +0.0019 [−0.0011, +0.0052] 12/7, Cql −0.0011 · ms_lik_qwen3_8b +0.0004 [−0.0019, +0.0026] (unknown, 진단) | 나머지 41 FAIL, GATE-FAIL 0 | R1D-01 navigator63 540행: 주 대리는 구조상 몫 0(540행 = B0 fold 0), 540행 안 참고(R55) 더하기 −0.0056 [−0.0204, +0.0111] · low25 +0.0019 · q38r4 바꾸기 +0.0093 [−0.0093, +0.0278] < 2SD 0.0213 → FAIL | R1D-08 G1 사전 FAIL(공식 2,699행으로 학습) | R1D-07 · 11 · 12 · 14 대리 없음(GPU 순전파 · joblib) | **E14v2 재현 카드: 공개 재료로 다시 만든 E11r Cq 위 −0.0011 [−0.0037, +0.0018](단독 0.4334, 공개 E11 0.5157) → 재현 FAIL → "몫 출처 불명으로 안 씀"으로 닫음** | 우연 PASS 기대 약 1.0개

## 1. 판정 표 (주 줄, `measure_h63.json`)

Δ = 18-way 가중 BA 차, 구간 = 프롬프트 묶음 paired bootstrap 95 %, 고침/망침, 2SD = 2√(f/2699). 열: 단독 BA | Cq 위 Δ [95 %] 고침/망침 (2SD) | Cql 가드 | Bn 위(참고) | low25(참고).

| 줄 | 카드 · 라이선스 | 단독 | Cq 위 | Cql | Bn | low25 | 판정 |
|---|---|---|---|---|---|---|---|
| **sd_q14_seth** | R1D-05 · Apache-2.0 | 0.6494 | **+0.0063 [−0.0004, +0.0133] 57/40 (0.0073)** | +0.0070 | +0.0152 | −0.0019 | **BUNDLE** |
| am_d_mt_lgb | R1D-03 · CC-BY-SA-4.0 | 0.2393 | +0.0019 [−0.0011, +0.0052] 12/7 (0.0032) | −0.0011 | −0.0015 | +0.0004 | BUNDLE |
| ms_lik_qwen3_8b | R1D-13 · unknown(진단) | 0.1589 | +0.0004 [−0.0019, +0.0026] 6/5 | −0.0004 | −0.0019 | +0.0004 | BUNDLE(진단) |
| am_d_eng_et | R1D-03 | 0.2323 | +0.0026 [−0.0033, +0.0089] 35/28 (0.0059) | −0.0015 | −0.0011 | +0.0022 | FAIL(구간 아래 < −0.002) |
| am_depth_L512_pb115_lgb5 | R1D-04 · CC-BY-SA-4.0 | 0.2438 | +0.0019 [−0.0030, +0.0067] 26/21 | +0.0045 | −0.0022 | +0.0026 | FAIL |
| am_depth_L256_ll54_lr | R1D-04 | 0.2423 | +0.0015 [−0.0030, +0.0059] 23/19 | +0.0019 | +0.0033 | +0.0019 | FAIL |
| am_d_nlmean6 · eng_lgb1 · lgb2 · lr · mlp · xgb · cat | R1D-03 | 0.22 ~ 0.25 | +0.0011 · +0.0004 · 0.0000 · −0.0019 · −0.0015 · −0.0019 · −0.0007 | | | | FAIL |
| am_depth 나머지 12줄(L160 ~ L512 × pb115_lr · lgb5 · ll54_lr) | R1D-04 | 0.21 ~ 0.25 | −0.0026 ~ +0.0004 | | | | FAIL |
| sd_chatc_lr(우리 LR 머리, 115열) | R1D-02 · Apache-2.0 | 0.2586 | −0.0026 [−0.0063, +0.0007] 8/15 | −0.0007 | −0.0041 | −0.0019 | FAIL |
| ak_minicpm5_2b_base · ak_gemma3_1b · ak_cl1_mean2 | R1D-06 · CC0-1.0 | 0.554 · 0.571 · 0.598 | −0.0007 · 0.0000(몫 0) · −0.0022 | −0.0000 · −0.0030 · −0.0030 | −0.0019 · +0.0026 · +0.0052 | | FAIL |
| az_qwen4b · stylo_cbm · tfidf_word · char · comb · mean3 | R1D-09 · Apache-2.0 | 0.445 · 0.326 · 0.414 · 0.460 · 0.466 · 0.514 | −0.0019 · −0.0011 · −0.0037 · −0.0037 · −0.0048 · −0.0011 | | | | FAIL |
| kr_exp005_q8 | R1D-10 · CC0-1.0 | 0.5712 | −0.0011 [−0.0030, 0.0000] 0/3 | −0.0015 | −0.0007 | | FAIL |
| ms_lik_glm4_9b · gemma3_1b · smollm2_360m · all4 · fp | R1D-13 · unknown | 0.156 · 0.154 · 0.160 · 0.194 · 0.297 | −0.0033 · −0.0011 · −0.0019 · −0.0007 · 0.0000 | | | | FAIL |
| nv_run6a_f0 | R1D-01 · Apache-2.0(가중치) | 0.6796(540행) | 0.0000(구조상 몫 0, 아래 2장) | | | | FAIL(아래 참고로) |

- 참고 줄: am_d_mt_lr(B 안 성분) Cq 위 0.0000. 셀프 점검: q38r4를 후보로 넣으면 Cq 위 +0.0022(2SD 0.0060 안, PASS 아님) · lora24 −0.0019 — H62와 같음.
- R1D-05 q14_seth는 v21-H34(B 위 +0.0167 [+0.0059, +0.0270], Gemini 조건 FAIL)를 인용하고, 카드 요청대로 **Cq 위 전역 Δ만 새로 잼** → +0.0063, 2SD 0.0073에 못 미치고 구간 아래 −0.0004 → BUNDLE. q38r4 칸이 몫의 약 60 %를 이미 가져감(Bn 위 +0.0152 → Cq 위 +0.0063).
- 다시 안 잰 것(인용): R3D-01 ATLAS 4B v21-H31 +0.0011 묶음 · cl5 · cl6 무리 v21-H5 · cl6/7/8 v21-H62 FAIL · WeMM · halley v21-H44 FAIL.

### 관문 요약 (`fmt_h63.json`, `logs/measure_h63.log` 앞부분)
- G0: 모두 통과. andreshzapke 다섯 CSV의 `text_sha256`이 우리 train 본문 sha256과 1.0000 일치 · `true_model` = train 라벨. kirito `target` = train. navigator63 `truth` = train. cl1 `ensemble_oof` 배열과 `job_f*`(`G[best_ckpt − 1]`, best_ckpt는 1부터) 조립의 argmax 일치 1.000(2,699행).
- G1(단독 > 0.76): 0줄. 단독 최고는 navigator63 0.6796(540행) · q14_seth 0.6494.
- G2: 프롬프트 가로지름 0(fold 있는 줄 모두). **navigator63 fold0 540행 = B0 fold 0과 같은 행**(same_as_B0). cl1 · kirito는 B0와 다른 분할(약한 섞임, 판정 안 바꿈). amanatar 두 파일은 fold 없음(groups = train prompt 1.000) → 분할 미확인. 우리 LR 머리 줄은 B0.
- G3 ρ: 셀프 Bn 2.10 · q38r4 2.29 · lora24 4.80. 후보 1.64(navigator63) ~ 6.29(ms lik), 0.5 아래 0줄.
- 주의(결과에 적음): cl1 `best_ckpt`는 저자가 val fold BA로 6개 중 고른 것(약한 낙관) — 그래도 Cq 위 ≤ 0.

## 2. R1D-01 navigator63 Run6A 540행 — 결과 뒤 참고(R55, 판정 규칙 안 바꿈; `supp_nv_h63.py`)
- H62 nested는 바깥 B0 fold k의 몫을 나머지 네 fold에서 고르는데, 540행이 모두 B0 fold 0이라 나머지 fold에 후보 값이 없어 **몫이 구조상 0**(design이 못 본 꼴, 대리 무효). 그래서 540행(프롬프트 30개) 안에서 GroupKFold(5) 안쪽 nested로 다시 잼. BA는 540행, 2SD = 2√(f/540).

| 꼴 | Δ [95 %] | 고침/망침 | 2SD | 몫 |
|---|---|---|---|---|
| Cq + run6a (540행 전부) | −0.0056 [−0.0204, +0.0111] | 12/15 | 0.0192 | 0.25 0.15 0.1 0.25 0.65 |
| Cq + run6a (low25만) | +0.0019 [−0.0111, +0.0167] | 11/10 | 0.0170 | |
| Cql + run6a | −0.0037 [−0.0204, +0.0130] | 20/22 | 0.0240 | |
| q38r4 대신 run6a(Bn + run6a · low25) | +0.0093 [−0.0093, +0.0278] | 19/14 | 0.0213 | 0.3 0.3 0.3 0.3 0.35 |
| (셀프) Cq + q38r4 한 번 더 | +0.0148 [+0.0037, +0.0278] | 10/2 | 0.0128 | |

- 540행 BA: Bn 0.7074 · Cq 0.7130 · q38r4 단독 0.6519 · **run6a 단독 0.6796** · run6a와 q38r4 argmax 일치 0.743.
- 읽기: run6a는 이 540행에서 q38r4보다 단독 +0.028 높지만, Cq에 더하면 오르지 않음. 바꾸기 꼴 +0.0093은 2SD 0.0213 안(표본 540행). 셀프 점검(q38r4 한 번 더 +0.0148)이 2SD를 넘는 것으로 보아 540행 안쪽 nested는 잡음 · 낙관이 큼. → **FAIL(PASS 근거 없음)**. 다음 수가 있다면 5 fold run6a OOF(`ntl-run6a-final`은 fold 가중치 없음 — 공개 OOF 없음)가 먼저 필요.

## 3. E14v2 재현 카드 (design 4절, `e14repro_h63.py`)
- **출처 추적**: E14v2 메타 `E11 = E10 DeBERTa LR + E02-EXT TFIDF/POS LinearSVC, fixed alpha_E10=0.65`, E14v1 메타 `source_artifacts.E11 = /kaggle/working/e11_results/e13_fingerprint_ablation/e13_oof_probabilities.csv`. petertony25 공개 데이터셋 15개(E05 · E14 · E15 · E16 · E17 · research-cache · ap-v2-mnli) 어디에도 E02 · E10 · E11 · E13 산출물 · 설정이 없고 공개 커널 0개. 'EXT'를 풀어 쓴 공개 문서 없음. 공개 재료는 `ntl-research-cache-v1`의 DeBERTa-v3-base 평균 임베딩 · spaCy POS 열(`pos_train.npz`, en_core_web_sm 3.8.0) · 저자 fold 표뿐.
- **다시 만들기**(공개 재료 + train.csv, B0 바깥 5 fold, 안쪽 GroupKFold(3)로 C · 온도):

| fold | E02r C · 안쪽 BA · T02 | E10r C · T10 | 바깥 BA E02r · E10r · E11r |
|---|---|---|---|
| 0 | 0.3 · 0.2945 · 0.153 | 0.01 · 1.05 | 0.3148 · 0.4333 · 0.4500 |
| 1 | 0.1 · 0.2889 · 0.092 | 0.01 · 1.05 | 0.3298 · 0.4022 · 0.4261 |
| 2 | 1.0 · 0.2977 · 0.187 | 0.01 · 0.95 | 0.3185 · 0.3907 · 0.4241 |
| 3 | 0.3 · 0.3056 · 0.138 | 0.01 · 0.95 | 0.3407 · 0.4148 · 0.4426 |
| 4 | 0.3 · 0.3084 · 0.138 | 0.01 · 1.05 | 0.3204 · 0.4222 · 0.4241 |

- 재현 충실도: 우리 T02(0.09 ~ 0.19)는 공개 메타의 T_E02EXT(0.137 ~ 0.140)와 같은 크기 — SVC 점수 크기는 맞음. 그러나 **E11r 단독 0.4334 vs 공개 E11 0.5157(차 −0.082)**, 공개 E11과 argmax 일치 0.548. E02r 단독 0.3248, E10r 0.4127.
- **Cq 위(H62 규칙)**: E11r **−0.0011 [−0.0037, +0.0018] 8/11 (2SD 0.0032), Cql −0.0015 → FAIL** · E02r −0.0022 · E10r −0.0007. Bn 위도 셋 다 ≤ 0.
- **닫음**: 공개 재료로 E11의 몫(+0.0104)을 다시 만들지 못함. 차이 −0.08은 공개되지 않은 무엇(E02-EXT의 'EXT' 특징 · 학습 자료, 또는 E10 처리)에서 나옴 → **"E14v2 / E11: 몫 출처 불명 → 안 씀"**. A 칸 설계 없음.

## 4. PASS 설계 (R51 · R43) — 해당 없음
- PASS 0. BUNDLE 셋은 R74 합친 판 재료로만(단독 LB 금지). sd_q14_seth는 A 칸으로 옮기려면 GPU 순전파가 필요(14B 36층 세트 판독기, 공개 가중치 `q14_seth__full.pt` 232MB, 25 % 행 2×T4 약 6 ~ 8분(R1 추정)) — 합친 판 재고 때 S1 판단.
- **R76 묶음 출처(R1D-05)**: `q14_seth__args.json`의 `set`(sizes [1, 4], `max_total_infer 1536`, `passes 2`) = 예측 프롬프트 묶음(qwen_groups.py)을 한 입력으로 읽는 세트 판독기. README: "q14_seth ... never see train.csv, so their predictions are out of sample". train OOF가 참 묶음 · 예측 묶음 · k=1 중 무엇으로 읽혔는지는 README · 코드에 적혀 있지 않음(미확인). G3 ρ 1.88(참 묶음 신호 없음). BUNDLE이라 더 파지 않음 — 합친 판에 넣을 때 첫 관문으로 넘김.

## 5. R77 깨끗한 판 후보 (라이선스 깨끗: Apache-2.0 · MIT · CC0 · CC BY · CC BY-SA)
- PASS 0. BUNDLE 둘: **sd_q14_seth**(Apache-2.0, +0.0063 [−0.0004, +0.0133], Cql +0.0070) · **am_d_mt_lgb**(CC-BY-SA-4.0, +0.0019 [−0.0011, +0.0052], Cql −0.0011).
- FAIL(깨끗): navigator63 run6a(Apache) · siddhantrajhans chatc(Apache) · amanatar 22줄(CC-BY-SA) · cl1 MiniCPM5 · Gemma-3-1B(CC0) · andreshzapke 다섯(Apache, Kaggle 태그 기준) · kirito1sasa(CC0).
- 라이선스 정정: R1 보고서는 ifuurh를 Apache-2.0으로 적었으나 Kaggle 태그는 'other'(README는 가중치 Apache-2.0 · 코드 MIT로 적음). msamarth2882 · petertony25 unknown.

## 6. 대리 없음 · 사전 FAIL (받은 메타로 확인)
- **R1D-08 yukailiu**: `metadata.json` total_fit_rows 200,316 = **official_rows 2,699** + matched_clean 24,443 + open_pool_safe 173,174 → 공식 train으로 학습한 판독기라 train 2,699행 점수는 정직 OOF가 아님(G1 사전 FAIL). 받지 않음.
- **R1D-07 ayhampar OLMo-2 style_content · R1D-12 ifuurh warmup 8B**: 행별 OOF 없음(ifuurh README: "No ... OOF identity/label table"), 제로샷 OOF는 가중치 순전파(GPU) 필요 → 이번 승인(GPU 0) 밖.
- **R1D-11 HLDKNotFound ArcFace DeBERTa**: 공개 npz는 자기 val 5,481 · 13,045행(train.csv id 없음), train 점수는 가중치 순전파 필요. 라이선스 표기 없음.
- **R1D-14 rudrabhaskar**: OOF 파일 없음(`experiment.py`가 `screening_oof.npz`를 만들지만 올리지 않음), 머리는 joblib(안 엶), Qwen 특징은 GPU.
- 다음 수(제안): 위 넷은 GPU 순전파 카드라 R1 Wave 3(PC 3060 약 15분)로만 열 수 있음 — 이번 회차 CPU 결과(7B ~ 27B 판독기도 Cq 위 ≤ 0 또는 잡음 안)를 보면 기대값 낮음(추정).

## 7. 다음 수 (S1 판단용)
1. R82 셈: H62(PASS 1, 재현 FAIL) · **H63 PASS 0** → 재현 FAIL을 빼면 두 회차 연속 깨끗한 PASS 0. "두 회차 연속 PASS 0이면 원래대로" 조건에 걸림(판정은 S1).
2. BUNDLE 셋(q14_seth +0.0063 · mt_lgb +0.0019 · lik_qwen3_8b +0.0004)은 H62 BUNDLE 일곱과 함께 R74 합친 판 재고 재료. q14_seth가 가장 큼(Cql +0.0070).
3. 공통 관찰(H62와 같은 꼴): 단독 0.55 ~ 0.68 공개 판독기도 Bn 위로는 +0.003 ~ +0.015지만 Cq(q38r4 칸) 위에서는 거의 다 0 이하. PB-115 이웃 머리(깊이 · 비선형 · chat 템플릿)는 B 안 `mt_lr`과 겹쳐 몫 없음.

## 삭제함
- 체크포인트 · 캐시 · smoke 없음. 받은 파일 `out/v21/H63/dl/`(약 23MB, gitignore)는 OOF · 메타 · 작은 특징이라 남김(1MB 넘는 특징 파일 없음; 1MB 넘는 것은 OOF: depth npz 2.7MB · cl1 ensemble_oof 2.8MB · CSV 0.9 ~ 1.3MB · lora24_oof 6.7MB). 우리 산출 `out/v21/H63/our_heads_h63.npz`(2.6MB, LR 머리 OOF) · `out/v21/H63/e14repro_oof.npz`(1.1MB) 남김. `analysis_v21/H63_honestoof2/__pycache__` 지움.
