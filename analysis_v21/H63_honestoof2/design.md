# v21-H63 design: 공개 정직 OOF · 단계 14장(R1 agy R82 2차) Cq 거르기 + E14v2 재현 카드 — 결과 전 커밋

- T1 v21-H63 (task task_d620a7c7eb0b, dispatch ctx_e239a5cab05d), 12-13 14:xx KST. 상위 S1 13:3x.
- 근거: 웹 조사 agy R1 `out/orchestration/research/R1_kaggle_public_agy_20261213-1336.md` 14장(R1D-01 ~ 14).
- **틀 · 코드 · 문턱은 v21-H62 그대로**(`analysis_v21/H62_honestoof/design.md` 2a94703 + 덧붙임 87c2b86): `measure_h62.py`의 nested(B0 바깥 5 fold, 몫 격자 0 ~ 3 / 0.05, 같으면 작은 몫) · 관문 G0 ~ G3 · `judge_h20.paired`(RandomState(62)) · 판정 규칙을 import해서 씀(코드 복사 안 함, 후보 로더만 새로 씀).
- 비교 기준(R18): **v21 = Av734p20**(LB 0.734). 대리 바탕 **Cq = Bn + 1.2 · q38r4 · [낮은 확신 25 %] (0.7302 assert)**, A 겹침 가드 **Cql**(Cq + lora24 nested, 0.7283). Bn 위 Δ는 참고.
- 바꾸는 요소 하나: 후보 공개 OOF(또는 공개 특징 위 우리 B0 OOF 머리) 하나를 Cq에 nested 한 몫으로 더함.
- 승인: 서버 CPU ≤ 1.5h(`nice -n 10`, 2스레드), 받기 ≤ 300MB(OOF · 메타 · 특징 · 작은 파일만, **가중치 0**), GPU 0, 제출 0. 받은 코드 실행 0, npz `allow_pickle=False`(문자열 객체는 H62 제한 unpickler), joblib · pt · pickle · cbm 안 엶.
- 받는 곳: `out/v21/H63/dl/kg/<slug>/`(gitignore). 출처 · 올린 이 · 라이선스 · 판은 `sources_h63.json`.

## 0. 이미 잰 것 — 다시 안 재고 인용
| 카드 | 인용 값 | 출처 |
|---|---|---|
| R1D-05 q14_seth | B 위 +0.0167 [+0.0059, +0.0270](2SD 0.0110) 이나 Gemini 3.7+3.8 재현율 −0.0133 → FAIL(H34 조건) | v21-H34 `measure_h34.json` |
| (참고) R3D-01 ATLAS 4B | B + q38r4 위 +0.0011 [−0.0011, +0.0037] 묶음 | v21-H31 592bee9 |
| (참고) cl5 · cl6 무리(aikhmelnytskyy) | 1단 블렌드 B 위 +0.007 ~ +0.014, 둘은 구간 0에 걸림 · M2 형제 동률 깨기 FAIL | v21-H5 |
| (참고) cl6 stage2 = H5 은행 m_cl6 같은 판, cl7 · cl8 · cl 셋 평균 Cq 위 FAIL | v21-H62 `measure_h62.json` |
| (참고) WeMM · halley · lightningv08 캐시 | Bq 위 전부 FAIL | v21-H44 |
| (참고) E14v2 PASS +0.0115 · E11 +0.0104 · 우리 E10 −0.0007(재현 FAIL) | v21-H62 result 2장 |

- **R1D-05 q14_seth는 H34가 Cq가 아니라 B 위 + Gemini 조건으로 닫았으므로**, 카드 요청대로 **Cq 위 전역 Δ 한 줄만 새로 잼**(H34 값은 위처럼 인용). R76 묶음 출처 감사는 `q14_seth__args.json` · `infer_lora.py` · `qwen_groups.py` 읽기(실행 안 함) + G3 ρ로.

## 1. 후보 줄 (14장 → 줄; 주 줄만 판정. 받아 보고 파일 · 열이 없으면 "파일 없음"으로 적고 뺌)

| 카드 | 줄(주) | 파일 · 꼴 | 라이선스(R1 기준, 받을 때 다시 확인) |
|---|---|---|---|
| R1D-01 | `nv_run6a_f0`: navigator63 Run6A 27B NF4 fold0 540행 로짓(꼴 G, rows = 540행) | 커널 출력 `qwen38_fold0_logits.parquet` · `qwen38_fold0_result.json` | Apache-2.0(가중치 tarunnn123) · 커널 출력 |
| R1D-02 | `sd_chatc_lr`: siddhantrajhans `pb_train_chatc.parquet`(2699 × 115 수치 열) → 우리 B0 OOF 머리(StandardScaler + LR, C는 안쪽 GroupKFold(3)로 {0.03, 0.1, 0.3, 1}) | 로컬 | Apache-2.0 |
| R1D-03 | `am_d_<k>` 8줄: `pb115_L160_max_diverse_oofs.npz`의 `mt_lgb · eng_lr · eng_lgb1 · eng_lgb2 · eng_et · eng_mlp · eng_xgb · eng_cat` + `am_d_nlmean6`(eng_lgb1 · lgb2 · et · mlp · xgb · cat log 확률 평균). `mt_lr`은 이미 B 안 → 참고 줄 | 로컬 | CC-BY-SA-4.0 |
| R1D-04 | `am_depth_<key>`: `pb115_depth_and_ensemble_oofs.npz`의 2699 × 18 배열 중 L160 ~ L512 low 깊이별 OOF와 앙상블 배열(키 이름은 fmt 단계에서 적고 덧붙임 커밋 뒤 잼; centered · oracle · relative 이름은 뺌) | 받기 2.7MB | CC-BY-SA-4.0 |
| R1D-05 | `sd_q14_seth`: `oof__q14_seth__stage1_on_train.npz`(Cq 위만 새로) | 로컬 | Apache-2.0 |
| R1D-06 | `ak_minicpm5_2b` · `ak_gemma3_1b` · `ak_cl1_mean2`: merged-part-01 `ntl_cl1_tpu/<m>/job_f0..4.npz` 조립(꼴 · 키는 fmt에서 적음; best_ckpt 예측만) | 받기 약 2.5MB(+ ensemble_oof 2.8MB 참고) | CC0-1.0 |
| R1D-09 | `az_qwen4b` · `az_stylo_cbm` · `az_tfidf_word` · `az_tfidf_char` · `az_tfidf_comb` · `az_mean3`(qwen4b + stylo + tfidf_comb) | `*validation_probabilities.csv` 받기 약 6MB | Apache-2.0(qwen) · 나머지 받을 때 확인 |
| R1D-10 | `kr_exp005_q8`: kirito1sasa `oof_preds.parquet` prob_* | 받기 0.3MB | CC0-1.0 |
| R1D-13 | `ms_lik_<lm>` 4줄(glm4_9b · gemma3_1b · smollm2_360m · qwen3_8b) + `ms_lik_all4` + `ms_fp`(fingerprints): 공개 특징 → 우리 B0 OOF 머리(R1D-02와 같은 LR, **참 묶음 중심화 안 함**) | 받기 약 1.3MB | unknown → **진단 줄**(PASS여도 "진단 PASS · 클린 재구현 필요") |
| R1D-08 | `yl_*`: yukailiu 200k SVC — **조건부**: `metadata.json` 기준 `official_rows 2699` · `matched_clean_rows 24443`이 학습 행에 들어 있음(total_fit_rows 200,316 = 공식 2699 포함) → **G1 사전 FAIL(공식 train으로 학습한 판독기, 정직 OOF 아님)**. 받지 않음 | — | CC-BY-SA-4.0 |
| R1D-07 · 11 · 12 · 14 | 대리 없음: 행별 OOF 공개 없음, 가중치 순전파(GPU) 또는 joblib/pickle 열기 필요 → 이번 승인(GPU 0, 가중치 0) 밖. 메타 · README만 받아 적음 | — | |

- 평균 줄은 카드 안 구성품 log 확률 평균(결과 전 정한 묶음, 몫 하나).
- R1D-01 참고 줄(판정 안 함): `nv_run6a_replace`(Bn + w · run6a · low25 vs Cq, 540행 위) · 540행만의 BA Δ.
- R1D-03 참고: `am_d_mt_lr`(B 안 성분과 같은지 argmax 일치로 확인).

## 2. 관문 (H62 그대로, 결과 전 고정)
- G0 정렬 · G1 누수 경보(단독 18-way BA > 0.76 → 제외) · G2 분할(프롬프트 가로지름 = 0, B0 교차표; fold 정보 없으면 "PASS(분할 미확인)") · G3 참 묶음 신호(라벨 층화 가짜 묶음 ρ < 0.5 → 제외). 무리 판독기는 없음(이번 14장은 전부 18-way).
- 우리가 머리를 맞추는 줄(R1D-02 · 13)은 B0 fold로 맞추므로 G2 = B0와 같음, 특징 자체는 라벨 없이 만든 값이어야 함(파일 메타로 확인; 라벨 쓴 특징이면 제외).
- R1D-01: 540행 = 저자의 fold0. G2는 540행 프롬프트가 B0 fold 몇 개에 걸치는지 적음(저자 학습 fold와 B0가 다르면 nested 몫 고를 때 약한 섞임 — H62와 같은 조건, 판정 안 바꿈).

## 3. 판정 (H62 그대로, 결과 전 고정)
- **PASS** = Cq 위 nested Δ ≥ 2SD ∧ 95 % 구간 아래 > 0 ∧ Cql 위 Δ > 0 ∧ G0 ~ G3 통과. Δ ≥ 3SD(코드 1.5 × two_sd) = 강한 PASS.
- **BUNDLE** = 0 < Δ < 2SD ∧ 구간 아래 > −0.002(R74 합친 판 재료). **FAIL** = 그 밖.
- 행 일부만 있는 줄(R1D-01 540행)은 그 행에만 더하고 BA는 2,699행 전체로 잼(H62 as_q8pool과 같음).
- 다중 비교: 주 줄 약 30 → 우연 PASS 기대 약 0.7개(한쪽 2.3 %). PASS는 Δ/SD 순으로 적음.
- R1D-13 · unknown 라이선스 줄은 PASS여도 A 칸 후보가 아니라 "클린 재구현 진단"으로만 넘김.

## 4. E14v2 재현 카드 (H62 유일 PASS, 결과 뒤 R76 재현 FAIL)
- 추적(받은 메타 읽기, 결과 전 적음): E14v2 메타 `base_model.E11 = "E10 DeBERTa LR + E02-EXT TFIDF/POS LinearSVC, fixed alpha_E10=0.65"`, E14v1 메타 `source_artifacts.E11 = /kaggle/working/e11_results/e13_fingerprint_ablation/e13_oof_probabilities.csv`. 'EXT'를 설명하는 공개 파일 없음. petertony25 공개 데이터셋 15개 중 E02 · E10 · E11 · E13 산출물 · 노트북 없음(공개 커널 0). 공개된 재료: `ntl-research-cache-v1`의 DeBERTa 임베딩(H62에서 씀) · **`pos_train.npz`(en_core_web_sm 3.8.0 POS 열 2699행)** · `fold_manifest.json`(저자 5 fold).
- **다시 만들기(공개 파일 + train.csv만)**: E02r = [word TF-IDF (1, 2)gram sublinear min_df 2 · char_wb TF-IDF (2, 5) sublinear min_df 3 · POS TF-IDF (1, 4)gram on `pos_sequences`] hstack → LinearSVC(C는 안쪽 GroupKFold(3) BA로 {0.03, 0.1, 0.3, 1}). E10r = H62 `our_e10_oof.npz`(그대로). 온도 T는 바깥 학습 쪽 안쪽 OOF log loss 최소(격자 0.05 ~ 20 log 간격). **E11r = log(0.65 · softmax(E10r / T10) + 0.35 · softmax(E02r / T02))**. 바깥 = B0 5 fold.
- 재현 충실도(참고): E11r 단독 BA vs 공개 E11 0.5157 · argmax 일치.
- **재현 PASS** = E11r이 Cq 위에서 H62 PASS 규칙(Δ ≥ 2SD ∧ 아래 > 0 ∧ Cql > 0) 통과 → A 칸 설계(R51 · R43). **재현 FAIL**이면 **"E14v2 / E11: 몫 출처 불명(공개 재료로 재현 안 됨) → 안 씀"으로 닫음.** E02r 단독 줄도 참고로 적음.

## 5. PASS 뒤 A 칸 설계 틀 (H62 4장 그대로)
- R51 새 칸 하나(셀 33 `P_final` 뒤, CLM 전, 고정 몫 = nested 몫 중앙값, R54 바뀐 행 > 8 %면 몫 반) · R43 시간 장부(T4 시험 약 4,000행, A 여유 0.275h · V1 덮개 ≥ 20 %) · Kaggle 커널 가능성 표 · R50 B안 · R77 라이선스 깨끗한 PASS는 따로 줄.

## 6. 시간 · 삭제
- CPU: 받기 수 분 + 측정(줄 약 30 × 3 바탕 + bootstrap) 약 10분 + LR 머리 · E02r(TF-IDF SVC 5 × 4 C × 3 안쪽) 약 10 ~ 20분(추정). 1.5h 안.
- 삭제: 체크포인트 · 캐시 없음. 받은 OOF는 남김; PASS 없으면 1MB 넘는 특징 파일은 지우고 result "삭제함"에 적음.

## 덧붙임 1 (결과 전, 받은 파일 꼴만 보고 — Δ · 몫은 아직 안 잼)
- 받기 16MB(40파일 + navigator63 커널 출력 4파일, 가중치 0). `logs/dl_kaggle.log`.
- **R1D-04 줄 확정(15줄)**: `pb115_depth_and_ensemble_oofs.npz` 키 = L160 · L224 · L256 · L320 · L512 × {`pb115_lr`, `pb115_lgb5`, `ll54_lr`}(ids · labels · groups 있음, centered 이름 없음). 15줄 모두 주 줄 → 주 줄 합 약 44, 우연 PASS 기대 약 1.0개.
- **R1D-06**: `ensemble_oof.npz`에 `minicpm5_2b_base` · `gemma3_1b` 2699 × 18 배열이 있음 → 이것을 줄로 쓰고, `job_f0..4.npz`(`G[best_ckpt]`, `ev` 행 번호) 조립과 argmax 일치를 lab_src에 적음. 주의: `best_ckpt`는 저자가 **그 val fold BA로 6개 중 고른 것**(약한 낙관, 결과에 적음).
- **R1D-01**: 커널 출력 `qwen38_fold0_logits.parquet`(540 × 18 로짓, `truth`) — `truth`가 train 라벨과 같은지 assert. 저자 fold0 = 우리 B0의 어느 fold들인지 G2에 적음.
- **R1D-09**: CSV에 `text_sha256` · `true_model` 있음 → G0에 sha256 일치율 덧붙임. tfidf `metadata.json` `training_rows 89817`(공식 train 밖에서 학습, 2699행은 'validation'). qwen4b · stylometry 학습 행은 공개 메타로 확인 못 함 → G1(단독 ≤ 0.76)과 G3로만.
- **R1D-13**: 4 lik 블록(각 14열) · fingerprints(132열), index = id. 저자 manifest는 `relative: true`(묶음 중심화) 방법을 쓰지만 **우리 머리는 중심화 없이 원 특징만** 씀.
- G0 약한 판독기 문턱 0.14(H62 WEAK와 같은 뜻): 특징 위 우리 머리 · 문체 · TF-IDF · PB-115 머리 줄(`sd_chatc`, `ms_*`, `am_d_*`, `am_depth_*`, `az_stylo`, `az_tfidf_*`).
- 코드: `measure_h62.py`는 import 때 실행되므로 `nested` · `g3_rho` · `split_gate` · 판정 줄을 **글자 그대로 복사**(g3_rho에 rows 제한 인자만 더함 — 540행 줄용). 후보 로더는 `cands_h63.py`.
