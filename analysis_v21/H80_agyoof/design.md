# v21-H80 design: agy R2 14장 + agy R1 16장 공개 정직 OOF 한 번에 거르기(Bn 바탕, H62 · H63 틀) — 결과 전 커밋

- T1 v21-H80 (task task_edfdaa2f483f, dispatch ctx_8c1877eac6e2), 12-13 19:0x KST. 상위 S1 19:0x, S1 고침 두 번(근거 파일 = `R2_papers_agy_20261213-1858.md` R2E-01 ~ 14; agy R1 `R1_kaggle_public_agy_20261213-1901.md` R1E-01 ~ 16 더함, 겹치는 것은 한 번만).
- **R82 마지막 회차**: H62 · H63에서 공개 정직 OOF 깨끗한 PASS 0 / 약 60줄. **이번 PASS 0이면 공개 OOF 거르기 줄을 닫는다**(판정은 S1).
- 비교 기준(R18): **v21 = Av734p20**(LB 0.734). 대리 바탕 **Bn = log_softmax(B/3)**(`analysis_v21/H54_cqerr/cq_base.load()['Bn']`, BA 0.7109; q38r LB 덮개 0이라 Bn, v21-H75). A 겹침 가드 **Bnl** = Bn + nested 몫 × A `lora24_public` OOF(H63과 같은 `lora24_oof.npz` plain[0]). 참고(판정 안 씀): Cq(= Bn + 1.2 · q38r4 · low25, 0.7302) 위 Δ · Bn low25 행에만 더한 Δ.
- 바꾸는 요소 하나: 후보 공개 OOF(또는 공개 라벨 없는 특징 위 우리 B0 OOF 머리) 하나를 Bn에 nested 한 몫으로 더함.
- 외부 가중치: **없음**(받은 것은 OOF · 특징 · 메타만, 가중치 · 어댑터 0). 출처 · 올린 이 · 라이선스 · 판은 `sources_h80.json`.
- 승인: 서버 CPU ≤ 1.5h(`nice -n 10`, 2스레드), 받기 ≤ 3GB(**실제 약 1.43GB**: OOF · 특징 약 105MB + abh001 Qwen3-4B/8B 층 특징 1.33GB), GPU 0, 제출 0. 받은 코드 실행 0(읽기만: richardyliu `train_meta_stacker.py` 교차가족 차 식은 우리 코드로 다시 씀), npz는 H62 `safe_npz`(제한 unpickler), safetensors · joblib · pt · pickle 안 엶.
- 받는 곳: `out/v21/H80/dl/`(gitignore).

## 1. 카드 → 줄 (겹침은 한 번만; 받은 파일 꼴은 결과 전에 확인함 — Δ는 아직 안 잼)

| 카드(겹침) | 줄(주) | 파일 · 꼴 | 라이선스 |
|---|---|---|---|
| R2E-01 = R1E-06 | `rl_ref_{gemma2,glm4,llama31,qwen14b}`(각 24열) · `rl_ref_all4`(96열) · `rl_ref_all4x`(96 + 교차가족 차 36열 = 132열) → 우리 B0 LR 머리 | GitHub richardyliu/Name-That-LLM `outputs/features/ref_*_train.parquet`(2699 × 25, id) | LICENSE 없음 → **진단** |
| R2E-02 = R1E-01 | `ay_g4deep`(oof_best.npy 2699 × 18 fp16, 알파벳 순) · 참고 `ay_g4deep_ref`(저자 bf16 재순전파 — R76 대조용, 판정 안 함) | Kaggle ayhampar/ntl-frozen-gemma4-12b-deep | CC-BY-SA-4.0 |
| R2E-03 ⊂ R1E-10 | `rl_gemma2_9b_v5` · `rl_glm4_9b_v5` · `rl_v5_mean2` | richardyliu `outputs/oof/*_v5_s2_logits.npy`(folds.parquet 행 순서 = train id, label_map.csv) | 진단 |
| R2E-04 | **대리 없음**(dddmdd: 가중치만, 행별 OOF 없음 → GPU 순전파 필요, 승인 밖) | — | CC-BY-SA-4.0 |
| R2E-05 | **대리 없음**: anilmittal benchmark 1,800행은 train 행이 아님(id 0 ~ 1799, text_hash sha1/md5/sha256 모두 train 0 % 일치) — train 점수는 DeBERTa 순전파 필요 | — | CC0-1.0 |
| R2E-06 = R1E-05 | `pv_q8l24_seedavg`(2,429 비봉인 행에만; 봉인 270행 NaN은 더하지 않음) | Kaggle prvsiyan/... `oof/oof_probs__seedavg.npy` + `oof_predictions.csv`(id · fold · p_*) | CC-BY-SA-4.0 |
| R2E-07 ⊃ R1E-10 | `rl_qemb8b_v5` · `rl_q14b_v5` · `rl_mf_crel_lgb` · `rl_mf_joint_probe` · `rl_q4b_lp_lgb` · `rl_q4b_ml_raw` · `rl_deberta_l` · `rl_v5_mean4`(gemma2 · glm4 · qemb8b · q14b) · 참고 `rl_qemb8b_v4` | richardyliu `outputs/oof/` | 진단 |
| R2E-08 ⊂ R1E-13 | `abh_eg2`(768) · `abh_loglik`(1.7B + 4B 6열씩) · `abh_q4b_L24` · `abh_q8b_L24`(층 특징 37칸 중 **24번 칸 하나**, 결과 전 고정; 0번 = 토큰 임베딩) → 우리 LR 머리 | Kaggle abh001/ntl-frozen-lm-features-train(index.csv = train id) | CC-BY-SA-4.0 |
| R1E-13(더) | `mc_styledistance` · `mc_mpnet`(2699 × 768, train.csv 순서 — 저장소 train.csv id가 우리와 같음 확인) → 우리 LR 머리 | GitHub maeli-c/name-that-llm `embedded_train_dataset/` | MIT |
| R2E-09 | `rl_track1` · `rl_stylo_lgb` · `rl_stylo_lr` · `rl_stylo_svc` · `rl_stylo323`(323열 특징 → 우리 LR 머리). 질량보존 형제 잔차(`mass_preserving_sibling_residual_cv`)는 받은 코드 실행 0이라 이번에 안 잼(재구현은 PASS 줄 뒤) | richardyliu | 진단 |
| R2E-10 = R1E-15 | `su_encoder` · `su_sparse` · `su_mean2`(3 fold, oof_predictions.parquet id = train) | Kaggle 커널 suyuchuan/name-that-llm-cpu-baseline-fold-honest-encoder 출력 | Apache-2.0 |
| R2E-11 | `zk_instyle_plain`(fold0 539행 특징 32,768차 @ `plain_coef`ᵀ + b; `center_*` 안 씀) · `zk_claude5`(5-way Claude 무리 판독기, 대상 열만) | Kaggle zbigniewkirchner/ntl-qwen3-8b-lora-instyle fold0 | Apache-2.0 |
| R2E-12 · R2E-13 | **대리 없음**(가중치 · 어댑터만; R2E-13 동봉 npz는 train 전행 적합본 = G1 위반) | — | CC0 · CC-BY-SA |
| R2E-14 | `dh_style`(25열) · `wm_stylo`(64) · `ra_stylo`(64) · `pd_stylo`(21) → 우리 LR 머리(라벨 열 id · prompt_id · model · family 뺌) · `dh_oofpred`(hard 예측 → 0.9 one-hot). coltondowning은 행별 특징 없음(코드 · 요약만) → 대리 없음 | Kaggle 넷 | CC0 · CC-BY-SA |
| R1E-02 | `ab_q14v2`(`lp_q14_plain`; cent · gauss 뺌) + **바꿔 끼우기 줄 `ab_q14v2_swap`**(아래 3장) | Kaggle 커널 arbaazk/name-that-llm-q14-two-stage-qlora-v2 `out_q14/oof_q14_v2_bundle.npz` | Apache-2.0 |
| R1E-03 | `ab_q8emb`(`lp_q8emb_plain`) | arbaazk/name-that-llm-qwen3-embed-8b-trainer | Apache-2.0 |
| R1E-04 | `ab_mbert` · `ab_qwen8`(`lp_qwen_plain`; `lp_qwen_cent` 뺌) | arbaazk/name-that-llm-apex-champion-trainer `out/oof_bundle.npz`(folds 있음) | Apache-2.0 |
| R1E-07 | `az_e6_warm` · `az_e6_resid`(train 0행 학습; 행 = text sha256로 맞춤, 1.000 일치) | 커널 andreshzapke/classify-train-on-extended-features | Apache-2.0 |
| R1E-08 | `ab_ll8`(`ll8_2s_f0..4/valid_oof.npz` `logits_plain`, idx = train 행 → 2,699행 조립; 알파벳 순 — G0로 확인) | arbaazk/name-that-llm-apex-v4-mb-llama-trainer | Apache-2.0 |
| R1E-09 | `nk_lgbm_r005`(이름 있는 열) | Kaggle nakagawaren0805/nllm-lgbm-r005-oof | CC0-1.0 |
| R1E-11 | `er_deb_gauss` · `er_deb_logits`(label_mapping.json) | Kaggle ernestorafaelperez/ntl-deberta-v3-large-5fold-apex | CC0-1.0 |
| R1E-12 | `gg_q4b`(2,699) · `gg_q9b`(1,619행에만) | Kaggle gougou1/ntllm-4b-soft · ntllm-9b-softv2 | CC0-1.0 |
| R1E-14 | `nk_glm53`(GLM-5.3 흔적 요약 24열 → 우리 LR 머리) | Kaggle nakagawaren0805/nllm-glm-logits-train | CC0-1.0 |
| R1E-16 | `mm_affix_svc` · `mm_skeleton_svc` · `mm_style_lgbm` · `mm_tfidf_logreg`(lora_q14v5 · q8v5는 A 구성품이라 뺌) · `ds_lora` · `ds_tfidf`(파일에 라벨 이름 없음 — mahmudulmadu 순서로 y == train 1.000) · `lz_rob_s43` · `lz_rob_s44` · `lz_rob_mean2`(3 fold, 라벨 순서 = y_pred를 재현하는 순서) | 커널 mahmudulmadu · dedisandoro, Kaggle liuzt123 | Apache-2.0 · Apache-2.0 · other |

- 주 줄 약 62. 한쪽 2.3 % 기준 우연 PASS 기대 약 1.4개. PASS는 Δ/SD 순으로 적음.
- 평균 줄은 카드 안 구성품 log 확률 평균(결과 전 정한 묶음, 몫 하나).
- 우리 LR 머리 = H63 `lr_oof`(StandardScaler + LR, C는 바깥 학습 쪽 안쪽 GroupKFold(3) BA로 {0.03, 0.1, 0.3, 1}, NaN → 학습 쪽 중앙값). 특징은 라벨 없이 만든 값(파일 메타 · 열 이름으로 확인).

## 2. 관문 (H62 · H63 그대로, 결과 전 고정)
- G0 정렬(단독 acc ≥ 0.35, 문체 · 우도 · 특징 머리 줄은 ≥ 0.14; 무리 판독기는 무리 안 행) · G1 누수 경보(18-way 단독 BA > 0.76 → 제외) · G2 분할(프롬프트 가로지름 = 0; fold 정보 없으면 "PASS(분할 미확인)") · G3 참 묶음 신호(ρ < 0.5 → 제외).
- 행 일부만 있는 줄(pv 2,429 · gg_q9b 1,619 · zk 539)은 그 행에만 더하고 BA는 2,699행 전체로 잼. **그 행이 B0 fold 하나 안에만 있으면**(H63 navigator63 꼴: 몫이 구조상 0) 주 대리 대신 그 행 안 GroupKFold(5) 안쪽 nested로 재고, 같은 판정 규칙을 그 행에 적용(2SD = 2√(f/행 수)); 셀프 점검(q38r4를 같은 꼴로) 함께 적음.

## 3. 판정 (H62 · H63 규칙, 바탕만 Cq → Bn)
- **PASS** = Bn 위 nested Δ ≥ 2SD ∧ 95 % 구간 아래 > 0 ∧ **Bnl 위 Δ > 0** ∧ G0 ~ G3 통과. Δ ≥ 1.5 × 2SD = 강한 PASS.
- **BUNDLE** = 0 < Δ < 2SD ∧ 구간 아래 > −0.002(R74 합친 판 재료). **FAIL** = 그 밖.
- 라이선스 unknown · 표기 없음(richardyliu 줄)은 PASS여도 A 칸 후보가 아니라 "클린 재구현 진단 PASS"로만 넘김.
- **R1E-02 바꿔 끼우기 줄**(판정과 별도, 깨끗한 판 대체 후보 표): B를 만드는 atlas_base 줄 그대로에서 spine `(3 · q14v5 + 2 · q8v5 + ll8v5)/6`의 **q14v5(A `ntl-q14-lora-v4` 자리의 우리 대리)를 ab_q14v2로 바꾸고** nq8 · PBmt nested를 다시 해 Bn′ = lsm(B′/3). 셀프 점검: 바꾸지 않은 재구성 == Bn(assert). 적는 값: 단독(q14v5 vs ab_q14v2) · Bn 위 더하기(주 줄 `ab_q14v2`) · 바꿔 끼울 때 Δ(Bn′ vs Bn, Bnl 꼴도). 판정: **SWAP-GAIN** = Δ ≥ 2SD ∧ 아래 > 0 · **SWAP-OK(손실 없음)** = Δ > −2SD · **SWAP-LOSS** = Δ ≤ −2SD.

## 4. PASS 뒤 (R84 (a) · (b) 한 줄)
- PASS 줄마다: Kaggle 판으로 넣을 수 있는지(공개 가중치 있음? · T4 시간(시험 약 4,000행) · 라이선스) + (a) E × p(LB), (b) 검정력(기대 대리 Δ / 2SD). A 칸 설계(R51 · R43)는 S1이 고름.

## 5. 시간 · 삭제
- CPU: LR 머리 약 20개(4096차 층 특징 포함) 약 15 ~ 40분(추정) + 측정(줄 약 66 × 4 바탕 + bootstrap) 약 15분. 1.5h 안.
- 삭제: abh001 층 특징 1.33GB · zk validation_features 66MB는 결과 뒤 지움(PASS여도 다시 받을 수 있음; result "삭제함"에 적음). OOF · 작은 특징 · 우리 머리 OOF는 남김. 후보 캐시 pkl은 지움.

## 덧붙임 1 (결과 전 — 관문만 돌림, Δ는 아직 안 잼; `logs/gates_h80.log` · `fmt_h80.json`)
- 받기: OOF · 특징 약 105MB + abh001 층 특징 1.33GB = **약 1.43GB**(가중치 0). 우리 LR 머리 21개 약 12분(2스레드).
- **G0 고침**: 0.35 문턱은 라벨 순서 정렬 점검인데, 실제로 약한 판독기 몇 줄이 0.35 아래로 떨어짐 — 저자 보고 값과 같음(er_deb_logits 0.269 = 카드 'raw logits 0.2694', rl_q4b_ml_raw 0.333, mm_tfidf_logreg 0.340, ds_lora 0.338 · ds_tfidf 0.323, lz_rob 0.344 · 0.345; 라벨 순서는 파일 labels · y · y_pred로 이미 assert). 그래서 **G0 = 단독 acc ≥ 0.14를 모든 줄에**(H62 WEAK 뜻), **우리 B0 LR 머리 줄은 정렬이 구성상 맞으므로 G0 통과**(abh_loglik 0.122 · mc_mpnet 0.141 등 약한 머리도 판정 받음). 성능 문턱은 안 바꿈(R55).
- 관문 결과: G1(단독 > 0.76) 0줄(최고 rl_v5_mean4 0.669 · rl_qemb8b_v5 0.649). G2 프롬프트 가로지름 0(fold 있는 줄 모두). **arbaazk apex(ab_mbert · ab_qwen8) · ll8의 fold = B0와 같은 분할**(same_as_B0). ab_q14v2 · ab_q8emb는 fold 없음(prompts == train) → 분할 미확인. G3 ρ 1.69 ~ 6.52(0.5 아래 0줄; 셀프 Bn 2.10 · q38r4 2.29 · lora24 4.80). 한 B0 fold 안에만 있는 부분 행 줄 0(zk 539행은 B0 다섯 fold에 걸침 → 주 대리 그대로).
- **ay_g4deep_ref(저자 bf16 재순전파)는 단독 acc 1.000** — 전행 학습 머리로 다시 순전파한 값(정직 OOF 아님) → 참고에서도 뺌(판정 안 함; R76 대조 기준이 못 됨). oof_best와 argmax 일치 0.588.
