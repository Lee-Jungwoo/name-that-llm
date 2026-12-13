# v21-H80 결과: agy R2 14장 + agy R1 16장 공개 정직 OOF Bn 바탕 거르기 — 주 줄 62 중 깨끗한 판 PASS 1(er_deb_gauss, 2.3 SD · 분할 미확인) · 진단 PASS 1(rl_v5_mean4, 라이선스 없음) · 겉보기 PASS 2는 군집 중심화(k>1)라 GATE-FAIL · R1E-02 바꿔 끼우기 SWAP-LOSS

- T1 v21-H80 (task task_edfdaa2f483f, dispatch ctx_8c1877eac6e2), 12-13 19:0x ~ 19:5x KST. design **c5f0fe1**(결과 전) · 덧붙임 1 **14667b8**(결과 전: 관문 결과 · G0 0.14 통일 · ay ref 제외).
- 비교 기준: v21 = Av734p20(LB 0.734). 대리 바탕 **Bn 0.7109**. 가드 **Bnl 0.7109**: lora24 nested 몫이 다섯 fold 모두 0이라 **Bnl = Bn**(가드가 아무것도 거르지 않음 — 적어 둠). 참고 Cq 0.7302.
- 자원: 서버 CPU 약 17분(`nice -n 10`, 2스레드: 우리 LR 머리 21개 약 12분 · 측정 3분 · 감사 1분), 받기 약 1.45GB(가중치 0; 층 특징 1.33GB는 지움), GPU 0, 제출 0. 받은 코드 실행 0(richardyliu `ensemble.py` · `train_single_v4.py`는 읽기만).
- 출처 · 라이선스 · 판: `sources_h80.json`. 로그: `logs/gates_h80.log`(관문) · `logs/measure_h80.log`(판정) · `logs/audit_h80.log`(결과 뒤 정직성 감사). 수치: `measure_h80.json` · `fmt_h80.json` · `audit_h80.json`.

판정 입력: 주 줄 62(+ 참고 3) 중 **깨끗한 판 PASS 1: er_deb_gauss**(R1E-11 ernestorafaelperez DeBERTa-v3-large + WPCA 가우스 머리, CC0 · MIT) Bn 위 **+0.0119 [+0.0019, +0.0216] 110/78 (2SD 0.0102, 2.33 SD)**, Bnl +0.0119, Cq 위(참고) +0.0063, 분할 미확인 | **진단 PASS 1: rl_v5_mean4**(richardyliu v5 4판 평균, LICENSE 없음 · 가중치 비공개) +0.0115 [+0.0019, +0.0204] 118/87 (2SD 0.0106), Cq 위 −0.0015 | **겉보기 PASS 2 → GATE-FAIL(결과 뒤 코드 감사, H62 1.1 'centered · k>1' 규칙)**: rl_mf_joint_probe +0.0245 · rl_mf_crel_lgb +0.0148 — val fold 안 형제 군집(≤ 18) 평균으로 중심화한 특징(crel은 val fold early stop까지) | BUNDLE 9(최대 rl_q14b_v5 +0.0093 [0.0000, +0.0185] 진단 · 깨끗한 것 su_sparse +0.0018 · mm_tfidf_logreg +0.0015 · ds_tfidf +0.0015) | 나머지 FAIL, G1 누수 0 | **R1E-02 arbaazk q14v2 바꿔 끼우기: SWAP-LOSS −0.0111 [−0.0189, −0.0033]**(단독 0.5601 vs 우리 q14v5 0.6346) | 우연 PASS 기대 약 1.4개 — er_deb_gauss 2.33 SD는 우연과 구별 안 됨

## 1. 판정 표 (주 줄, `measure_h80.json` + `audit_h80.json`, Δ/SD 순)

Δ = 18-way 가중 BA 차, 구간 = 프롬프트 묶음 paired bootstrap 95 %, 고침/망침, 2SD = 2√(f/2699). 열: 단독 | Bn 위 Δ [95 %] 고침/망침 (2SD) | Bnl | Cq(참고) | low25(참고) | 판정.

| 줄 | 카드 · 라이선스 | 단독 | Bn 위 | Bnl | Cq | low25 | 판정(최종) |
|---|---|---|---|---|---|---|---|
| rl_mf_joint_probe | R2E-07 · 없음 | 0.5556 | +0.0245 [+0.0111, +0.0374] 193/127 (0.0133) | +0.0245 | +0.0044 | +0.0226 | ~~PASS(strong)~~ → **GATE-FAIL(centered k>1)** |
| rl_mf_crel_lgb | R2E-07/R1E-06 · 없음 | 0.4086 | +0.0148 [+0.0056, +0.0245] 105/65 (0.0097) | +0.0148 | +0.0052 | +0.0111 | ~~PASS(strong)~~ → **GATE-FAIL(centered k>1 + val early stop)** |
| **er_deb_gauss** | R1E-11 · **CC0 + MIT** | 0.4597 | **+0.0119 [+0.0019, +0.0216] 110/78 (0.0102)** | +0.0119 | +0.0063 | +0.0115 | **PASS(분할 미확인)** |
| rl_v5_mean4 | R2E-03/07 · 없음 | 0.6691 | +0.0115 [+0.0019, +0.0204] 118/87 (0.0106) | +0.0115 | −0.0015 | +0.0141 | **PASS → 진단만** |
| rl_q14b_v5 | R2E-07 · 없음 | 0.6409 | +0.0093 [0.0000, +0.0185] 112/87 (0.0105) | +0.0093 | +0.0011 | +0.0111 | BUNDLE(진단) |
| rl_track1 | R2E-09 · 없음 | 0.4008 | +0.0026 [−0.0007, +0.0059] 13/6 | | −0.0004 | | BUNDLE(진단) |
| rl_ref_all4x | R2E-01/R1E-06 · 없음 | 0.2074 | +0.0022 [−0.0000, +0.0048] 10/4 | | +0.0011 | | BUNDLE(진단) |
| rl_gemma2_9b_v5 | R2E-03 · 없음 | 0.6457 | +0.0067 [−0.0019, +0.0145] 76/58 | | +0.0019 | | BUNDLE(진단) |
| rl_ref_all4 · rl_ref_gemma2 | R2E-01 · 없음 | 0.21 · 0.17 | +0.0019 · +0.0011 | | | | BUNDLE(진단) |
| su_sparse | R2E-10/R1E-15 · Apache | 0.4326 | +0.0018 [−0.0011, +0.0048] 10/5 | | −0.0011 | | BUNDLE |
| mm_tfidf_logreg | R1E-16 · Apache | 0.3397 | +0.0015 [−0.0007, +0.0037] 7/3 | | −0.0030 | | BUNDLE |
| ds_tfidf | R1E-16 · Apache | 0.3234 | +0.0015 [−0.0011, +0.0041] 8/4 | | +0.0019 | | BUNDLE |
| rl_qemb8b_v5 · rl_v5_mean2 · rl_glm4_9b_v5 | R2E-03/07 · 없음 | 0.649 · 0.645 · 0.615 | +0.0074 · +0.0070 · +0.0011(구간 아래 < −0.002) | | | | FAIL |
| ay_g4deep | R2E-02/R1E-01 · CC-BY-SA | 0.5879 | +0.0022 [−0.0048, +0.0093] 63/57 | | −0.0011 | −0.0004 | FAIL |
| nk_lgbm_r005 | R1E-09 · CC0 | 0.5431 | +0.0011 [−0.0089, +0.0107] | | +0.0030 | | FAIL |
| 몫 0(다섯 fold 모두 w 0) | ab_q14v2 · zk_instyle_plain · zk_claude5 · gg_q9b · ds_lora · lz_rob_mean2 · abh_eg2 · abh_q8b_L24 · mc_mpnet · dh_oofpred | | 0.0000 | | | | FAIL |
| 나머지 음수 | pv_q8l24_seedavg −0.0022 · ab_q8emb −0.0033 · ab_mbert −0.0063 · ab_qwen8 −0.0022 · ab_ll8 −0.0052 · az_e6_warm −0.0007 · az_e6_resid −0.0041 · su_encoder −0.0007 · su_mean2 −0.0026 · gg_q4b −0.0019 · er_deb_logits −0.0026 · rl_deberta_l −0.0015 · rl_stylo_* · rl_stylo323 −0.0030 · rl_q4b_* · rl_ref_glm4 · qwen14b · llama31 · abh_q4b_L24 −0.0019 · abh_loglik −0.0015 · mc_styledistance −0.0026 · dh_style · wm · ra · pd_stylo · nk_glm53 · mm_affix · skeleton · style_lgbm · lz_rob_s43 · s44 | | ≤ 0 | | | | FAIL |

- 셀프 점검: q38r4를 후보로 넣으면 Bn 위 +0.0200 [+0.0089, +0.0311](H75 꼴 그대로), lora24 0.0000(몫 0 → Bnl = Bn).
- 참고 줄: rl_qemb8b_v4 +0.0078(BUNDLE 꼴) · ay_g4deep_ref는 단독 1.000(전행 적합 재순전파, 덧붙임 1) → 판정 밖.

### 관문 요약 (`fmt_h80.json`)
- G0: 모두 정렬(파일 labels · y · y_pred · text sha256로 assert; andreshzapke sha256 1.000 · suyuchuan pred 열 일치 1.000 · prvsiyan csv 일치 0.927). G0 0.14 통일은 덧붙임 1(결과 전).
- G1(단독 > 0.76): 0줄.
- G2: 가로지름 0. **arbaazk apex(ab_mbert · ab_qwen8) · ll8 fold = B0와 같은 분할.** richardyliu · prvsiyan · suyuchuan · liuzt123 · zk는 다른 분할(약한 섞임). ay · ab_q14v2 · ab_q8emb · az · nk · er · gg · ds는 fold 없음(분할 미확인).
- G3 ρ: 1.69 ~ 6.52(셀프 Bn 2.10 · q38r4 2.29 · lora24 4.80), 0.5 아래 0줄 — **G3는 '참 prompt 묶음 신호'를 보는 관문이라 val fold 안 예측 군집 중심화(rl_mf_*)를 못 잡음**(ρ 2.24 · 1.70). 그래서 결과 뒤 코드 감사로 잡음.

## 2. 결과 뒤 정직성 감사 (R55 코드 일치 탐침; 성능 문턱 안 바꿈; `audit_h80.py`)
- **rl_mf_joint_probe**: `src/ensemble.py` run_master_ensemble 2B = `load_multilayer_centered_matrix(npz, fold_cids)` — val fold 안에서 문장 임베딩(bge-base) 유사도로 크기 ≤ 18 군집(`build_fold_clean_val_clusters`)을 만들고 그 평균으로 층 은닉을 중심화(α 0.85) → probe. **형제 글 묶음에 기대는 k>1 중심화**(H19 rcc · H14 E2가 LB에서 진 꼴). H62 design 1.1 "centered · k>1 → 주 줄에서 뺌"(H80은 H62 · H63 틀 그대로) → GATE-FAIL. 파일 이름에 'centered'가 없어 결과 전 줄 고르기에서 못 거름.
- **rl_mf_crel_lgb**: 같은 파일 3절 — 군집 상대 z 우도 특징(`build_cross_family_logprob_features(fold_cids)`) + `center_by_cluster(stylo)` 55열 + **LGBM early stopping의 eval_set = 같은 val fold**(낙관). → GATE-FAIL.
- **rl_v5_*(v5_s2 판독기)**: `train_single_v4.py` "ZERO in-batch-center"(k=1) 확인. 다만 Stage-1 best 체크포인트를 공식 train **fold0 BA로 고름**(fold0 약한 낙관), Stage-2는 카드 기준 `--save-last-epoch`. LICENSE 없음 · 가중치(yongleliu ckpts) 403 → **PASS여도 진단만**: A에 넣으려면 9B ~ 14B 4판 LoRA 5 fold를 우리가 다시 학습해야 함. 게다가 Cq 위 −0.0015(q38r4 칸이 몫을 다 가져감).
- **er_deb_gauss**: 공개 fold_0 `wpca_d128_params.npz`(mx · sx · M 1024 × 128 · 클래스 평균 m 18 × 128 · λ)와 `train_emb.npy`(2,699 × 1024)로 확인 — m과 전 2,699행 클래스 평균의 최대 차 0.192(m 크기 0.60) → **전행 적합 아님**(val 행을 뺀 적합과 맞음). 저자 fold 표는 공개 안 됨 → G2 분할 미확인 그대로.

## 3. PASS의 Kaggle 판 가능성 (R84 (a) · (b))
| 줄 | 가중치 | T4 시간(시험 약 4,000행, 추정) | 라이선스 | (a) E × p(LB, 추정) | (b) 검정력(기대 대리 Δ / 2SD, 추정) |
|---|---|---|---|---|---|
| **er_deb_gauss** | 공개: fold_0..4 `model.safetensors` 각 1.74GB(fp32, 합 8.7GB) + `wpca_d128_params.npz`; 전체 학습판 없음 | DeBERTa-v3-large 512토큰 fp16 fold당 약 3 ~ 5분(추정) → 5 fold 15 ~ 25분, A 여유 0.275h(H63 장부)에 빠듯 — 2 fold면 들어감 | CC0-1.0(데이터셋) + MIT(deberta-v3-large) — **R77 깨끗** | E 약 +0.003(대리 +0.0119가 Cq 위 +0.0063으로 반 줄고, Bn 대리는 A 위 이득을 크게 봄 — H49 · H75) × p 약 0.3(62줄 중 2.33 SD 하나, 우연 PASS 기대 1.4) = **약 +0.0009 → Kaggle GPU 바닥 +0.001 아래** | 승자의 저주로 참 Δ를 관측의 반(+0.006)으로 보면 0.006 / 0.0102 = **약 0.6** |
| rl_v5_mean4 | **비공개**(yongleliu ckpts 403) | — | 없음 | 띄울 수 없음(재학습 필요) | — |

- 읽기: er_deb_gauss는 (b) ≥ 0.5이지만 (a) < +0.001 → R84로는 Kaggle GPU 칸에 바로 올리지 않는 쪽. 올린다면 먼저 R76 G3(공개 fold 가중치 × train 32행 순전파 = 공개 OOF 재현, GPU 수 분)와 fold 2개 판 시간 장부가 첫 관문.

## 4. R1E-02 arbaazk q14 two-stage QLoRA v2 — 깨끗한 판 ntl-q14-lora-v4 자리 대체 줄
| 꼴 | 값 |
|---|---|
| 단독 BA | ab_q14v2 **0.5601** vs 우리 q14v5(B spine 안 A q14 자리 대리) **0.6346**, argmax 일치 0.621 |
| Bn 위 더하기(주 줄) | 0.0000(다섯 fold 몫 0) → FAIL |
| **바꿔 끼울 때**(spine의 q14v5 → ab_q14v2, nq8 · PBmt nested 다시) | **−0.0111 [−0.0189, −0.0033]** 65/95 (2SD 0.0094), Bnl 꼴 −0.0111 [−0.0196, −0.0026] → **SWAP-LOSS** |
| 몫 | 원래 nq8 [1.8, 1.4, 1.7, 1.8, 1.8] · PBmt [2.0, 1.9, 1.7, 2.0, 2.0] → 바꾼 뒤 [1.1, 1.3, 1.3, 2.0, 1.8] · [1.5, 1.4, 0.9, 0.9, 0.9] |

- 셀프 점검: 바꾸지 않은 재구성 == Bn(assert 통과).
- 읽기: arbaazk q14v2(keep 27, 512토큰)는 단독이 0.075 낮고, 깨끗한 판에서 q14 자리에 넣으면 대리 −0.011(2SD 넘게 손해). **대체 후보 아님.** 깨끗한 판 q14 자리는 다른 출처(또는 우리 재학습)가 필요.

## 5. 대리 없음 · 사전 제외
- R2E-04 dddmdd · R2E-12 zhuyu2 · R2E-13 ahmedberatozer: 가중치 · 어댑터만(OOF 없음; R2E-13 동봉 npz는 train 전행 적합) → GPU 순전파 필요, 승인 밖.
- R2E-05 anilmittal: benchmark 1,800행은 train 행이 아님(id 0 ~ 1799, text_hash가 train 본문 sha1 · md5 · sha256 어느 것과도 0 % 일치) → train 점수 없음.
- R2E-09 질량보존 형제 잔차: 받은 코드 실행 0 원칙, 이름 그대로 형제 묶음 꼴이라 다시 짜지 않음. R2E-14 coltondowning: 행별 특징 없음.
- 겹침 한 번만: R1E-01 = R2E-02, R1E-05 = R2E-06, R1E-06 = R2E-01, R1E-10 ⊂ R2E-03 · 07, R1E-13 ⊃ R2E-08(+ maeli-c), R1E-15 = R2E-10.

## 6. 다음 수 (S1 판단용)
1. **R82 셈**: H62(깨끗한 PASS 0, E14v2 재현 FAIL) · H63(PASS 0) · **H80(깨끗한 PASS 1 = er_deb_gauss, 2.33 SD, 62줄 중 하나 — 우연 기대 1.4와 구별 안 됨, R84 (a) 약 +0.0009 < +0.001)**. 설계 "PASS 0이면 닫음"에는 글자로는 안 걸리나, PASS의 크기 · 다중 비교 · (a)를 보면 **공개 정직 OOF 줄은 사실상 닫는 쪽**을 제안(판정은 S1). 남길 한 수가 있다면 er_deb_gauss의 R76 G3(공개 fold 가중치로 train 32행 재현, GPU 수 분) 뒤 fold 2개 A 칸 — R84상 Kaggle GPU 카드로는 바닥 아래.
2. 공통 관찰(H62 · H63과 같은 꼴): 단독 0.52 ~ 0.67 공개 판독기도 Bn 위로는 +0.007 ~ +0.012가 나오지만 Cq(q38r4 칸) 위로는 거의 0 이하. Bn 위 큰 값 둘(+0.0245 · +0.0148)은 형제 군집 중심화에서 나옴 — **새 정직 신호가 아니라 H19/H14 꼴 묶음 신호**.
3. BUNDLE 깨끗한 셋(su_sparse +0.0018 · mm_tfidf_logreg +0.0015 · ds_tfidf +0.0015)은 모두 TF-IDF/희소 문체 — 서로 겹칠 공산이 큼(추정). R74 합친 판 재고에는 er_deb_gauss와 함께 넣을 수 있음.

## 삭제함
- `out/v21/H80/dl/kg/abh001__ntl-frozen-lm-features-train/qwen3_4b_base_layers.npy`(511MB) · `qwen3_8b_base_layers.npy`(818MB) — 층 24 머리 OOF는 `out/v21/H80/our_heads_h80.npz`에 남김(다시 받을 수 있음).
- `out/v21/H80/dl/kg/zbigniewkirchner__ntl-qwen3-8b-lora-instyle/fold0/validation_features.npz`(66MB) · `out/v21/H80/cands_h80.pkl`(25MB, 후보 캐시) · ernestorafaelperez `f0emb/fold_0/train_emb.npy`(11MB, 감사용) · `analysis_v21/H80_agyoof/__pycache__`.
- 남김: `out/v21/H80/dl/`(OOF · 작은 특징 · 메타 약 52MB) · `out/v21/H80/our_heads_h80.npz`(6.6MB, 우리 LR 머리 OOF 21줄). 체크포인트 · smoke 없음.
