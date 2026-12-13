# v21-H62 design: 정직 OOF 있는 공개 판독기 16장 Cq 바탕 CPU 거르기 (R82) — 결과 전 커밋

- T1 v21-H62 (task task_732944fecfb8, dispatch ctx_6d07acd02a05), 12-13 13:xx KST. 상위 S1 12:5x.
- 근거: 웹 조사 agy R2 `out/orchestration/research/R2_papers_agy_20261213-1255.md` 16장(R2D-01 ~ 16, OOF 35+, 누수 · 중복 12건 미리 막음).
- 비교 기준(R18): **v21 = Av734p20**(`ntl-v20-h19-av734p20` v1, LB 0.734). 대리 바탕(R78) = **Cq = Bn + 1.2 · q38r4 · [Bn 1 · 2위 차 낮은 25 %]**, Bn = log_softmax(B/3)(`analysis_v21/H54_cqerr/cq_base.load()`, BA 0.7302 assert). A 겹침 가드 = **Cql** = Cq + nested 몫 × A `lora24_public` OOF(H44 · H55 `lora24_oof.npz` plain[0]). 참고 바탕 Bn(판정 안 씀).
- 바꾸는 요소 하나: 후보 공개 OOF 하나를 Cq에 nested 한 몫으로 더함(무리 판독기는 대상 열 · 대상 행에만).
- 승인: 서버 CPU ≤ 1.5h(`nice -n 10`, 2스레드), 받기 ≤ 300MB(OOF · 메타 · 작은 특징만, **가중치 0**), GPU 0, 제출 0. 받은 코드 실행 0, npz `allow_pickle=False`, joblib · pt · pickle 안 엶.
- 받는 곳: `out/v21/H62/dl/<출처>/`(gitignore). 출처마다 slug · 올린 이 · 라이선스 · 판(HF commit sha · Kaggle 판 번호)을 `sources_h62.json`에 기록.

## 1. 후보 (R2 16장 → 줄; "주" 줄만 판정, 받아 보고 파일이 없으면 "파일 없음"으로 적고 뺌)

### 1.1 18-way 전역 판독기 (꼴 G: Cq + w · lsm(cand), 2,699행 전부)
| 카드 | 줄(주) | 출처 · 파일 | 라이선스(R2 기준, 받을 때 다시 확인) |
|---|---|---|---|
| R2D-03 | exp73 late-fork GenLM 8B | HF winterandchaiyun/ntl-colab-checkpoints `exp73_*/oof_logits_5fold.npy` | 표기 없음 |
| R2D-04 | exp61b Qwen3.5-9B · exp57c GLM-4-9B · exp60d Gemma-4-12B · 셋 평균 | 같은 HF `oof_probs_5fold.npy` | 표기 없음 |
| R2D-05 | exp71b 36L 잔차 SupCon | 같은 HF | 표기 없음 |
| R2D-07 | jingjiehuang88 6 champion `oof_plain_probs` 각각 · 6 평균 · `teacher_wave7_oof` | Kaggle `jingjiehuang88/ntllm-wave7-a100-multidepth` | Apache-2.0 |
| R2D-08 | Mistral-7B · OLMo-2-7B · 둘 평균 | Kaggle `emmanuelocheme/ntl-oof-mistral-olmo-lora` | CC0-1.0 |
| R2D-09 | exp66 ModernBERT-L · exp67 DeBERTa-L · exp69 ELECTRA-L · arumpuri DeBERTa typo · 넷 평균 | HF · Kaggle `arumpuri/ntl-model2-v1` | 표기 없음 · Apache-2.0 |
| R2D-10 | exp68 standalone18 · exp70b/c `oof_joint_super` · `oof_joint_mahal` · `oof_mahal_olmo2_7b` (있는 것) | HF | 표기 없음 |
| R2D-11 | ruifspinto exp020 modernbert · linear · 둘 평균 | Kaggle `ruifspinto/ntl-exp020-oof` | CC0-1.0 |
| R2D-12 | zhurunda m02 TF-IDF · llama8 midlayer · q8 midlayer · 셋 평균 | Kaggle `zhurunda/name-that-llm-5fold-midlayer-qlora-oofs` | CC0-1.0 |
| R2D-13 | ozertuu tokattn deb · q35 · q8l22 · 셋 평균 (`oof_lora24s7`은 A 중복 → 참고) | Kaggle `ozertuu/ntl-recovery-frozen-cv-20261025` | CC BY-SA 4.0 |
| R2D-14 | verracodeguacas `qwen_8b_style_lr` · `style_lr` · yauwes `stage3_gbdt_zoo_oof` · `stage3_6view_sparse_oof` | Kaggle · HF | CC BY-SA 4.0 · 표기 없음 |
| R2D-15 | antopil svm · llama3-8b · qwen3-8b · qwen3-14b lora · petertony25 E15 · E16 | Kaggle | CC BY 4.0 · 미표기(unknown) |
| R2D-16 | amanatar cleavage · shivanshbali47 qwen3 grouped cv | Kaggle | CC0-1.0 |

- 평균 줄은 카드 안 구성품의 log 확률 평균(결과 전 정한 묶음, 몫 하나).
- 대리 없음(행별 OOF 공개 안 됨, 결과에 "대리 없음"으로 적음): satwiksps LUAR(모델만) · avioniest(모델 · metrics만) · sefacicek46(특징 parquet만 — 이 카드에서는 우리 LR OOF를 만들지 않음, 시간 남으면 참고 줄).
- 받은 파일이 공개 행별 OOF가 아니면(요약 · k>1 · centered · cent18 · oracle · 시나리오 3/6) 주 줄에서 뺌 — **pure k=1 plain만**(H44 V1 s6 · H55 cardia 교훈).

### 1.2 무리 · 경계 판독기 (꼴 F: 대상 열에만 w · (lsm(sub) − 행 평균), Cq top-2가 대상 집합과 겹치는 행만)
| 카드 | 줄(주) | 대상 열 | 카드 문턱 무리 안 BA Δ |
|---|---|---|---|
| R2D-01 | exp74b Gemini 3-way SupCon (exp74 CE는 참고) | gemini-3.6/3.7/3.8-flash | ≥ +0.025 |
| R2D-02 | exp75 · exp75b · 둘 평균 (GPT 4-way) | gpt-5.5 · 5.6-luna/sol/terra | ≥ +0.020 |
| R2D-06 | exp80 Kimi 7-way · exp85 · exp86 (4-way) | 파일 meta의 라벨 | ≥ +0.025 |
| R2D-10 | exp68 gate google_flash · gpt56 · glm_fable (있는 것) | 파일 meta의 라벨 | ≥ +0.020 |

- 무리 안 BA = 참 라벨이 대상 집합인 행에서 대상 열만의 argmax로 잰 가중 BA(H55 `fam_ba`).
- 열 순서는 파일 meta · parquet로만 정함. 못 정하면 ALIGN-FAIL(추측 순서 안 씀).

## 2. 관문 (하나라도 실패면 판정 제외, 결과 전 고정)
- **G0 정렬**: ids가 있으면 train.csv id와 100 % 일치(순서가 다르면 id로 맞춤); 없으면 train.csv 순서로 보고 단독 정확도 ≥ 0.35(문체 · 토크나이저 판독기는 ≥ 0.14) — 무리 판독기는 대상 행 무리 안 정확도 ≥ 1/k + 0.10. 라벨 순서는 파일의 labels · meta에서만.
- **G1 누수 경보**: 단독 18-way BA > 0.76 → 제외.
- **G2 분할(누수 점검 ①, B0 분할 일치)**: 생산자 fold 정보(fold 열 · val_idx · fold_id · parquet fold)가 있으면 (a) 프롬프트가 두 fold에 걸친 수 = 0이어야 함, (b) B0 fold와 교차표를 적음(같음 / 다름 — 다르면 nested 몫 고르기에 약한 섞임, H34 · H44와 같은 조건, 판정 안 바꿈). fold 정보가 없으면 "분할 미확인"으로 적고 PASS여도 **"PASS(분할 미확인)"**으로 낮춰 S1에 넘김.
- **G3 참 묶음 신호(누수 점검 ②, 참 prompt 묶음 정보 안 씀 — H55 cardia 교훈)**: 같은 프롬프트 18행의 열 평균(lsm(cand)) 분산을 프롬프트마다 재고, 같은 fold 안에서 프롬프트 표지를 섞은 가짜 묶음(200회)의 분산과 비교한 비 ρ = 참 묶음 분산 / 가짜 묶음 분산 중앙값(18열 평균). 행마다 따로 읽은 판독기는 ρ ≈ 1 이상(주제가 같은 행끼리 비슷해서), 참 묶음으로 중심화 · 할당한 OOF는 ρ ≪ 1. **ρ < 0.5면 "묶음 신호"로 제외.** 같은 값을 Bn · q38r4 · lora24에도 재서 기준으로 적음(셀프 점검: 이 셋은 ρ ≥ 0.5여야 하고, 아니면 G3을 버리고 결과에 적음).
- 무리 판독기의 G3은 대상 열에서 같은 식.

## 3. 판정 (결과 전 고정, `measure_h62.py`)
- nested: 바깥 B0 fold k를 뺀 네 fold의 BA(18-way 가중 BA `ntl_eval.wba`)를 최대로 하는 몫 w(격자 0 ~ 3, 0.05, 같으면 작은 w)를 fold k에 씀. 꼴 F는 고른 행 · 대상 열에만 더하고 BA는 2,699행 전체로 잼.
- 평가: `judge_h20.paired`(프롬프트 묶음 paired bootstrap 2,000회, 고침 · 망침, f, SD = √(f/2699)), 줄마다 같은 RandomState(62)로 새로 만듦.
- **PASS(꼴 G)** = Cq 위 Δ ≥ 2 SD ∧ 95 % 구간 아래 > 0 ∧ Cql 위 Δ > 0 ∧ G0 ~ G3 통과.
- **PASS(꼴 F)** = 위 셋 ∧ 무리 안 BA Δ(Cq 대비) ≥ 1.2장 카드 문턱.
- **BUNDLE** = 0 < Δ < 2SD ∧ 구간 아래 > −0.002(R74: 단독 LB 금지, 합친 판 재료). **FAIL** = Δ ≤ 0 또는 위 PASS · BUNDLE 아님.
- 참고 열(판정 안 바꿈): Bn 위 Δ, Cq 낮은 확신 25 % 행만 더한 Δ(R43 장부용), 단독 BA, Cq와 argmax 일치율, 오류 φ, Cq 틀린 행 정확도, fold별 w.
- **다중 비교**: 주 줄이 약 45개라 2 SD 문턱에 우연 PASS가 한두 개 섞일 수 있음(한쪽 2.3 % × 45 ≈ 1). PASS가 여럿이면 Δ / SD 순으로 적고, **Δ ≥ 3 SD를 "강한 PASS"**로 따로 표시(S1 순서 판단용). 짝 쌓기(PASS 1위 위에 2위)는 결과 뒤 참고(R55)로만.
- **R76 재현(PASS 줄만, 할 수 있는 것만)**: 같은 출처에 공개 head · 계수(npz · json · csv, 코드 실행 없이 읽히는 꼴)와 공개 특징이 함께 있으면 head × 특징 → 공개 OOF를 다시 만들어 argmax 일치 ≥ 0.98 ∨ max|Δp| < 1e-2인지 봄. FAIL이면 "재현 FAIL"(cardia 꼴) — S1 판단. 가중치(pt · safetensors) · 실행 코드가 필요하면 "재현 못함(GPU · 가중치 필요)"으로 적고, 그 카드의 다음 단계 첫 관문으로 넘김.
- 셀프 점검(결과 전): A 안 칸 q38r4 자신을 후보로 넣으면 Cq 위 PASS가 아니어야 함(이미 든 칸); lora24를 꼴 G 후보로 넣은 값도 참고로 적음.

## 4. PASS 뒤 A 칸 설계 틀 (R51 · R43 · R50, 결과 전)
- R51: A 칸을 바꾸지 않고 **새 칸 하나**를 A 최종 log 확률(셀 33 `P_final` 뒤, CLM 전)에 고정 몫으로 더함(몫 = 대리 nested fold 몫 중앙값, 결과 뒤 안 고침). 무리 판독기는 Cq top-2가 대상과 겹치는 행 · 대상 열만. R54: 커밋 런 결정 바뀐 행 > 8 %면 몫 반.
- R43 시간 장부: H44 4장 수치(A 여유 0.275h, V1 덮개 20 %까지)와 q38r 칸(v21-H37)이 먼저 쓰는 시간을 이어 받아, PASS 판독기의 크기(인코더 0.4B · 8 ~ 12B LoRA)로 T4 시험 약 4,000행 추론 시간을 추정(추정 표시). 낮은 확신 25 % 행만(약 1,000행)일 때와 전 행일 때 둘 다.
- Kaggle 커널 가능성: 가중치가 Kaggle · HF에 있는지 · 라이선스 · 베이스 모델이 A 입력에 있는지(+칸 수) · 추론 코드 공개 여부 · R80 CPU dry-run 필요 여부를 표로.
- R50 B안: 가중치 쓰기 FAIL이면 PC 3060 32행 probe 뒤 LB 탐침 하나.
- R77: 라이선스 깨끗(Apache-2.0 · MIT · CC0 · CC BY · CC BY-SA) PASS는 Av734clean 후보 줄로 따로 적음.

## 5. 시간 · 삭제
- CPU: 받기 수 분 + 측정(후보 약 50 × nested 3바탕 + bootstrap) 약 10 ~ 20분(추정). 1.5h 안.
- 삭제: 체크포인트 · 캐시 없음. 받은 OOF는 남김(작음); PASS가 없으면 1MB 넘는 특징 파일은 지우고 result "삭제함" 줄에 적음.

## 덧붙임 1 (결과 전, 13:4x — S1 13:1x R3 14장 추가 · 받은 파일 꼴 · 관문 표; `logs/fmt_h62.log` · `fmt_h62.json`, Δ · 몫은 아직 안 잼)
- **R3 agy 13:08 14장 추가**(S1 13:1x, `out/orchestration/research/R3_external_data_agy_20261213-1308.md`). 같은 틀 · 같은 문턱(꼴 G).
  - 주 줄: R3D-02 · 05 dnghoic `oof_plain` qwen3_14b · qwen35_9b · gemma4_12b · llama31_8b · 넷 평균(`oof_centered`는 안 씀) · R3D-03 aikhmelnytskyy cl8 gemma3_4b stage2 · R3D-04 cl7 olmo2_7b stage2 · 둘+cl6 평균 · R3D-07 pierrevanvolsem Qwen3.5-0.8B full · 4B lora16 · linear_ext_regen · 셋 평균 · R3D-11 petertony25 E14v2.
  - 참고 줄(판정 안 함): R3D-08 **cl6 llama32_3b stage2 = H5 은행 `m_cl6`과 argmax 일치 1.000 → v21-H5에서 이미 잰 같은 판**(S1 지시대로 확인; cl7 · cl8은 m_cl6과 0.67 · 0.68 → 다른 판) · cl 셋 stage1 · R3D-10 liuyihuileo qwen27 문장 평균 · ModernBERT(2,159행만) · R3D-13 adityashukla q8pool a · b(540행만) · R3D-11 E05v2 `shared_prompt_gaussian_recovered_legacy`(되찾은 묶음 구조 = R79) · `raw_diag_gaussian`(주, 그러나 G0 0.245 < 0.35로 관문 FAIL).
  - R3D-01 harshitakumari256 ATLAS 4B: **다시 안 잼**, v21-H31 값 인용(B + q38r4 위 +0.0011 묶음, 592bee9).
  - 대리 없음(행별 OOF 없음): R3D-06 teddybrown414(토큰 우도 특징 CSV뿐), R3D-09 gibranfayzati(가중치 1.58GB · metrics만, 받기 한도 밖), R3D-12 siddhantdubey1 · takasuh168(선형 가중치 · 머리뿐), R3D-14 rudrabhaskar · fleongg(머리 · 요약뿐).
- **라벨 순서(G0 보충)**: 파일에 라벨이 없는 것은 같은 생산자 다른 파일의 meta 순서(winterandchaiyun · yauwes · ozertuu 모두 알파벳)를 쓰고 G0 정확도로 맞는지 봄. **ozertuu tokattn 셋은 알파벳 순서에서 정확도 0.12 ~ 0.14 → G0 FAIL(순서 모름)**. 진단(판정 안 씀): 혼동행렬 최적 순열 정확도 0.37 ~ 0.41 → 파일은 다른 순서로 저장된 것(추정). 순서를 밝히는 meta가 없어 이 카드(R2D-13)는 "정렬 미결".
- **G3 가짜 묶음은 라벨 층화**: 같은 B0 fold · 같은 참 라벨 칸 안에서만 행의 프롬프트 표지를 섞음(가짜 묶음도 라벨 하나씩 18행 — 참 묶음과 라벨 구성 같음). 셀프 점검 ρ: Bn 2.10 · q38r4 2.29 · lora24 4.80(모두 ≥ 0.5) → G3 유지. 후보 ρ 1.01(E16, R79 참고) ~ 7.0, 0.5 아래 없음.
- G0 FAIL: exp68 gate google_flash(무리 안 0.424 < 0.433) · glm_fable(0.376 < 0.433), ozertuu 셋 · 평균, E05 raw_diag.
- G2: 생산자 fold가 있는 줄은 모두 프롬프트 가로지름 0. B0와 같은 분할은 antopil LoRA 셋 · ozertuu뿐, 나머지는 다름(약한 섞임, 판정 안 바꿈). 분할 미확인(fold 정보 없음): exp68 · exp70 · exp80 · exp85 · exp86 · jj · rs · zr · ya · am · sb · dn · pv → PASS면 "(split unconfirmed)".
- R79 참고로 돌림: E16(선택 판 `CONCAT_ALL__centered_recovered` = 되찾은 묶음 중심화) · E05 recovered.
- "강한 PASS" = Δ ≥ 3 SD(코드 `1.5 × two_sd`).
- 주 줄 수: 약 60(R2 45 + R3 15) → 우연 PASS 기대 약 1.4개(한쪽 2.3 %).
