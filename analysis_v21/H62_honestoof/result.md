# v21-H62 결과: 정직 OOF 있는 공개 판독기 30장(R2 16 + R3 14) Cq 바탕 CPU 거르기 — 주 줄 PASS 1(petertony25 E14v2, 라이선스 unknown · R76 재현 FAIL) · 깨끗한 판 PASS 0

- T1 v21-H62 (task task_732944fecfb8, dispatch ctx_6d07acd02a05), 12-13 12:58 ~ 14:2x KST. design **2a94703**(결과 전) · 덧붙임 1 **87c2b86**(결과 전: R3 14장 · 관문 표, Δ 안 잼).
- 비교 기준: v21 = Av734p20(LB 0.734). 대리 바탕 R78 **Cq 0.7302**(Bn 0.7109 + 1.2 · q38r4[낮은 확신 25 %]), 가드 **Cql 0.7283**(Cq + lora24 nested 몫 0 · 0 · 0.05 · 0 · 0.1).
- 자원: 서버 CPU 약 15분(`nice -n 10`, 2스레드; 거르기 약 9분 + 결과 뒤 참고 2개), 받기 64MB(가중치 0, OOF · 메타 · 작은 임베딩 8MB 하나), GPU 0, 제출 0. 받은 코드 실행 0, 객체 배열은 numpy 재구성만 허용하는 제한 unpickler로 읽음.
- 출처 · 라이선스 · 판: `sources_h62.json`(Kaggle 23 · HF 2; HF는 commit sha). 로그 `logs/fmt_h62.log`(관문) · `logs/measure_h62.log`(판정) · `logs/supp_h62.log` · `logs/supp_e10_h62.log`(결과 뒤 참고, R55).

판정 입력: 주 줄 약 60 중 **PASS 1 = pt_e14v2**(petertony25 E14v2, 라이선스 unknown) Cq 위 **+0.0115 [+0.0030, +0.0204]**, 고침 90 / 망침 59, 2SD 0.0090(3SD 아님), Cql 가드 +0.0070, Bn 위 +0.0118, 관문 G0 ~ G3 통과 | BUNDLE 7(jj qwen3-1.7b +0.0019 · wc exp70c joint_mahal +0.0019 · rs exp020_linear +0.0015 · wc exp60d +0.0011 · wc exp69 +0.0007 · wcF exp74b Gemini +0.0007 · 그 밖 0 ~ +0.002) | 나머지 FAIL · GATE-FAIL | **결과 뒤 참고(R55 · R76, 판정 안 바꿈): E14v2 몫은 거의 다 E11 바탕(+0.0104)에서 나오고, E11의 E10 성분을 공개 임베딩으로 다시 만든 판은 Cq 위 −0.0007 → 재현 FAIL**(cardia 꼴) · 기대 우연 PASS ≈ 1.4개

## 1. 판정 표 (주 줄, Cq 위 Δ 순; 전부 `measure_h62.json`)

Δ = 18-way 가중 BA 차(Cq 대비), 구간 = 프롬프트 묶음 paired bootstrap 95 %, 고침/망침, 2SD = 2√(f/2699).

| 줄 | 카드 · 라이선스 | 단독 BA | Cq 위 Δ [95 %] 고침/망침 (2SD) | Cql 가드 | Bn 위(참고) | low25 | 판정 |
|---|---|---|---|---|---|---|---|
| **pt_e14v2** | R3D-11 petertony25 E14v2 · unknown | 0.5282 | **+0.0115 [+0.0030, +0.0204] 90/59 (0.0090)** | +0.0070 | +0.0118 | +0.0033 | **PASS**(규칙대로; R79 · R76 아래) |
| pt_e16_mldeb | R2D-15 E16 · unknown | 0.5297 | +0.0085 [−0.0004, +0.0174] 95/72 (0.0096) | +0.0082 | +0.0289 | +0.0070 | 참고(R79, 결과 전) |
| wc_exp73_genlm | R2D-03 · 표기 없음 | 0.539 | +0.0030 [−0.0022, +0.0078] 29/21 (0.0052) | −0.0007 | +0.0044 | −0.0015 | FAIL(구간 아래 < −0.002) |
| wc_exp70c_joint_mahal | R2D-10 · 표기 없음 | 0.3445 | +0.0019 [−0.0007, +0.0048] 11/6 | −0.0011 | −0.0041 | −0.0011 | BUNDLE |
| jj_qwen3_1_7b_l24 | R2D-07 · Apache-2.0 | 0.5249 | +0.0019 [−0.0004, +0.0041] 7/2 | +0.0011 | −0.0004 | −0.0019 | BUNDLE |
| rs_exp020_linear | R2D-11 · CC0 | 0.4627 | +0.0015 [−0.0019, +0.0048] 12/8 | +0.0026 | +0.0015 | +0.0015 | BUNDLE |
| ak_mean3_s2 (cl8 · cl7 · cl6) | R3D-03/04/08 | 0.6375 | +0.0015 [−0.0048, +0.0074] 40/36 | 0.0000 | +0.0104 | +0.0004 | FAIL |
| wcF_mean_exp75_75b (GPT 4-way) | R2D-02 · 표기 없음 | 무리 0.670 | +0.0015 [−0.0026, +0.0056] 17/13, 무리 안 +0.0167 < 0.020 | +0.0019 | +0.0022 | −0.0004 | FAIL |
| wc_exp60d_gemma4_12b | R2D-04 · 표기 없음 | 0.5876 | +0.0011 [−0.0007, +0.0033] 4/1 | −0.0022 | −0.0011 | +0.0011 | BUNDLE |
| wc_exp69_electra | R2D-09 · 표기 없음 | 0.5227 | +0.0007 [−0.0011, +0.0026] 4/2 | −0.0022 | +0.0015 | +0.0007 | BUNDLE |
| wcF_exp74b_gem3_supcon | R2D-01 · 표기 없음 | 무리 0.620 | +0.0007 [−0.0011, +0.0026] 4/2, 무리 안 +0.0022 < 0.025 | −0.0004 | −0.0004 | −0.0004 | BUNDLE(무리 문턱 못 넘음) |
| wcF_exp75_gpt4 · exp75b | R2D-02 | 무리 0.682 · 0.670 | −0.0004 · +0.0004, 무리 안 +0.010 · +0.013 | | | | FAIL |
| wc_exp61b · 57c · 71b · mean3 | R2D-04 · 05 | 0.615 · 0.604 · 0.603 · 0.647 | 0.0000(몫 0) · 0.0000 · 0.0000 · −0.0015 | | Bn 위 +0.0052 · +0.0052 · −0.0048 · +0.0056 | | FAIL |
| wcF_exp80 · 85 · 86 | R2D-06 | 무리 0.566 · 0.516 · 0.514 | 0.0000 · −0.0004 · 0.0000, 무리 안 0 ~ +0.002 | | | | FAIL |
| jj 다섯 나머지 · mean6 · teacher | R2D-07 · Apache-2.0 | 0.49 ~ 0.57 | −0.0044 ~ 0.0000 | | | | FAIL |
| em_mistral7b · olmo2_7b · mean2 | R2D-08 · CC0 | 0.586 · 0.576 · 0.603 | 0.0000 (몫 0) | | −0.0041 · −0.0011 · −0.0033 | | FAIL |
| wc_exp66 · 67 · ar_deberta_typo · enc_mean4 | R2D-09 | 0.566 · 0.555 · 0.481 · 0.591 | −0.0015 · −0.0033 · −0.0019 · −0.0037 | | | | FAIL |
| wc_exp68_standalone18 · exp70b/c 나머지 | R2D-10 | 0.25 ~ 0.35 | −0.0019 ~ +0.0007 | | | | FAIL |
| rs_exp020_modernbert · rs_mean2 | R2D-11 · CC0 | 0.487 · 0.514 | 0.0000 · −0.0011 | | | | FAIL |
| zr m02 · llama8_mid · q8_mid · mean3 | R2D-12 · CC0 | 0.48 · 0.50 · 0.48 · 0.54 | −0.0030 · 0.0000 · −0.0007 · −0.0022 | | | | FAIL |
| vg qwen_8b_style · style · ya gbdt · 6view | R2D-14 | 0.43 · 0.28 · 0.42 · 0.37 | 0.0000 · −0.0033 · −0.0022 · −0.0015 | | | | FAIL |
| ap svm · llama3-8b · qwen3-8b · qwen3-14b · pt_e15 | R2D-15 · CC BY 4.0 / unknown | 0.50 · 0.60 · 0.61 · 0.63 · 0.36 | 0.0000 · 0.0000 · 0.0000 · −0.0015 · −0.0011 | | | | FAIL |
| am_cleavage · sb_champ_qmid | R2D-16 · CC0 | 0.155 · 0.409 | −0.0033 · −0.0044 | | | | FAIL |
| dn qwen3_14b · qwen35_9b · gemma4_12b · llama31_8b · mean4 | R3D-02 · 05 · CC0 | 0.51 · 0.51 · 0.43 · 0.50 · 0.54 | −0.0026 · −0.0007 · 0.0000 · 0.0000 · 0.0000 | | | | FAIL |
| ak_cl8_gemma3_4b_s2 · ak_cl7_olmo2_7b_s2 | R3D-03 · 04 · Apache-2.0 | 0.605 · 0.603 | −0.0022 · −0.0045 | | Bn 위 +0.0041 · +0.0078 | | FAIL |
| pv 0.8B full · 4B lora16 · linear_ext · mean3 | R3D-07 · CC BY-SA 4.0 | 0.39 · 0.41 · 0.36 · 0.47 | −0.0015 · −0.0007 · −0.0015 · −0.0015 | | | | FAIL |

GATE-FAIL(판정 없음): ozertuu tokattn 셋 · 평균(R2D-13, 알파벳 순서 정확도 0.12 ~ 0.14 → 라벨 순서 모름) · exp68 gate google_flash(무리 안 0.424 < 0.433) · glm_fable(0.376 < 0.433) · E05 raw_diag(0.245 < 0.35).
참고 줄: ak_cl6_llama32_3b_s2 = **v21-H5 은행 `m_cl6`과 argmax 일치 1.000(같은 판)**, Cq 위 −0.0011 · cl 셋 stage1 −0.0026 ~ 0.0000 · ly qwen27 문장 평균(2,159행) −0.0011 · ly ModernBERT(2,159행) −0.0015 · as q8pool a · b(540행) +0.0019 · −0.0007 · E05 recovered(R79) −0.0007 · oz_lora24s7(A 중복) 관문 FAIL. 셀프 점검: q38r4를 후보로 넣으면 Cq 위 +0.0022(2SD 0.0060 안 → PASS 아님, 이미 든 칸), lora24 −0.0019.
R3D-01 ATLAS 4B(harshitakumari256): 다시 안 잼 — v21-H31 B + q38r4 위 **+0.0011 묶음**(592bee9) 인용.
대리 없음: R2D-16 satwiksps LUAR · R2D-15 avioniest · sefacicek46(모델 · 특징만) · R3D-06 teddybrown414(특징 CSV) · R3D-09 gibranfayzati(1.58GB 가중치뿐) · R3D-12 siddhantdubey1 · takasuh168 · R3D-14 rudrabhaskar · fleongg(머리 · 요약).

### 관문 요약 (`fmt_h62.json`)
- G1 누수 경보(단독 > 0.76): 0줄. G2: fold 정보가 있는 줄은 모두 프롬프트 가로지름 0. B0와 같은 분할은 antopil LoRA 셋 · ozertuu뿐(나머지 다름 = 약한 섞임). 분할 미확인: exp68/70/80/85/86 · jj · rs · zr · ya · am · sb · dn · pv.
- G3 참 묶음 신호 ρ(라벨 층화 가짜 묶음 대비): 셀프 Bn 2.10 · q38r4 2.29 · lora24 4.80. 후보 1.01(E16) ~ 7.0, 0.5 아래 0줄. **E14v2 1.93 — G3은 E14v2의 '되찾은 묶음' 중심화를 잡지 못함**(아래 2장).

## 2. PASS 줄 pt_e14v2 — 결과 뒤 점검 (R55 참고, 판정 안 바꿈)
- 메타(`e14_v2_metadata.json`): `P_final = normalize_family(P_E11 · P_family_head^γ) · normalize_within_family((1−λ) P_E11(c|f) + λ P_style(c|f))`. E11 = E10 DeBERTa-v3-base LR + E02-EXT TF-IDF/POS LinearSVC(α 0.65). **family_head · sibling_style은 'prompt-centered by known train prompt_id / recovered validation groups'** → R79(test 묶음 구조 가정) 대상. 바깥 GroupKFold(5) 프롬프트 묶음 · 안쪽 GroupKFold(3)로 γ · λ · 온도 고름.
- 분해(`supp_h62.py`): **E11만 Cq 위 +0.0104 [+0.0030, +0.0185] 73/45(2SD 0.0080)** · style 성분만 +0.0011 · **E11을 먼저 넣은 바탕 위 E14v2 −0.0026** → E14v2 몫은 거의 다 E11에서 나옴(묶음 중심화 부분은 몫 없음).
- R76 재현(`supp_e10_h62.py`, 할 수 있는 것만): E11의 E10 성분을 공개 임베딩(`petertony25/ntl-research-cache-v1` deberta_train_embeddings.npy, DeBERTa-v3-base 평균 풀링 320 토큰, 2699×768)으로 우리가 다시 만듦(StandardScaler + LR, C는 안쪽 3 fold → 다섯 fold 모두 0.01, B0 바깥 5 fold, 묶음 중심화 없음): 단독 **0.4127**, E11과 argmax 일치 0.528, **Cq 위 −0.0007 [−0.0026, +0.0011]** → **재현 FAIL**. E11의 몫이 (a) E02-EXT(외부 데이터 TF-IDF/POS SVC — 코드 · 산출물 비공개, "EXT" 출처 모름)에서 나오는지, (b) E10 안의 다른 처리(중심화 등)에서 나오는지 가릴 수 없음.
- 같은 판정 틀의 반대 근거: 문자 · 단어 TF-IDF SVC 줄(ap_tfidf_svm 0.0000 · rs linear +0.0015 · ya 6view −0.0015 · zr m02 −0.0030)은 Cq 위에서 몫이 없었음.
- 라이선스 unknown(R77 깨끗한 판 불가). 가중치 · 추론 코드 공개 없음(OOF · 진단 표뿐) → 그대로는 A 칸으로 못 올림.

## 3. PASS 설계 (R51 · R43 · Kaggle 가능성)
| 항목 | pt_e14v2(E11 경로) |
|---|---|
| A 칸 꼴(R51) | 새 칸 하나: A 최종 log 확률(셀 33 `P_final` 뒤, CLM 전)에 E11 18열 log 확률 × 고정 몫(대리 nested 몫 중앙값 0.65, E14v2면 0.9), R54 결정 바뀐 행 > 8 %면 몫 반 |
| 필요한 것 | E10: DeBERTa-v3-base(MIT, A 입력에 없음 → +1칸) 평균 임베딩 + LR 머리(우리 학습, 2,699행) · E02-EXT: TF-IDF + spaCy en_core_web_sm POS(+1 휠 칸) LinearSVC — **'EXT' 외부 데이터가 무엇인지 모름**(공개 안 됨) |
| R43 시간(추정) | DeBERTa-base 320 토큰 시험 약 4,000행 T4 약 2 ~ 3분 + spaCy POS CPU 약 2 ~ 4분 + SVC 초 단위 → 약 0.1h. A 여유 0.275h(H44 4장, q38r 칸이 먼저 씀) 안 |
| Kaggle 커널 가능성 | 머리 · SVC를 우리가 다시 학습해야 함(공개 가중치 없음). R80 CPU dry-run 필요. 휠: spaCy 모델 오프라인 휠 |
| 열리기 전 관문(제안) | ① E02-EXT 성분을 우리가 다시 만들어(외부 = Open Pool 판 20?) 공식 B0 OOF가 E11 단독 ≥ 0.50 · Cq 위 Δ ≥ 2SD를 재현해야 함(재현 못 하면 닫음). ② R79: 되찾은 묶음 중심화 부분은 쓰지 않음(몫 없음 확인됨) |
| B안(R50) | ① FAIL이면 닫음(GPU 0) |

- 판단 재료(제안, 판정은 S1): 대리 PASS지만 (i) 3SD 아님 · 주 줄 약 60에 우연 PASS 기대 약 1.4, (ii) R76 재현 FAIL, (iii) 몫의 출처(E02-EXT) 불명 · 라이선스 unknown → **"PASS(재현 FAIL · 출처 불명)", A 칸 빌드 전 CPU 재현 카드 ①이 먼저**.

## 4. R77 깨끗한 판 후보 (라이선스 깨끗: Apache-2.0 · MIT · CC0 · CC BY · CC BY-SA)
- PASS 0. BUNDLE 둘: **jj_qwen3_1_7b_l24**(Apache-2.0, +0.0019 [−0.0004, +0.0041], Cql +0.0011) · **rs_exp020_linear**(CC0, +0.0015 [−0.0019, +0.0048], Cql +0.0026). R74: 단독 LB 금지, 합친 판 재료.
- FAIL: jj 나머지 · em(CC0) · ar(Apache) · zr(CC0) · vg(CC BY-SA) · ap(CC BY) · am · sb(CC0) · dn(CC0) · ak cl7 · cl8(Apache) · pv(CC BY-SA). ozertuu(CC BY-SA)는 라벨 순서 미결.
- 표기 없음 · unknown: winterandchaiyun HF 전부 · yauwes HF · petertony25 전부 · adityashukla1908 · aikhmelnytskyy cl6('other' = Llama 3.2).

## 5. 다음 수 (S1 판단용)
1. (CPU 0.5h) E14v2 재현 카드: E02-EXT TF-IDF/POS LinearSVC를 Open Pool로 다시 만들어 E10(공개 임베딩) + E02 → E11 재현 여부. 재현 Δ ≥ 2SD면 A 칸 설계(위 3장), 아니면 닫음.
2. BUNDLE 일곱(+0.0007 ~ +0.0019)은 R74 합친 판 재료로만(Cq 바탕 묶음 재고 때 한 번에).
3. R82: 이번 회차 깨끗한 판 PASS 0, 전체 PASS 1(재현 FAIL). "두 회차 연속 PASS 0이면 원래대로" 셈에서 이 회차는 PASS 1로 적되 재현 FAIL 표시.
4. 공통 관찰: 7B ~ 14B 단독 0.60 ~ 0.64 공개 판독기들이 Bn 위에서는 +0.004 ~ +0.010(ak 셋 · wc 61b · 57c · mean3)이지만 Cq 위에서 0 이하 — q38r4(27B) 칸이 이 몫을 이미 가져감.

## 삭제함
- 체크포인트 · 캐시 · smoke 없음. 받은 파일 `out/v21/H62/dl/`(약 64MB, gitignore)는 OOF · 메타라 남김(E14v2 재현 카드 입력: `kg/petertony25__ntl-research-cache-v1/deberta_train_embeddings.npy` 8.3MB). 우리 E10 OOF `out/v21/H62/our_e10_oof.npz` 남김.
