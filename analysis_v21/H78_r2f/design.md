# v21-H78 design (결과 전): R2f 작은 CPU 셋 + R1f 둘 — 바탕 Bn, R79 세 틀

- T1 task_6ec0ea3339b7 (dispatch ctx_b0eba209e5ef), S1 12-13 18:4x. 근거: `out/orchestration/research/R2_papers_20261213-1844.md`(R2f-01 · 03 · 05, 흔적 있으면 04 · 08) + S1 덧붙임 msg_07fae55f5b25(`R1_kaggle_public_20261213-1845.md` R1f-01 · R1f-03).
- **이 파일은 어떤 카드의 Δ도 재기 전에 커밋한다.** 코드 `h78.py`는 같은 커밋 또는 바로 다음 커밋(결과 로그 없음).
- 기준(R18): v21 = Av734p20(`ntl-v20-h19-av734p20` v1, LB 0.734). **대리 바탕 Bn** = log_softmax(B/3)(wBA 0.7109, `analysis_v21/H54_cqerr/cq_base.py`). Cq(0.7302)는 참고로만 적고 판정에 안 씀(q38r은 LB에서 덮개 0 — v21-H75).
- 자원(승인): 서버 CPU ≤ 2h, `nice -n 10`, 스레드 2, GPU 0, 제출 0. 외부 가중치: 없음(새로 내려받지 않음). 이미 디스크에 있는 임베딩 둘 — StyleDistance(v14-H1 `out/v14/H1/se_emb.npz`, rev b7df5f0b…, CPU 620 s/2,699행) · all-MiniLM-L6-v2(v14-H23, commit 1110a243…) — 과 V1 GLM 흔적(H29 teddy, CC BY 4.0) · Qwen3-8B-Base 흔적(H53 PC 우리 계산).

## 0. 카드별 첫 줄 (R84 (a) E × p · (b) 검정력 = 기대 대리 Δ / 대리 2SD)
모두 CPU 카드라 R84 Kaggle 줄은 해당 없음(서버 CPU만, Kaggle 시간 0). 대리 2SD는 바뀐 행 약 60(f ≈ 0.022)일 때 2√(f/2,699) ≈ 0.0057로 잡음.

| 카드 | 한 줄 | (a) E × p | (b) 검정력 |
|---|---|---|---|
| R2f-01 | 형제 없는 '배운 prompt 중화'(learned PN) 잔차 → 무리 안 LR head | +0.003 × 0.12 = +0.00036 | 기대 +0.004 / 0.006 ≈ 0.7 |
| R2f-03 | 덮개 칸(V1 덮개 × 낮은 확신 25 %)마다 (T, w) | +0.0015 × 0.20 = +0.0003 | +0.003 / 0.006 = 0.5 |
| R2f-05 | 아는 것 밀도 12열 → GPT 등급 · Claude 등급 head | +0.002 × 0.12 = +0.00024 | +0.003 / 0.006 = 0.5 |
| R2f-08 | fable ↔ GLM 짝: GLM 흔적 ÷ Qwen3-8B 흔적 우도 비 | +0.002 × 0.12 = +0.00024 | +0.002 / 0.004 = 0.5 |
| R1f-01 | 호스트 train만으로 맞춘 글꼴 Bernoulli 우도 항 | +0.002 × 0.35 = +0.0007 | +0.0035 / 0.004 ≈ 0.9 |
| R1f-03 | twin을 되찾은 묶음 크기 ≥ k일 때만 | +0.002 × 0.20 = +0.0004 | (H71 틀 크기 0.005 ~ 0.019) / 0.009 ≈ 0.3 ~ 0.5 |
| R2f-04 | Kimi 흔적 저엔트로피 게이팅 | — | **재지 않음**: H35 · H58 `out.tsv`는 토큰 logp만 있고 문맥 엔트로피가 없음(Glo 계산 불가) → 카드 규칙대로 'Kimi 셀 흔적 저장 패치(엔트로피 열)'만 result에 적고 끝냄 |

## 1. 공통 판정 (결과 전 고정, S1 브리프)
- **전체 train 대리**: Bn(2,699행) 위 후보 항을 H62 `nested`(격자 0 ~ 3 / 0.05, fold k 밖 행 argmax wBA로 w, 동률이면 작은 w)로 더함 → `judge_h20.paired`(prompt 묶음 bootstrap 95 %, 고침 · 망침, 2SD = 2√(f/N)).
- **R79 세 틀**: H60 `grpframe.make_frame`의 F1 · Q04 · D13(반복 각 5, H71과 같은 씨앗). 틀 바탕 = H71 기준 쌓기 S0 = Bn + twin T + gauss G(H71 `proxy_h71.py` 식 그대로), 결정 = Av734tp 셀 24 `decide_scores`(Sinkhorn 0.30 · ρ 0.35) 원문. 후보 = S0 + (전체 train nested에서 정한 fold별 w) × 항(행의 fold), 다시 맞추지 않음. 평가 `proxy_all.paired2`. 참고로 FULL 틀(1회)도 적음(판정 밖).
- **PASS(카드마다)** = 카드 관문(아래) ∧ 전체 train **Δ ≥ 2SD ∧ 95 % 아래 > 0** ∧ **F1 · Q04 · D13 세 틀 Δ 모두 > 0**. 하나라도 빠지면 FAIL(묶음 후보 아님). 전체 train 0 < Δ < 2SD ∧ 세 틀 > 0이면 '묶음'으로 적음(R74 재료, 단독 판 없음).
- **R75**: 각 카드의 바뀐 행(전체 train 결정 기준) < 20이면 NO_LEVER(FAIL).
- 둘 이상 PASS면 R74 합친 대리: 합친 Δ ≥ max 단독 + 2SD ∧ 아래 > 0(같은 순서: R1f-01 → R2f-05 → R2f-01 → R2f-08 → R2f-03 → R1f-03).
- 결과 뒤 문턱 · 바탕을 고치지 않음(R55). 코드 일치 탐침(K0: Bn wBA 0.7109, H71 base 틀 BA 재현)만 고칠 수 있고 고치면 커밋에 밝힘.

## 2. 카드별 설계 · 관문

### R2f-01 learned PN (형제 글 test에 안 씀)
- 공간 f = **StyleDistance 768(주)**, MiniLM 384(참고). 회귀기 g: ridge(α 10, 표준화) f_i → 같은 prompt 다른 17글 평균 f(자기 뺀 형제 평균 = '내용 몫'). g는 prompt 5 fold(B0 분할)로 교차 맞춤, 모든 행의 ĝ(f_i)는 fold 밖 예측(라벨 안 씀). 잔차 r_i = f_i − ĝ(f_i).
- head: 무리마다(gpt 5 · gemini 4 · claude 5 · glm 2) 표준화 + 다항 LR(C 0.5)을 fold k 밖 무리 행으로 맞춰 fold k 행 전부에 그 무리 열 log-prob(다른 열 0) → 항. Qwen · Kimi는 항 0.
- 관문: (1) g의 fold 밖 R²(전 차원, 표적 = 형제 평균) ≥ 0.5. (2) 공통 판정. 참고(판정 밖): 같은 head를 원 f에 건 판(PN 없음)과의 차.
- 닫힌 길과 다른 점(R73): H19 rcc(묶음 상대 LR, LB 0.728) · H14 E2(LB −0.020) · H27 · R2-11 LEACE와 달리 test 형제 · 묶음을 전혀 안 씀(글 하나 → 회귀기). v14-H1 StyleDistance LR 분기는 원 f(중화 없음), v11 바탕.

### R2f-03 덮개 칸별 (T, w)
- 칸: c_V1 = Bn GLM 두 열 질량 큰 순 24.7 %(H64 7단계 덮개 규칙) × c_lo = Bn 1·2위 차 낮은 25 %(A q38r 고르기 규칙; Bn 판에선 q38r 0이라 '낮은 확신 고른 행' 칸) → 4칸.
- 변형: Z = Bn / T_c + (w_c − 1) · d_lum[c_V1 행], d_lum = H38 `p0a.vs.compute_hybrid_delta`(Bn, ll_lum160) V1 몫(H64처럼 Bn에 이미 든 것으로 봄; 덮개 0.247 < 0.30이라 ramp 항 0). T ∈ {0.6, 0.8, 1, 1.25, 1.6}, w ∈ {0, 0.5, 1, 1.5, 2}(V1 칸만). fold k 밖 행에서 칸별 좌표 오르기 2바퀴로 고름(목표 = 그 행들 위 `decide_scores` wBA), fold k에 적용.
- 이 카드만 주 결정 = `decide_scores`(T는 Sinkhorn에서만 결정을 바꿈); argmax 판은 참고. 관문: 칸당 행 ≥ 150(작은 칸은 이웃 칸과 합침) ∧ fold 5개 중 4개 이상에서 fold Δ ≥ 0 ∧ 공통 판정.
- R73: R2c-06 FWLS · R2C-01 PIT · H64 · H69 쌓기는 덮개 지시자를 칸으로 안 씀; H54 K1 덮개 넓히기와 다름(덮개는 그대로, 무게 · 온도만).

### R2f-05 아는 것 밀도 12열
- 열(100단어당 또는 비율; spaCy · wordfreq가 없어 정규식 + Open Pool 단어 빈도 표로 대신): 문장 첫머리 아닌 대문자 단어 · 그 고유 수 비 · 대문자 약어 · 숫자 · 4자리 연도 · 달 이름 · 단위/%/$ · 희귀어(pool 백만당 < 1) · pool에 없는 단어 · 내용어 평균 log 빈도 · 앞 100단어 TTR · 평균 단어 길이. 빈도 표 = Open Pool 판 20 글 전체 단어 수(라벨 안 씀, 서버 안).
- 관문 (i) 12열만, prompt fold 밖 LR: sol/terra/luna 3-way BA > 0.40 ∧ opus-5/sonnet-5 AUC > 0.58. (i) FAIL이면 카드 FAIL((ii)는 참고로만 적음).
- (ii) head: GPT 등급 3-way(luna · sol · terra) · Claude 등급 2-way(opus-5 · sonnet-5) LR(C 0.5) log-prob을 그 열에만 → 공통 판정 ∧ 고침 > 망침 × 1.3.
- R73: R2e-05(세대 축) · R2d-08(아는 시점) · H17 M1 표면 · R2d-09 · K14 Biber에 개체 · 희귀어 밀도 없음(grep '고유명사 · 개체 밀도 · IKP' v20 · v21 0건).

### R2f-08 GLM ÷ 다른 가족 기준 우도 비 (흔적 있음 → 잼)
- 흔적: V1 GLM-5.3 · GLM-5.3-Flash 토큰 logp(H29 teddy `*_prefix_scores.npz`, 앞 160토큰) · Qwen3-8B-Base 토큰 lp(H53 `renyi_qwen3_8b_train.npz`, 앞 160토큰). 열 4: 평균 lp(glm) − 평균 lp(qwen), flash − qwen, 25 % 분위 lp 차 둘.
- 덮개 행 = R2f-03의 c_V1(Bn GLM 질량 24.7 %). 관문 (i): 덮개 ∧ y ∈ {fable, glm-5.3, glm-flash} 행에서 fable 대 GLM 둘 AUC: LR([s_V1, 4열]) fold 밖 ≥ s_V1 단독 + 0.03, s_V1 = ll_lum160[fable] − logsumexp(ll_lum160[GLM 둘]). (ii) 3-way LR(4열, y ∈ 셋 행으로 fold 밖 맞춤) log-prob을 덮개 행의 그 세 열에만 → 공통 판정 ∧ 고침 > 망침 × 1.3.
- R73: R2-09 Binoculars(같은 가족 base/instruct, 전 무리)와 다름; H43 짝 n-gram · H53 Q(Qwen 단독 Rényi, 기각)와 다른 신호(두 가족 비, 짝 하나).

### R1f-01 글꼴 Bernoulli 우도 (S1 덧붙임)
- 이진 8열: 곧은 `'` · 굽은 `’‘` · 곧은 `"` · 굽은 `“”` · 띄운 긴 대시 ` — ` · 붙은 긴 대시(`—` 있고 ` — ` 아닌 곳) · en dash `–` · 쌍점 `:`. fold k 밖 train 행만으로 클래스별 Laplace(α 1) Bernoulli 표 → 항 = 클래스 로그우도 합(행마다 클래스 평균 뺌).
- **A 글꼴 거부 규칙 셋(셀 34: 띄운 긴 대시 허용 4모델 밖 · 굽은 따옴표 Claude/GLM · 긴 대시 Gemini)을 기준 · 후보 두 판에 똑같이 걸고**(위반 열 가림 뒤 argmax; 틀에서는 decide_scores 뒤 위반 행만 가린 확률 argmax — 셀 34 순서) 잼 → A 규칙과 겹치는 몫은 이득으로 안 셈. 주 = 8열 18-way. 참고: 무리 안 제한판(무리 안 평균 뺌) · A 규칙 밖 4열(곧은 `'` · 곧은 `"` · en dash · 쌍점)판.
- 관문: R75' 곧은 `'` ∧ (Bn + 거부) 예측 ∈ {luna, sol} 행 ≥ 10(참 라벨 분포 적음) ∧ 공통 판정 ∧ 고침 > 망침 × 1.5(카드 문턱).
- R73: H17 문체 head는 adisak(pool 성격) 자료로 맞춤; 호스트 train만의 글꼴 표 · GPT 곧은 따옴표 규칙은 v20 · v21 grep 0건.

### R1f-03 twin 크기 gate (S1 덧붙임)
- H71 틀 식 그대로, twin 항의 행 조건만 `size ≥ 2` → `size ≥ k`, k ∈ {3, 4, 6}. 틀마다 fold 밖(그 틀 반복 합친 채점 행 중 fold ≠ f) S0 결정 wBA가 가장 큰 k를 골라 fold f 행에 씀(nested).
- 이 카드는 묶음이 있어야 뜻이 있어 전체 train(SINGLE) 판정이 없음 → 대신 **세 틀 모두 Δ > 0 ∧ 둘 이상 Δ ≥ +1SD(카드 문턱) ∧ 세 틀 이은 판(묶음 = 틀 · 반복 · prompt) Δ ≥ 2SD ∧ 아래 > 0**, R75 = 어느 틀이든 바뀐 행 ≥ 20. FAIL이면 twin 갈래를 닫음(카드 문구).
- R73: H71(twin 전부 끔, 관문 FAIL 1/3)과 달리 큰 묶음 이득은 남김; 크기 gate는 v20 · v21 grep 0건(hypotheses_v21 H78 줄 하나뿐).

## 3. 순서 · 시간
1. `h78.py terms`(서버 CPU 2스레드, 약 15분 추정): 카드 항 · 관문 · 전체 train 판정 · fold w → `out/v21/H78/terms.npz`, `logs/terms_h78.json`.
2. `h78.py frames`(약 30분 추정, H71 D13 반복당 5 ~ 7분): F1 · Q04 · D13 × 5(+ FULL 1)에서 모든 카드 한 번에 → `logs/frames_h78.json`, 끝에 '판정 입력' 줄.
3. smoke(1코어 · 5분 안)는 직접, 1 · 2는 expq(requester_dispatch = ctx_b0eba209e5ef).
4. PASS 카드가 있으면 A 사본 단계(CPU 셀, Kaggle 시간 0) 길을 result에 설계(빌드 · 제출은 S1). PASS 0이면 그 줄 생략.

R73 grep 근거: hypotheses_v21 `d212aff` · hypotheses_v20 `0332a12`, 패턴 'PN · prompt 평균 · 중화'(R2C-02 교란 뉴런 중화 · 이 H78 줄뿐) · '덮개 칸 · missing'(H78 줄뿐) · '고유명사 · 개체 밀도 · IKP'(0) · '곧은 · straight'(0) · 'twin 크기 gate'(H78 줄뿐) · 'Binoculars · 기준 LM'(0). 닫힌 길 H19 · H39 · H46 · H53 · H64 · H69와 다른 점은 카드별 칸에 적음(H39 · H46 = H19 셀 head 자료 바꾸기, 이번 카드는 H19 셀을 안 씀; H53 Glo는 V1 흔적 게이팅, R2f-08은 가족 비; H64 · H69 쌓기는 R2f-03의 칸 없는 판).
