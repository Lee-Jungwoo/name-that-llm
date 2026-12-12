# v21-H40 design: 토큰 흔적 재활용 — R2B-02 witness · R2B-03 고엔트로피 게이팅 + 위치 궤적 · R2B-05 BiScope (결과 전 커밋)

- T1 task_05654c457651, dispatch ctx_63026b4449bf, S1 12-13 06:5x. 근거: `out/orchestration/research/R2_papers_agy_20261213-0644.md` R2B-02 · R2B-03 · R2B-05.
- 기준(R18): v21 = Av734p20(LB 0.734). 대리 기준 = H38 결과(`a6f5c90`)의 교훈대로 **A와 같은 115열 머리 + lumibee 맞춤 팔(lum, A 지금 꼴)**.
- **R75(레버 켜짐, 결과 전 확인)**: A V1은 켜져 있습니다(ll_model.json W 1.5 · α 0.55 · `max_text_tokens` 160, 셀 30 · 31). H38 `ll_lum160.npy`로 센 대리: **덮개 0.247(A 실제 계획)에서 291 / 667행 결정이 바뀌고 BA +0.0467**, 덮개 0.40에서 318 / 1,080행 · +0.0478. CLM(셀 37)은 sanpier GPT 4-tag head를 GPT 답 행에 `+0.5 log p_head`로 씁니다(H12 design: 오프라인 18-way +0.0067). CLM 토큰 흔적(lp (4, T))은 서버에 저장된 것이 없어 카드 1 · 2는 V1 흔적만 씁니다.
- 외부 가중치: 카드 1 · 2 없음(teddybrown414 `glm53-user-prefix-likelihood-ntl-train` v1 흔적, CC BY 4.0, H29에서 받은 것 · lumibee `ntl-prefixb-full-115` CC0 · kirilltym 모듈 Apache 2.0). 카드 3 `Qwen/Qwen3-8B-Base`(HF 공식, Apache 2.0, PC에 있는 판; 없으면 main 받기). 알고리즘은 논문 수식 직접 구현(AdaDetectGPT MIT · BiScope CC-BY-SA 코드 복사 없음).

## R73 닫힌 길과 다른 점(숫자)
| 닫힌 카드 | 무엇을 더했나 | 결과 | H40과 다른 점 |
|---|---|---|---|
| v21-H9 F1 | 다른 열린 LM(Gemma-4-12B · Qwen3-8B/4B · Qwen3.5-2B · Llama-8B) 글 단위 우도 통계 | −0.0026 ~ +0.0011 FAIL | **새 우도 원천 없음**. 이미 A에서 +0.0467을 내는 V1 GLM 흔적의 요약 함수만 바꿈 |
| v21-H10 | Qwen3-8B-Base 글 단위 순방향 통계 12열 | −0.0041(2SD 0.0133) | 카드 3은 같은 순전파에서 **역방향 CE 10열**(입력 토큰 재생 확률)을 더하고, 판정을 B − F(역방향 몫)로 함 |
| v21-H28 | 같은 회사 열린 모델 우도 비(무리 안) | −0.0004 ~ −0.0030 | 위와 같음(새 원천 아님) |
| v21-H32 K4 | ICL 조건부 우도 | −0.0093 | 위와 같음 |
| v21-H38 | V1 읽기 캡 160 → 384 | +0.0022 < 2SD | 캡 · 덮개 · GPU 그대로, 열만 더함 |
- 115열에 이미 있는 것: 고정 문턱 게이팅 `h > 1.5`(lp_hi_ent · z_hi_ent · dlp_hi_ent 등 9열), head32 / tail32 · first / second(반 나눔), z 분위수 3 · dlp 분위수 5 · lp 분위수 6. **새 것**: (W) 6개 토큰 변수의 고정 매듭 단조 램프 8기저 글 평균 48열 = 학습된 witness의 선형 꼴(분위수보다 촘촘한 경험 CDF + 머리가 가중치를 학습), (G) **글마다 상대 상위 20 %** 엔트로피 게이팅(문턱 고정 아님) · 위치 5칸 정류 궤적 · UID 분산비 30열. 겹침이 커서 기대 이득은 작습니다(추정 +0.000 ~ +0.003).

## 카드 1 · 2 (서버 CPU, `p0.py`, nice 10 · 1 스레드 × 2 프로세스)
- 대리 틀 = H38 p0a.py 그대로(A 근사 OOF mean3 base BA 0.6402, B0 5 fold, A `fit_and_predict_pb115` 머리 LR C 0.025 55 % + LGBM 셋 45 %, `compute_hybrid_delta` W 1.5 · entropy_ref 0.5692 · α 0.55 + ramp, GLM 질량 순서).
- 팔(맞춤 = lumibee 115 + 새 열, 읽기 = teddy 160캡 115 + 새 열; 새 열은 맞춤 · 읽기 모두 teddy 160캡 흔적 — test가 160캡으로 읽으므로):
  - `lum`(A 지금 꼴, 대조) · `W`(+48) · `Wsh`(W 행 섞음 seed 1) · `Ghi`(+30) · `Glo`(같은 30열이지만 게이팅을 **하위 20 %** 엔트로피로, 궤적 · UID는 같음) · `Gsh`(Ghi 행 섞음) · `WG`(+78, 참고).
- witness 매듭: train 전체 토큰의 분위수 2 % ~ 98 % 9점(라벨 안 씀, `logs/witness_knots.json`에 고정 → test도 같은 매듭).
- **주 판정 덮개 = 0.247(A 실제 V1 계획, H38 덧붙임 2)**, 참고 0.40.
- **문턱(결과 전)**:
  - R2B-02 PASS = Δ(W − lum) ≥ 2SD ∧ 묶음 bootstrap 95 % 아래 > 0 ∧ Δ(Wsh − lum) ≤ 0.
  - R2B-03 PASS = Δ(Ghi − lum) ≥ 2SD ∧ 아래 > 0 ∧ Δ(Gsh − lum) ≤ 0 ∧ Δ(Ghi − Glo) > 0(고엔트로피 게이팅이 저엔트로피보다 나아야 함).
  - 판정 제안: PASS ∧ Δ ≥ +0.007 → 채택 후보 / PASS ∧ Δ < 0.007 → 묶음 후보 / FAIL ∧ Δ > 0 → 묶음(약) / Δ ≤ 0 → 기각.
  - 2SD = 2√(f / 2699), f = 두 팔 답이 다른 행 비율(H38과 같은 `paired`).
- 시간 장부(R43): test 4,000행 × 160토큰 × 2모델 특징 셈 CPU 약 15초(train 2,699행 9.9초 실측), GPU 0. V1 덮개 0.247 그대로(≥ 20 %).
- 예산: 팔 7 × 5 fold(H38 팔당 약 3분) ≈ 25분, 두 프로세스. 전체 CPU < 40분.

## 카드 3 R2B-05 BiScope (설계 · PC 스크립트만, 띄우기는 S1)
- 가설 한 줄: 인과 LM이 위치 t에서 **방금 읽은 입력 토큰 x_t(와 x_{t−1})를 다시 내놓을 확률**(역방향 암기 CE)은 순방향 우도와 다른, 모델별 복사 · 반복 습관 신호입니다.
- 바꾸는 요소 하나: 같은 `log_softmax`에서 gather 2줄(`pc/lik_bi.py` 주석 "BiScope 줄 1 · 2").
  - A의 `clm_member.py` 79행에 붙일 때(P0 PASS 뒤, 판 짓기 단계): `ls = torch.log_softmax(...)` 를 변수로 꺼내고 `fw = ls.gather(-1, tg[...])`(지금 것) 옆에 `bw = ls.gather(-1, x_in[...])`(입력 토큰 ids[t])를 더해 rows별로 돌려줌. 추가 순전파 0, CH 덩어리당 gather 1회.
- P0(PC 3060, `pc/run_pc.sh`): Qwen3-8B-Base NF4, train 2,699행, max_tok 512, bs 8(H10과 같은 읽기) → 22열(H10 순방향 12 + 역방향 10). H10 실측 26.7분 · GPU 12.6 GiB → 상한 timeout 40분. df < 70 % 확인 · smoke 16행 먼저. PC는 R2-03이 08:4x까지 쓰므로 S1이 그 뒤 띄움.
- 판정(`judge_bi.py`, 이 커밋에 고정; H10 judge 틀: A 근사 OOF 18열 + 특징 → GroupKFold C 고름 LR, B0 5 fold): 팔 ctrl · F(+fwd12, H10 재현) · B(+fwd12 + bwd10) · Bo(+bwd10) · Bsh(bwd 섞음).
  - **PASS = Δ(B − ctrl) ≥ max(0.004, 2SD) ∧ 아래 > 0 ∧ Δ(B − F) > 0 ∧ Δ(Bsh − F) ≤ 0**. 판정 제안 사다리는 카드 1 · 2와 같음.
  - 참고: GPT 4-tag 정답률(팔별), F는 H10 −0.0041의 재현 확인.
- PASS면 다음: sanpier CLM 어댑터 위 역방향 열(clm_member 2줄) → A_w 흉내(H12 틀).
- 사전 기대(추정): H10에서 같은 모델 순방향이 −0.0041이었으므로 p 약 0.15.

## 삭제
- 카드 1 · 2: 팔 ll(`logs/ll_*.npy`, 각 0.4 MB)과 특징 npy는 커밋하지 않고 판정 뒤 지움(재현 가능, `p0.py feats` 10초). judge.json · verdict_line · witness_knots는 남김.
- 카드 3: PC smoke npz는 스크립트가 지움. 베이스 16GB는 다음 카드가 쓰지 않으면 S1 판단.
