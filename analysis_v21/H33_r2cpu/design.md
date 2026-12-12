# v21-H33 design: R2 agy CPU 카드 둘 — R2-01 gauss v2 · R2-02 전 무리 탈어휘 문체 LM (결과 전 커밋)

**R75 확인 줄**:
- R2-01: Av734p20 셀 12 `gauss.py` 활성(q14v5 0.70 · q8v5 0.44). H16 P0에서 in-sample → OOF 맞춤이 바꾼 쌓기 행은 고침 8 / 망침 1(25판), H25 틀에서 19 / 22. 무게가 0이 아니고 결정을 바꾸는 단계입니다.
- R2-02: Av734p20 셀 35 `gpt_writing_style` 활성(GPT-5.6 세 클래스만, Dirichlet-16). 셀 35는 Claude · Gemini · GLM에는 무게 0(없음)입니다. 이 카드는 그 빈 무리에 새 칸을 더합니다. 기존 H19 셀(rcc, W 0.25, P2 바뀜 GPT 8.1 % · Claude 3.4 % · Gemini 2.3 % · GLM 13.7 %)에 head 하나를 더하는 꼴입니다.

**R73 grep 줄**(HEAD adc191a, `kneser|ppm|compression|압축|문체 LM|writing_style`):
- v14-H15 "라벨별 문자 LM(보간 KN, 차수 6)" **기각**(EXPERIMENTS 3764행; Open Pool 230,950행, 18라벨 분기 단독 BA 0.337, 부 셀 쌍 AUC 0.64). → R2-02의 **바이트/문자 6-gram PPMd 갈래는 같은 길이라 재지 않습니다.** 이 카드는 내용어를 지운 토큰 4-gram MKN만 재고, 18-way 분기가 아니라 A 위 무리 안 결정에만 씁니다.
- v21-H17 · H19 · H26: 판별형 bag-of-n-gram(TF-IDF + SGD/LR), 순서 무시. 이 카드는 생성형 순차 LM(문맥 3토큰 조건부 확률).
- v21-H16 카드 3 · H18 · H25 · H20 · H23: gauss 수학(선형 LW 가우시안)은 그대로, 입력만 in-sample → OOF. R2-01은 수학(Tukey · L2 · 비선형 축소 · Student-t)을 바꿉니다.

**R76 줄**: 외부 산출물을 A 로더에 넣지 않습니다(가중치 · GGUF 없음). R2-02의 외부 자료는 이미 서버에 있는 판입니다(아래 표). LB 길로 갈 때 `.npz` 통계표 머리(형식 문자열 · 클래스 순서 · 어휘 크기)를 셀 35 `load_weights`와 같은 꼴로 검사합니다.

- 2026-12-13 05:3x KST. T1 v21-H33(task_22b0dbe51ddd, dispatch ctx_7a0064df907a). 근거: `out/orchestration/research/R2_papers_agy_20261213-0516.md` R2-01 · R2-02.
- 비교 기준(R18): v21 = Av734p20(LB 0.734). 대리 기준 = B0 A 근사 OOF(`analysis_v20/H20_sibclm/judge_h20.py` `load_base`, L24 세 칸 평균, wBA 0.6402, 2,699행).
- 외부 가중치: 없음(알고리즘 자체 구현). 외부 자료(R2-02만):

| 자료 | slug · 올린 이 | 라이선스 | 판 |
|---|---|---|---|
| adisak | `adisak/name-that-llm-generated-passages-18-models` | CC BY 4.0 | 우리 사본 `out/v20/H18/ds/rows_h18_adisak.parquet`(sha256는 result에) |
| Open Pool 판 22 | `crtproduction/name-that-llm-open-pool` | CC BY-SA 4.0 | `out/v20/T/pool22/ntl_open_pool.parquet`(sha256는 result에) |

## R2-02. 전 무리 탈어휘 Modified Kneser-Ney 문체 LM

### 1. 가설 · 바꾸는 요소
- 가설: 내용어를 지운 토큰열(기능어 · 구두점 · 마크다운 기호 · 단어 꼴 · 숫자 꼴 · 줄바꿈)의 클래스별 생성 확률은 A가 무리 안에서 틀린 행(GPT 203 · Gemini 185 · Claude 121 · GLM 89)을 일부 가릅니다. H17/H19의 순서 없는 n-gram head가 못 잡는 순차 신호입니다.
- 바꾸는 요소 하나: 무리 안 결정의 head 신호 = MKN 4-gram LM 점수.

### 2. LM (`lm_mkn.py`)
- 토큰화: 셀 35 `sequence`와 같은 규칙(NFKC, 같은 정규식, `PARAGRAPH` · `NEWLINE` · `NUMBER_k`(k ≤ 5) · 어휘 밖 글자 단어 → `WORD_{shape}_{size}` · 어휘 밖 기호 → `SYMBOL`).
  - 어휘: LM 학습 글 전체에서 문서 빈도 상위 600 소문자 글자 단어 + 상위 120 기호 + 특수 토큰. ≤ 1,023(RADIX 1024). 상위 600은 대부분 기능어입니다(목록은 결과 json에 남김).
- 모형: 보간 **Modified Kneser-Ney 4-gram**(Chen & Goodman; 차수마다 D1 · D2 · D3+를 count-of-counts로; 최고 차수는 원 횟수, 아래 차수는 이어짐 횟수; 1-gram은 균등과 보간). 글 앞은 BOS(0)로 채움. 클래스마다 따로 맞춥니다.
- 학습 글(외부만, train 0행 → fold 교차 없음): H26 `load_sources` 규칙 그대로 옮김 = adisak + 판 22 정리판(flag_kb_proxy_after_ruling · flag_train_prompt_regen · served-model 불일치 · claude-fable-5 × abdullah1afify · 저장 max_cos_train ≥ 0.3 · train/test/adisak/strict 키 겹침 · 키 중복을 뺌), **ystsuji codex · claude_code 행 뺌**(R52 기본). 클래스마다 상한 12,000(adisak 먼저, 나머지 시드 0). 대상 클래스는 네 무리 16개.
- 점수: 행 i · 클래스 c마다 토큰당 평균 로그 확률 `m[i, c]`.

### 3. 대리 · 결정 (H17 꼴, `measure_h33lm.py`)
- 주 입력 **L1 단독(H17 꼴)**: 무리 F ∈ {GPT 5, Claude 5, Gemini 4, GLM 2}. A argmax가 F인 행만 `argmax_{c∈F} logA[c] + 0.5·log p_head[c]`. 무리 · fold마다 바뀐 비율 > 0.25면 그 칸 건너뜀.
  - head = `judge_h20.fit_head`(StandardScaler + 다항 LR, C는 prompt 묶음 5-fold logloss). X = 그 무리 클래스의 `m[i, c] − 무리 안 평균`(k열). B0 fold k마다 fold 밖 · 정답이 F인 train 행으로 맞춤.
- **L2 합친(R74)**: check_h19 P1 틀 그대로(배포 h19 head, fold마다 rt head, adisak 확률 = h19_ref, m3 묶음, W 0.25, MAXCH 0.25)에 무리마다 `+ 0.25·log p_lm` 한 항을 더합니다(p_lm = L1과 같은 fold 밖 head). h19core.decide를 고치지 않고 사본에 한 항만 더합니다.
  - 코드 일치 관문 K0: 같은 사본에서 LM 항을 끄면 H19 P1 Δ +0.0115 ± 0.001이어야 합니다(아니면 중단).
- 참고(판정 아님): L1 원 점수 판 `logA[F] + 0.25·z`(z = 토큰 로그 확률 합/√n, 무리 안 중심화 — 카드 식), L1 W 0.25 · 1.0, 무리별 고침 · 망침, head 단독 무리 안 BA.
- 짝 차이 = `judge_h20.paired`(prompt 묶음 bootstrap 2,000), 2 SD = 2√(f/2699).

### 4. 판정 (결과 전 숫자)
- 자기 대조(같은 실행): (a) W = 0 → Δ ≡ 0(아니면 중단). (b) head 맞춤 행의 X를 무리 안에서 뒤섞은 판 → Δ_shuf.
- **L1 단독**: PASS = Δ ≥ max(+0.008, 2 SD) ∧ 95 % 구간 아래 > 0 ∧ 고침 > 1.3 × 망침 ∧ Δ − Δ_shuf ≥ 2 SD ∧ (카드 조건) Gemini · Claude 무리 각각 고침 > 망침. 묶음 = 0 < Δ, PASS 아님. FAIL = Δ ≤ 0.
- **L2 합친(LB 길 판정)**: PASS = Δ(합친 vs A) ≥ T ∧ 구간 아래 > 0, **T = H19 단독 Δ(이 틀, K0 값) + 2 SD(합친 줄)**. 참고로 합친 vs H19 짝 Δ도 적습니다. Δ(합친) ≤ H19 단독이면 FAIL, 그 사이는 묶음입니다.
- PASS 뒤 LB 길: H19 셀 B(`ntl-v21-h19-av734rcc` 꼴)에 LM `.npz`(≤ 30 MB, 클래스 16 × 차수 4 표) + head 계수를 더하는 판(GPU 0, 채점 CPU < 30 s 추정). 빌드 · 제출은 S1이 정합니다.

### 5. 자원
- 서버 CPU ≤ 35분(`nice -n 10`, OMP 2). GPU 0, 제출 0, 받기 0. 산출 `out/v21/H33/`(LM npz · 점수 npz · json), 로그 `analysis_v21/H33_r2cpu/logs/`.

## R2-01. gauss.py v2 (Tukey · L2 · 비선형 축소 · Student-t, 다중 백본 공동)

### 1. 가설 · 바꾸는 요소
- 가설: A gauss 머리의 선형 LW 가우시안 대신 무거운 꼬리 기하로 맞추면 무리 안 판단이 오릅니다.
- 바꾸는 요소: gauss 수학 하나. 셀 24 CFG · T 3 · W_G 0.073(q8v5 몫) · Zte 경로는 그대로.
- v2 판 하나만 미리 정합니다(nested 고르기 없음, 갈림길 줄이기):
  - 특징: `sign(x)|x|^0.5` → 행 L2 정규화 → 기존 wpca 128.
  - Se · Sp 축소: LW 대신 **해석적 비선형 축소**(Ledoit-Wolf 2020, 고유값 커널 식).
  - 우도: singleton · EM 경로의 `−½Σr²/(1+λ)`를 Student-t ν = 10 `−(ν+d)/2·log(1 + Σr²/(1+λ)/ν)`로. exact 경로(n_exact 5 묶음 joint 표)는 가우시안 그대로 둡니다(차이로 기록).
  - 공동(q14v5 특징이 있을 때만): q8v5 · q14v5 wpca 128씩 이어 붙인 256-d 하나로 2-way 맞춤. 무게는 두 칸 무게 합(0.073 + q14 몫).
- 맞춤 입력은 OOF 특징(H16 카드 3 꼴)입니다.

### 2. 틀 둘 (작업 지시: 틀마다 어긋남, H16 +0.0032 STABLE vs H25 −0.0003)
- **F1 H16 틀**(`gauss_oof.py` 꼴): B0 fold k마다 fold 밖으로 맞춤, fold 안 m = 3 표본 × 5번(RandomState 200 + r).
- **F2 H25 틀**(`gauss_frame.py` · `proxy_all.py` 꼴): 반복 20 × 프롬프트 150 × 3행 = 9,000행, 프롬프트 군집 bootstrap, 2 SD = max(paired, 2 × bootstrap SD).
- 기준 = A가 배포하는 in-sample LW fit. 후보 = v2 OOF fit. 참고 = v2 vs OOF LW(H18 판) — 수학만의 몫.
- 관문 K0: 특징 × heads plain argmax와 저장된 q8v5 B0 OOF 일치 ≥ 0.97(H16과 같음).

### 3. 판정 (결과 전)
- **PASS = 두 틀 모두** 쌓기 Δ ≥ max(+0.004, 2 SD) ∧ 95 % 구간 아래 > 0 ∧ 고침 > 1.5 × 망침.
- 한 틀만 통과 = 묶음(틀 의존, LB 길 없음). 두 틀 모두 Δ ≤ 0 = FAIL. K0 FAIL = 중단.

### 4. 자원 · 막힘
- 특징이 서버 · PC 어디에도 없습니다(H16 run_pc3 · H25 run_pc25가 지움; H21 q14 특징은 안 만듦). 다시 뽑으려면 PC 3060 GPU가 듭니다: q8v5 6벌 약 21분, q14v5 약 35분(추정).
- 이 카드의 승인은 GPU 0입니다. S1에 결정 요청을 보냈습니다(msg_352057dea0ac). **답이 없을 때 기본값: GPU 안 씀 → R2-01은 코드와 가짜 특징 smoke만 하고 미결(예산 부족)로 보고.**
- CPU: 맞춤 · 점수 약 10분(추정), 서버 `nice -n 10`.

## 덧붙임 (05:4x, R2-01 결과 전 · R2-01 특징 없음; R2-02 full 런 결과 전)
- R2-01 Student-t 범위 고침: 두 틀 모두 m = 3 묶음이라 n_exact 5 아래 **exact 경로만** 탑니다. exact를 가우시안으로 두면 Student-t가 아무 일도 안 합니다. 그래서 exact 표에도 적용합니다.
  - 가우시안 exact 표 `Q(c) = −½·q(c)`는 P_g를 적분한 공동 이차형식 q(c)입니다(행렬 I − γ11ᵀ). 이것을 다변량 t `Q_t(c) = −(ν + n·d)/2 · log(1 + q(c)/ν)`(ν 10)로 바꿉니다. log det는 c와 무관해 뺍니다.
  - singleton · EM 경로도 같은 꼴로 바꿉니다. T 3 · W_G 0.073은 그대로입니다.
- R2-01 Sp 비선형 축소: fold 밖 프롬프트 수(G − 1 ≈ 119)가 d = 128보다 작습니다. 그래서 LW 2020 해석적 비선형 축소의 p > n 갈래를 씁니다. Sp = NL(Pc) − mean(1/n_g)·Se_NL입니다. 음의 고유값은 기존 lam_floor가 자릅니다.
- 문턱 · 틀 · 기준은 바꾸지 않습니다.
