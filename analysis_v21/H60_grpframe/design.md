# v21-H60 design: 묶음 구조 대리 틀 고치기(R1d-09 k = 2 부분 묶음) · 이웃 밀도 게이트(R1d-02) — 결과 전 커밋

- 2026-12-13 12:5x KST. T1 v21-H60(task_77e9ab6926cb, dispatch ctx_6d8799424293). 근거: `out/orchestration/research/R1_kaggle_public_20261213-1245.md` R1d-09 · R1d-02.
- 비교 기준(R18): v21 = Av734p20(LB 0.734). 대리 바탕은 **R78 Bn = log_softmax(B/3)**(`analysis_v21/H24_colab/atlas_base.base()`, BA 0.7109). q38(H37 59782111) LB가 아직 없어 Cq가 아니라 Bn이 주 바탕입니다. 참고 바탕 LA(`judge_h20.load_base`, B0 A 근사)도 적지만 판정에 쓰지 않습니다.
- 외부 가중치: 없음. 외부 자료: Open Pool v20(`data/open-pool/ntl_open_pool.parquet`, 231,036행, 이미 A 입력; 출처별 라이선스는 `source_license` 열, train 근접 행은 이미 걸러짐 max_cos_train ≤ 0.3)의 **글만** D13 틀의 밀도 채우개로 씁니다. 공개 노트북 kiyotomokuroda/name-that-llm-prompt-residuals-on-cpu(CC BY-SA 4.0)의 네 상황 정의와 이웃 무게식만 읽어 옮깁니다(코드 실행 안 함).
- 자원: 서버 CPU ≤ 1.5h(`nice -n 10`, 2스레드, expq cpu). GPU 0, 제출 0.

## 0. R73 · R75 줄
- R73 grep(`hypotheses_v21.md`, 커밋 b7e0b87): 대리 틀 카드는 R1 2차 #11(묶음 크기 맞추기, S1 카드 안 됨)뿐. H50 재현기(F0 · F1 · Q 틀, 6153145)는 E2 부호를 **겹침을 일부러 만든 흉내 틀**로만 맞췄고 test 크기 · 밀도 틀은 아닙니다. 이웃 밀도 게이트는 닫힌 줄 없음(H27은 묶음 상대 특징, H45는 m = 1 온도, H50은 inj 스위치).
- R75(R1d-02): Av734tp 셀 24 · 25 gauss 묶음 적분 무게 q14v5 0.70 · q8v5 0.44(≠ 0). 바뀐 행 수는 결과에서 셉니다(아래 4장 R75 문턱, 결과 전).

## 1. 가설 · 바꾸는 요소
- **H60a(틀)**: test는 prompt당 1 ~ 3글(dev.to 상위 5, RohanExploit), A는 test 약 4,053행 전체에서 TF-IDF capped_agglo(thr 0.15, cap 18)로 묶음을 되찾습니다. train 대리를 **prompt당 k = 2(또는 1 ~ 3)글**로 줄이면 묶음 결정 카드(H14 E2)의 대리 부호가 LB(−0.020)와 같아진다.
- **H60b(R1d-02)**: gauss 묶음 적분 값을 행마다 이웃 밀도 w_i = √min(1, n_i / 3)로 줄이면(n_i = 되찾은 묶음 안 코사인 ≥ 0.12 이웃 수) 성긴 test에서 이득.
- 바꾸는 요소: (a) 대리 틀(표본 뽑기) 하나, (b) gauss 단계 안 무게 게이트 하나.

## 2. 틀 (`grpframe.py`, 행 = train 2,699행 B0 OOF, 150 prompt)
모든 틀은 표본 행을 뽑은 뒤 **그 판의 글만으로** A infer.py 설정 TF-IDF(sublinear, stop_words english, min_df 2, max_df 0.05) → `capped_agglo(cos, 18, 0.15)`로 묶음 G를 되찾습니다(SINGLE · Q 틀 빼고).

| 틀 | 뽑기 | 반복 |
|---|---|---|
| FULL | 2,699행 전체(kiyo "Full batch", H50 A_full) | 1 |
| UNEVEN | 라벨별 남김률 = linspace(0.28, 1, 18)를 반복마다 섞어 줌(kiyo "Uneven priors") | 5 |
| P19 | 행마다 확률 0.19로 남김(kiyo "Sparse batch", prompt당 평균 3.4) | 20 |
| SINGLE | 2,699행, 묶음 없음(모두 크기 1, kiyo "Single passage") | 1 |
| **K2** | prompt마다 무작위 2글(dev.to k = 2, 300행) | 20 |
| K13 | prompt마다 1 ~ 3글 균등(300행 안팎) | 20 |
| **D13** | K13 행 + Open Pool 채우개로 판 크기를 test N_te 4,053행에 맞춤. 채우개 = pool prompt를 무작위로 골라 prompt마다 1 ~ 3글(서로 다른 모델, 18 라벨 안). 채우개 행의 수치(Bn · 판독기 로짓 · rcc 특징)는 **같은 라벨의 train 행 하나**를 무작위로 빌려 씀(라벨 조건 bootstrap). 묶음 되찾기는 판 전체 글(train + pool)로. 채점은 train 행만 | 5 |
| F1 · Q04 | H50 재현기 `sample()` 그대로(R79 흉내 틀, 씨앗 200 ~ 204) | 5 |

- 반복 r의 씨앗 = `RandomState(600 + r)`(틀마다 같은 씨앗, 틀 이름 crc로 더함).
- 평가: 반복을 합친 행에서 Δ = wBA(후보) − wBA(기준), **2 SD = max(paired, 2 × prompt 군집 bootstrap SD)**(H25 `paired2` 그대로, 2,000번). 1 SD = 2 SD / 2.

## 3. 잴 판 (A 순서, 모두 같은 표본)
- 기준 S0 = Bn + Σ_n W_n · G_n. G_n = gauss 대역 머리(H50 재현기: `gauss.py` 셀 13 원문을 B0 OOF 판독기 로짓 q14v5 · q8v5에 fold 밖 fit, T1 = Tg = 3, cfg 셀 24). A `scores()`처럼 크기 1 행은 singleton 사후, 크기 ≥ 2는 `group_logpost`. 묶음 fold는 다수 fold. W = q14v5 0.70/3/3 · q8v5 0.44/2/3(H50 그대로).
- **H14 E2**: `e2_assign(S0.argmax, lsm(S0), G)`(H14 배포 함수 본문, H25 proxy_all 사본) vs S0.argmax.
- **H50 V1**: G_n을 cfg inj = False로 다시 셈 vs 기준. (V2 inj · repel 끔도 함께 적음.)
- **H19 rcc**: `h19core.decide`(배포, fold 밖 rt head, MAXCH 0.25 무리 되돌림) on S0 vs 기준(참고, LB 59778550 채점 중).
- **H25**(합친 판): rcc → E2 vs 기준. gauss OOF prm 단계는 PC 특징이 없어 뺌(H25 틀에서 단독 −0.0003).
- **R1d-02 DG**: G_n^gate = w_i · G_n(묶음) + (1 − w_i) · G_n(singleton 사후), w_i = √min(1, n_i / 3), n_i = 같은 묶음 안 다른 행 중 판 TF-IDF 코사인 ≥ 0.12인 수(k = 3 고정, kiyo 0.12 문턱). w0 = 1(A의 지금 무게를 n_i ≥ 3에서 그대로 둠). vs 기준.
  - 카드와 다른 점(결과 전): A는 묶음이 없으면 이미 singleton 사후만 씁니다. 그래서 SINGLE 틀에서 DG Δ ≡ 0입니다(0이 아니면 버그). 카드의 "단독 상황 Δ ≥ 2SD"는 A에서 성립할 수 없어 문턱에서 뺍니다.
- 바탕 LA(참고)로도 E2 · V1 · DG를 같은 표본에서 잽니다.

## 4. 판정 (결과 전 고정)
1. **교정 관문(R1d-09)**: K2 틀에서 H14 E2 Δ(Bn) < 0 → **K2를 R79 묶음 틀로 등록 제안**. K2가 Δ ≥ 0이면 K2는 관문 FAIL이고, 미리 적은 둘째 후보 D13을 봅니다: D13 E2 Δ < 0이면 **D13 등록 제안**(이유: 크기만 아니라 test 밀도가 부호를 정함). 둘 다 Δ ≥ 0이면 **등록 없음**(k = 2 · 밀도만으로는 LB 부호를 못 냄; R79 흉내 틀 유지).
   - 덧붙여 적음: 모든 틀의 E2 Δ, 2 SD, 묶음 크기 분포, 되찾은 묶음 안 라벨 겹침 비율.
2. **다시 잼(등록된 틀에서)**: H14 E2 · H50 V1(V2) · H25 · H19 rcc의 Δ · 2 SD · 구간 · 고침/망침. 이 숫자는 판정이 아니라 LB와 맞춰 볼 예측입니다: **H50 V1(59782127) · H19(59778550) LB가 나오면 S1이 부호 일치를 셉니다**(LB Δ가 ±0.002 안이면 '중립'으로 셈).
3. **R1d-02 DG**:
   - R75 먼저: P19 틀에서 DG가 바꾼 최종 행(반복 합) ≥ 20. 아니면 카드를 짓지 않음(NO_LEVER).
   - **PASS**: P19 Δ ≥ 2SD ∧ FULL Δ ≥ −1SD ∧ (R79) F1 · Q04 Δ > 0 ∧ (등록 틀이 있으면) 그 틀 Δ > 0.
   - **닫음**: P19 Δ < 1SD.
   - 그 사이: 묶음 후보(R74, 단독 LB 탐침 없음).
   - UNEVEN · K2 · K13 · D13 값은 적기만 합니다(PASS 조건은 위 그대로).
4. PASS여도 빌드 · 제출은 이 카드 밖입니다(S1).

## 5. 산출 · 시간
- `grpframe.py`(틀 함수 `make_frame(name, rs, …)` — `scenario` 인자 꼴, 다음 카드가 import), `measure_h60.py`, 로그 `logs/measure_h60.log`, json `out/v21/H60/h60.json`.
- 시간(추정): gauss fit 약 3분, D13 agglo 4,053행 약 95 s × 5, FULL · UNEVEN · F1 agglo 약 3분, rcc RT fit 약 1분 → 합 약 20 ~ 30분.
