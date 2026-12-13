# v21-H70 design: 외부 판정 패널(scuthyx CC0 2,170행)을 둘째 눈금으로 (R3e-01 · 02 · 05)

- T1 task_4373b8610cb5 (dispatch ctx_342be7ef3acd), 2026-12-13 15:4x KST. 근거: `out/orchestration/research/R3_external_data_20261213-1544.md` R3e-01 · 02 · 05, 카드 hypotheses_v21 v21-H70.
- **비교 기준(R18)**: v21 = Av734p20(`ntl-v20-h19-av734p20` v1, LB 0.734). 대리 바탕(R78) Bn · Cq는 train 2,699행 공개 OOF 배열이라 패널 행에는 없음(아래 1장).
- 자원(승인 범위): 서버 CPU ≤ 1.5h(`nice -n 10`, 2스레드), 받기 ≤ 1GB(실제 1.4 MB), GPU 0, 제출 0.
- 외부 자료 칸: `scuthyx/ntl-eval-and-clean-pool`, 올린 사람 scuthyx, **CC0-1.0**, 파일 `eval_panels_2170.parquet` sha256 `8225bc90e7ff783683b2efdde3c383435d7ba641ad8cb220a72bfd47265f5f4c`(1,363,864 B, Kaggle 생성 2026-12-11 16:34Z), `manifest_summary.json` sha256 `4ffc2b5d…`. 사본 `out/v21/H70/dl/`. 외부 가중치: 없음.
- R73 grep: hypotheses_v20 · v21에 `eval_panels` · `ntl-eval-and-clean-pool` · '외부 판정 패널' 닫힌 줄 없음(R3b-02 아이디어만, 카드 판정 없음). 기준 커밋 3de470d.

## 0. 결과 전에 이미 본 것 (정직하게 적음)
패널 열(split · model · source · group · text)과 split × 라벨 행 수, 묶음 안 라벨 중복 비율을 design 전에 셌습니다(점수는 아직 0):
- 18라벨 모두 우리 LABELS와 같은 이름. 무리별 행: GPT 676 · Gemini 750 · Claude 309 · GLM 210 · Kimi 91 · Qwen 88.
- **진짜 group 안 라벨 중복: balanced 0 % · community 1.0 % · holdout 0 % · siblings 0 %**(siblings는 group 75개 × 7.3, 같은 prompt에 서로 다른 모델). 즉 패널은 설계상 '묶음 안 라벨 중복 없음' 꼴입니다. H14 E2 LB −0.020이 말하는 test 꼴(묶음 안 중복 있음, 추정)과 반대입니다. 그래서 묶음 구조 카드(E2 · H50)는 이 패널에서 부호가 **안 맞을 것으로 미리 예상**합니다(아래 3장 문턱은 그대로 잽니다).
- 단어 수 34 ~ 280, 평균 113.6(train 114.7).

## 1. 무엇이 패널 2,170행에 '예측 함수'로 점수를 낼 수 있나 (CPU · GPU 0)
| 판 · 카드 | LB 짝 | 패널 점수에 필요한 것 | CPU로 되나 |
|---|---|---|---|
| A 전체 · Av734p20 | 기준 0.734 | q8v5 · q14v5 L24 fold 어댑터, q38r4, V1 GLM INT4, n14b, gauss head(판독기 특징) | **안 됨**(GPU 판독기) |
| H14 E2 묶음 안 Hungarian | −0.020 | A 확률 + 되찾은 묶음(Gte: TF-IDF capped_agglo 0.15 — CPU) | 묶음 · 할당은 CPU, **A 확률 대신 CPU 대역 S 위에서만** |
| H15 train 패스 미리 계산 | 0 | 같은 출력 바이트 | 정의상 Δ ≡ 0(정보 없음) |
| H18 q8v5 gauss OOF prm | −0.002 | q8v5 L24 특징 | **안 됨** |
| v20-H21 Av734b(V51) | −0.002 | V51 판독기 · handwriting blend(GPU) | **안 됨** |
| H19 rcc 셀 | 채점 중(59778550) | h19core 문체 · 토크나이저 · adisak head(CPU) + A 확률 | head는 CPU, **대역 S 위에서만** |
| H50 V1 inj 끔 | 채점 중(59782127) | gauss head 특징(판독기) | 안 됨(대역 머리는 H50 재현기처럼 B0 OOF 로짓이 필요 — 패널엔 없음) |
| H37 q38 · H61 ATLAS 14B(R3e-02) | 채점 중 · 묶음 | 27B · 14B 판독기 출력 | **안 됨**(출력 없음) |

**CPU 대역 S**(A 대신 쓰는 바탕, 결과 전 고정): TF-IDF char_wb 3 ~ 5(20만) + word 1 ~ 2(20만), sublinear, LogisticRegression(C = 10, multinomial, class_weight balanced, max_iter 3000), train 2,699행 전부로 학습. train 점수는 prompt 묶음 5-fold OOF(GroupKFold, prompt_id). 패널 점수는 전체 학습 판. 로그 확률 = log_softmax(decision).

## 2. 관문 0 (패널 받기 · 꼴 확인, R3e-01 P0 문턱 그대로)
1. 가까운 중복: (a) train 2,699행과 단어 5-gram Jaccard ≥ 0.8, (b) pool 판 20(`out/v20/T/pool20/ntl_open_pool.parquet`, 245,586행)과 정규화 정확 일치 + 단어 8-gram 포함률 ≥ 0.8, (c) adisak head 학습 행(`out/v20/H18/ds/rows_h18_adisak.parquet`)과 같은 포함률 ≥ 0.8. 겹친 행은 뒤 측정에서 뺍니다.
2. 문턱: 가까운 중복(합집합) < 10 % ∧ 무리(gpt · gemini · claude · glm · kimi · qwen 중 앞 넷)마다 ≥ 60행 ∧ **|S 패널 BA − S train OOF BA| ≤ 0.10**(꼴이 같다는 확인). 셋 다면 관문 0 PASS.
   - Kimi(91) · Qwen(88)은 단일 라벨 무리라 행 수 조건에서 뺌(카드 '무리마다 ≥ 60'은 무리 안 판정이 있는 넷으로 읽음).

## 3. 교정 관문 (결과 전 고정)
- LB가 이미 난 짝 중 CPU로 잴 수 있는 것은 **H14 E2 하나뿐**(H15는 정의상 0, H18 · v20-H21은 GPU). 
- E2 측정: S 위에서 패널 2,170행(관문 0의 겹친 행 뺌)을 A와 같은 Gte로 묶음 되찾기 → `e2_assign`(H50 재현기 코드 그대로) → Δ = BA(E2) − BA(S), 18-way 가중 BA, paired bootstrap(`measure_h9.paired`, 묶음 = 패널 group 열 · split 붙임, 2,000회).
  - **재현**: Δ ≤ −2 SD(LB −0.020과 같은 쪽, 뚜렷함). **중립**: |Δ| < 2 SD. **반대**: Δ ≥ +2 SD.
  - 참고(판정 밖): 진짜 group 열로 묶은 E2, 되찾은 묶음 크기 분포 · 묶음 안 진짜 라벨 중복 비율(패널 vs train F0 틀).
- **등록 규칙**: 'R74 · R77 둘째 눈금(전체)' 등록은 LB 아는 짝 중 **0이 아닌 짝 ≥ 2개를 재고 모두 재현**일 때만. CPU에서는 E2 하나뿐이라 **이 T1에서 전체 등록은 결과와 무관하게 불가** — 결과는 (i) E2 재현이면 '묶음 구조 눈금(R79 셋째 틀) 후보', (ii) 중립 · 반대면 '묶음 구조 카드에는 못 씀'으로 적습니다. 판독기 · 블렌드 카드(H18 · V51 · q38 · ATLAS 류)의 눈금 여부는 B안(5장, GPU)에서만 답합니다.
- **채점 중 짝의 미리 적은 예측**(S1이 LB 뒤 대조): H19 rcc 패널 Δ(S 위, W 0.25, MAXCH 0.25, 묶음 = Gte)의 부호를 결과 로그에 남기고, LB(59778550) 부호와 같으면 '맞힘 1'로 셉니다.

## 4. R3e-05 · R3e-02
- **R3e-05 (siblings_550, GPT 무리 안)**: 진짜 라벨이 GPT인 siblings 행(335)에서, 무리 안 5-way BA(예측을 GPT 다섯 열 argmax로 제한)를 (old) S, (new) S + 0.25 · (log p_rt + log p_adk)(h19core.decide의 GPT 식, MAXCH 제외)로. paired bootstrap 묶음 = group.
  - 문턱(결과 전, 카드 그대로): Δ ≥ +0.01(공식 OOF H19 부호 +와 같음) → 'H19를 R74 합친 판에 남김' 근거 · **Δ < 0 → 'H19 셀 = 공식 행 과적합' 닫음 제안** · 그 사이 중립.
  - 참고(바탕 없음): head 단독(p_rt · p_adk 각각, p_rt · p_adk 곱) 무리 안 BA를 패널 GPT 335행과 공식 train GPT 행(adisak head는 외부 자료로 학습이라 train에 정직; rt head는 train 전부로 맞춰 train 값은 in-sample — 참고만)에서.
  - 한계: S는 A보다 약함(추정 BA 0.3 ~ 0.5) → W 0.25의 상대 크기가 A와 다름. 결과 로그에 S의 GPT 무리 안 BA를 함께 적습니다.
- **R3e-02 (Gemini 3.7 · 3.8 288행)**: H61 ATLAS 14B 출력이 패널 행에 없어 **이 T1에서는 안 함**(GPU 0). 행 수 · 출처만 셉니다. Kaggle 1회(H61 atlas14g2 커널, 약 10분)로 될 일이라 B안에 적습니다.

## 5. B안 (결과와 상관없이 지어 두는 다음 수 — GPU 필요, 이 T1 승인 밖)
- 관문 0 PASS면: Av734p20 사본에서 test 자리에 패널 2,170행(id · text만)을 넣은 커밋 한 번(제출 0, R43 장부: 4,000행 9h 상한 대비 2,170행 약 4.9h 추정 — 너무 큼) 대신 **싼 판**: A의 fold 판독기 둘(q8v5 · q14v5 L24) + q38r4만 패널에 돌려 'A-lite 패널 점수'를 만드는 Kaggle T4×2 커널 약 1h(추정). 그러면 H18(gauss prm) · H37(q38) · H61(ATLAS)의 패널 Δ를 잴 수 있고, LB 아는 짝 둘(H18 −0.002 · E2 −0.020)로 교정 관문을 다시 엽니다. 결정은 S1.
- 관문 0 FAIL이면: 패널은 눈금으로 안 씀, B안 없음.

## 6. 실행
- 코드 `analysis_v21/H70_panel/panel_h70.py`(한 파일): 받기 확인(sha) → 관문 0 → S 학습 · OOF → E2 · H19 rcc · R3e-05 → `out/v21/H70/panel_h70.json` + 로그 `analysis_v21/H70_panel/logs/panel_h70.log`, 끝 줄 '판정 입력 v21-H70: …'.
- H19 head 특징은 `out/v21/H19/ds`(h19core · h10tok · heads npz)를 그대로 씀. tiktoken 0.14.0 aarch64는 `out/v21/H70/pylib`(PyPI 같은 판), tokenizers 0.23.3(빌드 0.22.1과 다름) → **K0 코드 일치**: train 2,699행의 문체 · 토큰 특징을 `h19_ref.npz`와 대조, max |차| ≤ 1e-6이어야 H19 숫자를 씀(넘으면 H19 줄은 '환경 다름'으로 적고 판정 밖).
- 큰 작업(pool 245k 해시)은 expq cpu로(est 4GB · 2코어, timeout 1h). 
- 예상 CPU: S OOF 약 3분, pool 해시 약 5분, Gte 2,170행 약 2분, H19 특징 약 3분 → 합 약 15분.
