# v21-H45 design: Av734p20 버그 의심 둘 · GSQ가 버리는 특징 회수 · olegzholobov 오염 확인 (결과 전 커밋)

- 2026-12-13 07:0x KST. T1 v21-H45(task_3c0f66ddbe57, dispatch ctx_f0694520c632). 근거: R1 agy 2회차 `out/orchestration/research/R1_kaggle_public_agy_20261213-0652.md` 긴급 경보 2(오염) · R1B-07 · R1B-03.
- 비교 기준(R18): v21 = Av734p20(LB 0.734). 사본 `analysis_v20/H19_av734/kernel_Av734p20/`, 커널 출력 파일 `out/v20/H19/kernel_out_Av734p20/`(infer.py · pngy_residual.py · gsq_stage.py 등 셀 파일 그대로).
- 대리 기준: B0 A 근사 OOF(`analysis_v20/H20_sibclm/judge_h20.py` `load_base`, L24 세 칸 평균, wBA 0.6402, 2,699행).
- 외부 가중치: 없음(새로 받는 것 없음). 자원: 서버 CPU ≤ 1h(`nice -n 10`, 2스레드), GPU 0, 제출 0.
- 커밋 런 로그(`ntl-v20-h19-av734p20.log`)는 FAST_COMMIT 길이라 test 묶음 크기 줄(`test clusters … sizes`, `qwen groups …`)이 없습니다. test의 m = 1 행 수는 추정으로만 적습니다.

## 0. 코드 읽기에서 이미 본 것 (결과 아님, 숫자 전 사실)
- (i) `infer.py` L451–454 `blend`: `active = sum(abs(v).max() > 0 for v in terms.values())`는 **판 전체** 상수입니다. A의 항은 16개입니다: prefit core 3(svc4 ×12 · tfidf ×0.25 · distort ×0.10) + l24 plain 5(q14v5 3.0 · q8v5 2.0 · ll8v5 1.0 · n14b_clean 2.5 · q25_14 1.0) + deb 1.0 + `_twin` 5(adapt_w 1 × w × 0.35, 합 3.325) + `_gauss` 2(q14v5 0.70 · q8v5 0.44, 합 1.14).
  - `_twin` · `_gauss`는 묶음 크기 2..18 행에서만 0이 아니므로, m = 1 행은 9개 항의 합을 16으로 나눕니다. 무게 합으로 m = 1 행 22.85, 묶음 행 27.315입니다. **m = 1 행은 묶음 행보다 무게 비 22.85 / 27.315 = 0.837배로 평탄합니다(16 % 평탄).** agy 보고의 "30 %"(4.465 / (4.465 + 약 10.4))는 svc4 무게 12를 빠뜨린 값입니다(추정).
  - 행마다 같은 배율이므로 **blend 직후 argmax는 바뀌지 않습니다.** 결정은 뒤 단계에서만 바뀝니다: `decide_scores` Sinkhorn(0.30, 열 맞추기), GSQ 확률 섞기(0.0325), native 로그 섞기(몫 0.40), 셀 34 pngy gate · sibling odds(top1 − top2 < 0.8), V1 · fable_return.
- (ii) `pngy_residual.py` L9–10 `MARKERS`에 `""`가 있습니다(업스트림 `src/` 노트북도 같음). `value.count("") == len(value) + 1`이라 그 열은 `(len + 1) / n_words`로, shape 열 `chars / n`(= len / n)과 거의 같은 열이 하나 더 생깁니다(상수 잡음은 아님). 어느 표시를 뜻했는지는 모릅니다(agy는 백틱으로 봄).
- R1B-03: `gsq_infer.py`는 `features`(40,960d) · `centered_logits` · `valid_centered`를 저장하고, `gsq_stage.py` L80(노트북 L611)은 `plain_logits`만 읽습니다. 이것은 사실입니다. train 쪽: GSQ는 공식 2,699행 전부로 학습(OOF 없음, v20-H7·H1), 우리에게 있는 것은 `out/v20/H7/gsqf0c_out/gsq_fold0.npz`(fold 0 414행 plain logits, 학습 안 점수)뿐입니다.

## 1. 할 일과 판정 기준 (결과 전)

### 1.1 (i) 단독 행 온도 — `proxy_temp.py`
- 가짜 입력 재현: 항 16개(A 무게)로 행 4개(묶음 3 + 단독 1)를 만들어 `blend` 원문 함수(파일에서 읽어 씀)로 m = 1 행의 lpn 크기가 plain 합 / 16인지, 행별 무게 정규화 판과 비교해 몇 배인지 확인합니다.
- 대리 틀: H25 표본(반복 20, 프롬프트 150 × 3행, `RandomState(500 + r)`, 9,000행), 같은 표본의 q8v5 gauss 점수 `out/v21/H25/gauss_scores.npz`의 `sb`(A와 같은 in-sample fit).
  - 반복마다 프롬프트 40 %(`RandomState(900 + r)`)의 3행을 **단독 행**(twin · gauss 0)으로, 나머지를 참 프롬프트 묶음(m = 3)으로 둡니다. 참고: 단독 몫 20 % · 60 %.
  - 항(A 무게): 리더 셋 plain `w·lsm(L_r)`(q14v5 3 · q8v5 2 · ll8v5 1), 나머지 plain 무게 16.85(svc4 · tfidf · distort · n14b · q25 · deb)는 `16.85·LA`(A 근사)로 대신합니다. twin(묶음 행만): 리더마다 `w·0.35·lsm(L_r − 묶음 평균 L_r)`, n14b · q25 몫 `3.5·0.35·lsm(LA − 묶음 평균)`. gauss(묶음 행만): `1.14·sb`(q14v5 gauss 대신 q8v5 점수). 항 수 16, 나누기 16.
  - 판: **F0** 지금(전역 active), **F1** 행별 무게 정규화(m = 1 행 × 27.315 / 22.85 = 1.1954, 묶음 행 그대로 = agy "row_w"), **F2** 행별 항 수(m = 1 행 ÷ 9).
  - 결정: `decide_scores` 원문(sinkhorn 0.30, target_mix 0.35, prior = train 개수 + 1)을 반복(450행 = test 꼴 한 판)마다 → argmax.
  - 잴 것: 9,000행 wBA Δ(F1 − F0, F2 − F0), 프롬프트 군집 bootstrap 95 % 구간(2,000번), 고침 · 망침, 2 SD = max(paired, 2 × bootstrap SD)(H25 `paired2`), m = 1 행 · 묶음 행 따로 BA, P(Sinkhorn 전)의 m = 1 행 NLL · ECE, m = 1 행과 묶음 행 각각의 NLL 최적 온도 배율(진단).
  - **native 단계 대리 없음**: native q8 train OOF가 없습니다(v20-H2 P0 FAIL). 그래서 이 대리는 Sinkhorn 길만 잽니다. 온도 진단(최적 배율)으로 방향만 봅니다.
- **판정(결과 전)**:
  - 재현: 가짜 입력에서 m = 1 행 lpn = plain 합 / 16이고 F1과 배율 ≠ 1이면 "재현"(코드 사실 확인).
  - 고침 카드: 재현 ∧ 주 판 F1 Δ ≥ 0(나빠지지 않음, 작업 지시 문턱). F1 Δ < 0이면 고치지 않음. F2는 참고.
  - 강한 기준(agy, 참고): m = 1 행 NLL Δ ≤ −0.02 ∧ Δ ≥ max(+0.0025, 2 SD) ∧ 묶음 행 손실 ≤ 0.0005.
  - 바뀐 결정이 9,000행 중 √(고침 + 망침) 안이면 "잡음 안" 표시.

### 1.2 (ii) pngy `""` 마커 — `proxy_pngy.py`
- 가짜 입력 재현: `features(["ab cd"])`의 `""` 열 = (len + 1) / n, `chars/n` 열과의 상관(train 2,699행).
- 대리: B0 5 fold 교차 맞춤. `Residual`(A 원문 클래스, 파일에서 읽음)을 fold k 밖 train 행(text, model)으로 맞추고 fold k 행의 `LA`(A 근사 log prob)에 `predict_log_probability`. MARKERS 판: **P0** 지금(`""`), **P1** 백틱 `` "`" ``(agy 안), **P2** `""` 뺌(참고).
- 잴 것: 각 판의 정제 argmax wBA(2,699행)와 base LA 대비 Δ, P1 − P0 Δ(프롬프트 bootstrap 95 %, 2,000번), 고침 · 망침, P0 대 P1 결정이 다른 행 수.
  - A 셀 34에서는 GLM 답 · V1 fable_return 보호 행을 빼고 `refined_preds`가 들어가며 sibling odds가 그 위에 붙습니다. 대리는 refine 단독만 잽니다.
- **판정(결과 전)**: 재현(`""` 열 = (len + 1) / n) ∧ P1 Δ ≥ 0 → 고침 카드. P1 Δ < 0이면 고치지 않음. 결정 다른 행이 0이면 "효과 없음(위생 고침만)".

### 1.3 test에서 걸리는 행 수 (추정)
- test 약 4,000행(R43 장부). m = 1 행 = 참 단독 + 묶음 되찾기에서 빠진 행. 묶음 재현율 0.845(H25) → m ≥ 2 프롬프트라도 약 15 %는 단독으로 남음(추정). 참 단독 몫은 모릅니다(H9: test m은 2 · 3 · 6처럼 작음 추정). 범위로 적습니다.
- 결정이 바뀌는 행 = 대리의 바뀜 비율 × 4,000(추정).

### 1.4 R1B-03
- train 쪽 GSQ `features` · `centered_logits`가 있는지 찾습니다. 없으면 "대리 없음"으로 적고 다음 단계(정직 OOF를 얻는 GPU 비용)를 한 줄로만 적습니다. 문턱은 agy 카드의 것을 옮겨 적기만 합니다.

### 1.5 오염 (경보 2)
- `olegzholobov/name-that-llm-response-corpus`를 쓰는 코드 grep + 키(NFKC · 공백 · casefold sha256, v20-H17 `scan.key`) 겹침: A가 실제로 읽는 train 자료(Open Pool 판 20 `out/v20/T/pool20`, `nlm_matched_clean`), 우리 카드 자료(v21-H17 · H19 = adisak `out/v20/H18/ds/rows_h18_adisak.parquet`, v21-H26 D1 strict · D2 판 22 · D5 kaanefekeles), 비교 대상은 로컬 `data/response-corpus/external_short_wide.parquet`(24,025칸)입니다. 남이 학습해 A에 들어온 가중치(어댑터 · prefit core)의 학습 자료는 우리가 확인할 수 없음으로 적습니다.

## 2. R69 · R74
- 고침 카드가 나오면 "버그 고침 = 무게만 바꾼 판 아님"(R69)으로 적고, 같은 날 다른 카드와 합칠지(R74) 한 줄을 적습니다.

## 3. 시간
- (i) 9,000행 × 3판 × Sinkhorn 100번: 1분 안. (ii) 특징 2,699행 + LR 5 fold × 4 무리 × 3판: 2분 안. 오염 키: pool20 · 판 22 각각 1~3분. 합 10분 안(추정).
