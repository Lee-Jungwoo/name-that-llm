# v21-H53 design: 다중척도 Rényi 엔트로피 + 저확률 · 예측 가능 문맥 토큰 (R2C-04) — 결과 전 커밋

- T1 task_a9a99d63fb39, dispatch ctx_4874e133b93a, S1 12-13 09:5x. 근거: `out/orchestration/research/R2_papers_agy_20261213-0946.md` R2C-04 (Guo et al., ICML 2026, arXiv 2606.02158, 코드 `guoyikai2000/Uncertainty-AIGT` MIT — 코드 복사 없음, 수식 직접 구현).
- 동기: v21-H40 사후 관찰 `Glo`(하위 20 % 저엔트로피 게이팅) +0.0045 [+0.0011, +0.0082] @덮개 0.247 (0.40에서 +0.0033 < 2SD, 팔 일곱 중 사후 선택, `analysis_v21/H40_tokentrace/result.md`). **R55: 그 숫자로 문턱을 정하지 않고**, 아래 문턱을 결과 전에 고정해 다시 잽니다.
- 기준(R18): v21 = Av734p20(LB 0.734). 대리 기준 = H38/H40 **A 115열 머리 틀, 대조 팔 `lum`(A 지금 꼴: 맞춤 lumibee 115 · 읽기 teddy 160캡)**. H40에서 `lum`이 H38 `ll_lum160.npy`와 최대 차 0.0으로 재현됨.
- 외부 가중치: 주 팔(R · Glo) 없음 — teddybrown414 `glm53-user-prefix-likelihood-ntl-train` v1 흔적(CC BY 4.0, H29에서 받음, 글 아닌 토큰 점수) · lumibee `ntl-prefixb-full-115`(CC0) · kirilltym 모듈(Apache 2.0)은 H40과 같음. PC 비교 팔(Q): `Qwen/Qwen3-8B-Base`(HF 공식 베이스, Apache 2.0, PC `/home/linux/jw/models/Qwen3-8B-Base`; 없으면 main 받기).

## 할 일 2: 토큰 흔적이 이미 있나 (결과 전 확인)
- **있음**: teddy `glm53_prefix_scores.npz` · `glm53flash_prefix_scores.npz` (train 2,699행 전체, 토큰마다 4값 `lp, H(Shannon), m2 = E_p[logp²], rank`, segio.read_scores 정의). A 셀 30 · 31이 test에서 같은 4값을 만듭니다.
- **없음**: 어휘 전체 분포(logits). 그래서 V1 흔적에서 Rényi H_α는 **정확히는 못 셉니다**. 셀 수 있는 것: (a) 누적 2차 근사 `Ĥ_α = H − (α−1)/2 · Var_p[logp]` (Var = m2 − H²; 작은 |α−1|에서 맞음), (b) top-1 토큰(rank 0)에서는 `−lp = H_∞`가 **정확**, (c) 카드의 둘째 성분 "예측 가능 문맥 속 저확률 토큰"은 lp · H · rank만 쓰므로 **정확히** 셈.
- 결정: **주 판정 = 서버 CPU(R 팔, GPU 0)**. PC GPU는 정확한 H_α 비교용(Q 팔)과 "근사 vs 정확" 토큰 상관 점검에만 씁니다. H10(Qwen3-8B 글 단위 통계 −0.0041)처럼 새 우도 원천은 기대가 낮아 Q 팔은 판정 밖 참고입니다(문턱은 같은 틀로 미리 적어 둠).

## 바꾸는 요소 하나
- 115열 머리 입력에 **R 22열**을 더함(맞춤 · 읽기 모두 teddy 160캡 흔적에서 셈 — test가 160캡으로 읽으므로). 나머지(머리 초매개변수 · compute_hybrid_delta W 1.5 · entropy_ref 0.5692 · α 0.55 + ramp · GLM 질량 순서 · B0 5 fold)는 H40 `p0.py`(fe483fb)와 같음.
- R 22열 (`p0.py rfeats_one` × Flash · GLM + `rfeats_pair`):
  - 모델마다 9열: `mean Ĥ_0.5`, `mean max(Ĥ_2, 0)`, `mean max(Ĥ_5, 0)`, top-1 토큰 `mean H_∞ (= −lp)`, top-1 토큰 스펙트럼 기울기 `mean(Ĥ_0.5 − H_∞)`, 예측 가능 문맥 P = 글 안 `H ≤ Q_0.3(H)`, 그 안 저확률 L = P에서 `lp ≤ Q_0.2(lp|P)`: `mean lp_L`, `mean z_L`(z = (lp+H)/√Var), `P 안 rank>0 비율`, 현저성 `mean lp_L − mean lp_{비P의 하위 20 %}`.
  - 짝 4열(GLM − Flash, 공통 길이): 평균 H로 P, 평균 lp로 L → `dlp_L`, `dz_L`, `P 안 top-1 불일치율`, `dlp_P`.
  - 분위수 0.3 · 0.2는 카드 수식(`Q_0.3(H_1)`, 하위 q %)에서 가져와 고정. 튜닝 없음.

## 팔 (서버 CPU, `p0.py`, `nice -n 10`, BLAS 1 스레드 × 2 프로세스)
| 팔 | 입력 | 역할 |
|---|---|---|
| `lum` | 115열 | 대조(A 지금 꼴) |
| **`R`** | 115 + R 22 | **주 팔 (R2C-04)** |
| `Rsh` | R 행 섞음(seed 1) | 섞은 대조 |
| **`Glo`** | 115 + H40 `Glo` 30열(H40 `p0.feats` 그대로 호출, 출력만 이 폴더) | **H40 사후 관찰 재측정(결과 전 문턱)** |
| `Glosh` | Glo 행 섞음 | 섞은 대조 |
| `RG` | 115 + R + Glo | 참고(판정 밖) |
| `lum_s2` · `R_s2` · `Glo_s2` | 같은 입력, 머리 LGBM 씨앗 (42, 1042, 2042) → (7, 1007, 2007) | 씨앗 재현 |
| `Q` · `Qsh` · `Q_s2` (PC 뒤) | 115 + Qwen3-8B 정확한 Rényi 14열 (`p0.py qfeats`) | 비교용 |

## 문턱 (결과 전, 팔 R · Glo · Q 각각)
- 주 덮개 = **0.247**(A 실제 V1 계획), 참고 덮개 0.40. Δ = 팔 − lum(같은 씨앗끼리: `_s2`는 `lum_s2`와), 2SD = 2√(f/2699), 95 % = prompt_id 묶음 bootstrap(H38/H40 `paired` 그대로).
- **PASS = (덮개 0.247) Δ ≥ 2SD ∧ 95 % 아래 > 0 ∧ Δ > Δ(섞은 대조) ∧ (씨앗 2) Δ > 0 ∧ (덮개 0.40) Δ > 0.** 다섯 다 만족해야 PASS.
- 판정 제안: PASS ∧ Δ ≥ +0.007 → 채택 후보 / PASS ∧ Δ < 0.007 → 묶음 후보 / FAIL ∧ Δ > 0 → 묶음(약) / Δ ≤ 0 → 기각. 섞음 ≥ 진짜이면 닫음 제안.
- 카드 쪽 주장 점검(판정 밖 기록): R의 현저성 열 · 저확률 열이 있으면 Glo보다 나아야 이론이 맞음 → `R − Glo`를 적음(문턱 아님).
- 학습 곡선 · 중간 점검: 학습 없는 머리 맞춤이므로 해당 없음(fold마다 로그 5줄).
- Q(PC) 점검: `approx_check.json` 토큰 상관(정확 H_α vs 누적 근사). 상관 < 0.9이면 "V1 근사가 정보를 잃는다"로 적고, Q PASS ∧ R FAIL이면 다음 카드 = A 셀 30 · 31에 정확 H_α(segrun 마지막 세그먼트 softmax에서 3값 더) 넣기 — 그건 별도 카드(S1).

## 시간 · 자원 (R43 장부)
- 서버 CPU: feats 약 30초, 팔 9개 × 약 3분 = 약 27분(2 프로세스 → 벽시계 약 15–25분, 부하에 따라), 판정 1분. 합 < 1h(승인 1h 안). lightgbm은 scratch `--target`(공유 .venv 안 건드림).
- PC GPU(S1이 띄움, `pc/run_pc53.sh`): smoke 16행 + 2,699행 max_tok 512 bs 4. H10 같은 읽기 실측 26.7분(bs 8) → bs 4 · 행마다 Rényi 추가로 약 35–50분(추정). 상한 timeout 5분 + 80분 < 1.5h. df < 75 %, GPU < 1.5 GB · 다른 venv-ntl python 없을 때까지 기다림(최대 2h), 200글마다 체크포인트. 받기가 필요하면 +16 GB(받은 뒤 df < 80 % 확인).
- A 장부(R가 PASS일 때만 의미): test 4,000행 × 160토큰 × 2모델 특징 셈 CPU 약 15초, GPU 0, V1 덮개 0.247 그대로(≥ 20 %). Q는 test에 Qwen3-8B 새 셀이 필요(T4 약 40분 추정) → 장부상 R만 현실적.
- 제출 0. 사전 기대(추정): 카드 E +0.0045 · p 0.42를 H40 교훈(요약 함수만 바꾸는 카드는 2SD 넘기 어려움)으로 깎아 p 약 0.2, 기대 LB 몫 +0.001 이하.

## 끝 표시 · 삭제
- PC 끝: `out/v21/H53/run.log` 마지막 줄 `== H53 EXIT <code>`. 결과 `out/v21/H53/renyi_qwen3_8b_train.npz`.
- 판정 뒤 지움: `logs/ll_*.npy`, `logs/feats_*.npy`(재현 가능), PC smoke(스크립트가 지움) · `.part.npz`. 남김: design · p0.py · pc/ · judge.json · verdict_line · approx_check · 팔 로그. Qwen3-8B-Base 16 GB는 S1 판단(지우지 않음).
