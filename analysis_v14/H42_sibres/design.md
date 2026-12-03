# 실험 14-H42 설계: 형제 잔차(회사 안 질량 보존 재분배, train 텍스트 적합) + Sibling Odds

작성: S2 "실험 설계 v14-H42" (dispatch ctx_b1471514eca4), 2026-12-03. 상위: S1 "가설 제안" (v14, ctx_e33261833b1a). 출처: v14-H39 P1 5.3 5번(`analysis_v14/H39_top_rerun/p1_elements.md` D항, 공개 분해 AC 106 +0.005(타이포그래피와 함께), GP sibling odds +0.001). 자원: CPU만, 하루 안.
**실행 전에 쓴 문서입니다. 3~6장의 고정값과 8장(판정)의 숫자·규칙은 결과를 본 뒤 바꾸지 않습니다.**
S2는 H42의 예측을 하나도 계산하지 않았습니다. 1.2·1.3의 숫자는 노트북 코드와 이미 있는 로그에서 옮긴 것입니다.

## 1. 가설과 바꾸는 요소

- 근거: 공개 0.730 계열(R1 `lightningv08/0-730-qwen3-8-27b-pb115-54-feature-glm-vote`, 셀 9·31·33)은 회사 게이트 대신 두 단계를 씁니다.
  - **형제 잔차** `pngy_residual.Residual`: train 텍스트 문체 특징 52개로 회사마다 작은 LR을 적합합니다. 회사 안 1·2순위 확률 차가 작은 지문에서만 그 LR 확률을 최대 10% 섞습니다. 회사 질량은 그대로 둡니다.
  - **Sibling Odds**: 다른 모델의 의견 차(δ)를 회사 안에서 중심화하고 ×0.55 합니다. 18라벨 1·2순위 차 < 0.8이고 바뀐 답이 같은 회사일 때만 답을 바꿉니다.
- 가설: v11 회사 게이트 뒤에 형제 잔차 단계 하나를 넣으면 OOF SK와 G2 test 경로 BA가 오릅니다.
- 바꾸는 요소는 하나: **v11 회사 게이트 뒤·G2 앞에 형제 잔차 단계(+ 변형 (b)는 Sibling Odds)**. 세 분기, 분기별 온도, 블렌드 0.6/0.2/0.2, 회사 게이트, G2 γ(n_c), Sinkhorn(ρ 0.35, 10회, 감쇠 0.5, 지문 200개 이상), 묶음 추정(`fast_clusters`, 거리 0.9)은 v11 그대로입니다.
- 형제 묶음(회사)은 우리 정의 그대로입니다: `h1lib.FAMILIES` = gpt [0..4] 5개, gemini [5..8] 4개, claude [9..13] 5개, glm [15, 16] 2개. qwen3.8-max(14)·kimi-k3(17) 열은 어떤 단계에서도 바뀌지 않습니다. 공개 `family_columns`(접두어 claude-·gpt-·gemini-·glm-)와 같은 묶음입니다.
- **위치**: 판정군은 S1 스펙대로 게이트 뒤(POS_GATE)입니다. 공개 노트북은 마지막 단계(최종 로짓 위, argmax 직전)에 씁니다. 이 위치는 진단 군 END로 따로 잽니다(4장).

### 1.1 기준

| 항목 | 값 | 출처 |
|---|---|---|
| v11 M1 / 게이트 뒤 / SK OOF BA | 0.6342 / 0.6420 / 0.6446 | H24·H29·H31·H40 R1 |
| G2 test 경로 BASE (새 난수 `h29_`, 19시나리오, 682표본) | `out/v14/H29/sim_runs.csv` `ba_BASE` | H29 result |
| D4P(GC4) SK / G2 경로 BASE_D | SK 0.6468 (Δ +0.0022 P 0.807 4/5) / `out/v14/H31/sim_runs.csv` `ba_D4P` | H31 R2, H31 sim |
| 입력 | `analysis_v14/H24_group_push/h24lib.py` `load_all()`의 `G`, `GC4`, `BL`, `y`, `fold`, `PROMPT`, `TEXT`; `path_lp` | H24 |

### 1.2 공개 코드 옮김 (P0-0, 비용 0)

`pngy_residual.py`는 공개 노트북 21개 중 16개에서 같은 판(셀 원문 md5 앞 8자리 **942063f7**)입니다. 다른 판은 넷입니다. 원조 `pengyipeng1/0-687`(95aef97e)은 표지 26개와 BernoulliNB 종류가 더 있습니다. 나머지 셋(dennis6886 3bf631db, ozertuu 9ffae40c·78df8d32)은 같은 본문에 docstring이나 다른 함수만 덧붙였습니다. 0.730 계열이 쓰는 판은 942063f7입니다.

| 항목 | 공개 (942063f7, R1 셀 9·33) |
|---|---|
| 특징 52개 | 모양 10개: log1p(단어 수), log1p(글자 수), 글자/단어, 서로 다른 단어 비율, 단어 길이 평균·표준편차, 대문자·숫자·비ASCII·공백 비율. 표지 22개의 개수/단어 수: `,` `.` `;` `:` `!` `?` `—` `–` `’` `“` `”` `'` `"` `(` `)` `[` `]` `*` `""`(빈 문자열 = 글자 수+1) `**` `' - '` `'  '`. 기능어 20개 비율: the, and, but, which, however, therefore, moreover, because, perhaps, might, would, could, should, also, although, overall, finally, we, you, i. 단어 = `[A-Za-z]+(?:['’][A-Za-z]+)?`, 소문자로 셈 |
| 모델 | 회사마다 정답이 그 회사인 train 행으로 `StandardScaler` → `LogisticRegression(C=0.03, max_iter=500, class_weight="balanced", random_state=166)`. 증거 q = 회사 안 예측 확률(회사 밖 열은 1) |
| 적용식 `refine` (s = 0.10 고정) | 회사 F마다 p = softmax(z_F), q_F = q/Σq, g = clip((0.65 − (p₁ − p₂))/0.65, 0, 1)·s (p₁·p₂ = 회사 안 1·2순위), z′_F = logsumexp(z_F) + log((1 − g)p + g·q_F). 회사 질량 보존 |
| 적합 데이터 | train 2,699행 전체(노트북 안에서 적합) |
| 적용 자리 | 최종 로짓 위(마지막 단계). GLM 우도 단계가 GLM을 고른 행과 `fable_return` 보호 행은 바꾸지 않음 |
| Sibling Odds (셀 33) | δ = (GLM 우도 단계 뒤 로짓) − (단계 전 로짓), 40% 대상 행만 0이 아님. 회사 claude·gpt·gemini마다 adjusted_F = refined_F + 0.55·clip(δ_F − mean(δ_F), −3, 3). win = argmax refined, other = argmax adjusted. **바꿈 ⇔ 같은 회사 그리고 refined 18라벨 1·2순위 차 < 0.8** → 답을 other로(하드 결정). glm은 제외 |

### 1.3 비슷한 이전 실험과 다른 점

| | **H42 (이번)** | v12-H11 (기각) | D4P (H19 C4, 보류 재료) |
|---|---|---|---|
| 재분배 모델 | 문체 52개(1.2) LR, C 0.03, balanced | 문체 27개(`analysis_intra_org/features.py`) LR, C 1.0 | 블렌드 밖 v4 4B LoRA 쌍 로짓 차 |
| 적용식 | **확률 공간 섞기, 회사 안 1·2순위 차 < 0.65일 때만, 최대 s** | 로그 공간 덧셈 α·r, **모든 지문** | 쌍 합 보존, β 0.5, T nested |
| 범위 | 회사 4개 × 켜기/끄기, 형제 쌍 27개 | 회사 4개 α | 4쌍(gem, glm, fg53, fgfl; 둘은 회사 밖) |
| 결과 | — | nested α 다섯 fold 모두 0, SK +0.0000. 문체 LR 회사 안 정확도 gpt 0.385 / gemini 0.447 / claude 0.453 / glm 0.580 (게이트 0.705 / 0.700 / 0.784 / 0.587) | SK +0.0022 P 0.807 4/5, G2 경로 −0.0001 (H31) |

- 위험(추정): v12-H11의 문체 LR은 게이트보다 훨씬 약했습니다. 공개 판은 크기 제한(최대 10%)과 근소 조건으로 해를 줄입니다. 그래서 이득도 아주 작을 것으로 봅니다(바뀌는 지문 수십 개 이하, 추정).
- Sibling Odds의 2차 의견: 공개 판은 GLM-5.3 토큰 우도 단계의 δ를 씁니다. 그 단계는 공개 가중치라 우리는 쓸 수 없습니다(사용자 결정 12-03, H44 거절). 그래서 **판정 후보의 δ는 형제 잔차 LR 자신의 로그 확률**로 둡니다(3.3). 공개 판처럼 "다른 모델의 의견"을 쓰는 판은 참고 군 SOV4(블렌드 밖 v4 4B, D4P와 같은 출처)로 잽니다.

## 2. 형제 잔차 모델 (실행 전 고정)

- 특징과 모델은 1.2 표 그대로입니다. **코드는 노트북 셀에서 바이트 그대로 가져옵니다**: `out/v14/H39/pull/lightningv08__0-730-qwen3-8-27b-pb115-54-feature-glm-vote/*.ipynb` 셀 9의 원문(md5 앞 8자리 942063f7 확인, 다르면 멈춤)에서 `%%writefile` 첫 줄을 뺀 것을 `analysis_v14/H42_sibres/pngy_residual.py`로 저장하고(머리에 출처 주석 한 줄만 더함) import합니다. 고치지 않습니다.
- 라벨 순서: 공개는 `sorted(labels)`, 우리는 `h1lib.LABELS`입니다. 증거 q는 열 이름으로 맞춥니다.
- 적합 집합(누수 금지; 회사 F의 모델은 그 행 중 정답이 F인 행만 씀):
  - **M_f** (바깥 fold f용): fold ≠ f 행으로 적합. fold f 행에 적용.
  - **M_{f,g}** (안쪽 선택용): fold ∉ {f, g} 행으로 적합. fold g 행에 적용.
  - **M_full** (커널용): train 2,699행 전체(공개와 같음).
- q_oof: 행 i에 M_{fold(i)}의 q. G2 경로에서 행 i(점수 출처 src_i)는 q_oof[src_i]를 씁니다(본문도 TEXT[src_i]).
- fold는 `analysis_v4/oof_v4.npz` fold(= h24lib `fold`)입니다. 프롬프트로 나뉜 fold라 학습 행과 적용 행의 prompt_id가 겹치지 않습니다(R4b로 확인).

## 3. 단계와 후보 (실행 전 고정)

### 3.1 형제 잔차 단계 RES(s, F⊂)
입력 z(로그 점수, N × 18), q, 켠 회사 집합 F⊂ ⊆ {gpt, gemini, claude, glm}, 세기 s. 켠 회사마다 1.2의 `refine` 식을 그대로 씁니다(공개 함수 `refine`에 켠 회사의 열만 넘기고 `strength=s`). 끈 회사와 qwen·kimi 열은 z 그대로입니다. s = 0이면 z′ = z입니다.

### 3.2 Sibling Odds 단계 SO(k, F⊂)
입력 z′(RES 뒤), δ, k, 문턱 0.8. 공개 셀 33의 식 그대로입니다. 다만 우리 뒤 단계(G2, Sinkhorn)에 점수를 넘겨야 하므로 **부드러운 판**으로 씁니다.
- adjusted_F = z′_F + k·clip(δ_F − mean(δ_F), −3, 3) (켠 회사마다). win = argmax z′, other = argmax adjusted. 공개 판처럼 18라벨 전체에서 1·2순위 차를 봅니다.
- keep_i ⇔ family(win_i) = family(other_i) 그리고 z′ 1·2순위 차 < 0.8 그리고 other_i ≠ win_i.
- keep 행: 회사 F(other_i)의 열을 adjusted로 바꾸고, 그 회사 logsumexp를 z′의 값으로 되돌립니다(회사 질량 보존). 다른 회사 열은 z′ 그대로입니다. keep이 아닌 행은 z′ 그대로입니다.
- 그래서 argmax는 공개 하드 결정과 같습니다(R5c로 확인).
- **δ (판정 후보)**: δ = log q (형제 잔차 LR의 회사 안 로그 확률, 회사 밖 열 0).

### 3.3 후보 (순서 = 동률일 때 우선, 보수적인 것 먼저)
- 회사 부분집합 15개(공집합 제외). 순서: 크기 1 → 4, 같은 크기 안에서는 (gpt, gemini, claude, glm) 사전식.
- **A군 (형제 잔차만)**: s ∈ (0.05, 0.10, 0.20, 0.30, 0.50) × 부분집합 15 = 75. s 0.10이 공개 값입니다.
- **B군 (+ Sibling Odds)**: s ∈ (0, 0.10, 0.30) × k ∈ (0.30, 0.55, 1.0) × 부분집합 15 = 135. SO는 RES와 같은 켠 회사에만 씁니다. k 0.55가 공개 값입니다. s 0은 "SO만"입니다.
- 전체 순서: **ZERO → A군(s 작은 것부터, 그 안에서 부분집합 순서) → B군(s, k 작은 것부터, 그 안에서 부분집합 순서)**. 모두 211개.

### 3.4 nested 선택 (바깥 5 fold)
- 바깥 fold f마다 안쪽 점수를 만듭니다. fold g ≠ f 행은 M_{f,g}의 q, fold f 행은 M_f의 q로 단계를 적용합니다(fold f 정답은 쓰지 않으므로 누수 아님). 그 뒤 Sinkhorn(2,699행 전체, 라벨을 쓰지 않음) → argmax. 안쪽 4 fold 행을 이어 붙인 BA_in(c)를 냅니다.
- **선택 규칙**: Δ_in(c) = BA_in(c) − BA_in(ZERO). **Δ_in > 1e-12**인 후보 중 가장 큰 것을 고릅니다. 동률(차 ≤ 1e-12)이면 3.3 순서 앞을 고릅니다. 없으면 ZERO입니다. 고른 것이 c_f이고, fold f 행에는 M_f로 c_f를 적용합니다. (1e-12는 H40 수정 `91891a9`과 같은 부동소수 동률 처리입니다.)
- 판정 SK 점수 = 이어 붙인 단계 뒤 점수 → Sinkhorn 한 번 → argmax.
- 군별 선택(같은 규칙): **SEL**(211개 전체, **판정군**), **RA**(ZERO + A군 75), **RB**(ZERO + B군 135).
- 커널용 c_full: 5 fold OOF 전체(행마다 M_{fold})로 같은 규칙으로 고릅니다. 판정에 쓰지 않습니다.

### 3.5 형제 쌍 켜기·끄기 (S1 요청, 진단 군 SELP)
- 형제 쌍 27개: gpt 안 10, gemini 안 6, claude 안 10, glm 1.
- 바깥 fold f마다 SEL의 c_f에서 출발합니다(c_f = ZERO면 SELP = ZERO). 켠 쌍 집합 E는 27개 전부에서 시작합니다.
- 되돌림 규칙: 단계 전 argmax a_i, 단계 뒤 argmax b_i(둘 다 Sinkhorn 전)가 다르고 {a_i, b_i} ∉ E이면 행 i의 점수를 단계 전으로 되돌립니다.
- 안쪽 탐욕 제거: 안쪽 4 fold에서 바뀐 행이 있는 쌍 p마다 BA_in(E∖{p})를 잽니다. 가장 큰 쪽이 BA_in(E)보다 1e-12 넘게 크면 그 쌍을 끄고 되풀이합니다. 아니면 멈춥니다.
- **SELP는 판정군이 아닙니다.** H19에서 쌍 고르기는 nested로 −0.0030, 전체 OOF로 +0.0063이었습니다(과적합 약 0.009). 그래서 SELP는 쌍별 고침·망침을 읽는 진단으로만 씁니다.

## 4. 군

| 군 | 위치 | 단계 | 역할 |
|---|---|---|---|
| **BASE** | — | 없음 (v11 G) | 기준 |
| **SEL** | 게이트 뒤 | nested 211 | **판정군** |
| RA | 게이트 뒤 | nested ZERO + A군 | 변형 (a) 형제 잔차만 |
| RB | 게이트 뒤 | nested ZERO + B군 | 변형 (b) + Sibling Odds |
| SELP | 게이트 뒤 | SEL + 쌍 켜기·끄기(3.5) | 진단 |
| END | 마지막(SK 경로: Sinkhorn 뒤; G2 경로: G2 → Sinkhorn 뒤), argmax 앞 | nested 211 (END 위치로 다시 고름) | 진단: 공개 위치 |
| PUB_a | 마지막 | 고정 s 0.10, 네 회사 모두, SO 없음 | 참고: 공개 값 그대로(선택 없음, 모델은 M_f) |
| PUB_b | 마지막 | PUB_a + SO k 0.55, 문턱 0.8, SO 회사 claude·gpt·gemini, δ = log q | 참고: 공개 값 그대로 |
| SOV4 | 마지막 | s 0 + SO k 0.55, 문턱 0.8, 회사 claude·gpt·gemini, **δ = log_softmax(v4 `lora_oof`)** | 참고: 공개처럼 다른 모델 의견을 δ로 |
| BASE_D | — | D4P(GC4, nested T) | D4P 기준 |
| SEL_D | 게이트·D4P 뒤 | GC4 위에서 nested 211 (다시 고름) | D4P와 겹치는가 |

- 행 i에는 fold(src_i)의 c와 M을 씁니다(SK 경로는 src_i = i).
- SOV4는 `analysis_v4/oof_v4.npz` `lora_oof`(fold 밖 OOF)를 그대로 씁니다. 적합이 없습니다.

## 5. P0 (CPU, 한 실행)

### 5.1 P0-0 표 (비용 0, 코드에서)
- 1.2 표를 S3가 노트북 코드에서 다시 옮겨 같은지 확인합니다(R5a). 공개 노트북 21개의 `pngy_residual` 셀 md5 표와 942063f7과 다른 판의 diff 요약도 적습니다.
- 1.3 표의 H11·D4P 숫자는 로그에서 옮긴 값입니다. 바꾸지 않습니다.

### 5.2 잔차 모델 단독 (판정 안 함)
- 회사 안 정확도(정답이 F인 행에서 q의 F 열 argmax가 맞는 비율): q_oof, G(게이트 뒤), BL(블렌드). 회사별 표입니다. v12-H11 문체 27개 값과 나란히 적습니다(1.3).
- 형제 쌍 AUC(정답이 A 또는 B인 행, log q_A − log q_B): 5.4의 쌍 5개와 glm 쌍. G로 같은 값도 적습니다.
- **오답 겹침**: SK 오답 중 "예측과 정답이 같은 회사"인 행(회사 안 오답) 수, 그중 q 회사 안 argmax = 정답인 행 수와 비율.
- 단계가 건드리는 행: s 0.10, 네 회사일 때 g > 0인 행 비율, 회사 안 argmax가 바뀐 행 수(SK 전).

### 5.3 SK 표 (묶음 없음, 2,699행)
- 군 11개 각각 BA. 군 − BASE: Δ 점 추정, 95% 구간, P(Δ > 0), fold별 Δ, Δ > 0 fold 수, 바뀜/고침/망침. 프롬프트 150개 paired bootstrap 1,000회 seed 0(`analysis_v14/H31_d4p_push/h31_eval.py`의 `paired`와 같은 함수). SEL_D는 SEL_D − BASE_D로 잽니다.
- 선택 표: fold별 후보 211개의 BA_in·Δ_in(상위 10개와 ZERO, 공개 값 s 0.10 네 회사, 공개 값 + SO 0.55), 고른 c_f(SEL·RA·RB·END·SEL_D), c_full, SELP가 끈 쌍.
- **형제 쌍별 고침/망침**(S1 요청): SEL·RA·RB·SELP·PUB_a·PUB_b에서 바뀐 행을 (BASE 예측, 군 예측) 쌍으로 나눔. 27쌍 각각 바뀜/고침/망침, 그리고 "회사 밖"(Sinkhorn을 거쳐 회사가 바뀐 행) 한 줄.
- **형제 쌍 안 정확도 Δ**: 5.4의 쌍마다 정답이 A 또는 B인 행에서 sign(lp_A − lp_B)이 맞는 비율. lp는 SK 경로 최종 점수입니다. 군 − BASE.
- 라벨별 recall Δ(SEL − BASE), 회사 안 정확도 Δ(회사별).

### 5.4 목표 형제 쌍
docs/08 8쌍 중 같은 회사 쌍 5개: gemini-3.7-flash · gemini-3.8-flash, glm-5.3 · glm-5.3-flash, gpt-5.6-luna · gpt-5.6-sol, gemini-3.6-flash · gemini-3.7-flash, gpt-5.6-sol · gpt-5.6-terra. (S1의 "4쌍"인 D4P 4쌍 중 fable-5·glm 두 쌍은 회사 밖이라 이 단계가 회사 질량을 보존하는 한 직접 바꾸지 못합니다. Sinkhorn을 거친 간접 변화만 5.3 "회사 밖" 줄에 나옵니다.)

### 5.5 G2 test 경로 시뮬레이션 (주)
- `analysis_v14/H40_typo/sim_h40.py`(sim_h29.py 복사본, 행별 src·fold 처리와 끝 단계 자리가 있음)를 **복사해** `sim_h42.py`로 만들고 군과 단계만 바꿉니다. 시나리오 19개, 난수 `default_rng([crc32("h29_" + 이름), seed])`, seed 0~39(m18·merge_m18_f0.3은 R 1) = H29와 같은 682표본.
- 경로 (게이트 뒤 군): G[src] → 단계(c_{fold(src)}, q_oof[src]) → G2(추정 묶음) → 200행 이상이면 Sinkhorn → argmax. END·PUB·SOV4: G[src] → G2 → Sinkhorn → 단계 → argmax. D 군: GC4[src]에서 같은 경로.
- 군: 4장의 11개.
- 그룹 값(H29 sim과 같은 방식): **P6**(m18, m12, m9, m6, m3, mvar) Δ̄와 bootstrap(프롬프트 가중치 1,000회, seed 0) P(Δ̄ > 0)·2.5/97.5, **P7**(P6 + imb) 시나리오 평균 Δ 최솟값, H 6개 최솟값, 시나리오별 평균 Δ [반복 최소, 최대]·고침·망침. SEL_D는 BASE_D 대비.
- 형제 쌍별 고침/망침(SEL): m18·m6·m3 반복 합.

## 6. 재현·정합 점검 (R5a만 기록; 나머지는 하나라도 어긋나면 S3가 멈추고 S2에 알림)

| # | 점검 | 기대 | 허용 |
|:-:|---|---|---|
| R1 | v11 M1 / 게이트 뒤 / SK | 0.6342 / 0.6420 / 0.6446 | ±0.0005 |
| R1d | D4P(GC4) 게이트 뒤 / SK, Δ_SK(D4P − V11) | 0.6457 / 0.6468, +0.0022 P 0.807 4/5 (H31 R2) | ±0.0005, P ±0.01 |
| R2 | selftest: 모든 fold c = ZERO이면 모든 군 = BASE(또는 BASE_D) (SK·G2 경로 682표본); s 0·SO 없음이면 z′ = z; 켠 회사 없음이면 z′ = z | 바뀐 지문 0 | 정확히 (점수 ≤ 1e-12) |
| R3 | G2 BASE (시나리오, seed)별 BA = `out/v14/H29/sim_runs.csv` `ba_BASE`; BASE_D = `out/v14/H31/sim_runs.csv` `ba_D4P` | 같음 | ≤ 1e-9 |
| R4 | 누수: fold f 행의 y를 섞어(seed 100 + f) 다시 계산해도 M_f, M_{f,g}(g ≠ f)의 q와 고른 c_f가 같음 (SEL, 5 fold) | 같음 | 정확히 |
| R4b | 학습 행과 적용 행의 prompt_id 교집합 (M_f 5개, M_{f,g} 20개) | 0 | 0 |
| R5a | 1.2 표 옮김: 셀 9 md5 942063f7, 특징 52개·상수(C 0.03, 500, balanced, 166, 0.65, 0.10)·셀 33 SO 상수(0.55, ±3, 0.8, 회사 3개) | 같음 | 다르면 기록하고 노트북 값을 씀 |
| R5b | 공개 함수 동치: `Residual(sorted labels).fit(train 전체).predict_log_probability(z, train 텍스트)`(공개 클래스 그대로)와 h42lib RES(s 0.10, 네 회사, M_full)의 z′ (z = v11 G, 2,699행, 열 이름으로 맞춤) | 같음 | ≤ 1e-9 |
| R5c | SO 동치: 셀 33 블록을 함수로 옮긴 참조 구현의 refined_preds와 h42lib SO(k 0.55, 회사 3개) 뒤 argmax (z′ = R5b 결과, δ = log q) | 같음 | 정확히 |
| R6 | 질량 보존: 모든 군에서 회사별 logsumexp 차이(단계 전 vs 뒤, 모든 행), qwen·kimi 열 차이 | 0 | ≤ 1e-9 |

## 7. 커널 준비 (이번 작업은 셀 파일과 점검까지)

- **셀 파일** `analysis_v14/H42_sibres/sibres_cell.py`: v11 노트북 회사 게이트 셀 바로 뒤(G2 앞)에 넣을 코드입니다. `pngy_residual.py` 본문을 셀 안에 그대로 넣습니다(커널은 저장소 파일을 못 읽음). 커널 안에서 train.csv로 M_full을 적합하고 c_full 단계를 OOF와 test 게이트 뒤 lp에 적용합니다. `CFG["sibres42"]` = c_full(s, k, 켠 회사), `"off"`면 그대로입니다. 로그 줄: test 행 수, g > 0 행 수, 바뀐 argmax 수.
- **셀 점검** `check_cell.py`: 셀 파일을 exec해 2,699행에서 c_full을 M_full로 적용한 점수가 h42lib의 같은 계산과 같은지(≤ 1e-9) 봅니다. 작은 test(0·1·2·3·5행)와 3행 smoke(`data/name-that-llm/test.csv`)에서 죽지 않는지도 봅니다.
- 노트북 `name_that_llm_v14_H42.ipynb`·커널 push·실행·제출은 **하지 않습니다**. 채택이나 LB 확인 후보가 되면 S2가 S1에 올리고, S1이 정하면 별도 지시로 합니다(H29 LB 확인과 같은 절차).

## 8. 판정 (실행 전 고정, S1 공통 LB 후보 기준 그대로)

| # | 조건 (SEL − BASE) | 기준 |
|:-:|---|---|
| **C1** | SK Δ, P(Δ > 0), Δ > 0 fold | Δ **≥ +0.004**, P **≥ 0.90**, fold **≥ 4/5** |
| **C2 (주)** | G2 경로 P6 Δ̄ | **> 0** (P(Δ̄ > 0)는 함께 보고) |
| **C3** | G2 경로 P7 시나리오 평균 Δ 최솟값 | **≥ −0.003** |

결론 규칙:
- **채택(LB 후보)**: C1·C2·C3 모두 참. → S1에 worker_done으로 후보(c_full, 셀 파일)를 보고합니다.
- **보류 + S1 LB 확인 ask** (후처리라 OOF로 끝까지 못 가리는 경우, "기준 근처"): C1이 거짓이지만 아래 셋이 모두 참.
  1. C2·C3 참.
  2. SK Δ **≥ +0.002** 그리고 SK 고침 > 망침.
  3. Δ > 0 fold **≥ 3/5**.
  → S1에 `ask`로 LB 확인 여부를 묻습니다(H29와 같은 처리). 참고: H29는 G2 Δ̄ +0.0038로 LB −0.004였습니다. 이 사실을 ask 본문에 함께 적습니다.
- **기각**: C2 거짓(Δ̄ ≤ 0), **또는** SK Δ < 0, **또는** SK 망침 > 고침. (nested가 다섯 fold 모두 ZERO를 고르면 SEL = BASE, Δ̄ = 0이라 기각입니다. 뜻: "몫 없음".)
- **보류**: 그 밖.
- 함께 보고(판정 안 함): RA·RB(변형 (a)·(b)), SELP(쌍 켜기·끄기), END(공개 위치), PUB_a·PUB_b(공개 값), SOV4, **SEL_D − BASE_D(D4P 위에서 이득이 남는가)**, 5.2 잔차 모델 단독, 형제 쌍별 고침/망침, 형제 쌍 안 정확도 Δ.
- 코드·환경 실패로 숫자를 못 내면 판정하지 않고 `failed`로 보고합니다.

## 9. 파일과 비용

| 항목 | 위치 |
|---|---|
| 설계·S3 스펙 (S2) | `analysis_v14/H42_sibres/design.md`, `spec_S3.md` |
| 공개 코드 사본 (S3) | `pngy_residual.py` (셀 9 원문, 출처 주석 한 줄만 더함) |
| 라이브러리 (S3) | `h42lib.py` (M_f·M_{f,g}·M_full, q, 단계 RES·SO, 후보 211개 순서, nested 선택, 쌍 켜기·끄기; `h24lib`·`h31_eval.paired`는 import·복사만) |
| P0·SK (S3) | `h42_p0.py` → `out/v14/H42/p0.json`, `sel.json`, `pairs.csv`, `logs/h42_p0.log` |
| G2 test 경로 (S3) | `sim_h42.py` (sim_h40.py 복사) → `out/v14/H42/sim_runs.csv`, `sim_res.json`, `logs/sim_h42.log` |
| 판정 줄 (S3) | `h42_verdict.py` → `logs/h42_verdict.log` (C1·C2·C3, ask 조건 1~3, 종합) |
| 셀 (S3) | `sibres_cell.py`, `check_cell.py` → `logs/check_cell.log` |
| 실행 | `run_h42.sh` (단계 `selftest` = R1·R1d·R2·R3·R4·R4b·R5b·R5c·R6, `all` = p0 → sim → verdict → check_cell) |
| 결과 | `analysis_v14/H42_sibres/result.md` (숫자는 로그에서 그대로, 판정은 S2) |

- 파이썬 `.venv/bin/python`. 패키지 설치 없음. GPU 없음. 다른 가설 파일은 import·복사만 하고 고치지 않습니다.
- 비용(추정): LR 적합 4회사 × (5 + 20 + 1) = 104번(행 수백, 특징 52개라 수 초). SK nested는 후보 211 × 바깥 5 × (게이트 뒤, END, SEL_D) 위치, Sinkhorn 한 번에 수십 ms라 10~20분. G2 시뮬레이션 682표본 × 군 11 → 20~40분. 메모리 2~3GB. expq: est_mem_gb 3, est_cores 2, timeout_h 3. 산출물 수 MB.
