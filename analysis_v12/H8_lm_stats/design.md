# 실험 12-H8 설계: 대리 LM(Qwen3-4B-Base)의 토큰 확률 통계로 학습한 LR 분기를 v11 블렌드에 섞기

작성: S2 "실험 설계 v12-H8" (dispatch ctx_75e39ee98f6d), 2026-11-30. 상위: S1 "가설 제안" (v12, ctx_c46b8714a863). 출처: 리포트 §4.4 변형.
**실행 전에 쓴 문서입니다. 7장의 판정 기준과 3·4장의 고정값은 결과를 본 뒤 바꾸지 않습니다.**

## 1. 가설과 바꾸는 요소

- 가설: 동결한 공개 LM **Qwen3-4B-Base**(LoRA 없는 원본, 전체 층 + lm_head)로 지문의 다음 토큰 확률 통계(log p 평균·분산·분위수, 엔트로피, top-k 일치 비율, 순위 분포 등 26개)를 재고, 그 통계로 학습한 작은 LR 분기를 v11 블렌드에 w = 0.1로 섞으면 **게이트 + Sinkhorn OOF BA**가 오릅니다.
- 바꾸는 요소는 **LM 통계 LR 분기를 블렌드에 더하는 것 하나**입니다. 분기(n-gram v8, LoRA v9, DeBERTa H4), 분기별 온도, 블렌드 가중치의 비(0.6 / 0.2 / 0.2), 회사 게이트(α gpt 0.75, gemini 0.25, claude 0.5, glm 1.0, C 1.0, 특화 LR 입력은 세 분기 log 확률 그대로), G2 γ(n_c), Sinkhorn(ρ 0.35)은 v11 그대로입니다.
- 분기 재학습이 없습니다. GPU는 LM 순전파 한 번(train 2,699행)에만 씁니다.

### 리포트 §4.4와 다른 점

| | 리포트 §4.4 | 이 실험 |
|---|---|---|
| LM | 대상 모델(GLM-5.3 GGUF 등) | **대리 LM** Qwen3-4B-Base (v11 LoRA와 같은 백본, 원본) |
| 원리 | "자기 텍스트에서 perplexity가 낮다" | 모델마다 다른 **예측 가능성 분포**(어휘 선택이 얼마나 뻔한지) |
| 결과 | 9시간·T4 제한으로 대부분 포기 | train 지문이 짧아(평균 115단어, 최대 274단어) T4 수 분 |

## 2. 목표 쌍, 방향, 근거, 위험

- 목표 쌍(주 목표 4쌍): gemini-3.7-flash · gemini-3.8-flash(게이트 뒤 상호 오답 86), glm-5.3 · glm-5.3-flash(70), claude-fable-5 · glm-5.3-flash(57), claude-fable-5 · glm-5.3(58). 값은 hypotheses_v12.md "쌍별 v10 → v11 변화"(v11 게이트 뒤)입니다.
- 방향: **다른 방향(새 정보원).** 이 4쌍에 대해 v11~v12에서 해 본 것은 모두 효과가 없었습니다.

| 시도 | 종류 | 결과 |
|---|---|---|
| v11-H9, v11-H11 | 데이터 보강 | 기각 (Δ −0.0028, −0.0022) |
| v11-H4 | 같은 백본 강화 | GPT 쌍만 고침, 4쌍 쌍 AUC 변화 −0.000 ~ +0.009 |
| v11-H10, v12-H2 | 같은 정보의 다른 헤드 | 기각 / 보류 |
| v12-H5 | 학습 목표 변경 | 짝 정확도 0.7838 → 0.7880, 주 지표(게이트 + Sinkhorn) −0.0022 |

- 근거: 지금 분기는 모두 지문을 **분류 목적으로** 학습한 표현입니다. LM의 다음 토큰 확률은 분류 학습과 무관한 정보입니다. glm-5.3 vs glm-5.3-flash처럼 크기·증류가 다른 모델 쌍은 출력 엔트로피나 "뻔함"이 다를 수 있습니다(추정, 확인된 숫자 없음).
- 위험 (미리 적어 둠)
  - 통계는 26개뿐이라 18라벨 단독 BA가 낮을 것입니다(추정 0.10~0.20). 그래서 쌍 AUC 사전 점검(5.1)을 먼저 봅니다.
  - **길이 상관**: 통계가 지문 길이와 얽힐 수 있습니다. docs/08 5.7절은 길이 신호가 train에만 있고 풀에는 없다고 적었습니다. 그래서 (1) 길이 자체(단어 수·토큰 수)는 넣지 않고, (2) 앞 8토큰을 빼서 문맥 없는 토큰의 비율이 길이에 따라 달라지지 않게 하고, (3) 각 통계와 log 단어 수의 상관을 보고하고, (4) 길이를 빼낸 판(LMR)도 이득이 있어야 채택합니다(C5).
  - **주제 상관**: 예측 가능성은 주제에 크게 좌우됩니다(추정). test에는 prompt_id가 없어 프롬프트별 중심화는 못 합니다. fold가 프롬프트 그룹이라 OOF는 정직하지만, 이득이 작을 수 있습니다.
  - v12-H1·H3에서 게이트 뒤 이득이 Sinkhorn·G2 뒤에 남지 않았습니다. 그래서 주 지표를 게이트 + Sinkhorn으로 하고 G2 test 경로를 채택 조건에 넣습니다.
  - 기대 크기(추정, 판정과 무관): 게이트 + Sinkhorn Δ −0.002 ~ +0.004.

## 3. LM 통계 (실행 전 고정)

### 3.1 대리 LM과 실행 환경 결정

- LM: **Qwen3-4B-Base**(HF `Qwen/Qwen3-4B-Base`, 받은 커밋 sha를 로그에 적음). `AutoModelForCausalLM`, **fp16**, `attn_implementation="sdpa"`, eval, `torch.no_grad()`. LoRA는 붙이지 않습니다.
- 실행 환경: **Colab T4 한 대(S4)**. 더 작은 Qwen3-1.7B·0.6B를 CPU에서 돌리는 안은 쓰지 않습니다. 이유:
  - 4B를 CPU에서 돌리면 fp32 16GB로 이 서버(23GB, 다른 서비스 약 9GB)에 못 올립니다. 시간도 약 9시간 이상입니다(4B × 2 FLOP × 40만 토큰 ≈ 3e15, 4코어 약 100 GFLOPS, 추정).
  - 0.6B·1.7B로 바꾸면 LM이 다른 모델이 되어 가설(4B 원본)과 달라집니다. 커널에서도 이미 올리는 4B를 쓰는 편이 커널 비용이 작습니다.
  - T4에서는 4B 순전파가 train 전체에 수 분입니다(40만 토큰, 추정).
- 비용 추정: VM 준비·패키지 약 10분, HF에서 가중치 약 8GB 받기 약 5분, 순전파 약 5~10분, 합계 **약 30분**(최대 45분). VRAM 약 10GB(가중치 8GB + 배치 logits). `NTL_STOP_AT` = VM 시작 + 1.5시간.

### 3.2 입력과 토큰별 값

- 지문: `data/name-that-llm/train.csv`(없으면 `data/train.csv`)의 `text`. 저장은 train.csv 행 순서와 `id`로 하고, 평가에서 `analysis_v10/oof_v10.npz`의 `ids` 순서로 맞춥니다.
- 입력 = `[<|endoftext|>]` + `tok(text, add_special_tokens=False)`(텍스트 토큰은 최대 512개로 자름). 첫 토큰 `<|endoftext|>`(Qwen 문서 구분자)는 첫 텍스트 토큰을 예측할 문맥입니다. train 최대 274단어라 잘림은 없을 것입니다(잘린 지문 수를 로그에 적음).
- 텍스트 토큰 x_1 … x_n 각각(위치 t의 logits = 앞 토큰들로 x_t를 예측한 것)에서 **float32로** 계산합니다(logits를 float32로 바꾼 뒤 `log_softmax`, 전체 어휘):
  - lp_t = log p(x_t | x_<t)
  - H_t = −Σ_v p_v log p_v (예측 분포의 엔트로피)
  - V_t = Σ_v p_v (log p_v)² − H_t² (예측 분포에서 log p의 분산, Fast-DetectGPT 분모)
  - r_t = 1 + #{v : logit_v > logit_{x_t}} (실제 토큰의 순위, 1이 top-1)
  - m_t = max_v p_v
  - ws_t = 토큰 x_t를 단독 decode한 문자열의 첫 글자가 공백류(`str.isspace()`)인지 (단어 시작 토큰)
- 배치: 길이로 정렬해 묶고 오른쪽 패딩, attention mask로 패딩을 가립니다. 패딩 위치는 버립니다.
- 저장 `out/v12/H8/lm_tokens_train.npz`: `ids`, `offsets`(지문별 시작, 길이 n+1), `lp`, `H`, `V`(float32), `r`(int32), `m`(float32), `ws`(bool), `n_tok`, `trunc`, `model_sha`, `dtype`. 지문 2,699개 × 평균 약 150토큰이라 약 10MB입니다(추정).

### 3.3 통계 26개 (지문마다, 순서 고정)

**앞 8개 텍스트 토큰은 버리고 t ≥ 9인 토큰만 씁니다**(문맥이 거의 없는 토큰의 비율이 길이에 따라 달라지는 것을 막음). 아래에서 평균·분산은 그 토큰들 위에서 잽니다. 가장 짧은 지문(36단어)도 약 30토큰 이상 남습니다(추정, 남은 토큰 수 최솟값을 로그에 적음). 표준편차는 `ddof=0`, 분위수는 `np.quantile`(linear)입니다.

| # | 이름 | 정의 |
|:-:|---|---|
| 1 | lp_mean | mean lp |
| 2 | lp_std | std lp |
| 3~8 | lp_q05, lp_q10, lp_q25, lp_q50, lp_q75, lp_q90 | lp 분위수 |
| 9 | H_mean | mean H |
| 10 | H_std | std H |
| 11 | H_med | median H |
| 12 | lpH_mean | mean(lp + H) (실제 토큰이 예측 분포의 기대보다 얼마나 뻔한지) |
| 13 | fdg | mean(lp + H) / sqrt(mean V) (Fast-DetectGPT 판정량을 토큰 수로 나눠 길이와 무관하게 한 것) |
| 14 | V_mean | mean V |
| 15 | top1 | mean[r = 1] |
| 16 | top5 | mean[r ≤ 5] |
| 17 | top10 | mean[r ≤ 10] |
| 18 | rank_gt100 | mean[r > 100] |
| 19 | logr_mean | mean log r |
| 20 | logr_std | std log r |
| 21 | maxp_mean | mean m |
| 22 | p_mean | mean exp(lp) |
| 23 | surp_frac | mean[lp < log 0.01] |
| 24 | lp_drift | (뒤 절반 토큰의 mean lp) − (앞 절반 토큰의 mean lp). 쓰는 토큰을 순서대로 반으로 나눔(홀수면 가운데 토큰은 뒤 절반) |
| 25 | ws_lp_mean | 단어 시작 토큰(ws)의 mean lp (하위 단어 이어 붙이기를 뺀 "어휘 선택"의 뻔함) |
| 26 | ws_top1 | 단어 시작 토큰의 mean[r = 1] |

- 단어 수, 토큰 수, 문자 수는 **넣지 않습니다**(길이 신호).
- 계산 함수는 `analysis_v12/H8_lm_stats/h8lib.py`의 `lm_feats(tok_npz)` 하나로 둡니다. 평가와 (채택 시) 노트북이 같은 코드를 씁니다.
- 저장 `out/v12/H8/lm_feats.npz`: `ids`(oof_v10 순서), `X`(2,699 × 26, float64), `names`, `logwc`(log 단어 수, 길이 점검용·LR 입력 아님).

### 3.4 LR 분기와 섞기

- 분기 M (판정군 LMS): fold k마다(`h1lib.load_base()["folds"]`, 프롬프트 그룹 5-fold) fold 밖 행으로 `StandardScaler` → `LogisticRegression(C=1.0, max_iter=5000)`(lbfgs, 다항 18라벨, 나머지 기본값) 학습, fold k 행에 `predict_log_proba`. 결정적입니다.
- 온도: 다른 분기와 같은 방식 `T_M = h1lib.best_t(LR OOF log 확률, y)`(그리드 0.05~3, OOF NLL 최소), `M = lsm(LR OOF log 확률, T_M)`.
- 섞기: `MIX = (1 − w) · BLEND + w · M`, **w = 0.1 고정**. BLEND = 0.6·LoRA + 0.2·DeBERTa + 0.2·n-gram(온도 뒤 log 확률). 즉 기존 세 분기를 0.9배로 줄이고 M에 0.1을 줍니다.
- 그다음 회사 게이트를 v11 그대로 겁니다(`Blend.gate(MIX)`). 특화 LR 입력은 세 분기 log 확률 그대로이고 M을 넣지 않습니다(v12-H3과 같은 방식).
- 대안이던 "목표 쌍 라벨에만 거는 게이트(v12-H7 방식)"는 고르지 않았습니다. 목표 4쌍이 세 회사 다섯 라벨에 걸쳐 게이트 하나로 묶기 어렵고, v12-H7이 같은 세 라벨 게이트를 이미 시험하고 있어서 겹치지 않게 블렌드 섞기를 골랐습니다.

## 4. 군 (실행 전 고정)

| 군 | 점수 | 역할 |
|---|---|---|
| **BASE** | v11: gate(BLEND) | 기준 |
| **LMS** | gate(0.9·BLEND + 0.1·M), M = 3.3의 26개 통계 LR | **판정군** |
| LMR | 같은 MIX, M을 길이 뺀 통계 LR로 바꿈: fold k마다 fold 밖 행으로 통계마다 OLS `x_j ~ 1 + logwc`를 맞추고 모든 행에서 잔차를 씀 → 같은 Scaler·LR·T | 길이 아닌 몫 (C5) |
| 참고 LEN | 같은 MIX, M을 길이만 쓴 LR(입력 logwc, log 토큰 수)로 바꿈 | 길이만으로 얼마나 되는지 |
| 참고 w 표 | LMS에서 w ∈ {0.05, 0.1, 0.2, 0.3}, nested w(바깥 fold k를 뺀 4개 fold의 SK BA가 가장 높은 w를 fold k에) | 판정에 안 씀 |
| 참고 C 표 | LMS에서 C ∈ {0.1, 0.3, 1, 3} (w 0.1) | 판정에 안 씀 |

- DeBERTa 세 가지로 계산합니다: **판정 = H4**(`out/v11/H4/ntl_deb_v11h4_oof.npz`). 가드 = C0(`out/v11/H4/c0/ntl_deb_v11c0_oof.npz`), v10(`analysis_v10/oof_v10.npz`의 `deb_logits`). M은 DeBERTa와 무관하므로 그대로 쓰고, 블렌드·게이트만 그 DeBERTa로 다시 계산합니다(BASE·LMS만).

## 5. 지표

### 5.1 사전 점검 P0 (정보가 있는지 먼저 봄)

- **쌍 LR AUC**: 주 목표 4쌍과 나머지 4쌍(docs/08 8쌍) 각각, 두 라벨 행만 써서 fold 밖으로 `StandardScaler` → `LogisticRegression(C=1.0, max_iter=5000)` 이진 학습, fold 행의 `decision_function`을 모아 AUC(라벨 A = 1). 통계 26개(LMS), 길이 뺀 26개(LMR, 잔차는 그 쌍 학습 행으로 맞춤), 길이 2개(LEN) 세 가지.
- 18라벨 LR 단독: M의 OOF BA, 8쌍의 쌍 AUC(M에서 log p(A) − log p(B)).
- 각 통계와 logwc의 Spearman 상관(2,699행), |ρ|가 가장 큰 5개.
- 통계마다 주 목표 4쌍의 같은 프롬프트 짝 효과 크기 dz(docs/08 용어, 짝마다 A − B, 평균/표준편차), |dz| 상위 3개(참고).
- **P0 규칙: 주 목표 4쌍의 LMS 쌍 LR AUC가 모두 0.55 미만이면 블렌드 평가 없이 기각합니다.** (5.2 이후는 계산하더라도 판정에 쓰지 않습니다.)

### 5.2 OOF (h4_eval.py 방식)

- **SK (주) = 게이트 + Sinkhorn OOF BA**: gate(MIX) → `sinkhorn_balance`(ρ 0.35, n_iter 10, damping 0.5, OOF 2,699행 전체, h1lib) → argmax. V11(BASE) 값 0.6446.
- M1 = 블렌드(게이트 전) BA, M2 = 게이트 뒤 BA(V11 0.6420).
- Δ: 같은 행에서 짝지은 BA 차이. 95% 구간과 P(Δ > 0)는 프롬프트 150개 단위 paired bootstrap 1,000회(rng seed 0, h4_eval.py와 같은 BOOT 생성 순서, h3_eval.py 178~182행을 옮겨 씀). fold 부호: fold별 BA 차이가 0보다 큰 fold 수(0은 양수로 세지 않음).
- **G2 test 경로**: `analysis_v12/H3_gbdt_meta/sim_h3.py`를 복사해 군만 BASE · LMS · LMR로 바꿉니다. G는 sim_h3.py처럼 H1 `common._lsm`으로 만든 `Blend(..., lsm_fn=_lsm)`(bh)에서 계산하고, M은 h8_eval이 저장한 `out/v12/H8/lm_oof.npz`의 값을 그대로 씁니다: `G_LMS = bh.gate(0.9 · bh.blend(W_BASE) + 0.1 · M_LMS)`. 점수 G → `center_by_cluster_gamma(G, cl, GAMMA_FNS["G2"])` → 지문 200개 이상이면 Sinkhorn → argmax. 시나리오 17개, 난수 규칙, Δ̄(P 6개 m18, m12, m9, m6, m3, mvar 평균 Δ의 같은 가중 평균)와 그 bootstrap은 sim_h3.py 그대로입니다.
- **8쌍 지표**: `pair_v10_v11.py`의 `pair_stats`(옮겨 씀)로 **게이트 뒤 점수**(gate(MIX), Sinkhorn 전)의 상호 오답(A→B + B→A), 두 recall, 쌍 AUC. hypotheses_v12.md 표와 같은 정의입니다. SK 점수로도 같은 표를 냅니다(참고).

### 5.3 재현 점검 (하나라도 어긋나면 멈추고 S2에 알림. R5만 기록)

| # | 점검 | 기대값 | 허용 |
|:-:|---|---|---|
| R1 | H4 BASE: M1 / M2 / SK | 0.6342 / 0.6420 / 0.6446 | ±0.0005 |
| R1b | v10 DeBERTa BASE: M1 / M2 / SK | 0.6320 / 0.6383 / 0.6390 | ±0.0005 |
| R2 | 토큰 값 점검(GPU 로그): 지문 20개에서 mean lp(모든 텍스트 토큰) vs `model(input_ids, labels=…)`의 −loss(같은 위치) | 같음 | ≤ 2e-3 (fp16) |
| R3 | 토큰 값 단위 점검(CPU, 작은 무작위 Qwen3 config, fp32): lp·H·V·r·m을 토큰 하나씩 naive 루프로 다시 계산 / 배치 1개 vs 패딩 섞인 배치 4개 | 같음 | ≤ 1e-4 |
| R4 | test 경로: BASE의 (시나리오, seed)별 BA = `out/v12/H3/sim_runs.csv` BASE 줄 | 같음 | ≤ 1e-9 |
| R5 | BASE 8쌍 줄 = `analysis_v12/pair_table/logs/pair_v10_v11.log` "v11 게이트 뒤" (8쌍 합 418, 전체 오답 966) | 같음 | 정확히 (기록만) |
| R6 | 누수: 바깥 fold마다 Scaler·LR·잔차 OLS 학습 행과 예측 행의 prompt_id 교집합 | 0개 | 0 |
| R7 | 정렬: `lm_feats.npz`의 ids = `oof_v10.npz`의 ids, 2,699행 모두 유한값 | 같음 | 정확히 |

- selftest(GPU 결과 전, CPU): 통계 자리에 가짜 입력(난수 26열, seed 0)을 넣고 **w = 0**으로 LMS = LMR = BASE를 만들어 모든 Δ(OOF, test 경로)가 정확히 0인지 봅니다. (블렌드를 0.9배 하면 게이트 혼합 비율이 바뀌므로, 균등 M으로는 Δ = 0이 되지 않습니다.)

## 6. 함께 보고할 것 (판정에 안 씀)

- P0 표 전부(5.1).
- 요약 표(H4): BASE / LMS / LMR / LEN의 M1, M2, SK. 차이 줄 LMS − BASE, LMR − BASE, LEN − BASE, LMS − LEN(SK·M2 각각 점 추정, 95% 구간, P, fold별 Δ).
- 가드 표: C0, v10에서 BASE / LMS의 M2, SK와 Δ.
- 바뀐 지문 수, 고침(BASE 오답 → LMS 정답), 망침(BASE 정답 → LMS 오답). M2·SK 각각.
- 8쌍 표(BASE → LMS, 게이트 뒤와 SK 두 가지): 상호 오답, A→B / B→A, 두 recall, 쌍 AUC. 8쌍 합과 전체 오답 수. 라벨별 SK recall 변화.
- w 표, nested w, C 표. T_M, M의 OOF NLL(온도 뒤).
- G2 test 경로: 시나리오별 평균 Δ(LMS − BASE, LMR − BASE), Δ̄의 bootstrap 구간, m18의 주 목표 4쌍 상호 오답.
- LR 계수: 통계 26개의 |w|(18클래스 평균, fold 평균) 상위 5개(참고).
- GPU 실행: 모델 sha, 지문·토큰 수, 잘린 지문 수, t ≥ 9 토큰 수 최솟값, 순전파 시간, 최대 VRAM.

## 7. 판정 기준 (실행 전 고정. 결과를 본 뒤 바꾸지 않음)

DeBERTa = H4. Δ는 같은 DeBERTa의 BASE 대비입니다.

- 문턱 근거: LoRA 시드만 바꿔도 게이트 + Sinkhorn이 −0.0015 / −0.0044 움직였습니다(v12-H4, `h4_eval.log` 59·64행). 그래서 주 문턱을 v12-H5·H7의 +0.0030보다 높은 **+0.0040**으로 둡니다. 이 실험은 분기를 다시 학습하지 않으므로 그 잡음이 직접 들어오지는 않지만, test의 다른 분기 실현에서 남을 크기를 요구합니다. DeBERTa 실현을 바꾼 가드(G1·G2)도 둡니다.

| # | 조건 | 기준 | 판정 |
|:-:|---|---|---|
| P0 | 주 목표 4쌍 LMS 쌍 LR AUC 중 0.55 이상인 쌍 | ≥ 1개 | 아니면 바로 기각 |
| **C1 (주)** | Δ_SK(LMS − BASE), P(Δ > 0), Δ > 0인 fold 수 | Δ ≥ +0.0040, P ≥ 0.90, ≥ 4/5 | 채택 조건 |
| C2 | G2 test 경로 P 6개 Δ̄(LMS − BASE) | ≥ 0 | 채택 조건 |
| C3 | G2 test 경로 P 7개(+ imb) 시나리오 평균 Δ(LMS − BASE)의 최솟값 | ≥ −0.0030 | 채택 조건 |
| C4 | 주 목표 4쌍 중 게이트 뒤 상호 오답이 BASE보다 줄어든 쌍 수 | ≥ 2/4 | 채택 조건 |
| C5 | Δ_SK(LMR − BASE) (길이를 뺀 통계로도 이득) | > 0 | 채택 조건 |
| G1 | 가드: C0 DeBERTa에서 Δ_SK(LMS − BASE) | ≥ 0 | 채택 조건 |
| G2 | 가드: v10 DeBERTa에서 Δ_SK(LMS − BASE) | ≥ −0.0020 | 채택 조건 |

결론 규칙:
- **기각**: P0 거짓, **또는** Δ_SK(LMS − BASE) ≤ 0, **또는** C2의 Δ̄ < −0.0020.
- **채택**: C1~C5, G1, G2 모두 참. → 8장 후보를 만듭니다.
- **보류**: 그 밖. 숫자와 함께 S1에 올립니다(S1이 다음을 정함).
- GPU 실행이 끝나지 못하면(코드·환경 실패가 고쳐지지 않음) 판정하지 않고 `failed`로 보고합니다.

## 8. 채택되면: v12 후보 (커널 준비까지만)

1. 노트북 `name_that_llm_v12_H8.ipynb` = `name_that_llm_v11.ipynb`에 **LM 통계 셀 하나**를 DeBERTa 셀(셀 22) 뒤, 블렌드 셀(셀 24) 앞에 넣고, 블렌드 셀의 OOF·test 블렌드에 `0.9 · blend + 0.1 · M`을 적용하는 줄을 넣고, 셀 0 머리말 한 줄을 바꿉니다. 생성 도구 `analysis_v12/H8_lm_stats/make_v12_H8.py`(v11 `make_v11.py` 방식, 끝에 v11과 코드 셀 줄 단위 diff 출력).
   - LM 통계 셀: LoRA·DeBERTa 모델을 지운 뒤(`gc`, `torch.cuda.empty_cache`) LoRA 셀과 같은 Qwen 기본 폴더(`model_sources` `qwen-lm/qwen-3/Transformers/4b-base/1`)에서 `AutoModelForCausalLM`을 fp16으로 올려 **train과 test 둘 다** 3.2절 토큰 값을 계산합니다. 통계는 `h8lib.lm_feats`와 같은 코드(셀 안에 그대로 복사)입니다.
   - OOF: `cv_folds`에서 3.4절대로 M_oof와 T_M. test: train 2,699행 전체로 Scaler·LR 학습 → test 통계에 적용 → T_M을 건 log 확률 M_test.
   - LM 통계 OOF BA, MIX 블렌드·게이트 뒤 OOF BA, 순전파 시간을 출력합니다. 뒤 셀(게이트, G2, Sinkhorn)은 v11 그대로입니다.
   - 커널 시간 증가(추정): 모델 올리기 약 2분 + train·test 약 6,700지문 순전파 약 5~10분 = **약 10~15분**(v11 커널 약 32분 → 약 45분).
2. 커널 폴더 `analysis_v12/H8_lm_stats/kernel/`: `kernel-metadata.json`(id `blkbeansoymilk/name-that-llm-v12-h8`, `"is_private": true`, 데이터·모델 소스·docker·가속기는 `analysis_v11/v11_final/kernel/kernel-metadata.json`과 같게), `name-that-llm-v12-h8.ipynb`(노트북 사본, 바이트까지 같음).
3. 로컬 점검: 노트북 LM 통계 셀의 통계·LR 함수를 뽑아 `out/v12/H8/lm_tokens_train.npz`로 돌려 h8_eval의 LMS M2·SK와 같은지 확인합니다(±0.0005). 커널의 Qwen 파일(Kaggle 모델)과 HF 파일의 차이는 실행 전에는 잴 수 없으므로, 커널이 train 통계 26개의 평균을 출력하게 해 두고 Colab 값과 비교할 수 있게 합니다.
4. **커널 push·실행·대회 제출은 하지 않습니다.** S2가 후보를 S1에 `worker_done`으로 올리고, S1이 정합니다.

## 9. 파일과 비용

| 항목 | 위치 |
|---|---|
| 설계(S2) | `analysis_v12/H8_lm_stats/design.md`, S3 스펙 `spec_S3.md` |
| GPU 스크립트(S3) | `analysis_v12/H8_lm_stats/lm_tokens.py`(3.2, R2), `analysis_v12/H8_lm_stats/colab/`(v12-H5 `colab/` 도구를 복사해 고침) |
| CPU 코드(S3) | `h8lib.py`(lm_feats, LR·잔차·M 함수), `unit_tokens.py`(R3), `h8_eval.py`(5.1·5.2 OOF, R1·R5~R7), `sim_h8.py`(test 경로, R4), `run_h8.sh` |
| 로그 | `analysis_v12/H8_lm_stats/logs/` (`colab_lm_tokens.log`, `unit_tokens.log`, `h8_eval.log`, `sim_h8.log`, `run_h8.log`) |
| 결과 요약 | `analysis_v12/H8_lm_stats/result.md` (S3가 숫자를 로그에서 그대로 옮김, 판정은 S2) |
| 산출물(git 제외) | `out/v12/H8/lm_tokens_train.npz`, `lm_feats.npz`, `lm_oof.npz`(ids, M_LMS·M_LMR·M_LEN, T), `sim_runs.csv` |

- GPU: Colab T4 약 30분(최대 45분), VRAM 약 10GB(3.1절).
- CPU: 평가 수 분 + test 경로 약 3분(추정), RSS 1.5GB 이하(추정). expq `cpu` 한 작업(est_mem_gb 1.5, est_cores 2, OMP_NUM_THREADS=2, timeout_h 1). R3 단위 점검은 작은 무작위 Qwen3로 `out/v11/H4/smoke/venv`(torch 2.15 CPU, transformers 5.24.1)에서 돌립니다(1GB 이하).

## 10. GPU 결정 (S1, 2026-11-30, 실행 전)

- S1이 **Colab T4 1대, 최대 45분**을 승인했습니다. S4(`ctx_ea59e09f0ee3`)에 '종류: colab'으로 요청하고 `out/orchestration/requests.md`에 적습니다.
- v12-H9(약 5~6시간)가 뒤에 Colab을 씁니다. H8을 먼저 짧게 끝내고 VM을 바로 반납합니다.
- 판정 기준(7장)은 바꾸지 않습니다. P0에서 기각되면 블렌드 평가 없이 끝내도 된다고 S1이 허락했지만, CPU 몇 분이라 h8_eval·sim_h8는 그대로 돌리고 판정에는 쓰지 않습니다(7장 규칙대로).
