# 실험 12-H11 설계: 문체 잔차 모델로 하는 V40A 형제 잔차 (회사 질량 보존)

작성: S2 "실험 설계 v12-H11" (dispatch ctx_c08a7a4ef3c2), 2026-11-30. 상위: S1 "가설 제안" (v12, ctx_c46b8714a863). 출처: 리포트 §4.3 (Roman Tamrazov V40A).
**실행 전에 쓴 문서입니다. 7장의 판정 기준과 3·4장의 고정값(피처, C, α 격자, α 고르는 절차, 적용 순서)은 결과를 본 뒤 바꾸지 않습니다.**

## 1. 가설과 바꾸는 요소

- 가설: v11 회사 게이트 뒤 log 확률에 **회사 안 문체 잔차**를 모든 지문에 더하면(회사 질량 logsumexp는 그대로 되돌림) **게이트 + Sinkhorn OOF BA**가 오릅니다. 잔차는 회사마다 문체 통계량 27개로 학습한 회사 안 LR의 중심화한 log 확률입니다(GPT 5, Gemini 4, Claude 5, GLM 2).
- 바꾸는 요소는 **문체 잔차를 질량 보존으로 더하는 것 하나**입니다. 분기(n-gram v8, LoRA v9, DeBERTa H4), 분기별 온도, 블렌드(lora 0.6 / deb 0.2 / ng 0.2), 회사 게이트(α gpt 0.75, gemini 0.25, claude 0.5, glm 1.0, C 1.0), G2 γ(n_c), Sinkhorn(ρ 0.35)은 v11 그대로입니다.
- 분기 재학습이 없습니다. CPU만 씁니다(수 분). GPU는 쓰지 않습니다.

## 2. 근거, 다른 점, 목표 쌍

### 2.1 v6에서 해 본 V40A와 다른 점

| | v6 V40A (`analysis_v6/inject.py`, report.md 6·36·47행) | 이번 (v12-H11) |
|---|---|---|
| 잔차 모델 입력 | "stack": 분기 로짓(n-gram·LoRA)의 회사 열 → 회사 안 LR (게이트 특화 LR과 같음) / "text": TF-IDF char 3~5 + word 1~2 LR | **문체 통계량 27개** (`analysis_intra_org/features.py` `feats`, log1p) |
| 결과 | nested ΔBA stack +0.0004, text −0.0004 (v4 OOF, 게이트 없이 단독 적용) | — |
| 적용 자리 | v4 블렌드 위 (게이트 대신) | **v11 회사 게이트 뒤** |
| 주 지표 | 게이트 전 argmax BA | 게이트 + Sinkhorn BA |

- v6 stack은 게이트와 같은 정보를 두 번 쓴 셈입니다. text는 n-gram 분기와 겹치는 정보입니다(추정). 문체 통계량 27개는 **분기 로짓에도 TF-IDF에도 직접 들어가지 않는 정보**입니다(문장 길이, 문단 수, 축약 비율 같은 집계 통계).
- 근거: v12-H3(GBDT 메타)에서 문체를 넣으면 게이트 뒤 +0.0048, 빼면 +0.0011로 이득 대부분이 문체에서 왔습니다. v12-H7에서 문체는 fable-5 · GLM 세 라벨 안 정확도를 내렸습니다(로짓만 0.4655 → 로짓 + 문체 0.4143). 그래서 H3의 문체 몫은 그 세 라벨 **밖**, 남은 곳은 회사 안 형제(GPT · Gemini · Claude)라고 봅니다(추정).
- v6 방식(로짓 잔차)은 **대조군 RES_L**로 같은 코드에서 다시 돌려 문체의 몫을 가릅니다.

### 2.2 목표 쌍과 방향 (v11 게이트 뒤 상호 오답, hypotheses_v12.md 쌍 표)

| 쌍 | 상호 오답 | 쌍 AUC | 방향 |
|---|:-:|:-:|---|
| gpt-5.6-luna · gpt-5.6-sol | 42 | 0.870 | 같은 방향 (H4가 고친 회사 안 구분을 더 밈) |
| gpt-5.6-sol · gpt-5.6-terra | 36 | 0.875 | 같은 방향 |
| gemini-3.7-flash · gemini-3.8-flash | 86 | 0.691 | 다른 방향 (분기 밖 정보) |
| gemini-3.6-flash · gemini-3.7-flash | 32 | 0.904 | 다른 방향 |
| glm-5.3 · glm-5.3-flash | 70 | 0.628 | 다른 방향 |

### 2.3 위험

- 문체만으로 학습한 회사 안 LR은 게이트보다 훨씬 약할 것입니다. v12-H7 STY(문체만, 세 라벨)는 세 라벨 안 정확도 0.3853 < 로짓 0.4655, SK Δ −0.0056이었습니다. v12-H2 GPT 헤드도 0.697 < 게이트 0.705였습니다. 약한 잔차를 세게 더하면 해롭습니다.
- 그래서 회사마다 α를 0으로 둘 수 있게 하고, α는 **nested**(바깥 fold를 뺀 4개 fold로 고름)로 정합니다(3.4절).
- 회사 질량을 보존하므로 회사 밖 혼동(fable-5 · GLM, gpt-5.5 · kimi)은 바꾸지 못합니다. Sinkhorn을 통해서만 간접으로 움직입니다.

## 3. 잔차와 적용 (실행 전 고정)

### 3.1 회사

`FAMILIES` = h1lib와 같음: gpt [0..4] (5), gemini [5..8] (4), claude [9..13] (5), glm [15, 16] (2). qwen3.8-max(14), kimi-k3(17) 열은 어떤 단계에서도 바뀌지 않습니다.

### 3.2 잔차 모델

| 군 | 잔차 모델 입력 | 역할 |
|---|---|---|
| **RES_S** | 문체 통계량 27개 (fold 안 표준화) | **판정군** |
| RES_L | 분기 log 확률(ng, LoRA, DeBERTa 온도 뒤)의 회사 열 = h1lib `Blend.spec[F]` 그대로 (게이트 특화 LR, v6 stack 방식) | 대조군 (문체의 몫) |

- 문체 통계량: `analysis_intra_org/features.py`의 `feats(text)` 27개를 `FEATURES` 순서로, `log1p(clip(x, 0, None))` 후 float32. 노트북 `stylo_raw`와 같습니다(R3). 함수는 `analysis_v12/H7_trio_stylo/h7lib.py`의 `load_features_module`, `stylo_from_features`, `notebook_stylo_raw`, `load_train_text`를 import해 씁니다(고치지 않음).
- RES_S 학습(회사 F마다, 바깥 fold k마다): 학습 행 = fold k 밖 행 중 **정답이 F인 행**(GPT 약 600, Gemini 약 480, Claude 약 600, GLM 약 240). 그 행으로 `StandardScaler` → `LogisticRegression(C=1.0, max_iter=3000)`(lbfgs, 다항, 나머지 기본값). 타깃은 F 안 번호. fold k **모든 행**에 `predict_log_proba` → `s_F` (N × |F|). C 1.0은 실행 전 고정입니다(회사 게이트·v12-H7과 같은 값). fold는 h1lib `load_base()["folds"]`. 결정적입니다.
- RES_L: `Blend.spec[F]`(이미 fold 밖, C 1.0)를 그대로 씁니다. 새로 학습하지 않습니다.
- 잔차: `r_F = s_F − s_F.mean(1, keepdims=True)` (회사 안 평균을 뺀 log 확률). 질량을 되돌리므로 중심화는 결과에 영향이 없습니다(행마다 상수). 리포트 식과 v6 `apply`를 맞추려고 둡니다.

### 3.3 적용 식과 순서 (고정)

**블렌드 → 회사 게이트(v11) → 형제 잔차(이번) → (G2 γ(n_c), test 경로) → Sinkhorn → argmax.**

```
G = bh.gate(bh.blend(W_BASE))                          # v11 게이트 뒤 (N × 18)
for F in (gpt, gemini, claude, glm):                    # 회사끼리 열이 겹치지 않아 순서 무관
    sub  = G[:, F];  M = logsumexp(sub, 1)
    t    = sub + α_F · r_F
    R[:, F] = t − logsumexp(t, 1) + M                   # 모든 행
R[:, 다른 열] = G[:, 다른 열]
```

- 리포트 §4.3 식 그대로이고, `analysis_v6/inject.py`의 `apply(mode="v40a")`와 같은 식입니다(R8). **모든 지문**에 적용합니다(게이트처럼 1순위 조건을 두지 않음).

### 3.4 α 고르기 (고정)

- 격자 `A = (0, 0.25, 0.5, 1, 2)`, 네 회사 조합 5⁴ = 625개.
- 조합 c마다 R_c를 만들고 `sinkhorn_balance(R_c)`(OOF 2,699행 전체, ρ 0.35, n_iter 10, damping 0.5)의 argmax를 구합니다(Sinkhorn은 정답을 쓰지 않습니다).
- **nested (판정에 씀)**: 바깥 fold k마다, fold k를 뺀 4개 fold 행의 BA(18라벨 balanced accuracy)가 가장 높은 조합을 고릅니다. 동점이면 α 합이 작은 조합, 그래도 같으면 (gpt, gemini, claude, glm) 순 사전식으로 작은 조합. 고른 조합으로 fold k 행의 R을 가져와 이어 붙인 것이 **R_nested**입니다. M2 = R_nested argmax, SK = `sinkhorn_balance(R_nested)` argmax(이어 붙인 뒤 Sinkhorn 한 번).
- **full (참고, 채택 시 노트북 값)**: 5개 fold 전체로 같은 기준으로 고른 조합. OOF 값은 낙관적이라 판정에 쓰지 않습니다.
- 참고 표(판정에 안 씀): (1) 고정 α = 0.5(네 회사 모두), (2) 회사 하나만 α ∈ A로 바꾸고 나머지 0인 SK 표(회사 × α).
- RES_S와 RES_L에 같은 절차를 씁니다.

## 4. 군 (실행 전 고정)

| 군 | 점수 | 역할 |
|---|---|---|
| **BASE** | v11: G | 기준 |
| **RES_S** | R_nested(문체 잔차) | **판정군** |
| RES_L | R_nested(로짓 잔차, v6 방식) | 대조군 |
| 참고 | RES_S·RES_L의 full α, 고정 α 0.5, 회사 × α 표 | 판정에 안 씀 |

- DeBERTa 세 가지로 계산합니다: **판정 = H4**(`out/v11/H4/ntl_deb_v11h4_oof.npz`). 가드 = C0(`out/v11/H4/c0/ntl_deb_v11c0_oof.npz`), v10(`analysis_v10/oof_v10.npz`의 `deb_logits`). 가드에서는 그 DeBERTa로 블렌드·회사 게이트·nested α를 모두 다시 계산합니다(BASE·RES_S만). RES_S의 문체 LR은 DeBERTa와 무관해 같은 r을 씁니다.

## 5. 지표

- **SK (주) = 게이트 뒤(+ 잔차) + Sinkhorn OOF BA.** V11 값 0.6446.
- M2 = Sinkhorn 전 argmax BA. V11 값 0.6420.
- Δ: 같은 행에서 짝지은 BA 차이. 95% 구간과 P(Δ > 0)는 프롬프트 150개 단위 paired bootstrap 1,000회(rng seed 0, h3_eval.py 178~182행·h7_eval.py와 같은 BOOT 생성 순서). fold 부호: fold별 BA 차이 > 0인 fold 수(0은 세지 않음). Sinkhorn은 전체에 한 번 걸고 bootstrap은 그 예측을 다시 뽑습니다(h7_eval.py와 같음).
- **G2 test 경로**: `analysis_v12/H7_trio_stylo/sim_h7.py`(또는 `sim_h3.py`)를 복사해 군만 BASE · RES_S · RES_L로 바꿉니다. 군의 점수 = G(BASE) 또는 R_nested → `center_by_cluster_gamma(·, cl, GAMMA_FNS["G2"])` → 지문 200개 이상이면 Sinkhorn → argmax. G와 RES_L의 spec은 sim_h3.py처럼 `Blend(..., lsm_fn=_lsm)`에서 다시 만들고, nested α도 그 G로 3.4절 절차를 다시 돌려 고릅니다. 시나리오 17개, 난수 규칙, Δ̄(P 6개 m18, m12, m9, m6, m3, mvar 평균 Δ의 같은 가중 평균)와 그 bootstrap은 sim_h3.py 그대로입니다.
- **목표 쌍 5개**(2.2절): `pair_v10_v11.py`의 `pair_stats`(옮겨 씀)로 **Sinkhorn 전 점수**(G 또는 R_nested)의 상호 오답(A→B + B→A), 두 recall, 쌍 AUC. SK 점수로도 같은 표(참고). 8쌍(docs/08) 표도 함께 냅니다.
- **회사 안 정확도** (회사 F, 정답이 F인 행에서 F 열 argmax가 맞는 비율): 블렌드, G, 문체 LR 단독(`s_F`), 게이트 특화 LR 단독(`Blend.spec[F]`), R_nested(RES_S / RES_L).
- **잔차 모델 단독 쌍 AUC**: 목표 쌍 (A, B)마다 정답이 A 또는 B인 행에서 `s_F[:, A] − s_F[:, B]`로 줄 세운 AUC (문체 LR, 게이트 특화 LR, G 각각).

## 6. 재현 점검 (하나라도 어긋나면 멈추고 S2에 알림. R6만 기록)

| # | 점검 | 기대값 | 허용 |
|:-:|---|---|---|
| R1 | H4 BASE: M1 블렌드 / M2 / SK | 0.6342 / 0.6420 / 0.6446 | ±0.0005 |
| R1b | v10 DeBERTa BASE: M1 / M2 / SK | 0.6320 / 0.6383 / 0.6390 | ±0.0005 |
| R3 | 문체: `features.feats` 27열(log1p 뒤) vs `name_that_llm_v11.ipynb` 셀 16 `stylo_raw` 2,699행 | 같음 | 최대 절대 차이 ≤ 1e-6 |
| R4 | test 경로: BASE의 (시나리오, seed)별 BA = `out/v12/H3/sim_runs.csv` BASE 줄 | 같음 | ≤ 1e-9 |
| R5 | 누수: 바깥 fold마다 문체 표준화·LR 학습 행과 예측 행의 prompt_id 교집합 | 0개 | 0 |
| R6 | BASE 8쌍 줄 = `analysis_v12/pair_table/logs/pair_v10_v11.log` "v11 게이트 뒤" (8쌍 합 418, 전체 오답 966) | 같음 | 정확히 (기록만) |
| R7 | 질량 보존: 모든 군·조합에서 R과 G의 회사별 logsumexp 차이(모든 행), qwen·kimi 열 차이 | 0 | ≤ 1e-9 |
| R8 | 적용 식: 3.3절 함수 vs `analysis_v6/inject.py` `apply(mode="v40a")`(함수만 옮겨 씀) 난수 입력 100개 | 같음 | ≤ 1e-12 |

- selftest(실행 전, CPU): 격자를 A = (0,)으로 두면 R = G라 모든 Δ(OOF, test 경로)가 정확히 0이어야 합니다.

## 7. 판정 기준 (실행 전 고정. 결과를 본 뒤 바꾸지 않음)

DeBERTa = H4. Δ는 같은 DeBERTa의 BASE 대비입니다. 문턱 +0.004는 이 지표의 LoRA 시드 잡음(게이트 + Sinkhorn에서 약 ±0.004, hypotheses_v12.md 판정 기록 보충)에서 왔습니다.

| # | 조건 | 기준 | 판정 |
|:-:|---|---|---|
| **C1 (주)** | Δ_SK(RES_S − BASE), P(Δ > 0), Δ > 0인 fold 수 | Δ ≥ +0.0040, P ≥ 0.90, ≥ 4/5 | 채택 조건 |
| C2 | Δ_SK(RES_S − RES_L) (문체의 몫) | > 0 | 채택 조건 |
| C3 | G2 test 경로 P 6개 Δ̄(RES_S − BASE) | ≥ 0 | 채택 조건 |
| C4 | G2 test 경로 P 7개(+ imb) 시나리오 평균 Δ(RES_S − BASE)의 최솟값 | ≥ −0.0030 | 채택 조건 |
| C5 | 목표 쌍 5개 중 Sinkhorn 전(R_nested) 상호 오답이 BASE보다 줄어든 쌍 수, 그리고 5쌍 합 | ≥ 3/5 이고 합이 줄어듦 | 채택 조건 |
| G1 | 가드: C0 DeBERTa에서 Δ_SK(RES_S − BASE) | ≥ 0 | 채택 조건 |
| G2 | 가드: v10 DeBERTa에서 Δ_SK(RES_S − BASE) | ≥ −0.0020 | 채택 조건 |

결론 규칙:
- **채택**: C1~C5, G1, G2 모두 참. → 9장 후보를 만듭니다.
- **기각**: Δ_SK(RES_S − BASE) ≤ 0(nested α가 모두 0이라 Δ = 0인 경우 포함), **또는** Δ_SK(RES_S − RES_L) ≤ 0, **또는** C3의 Δ̄ < −0.0020.
- **보류**: 그 밖. 숫자와 함께 S1에 올립니다.

## 8. 함께 보고할 것 (판정에 안 씀)

- 요약 표(H4): BASE / RES_S / RES_L의 M2, SK(점, 95% 구간, fold별). 차이 줄 RES_S − BASE, RES_L − BASE, RES_S − RES_L(SK·M2 각각 점 추정, 95% 구간, P, fold별 Δ, 양수 fold 수).
- nested가 fold마다 고른 α(네 회사) — RES_S, RES_L. full α와 그 OOF M2·SK(낙관). 고정 α 0.5의 M2·SK. 회사 × α SK 표.
- 가드 표: C0, v10에서 BASE / RES_S의 M2, SK와 Δ, 고른 α.
- 바꾼 지문 수, 고침(BASE 오답 → 정답), 망침(BASE 정답 → 오답). M2·SK 각각, 회사별.
- 회사 안 정확도 표(5장), 잔차 모델 단독 쌍 AUC 표(5장).
- 목표 쌍 5개 표(BASE → RES_L → RES_S): 상호 오답, A→B / B→A, 두 recall, 쌍 AUC. Sinkhorn 전과 SK 두 가지. 8쌍 표와 8쌍 합, 전체 오답 수.
- 라벨별 SK recall 변화(RES_S − BASE) 18개.
- G2 test 경로: 시나리오별 평균 Δ(RES_S − BASE, RES_L − BASE), Δ̄ bootstrap 구간, m18의 목표 쌍 상호 오답.
- 문체 LR 계수: 회사별로 |w|(클래스 평균, fold 평균) 상위 5개 피처(참고).

## 9. 채택되면: v12 후보 (커널 준비까지만)

1. 노트북 `name_that_llm_v12_H11.ipynb` = `name_that_llm_v11.ipynb`의 회사 게이트 셀(셀 26) 바로 뒤에 **잔차 셀 하나**를 넣고, 셀 0 머리말 한 줄을 바꿉니다. 생성 도구 `analysis_v12/H11_sib_resid/make_v12_H11.py`(v11 `make_v11.py` 방식, 끝에 v11과 코드 셀 줄 단위 diff 출력).
   - α: h11_eval의 **full α**(H4, RES_S)를 상수로 넣습니다(로그에서 옮김).
   - 문체: n-gram 셀의 `S_train`, `S_test`(= `stylo_raw`)를 씁니다. None이면 그 셀의 `stylo_raw`를 train·test text에 직접 적용합니다.
   - OOF: `cv_folds`에서 3.2절대로 회사별 문체 LR → r → 게이트 뒤 OOF lp에 3.3절 식. test: 정답이 F인 train 행 전체로 표준화·LR 학습 → test r → 게이트 뒤 test lp에 같은 식.
   - OOF BA(게이트 뒤, 잔차 뒤)와 바뀐 지문 수를 출력합니다. 뒤 셀(G2, Sinkhorn)은 v11 그대로입니다.
2. 커널 폴더 `analysis_v12/H11_sib_resid/kernel/`: `kernel-metadata.json`(id `blkbeansoymilk/name-that-llm-v12-h11`, `"is_private": true`, 데이터·모델 소스·docker·가속기는 `analysis_v11/v11_final/kernel/kernel-metadata.json`과 같게), `name-that-llm-v12-h11.ipynb`(노트북 사본, 바이트까지 같음).
3. 로컬 점검: 노트북 잔차 셀의 함수를 뽑아 로컬 OOF에 full α로 돌려, h11_eval의 H4 RES_S full α M2와 같은지 확인합니다(±0.0005).
4. **커널 push·실행·대회 제출은 하지 않습니다.** S2가 후보를 S1에 `worker_done`으로 올리고, S1이 정합니다.

## 10. 파일과 비용

| 항목 | 위치 |
|---|---|
| 설계(S2) | `analysis_v12/H11_sib_resid/design.md`, S3 스펙 `spec_S3.md` |
| 코드(S3) | `h11lib.py`(잔차 모델, 적용 식, α 고르기), `h11_eval.py`(5장 OOF, R1·R1b·R3·R5~R8), `sim_h11.py`(test 경로, R4), `run_h11.sh` |
| 로그 | `analysis_v12/H11_sib_resid/logs/h11_eval.log`, `logs/sim_h11.log`, `logs/run_h11.log`(expq 판정용) |
| 결과 요약 | `analysis_v12/H11_sib_resid/result.md` (S3가 숫자를 로그에서 그대로 옮김, 판정은 S2) |
| 산출물(git 제외) | `out/v12/H11/resid_oof.npz`(ids, y, 회사별 s_F(문체), DeBERTa별 고른 α, R_nested), `out/v12/H11/sim_runs.csv` |

- 비용: CPU 수 분(문체 LR 20번, 조합 625개 × Sinkhorn × 2군 × DeBERTa 3개, test 경로 시뮬레이션 약 2분, 추정), RSS 1GB 이하(추정). expq `cpu` 한 작업(est_mem_gb 1.5, est_cores 2, OMP_NUM_THREADS=2, timeout_h 1).
