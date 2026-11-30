# 실험 12-H7 설계: fable-5 · GLM 회사 밖 3-way 게이트에 문체 통계량 넣기

작성: S2 "실험 설계 v12-H7" (dispatch ctx_38bf5ced295d), 2026-11-30. 상위: S1 "가설 제안" (v12, ctx_c46b8714a863). 출처: 자체.

## 1. 가설과 바꾸는 요소

- 가설: v11 회사 게이트 뒤 1순위가 claude-fable-5 · glm-5.3 · glm-5.3-flash 중 하나인 지문에서, 세 라벨의 분포를 **분기 log 확률 9개 + 문체 통계량 27개로 학습한 3-way LR** 쪽으로 옮기면(세 라벨 확률 질량 보존) v11의 **게이트 뒤 + Sinkhorn** OOF BA가 오릅니다.
- 바꾸는 요소는 **문체 통계량을 넣은 3-way 게이트 하나를 회사 게이트 뒤에 붙이는 것**입니다. 분기 로짓(n-gram v8, LoRA v9, DeBERTa H4), 분기별 온도, 블렌드(lora 0.6 / deb 0.2 / ng 0.2), 회사 게이트(α gpt 0.75, gemini 0.25, claude 0.5, glm 1.0, C 1.0), G2 γ(n_c), Sinkhorn(ρ 0.35)은 v11 그대로입니다.
- 분기 재학습이 없습니다. CPU만 씁니다(수 분). GPU는 쓰지 않습니다.

## 2. 근거와 다른 점

| 근거 | 내용 |
|---|---|
| hypotheses_v12.md 쌍별 표 (게이트 뒤) | fable-5 · glm-5.3 상호 오답 57 → 58, fable-5 · glm-5.3-flash 55 → 57, glm-5.3 · glm-5.3-flash 64 → 70 (v10 → v11). fable-5 recall 0.376 그대로 |
| v12-H3 result.md | 문체 통계량을 넣은 GBDT 메타: 게이트 뒤 +0.0048, 문체를 빼면 +0.0011. fable-5 · glm-5.3 58 → 51, fable-5 · glm-5.3-flash 57 → 55. 하지만 모든 지문에 섞어서 +Sinkhorn +0.0007, G2 test 경로 +0.0002 |
| docs/08 5.3절 (v10) | 로짓만 쓴 같은 3-way 게이트: α 0.25 / 0.5 / 0.75 / 1에서 0.6390 / 0.6379 / 0.6398 / 0.6383 (기준 0.6387) |

- v11 회사 게이트는 회사 안만 다시 나눕니다. fable-5(claude)와 GLM 두 라벨 사이의 **회사 밖 혼동**은 손대지 못합니다.
- docs/08 5.3절과 다른 점: **문체 통계량 27개를 입력에 넣습니다.** 로짓만 쓴 판은 대조군(TRI_L)으로 같은 설정에서 다시 돌립니다.
- v12-H3과 다른 점: 메타를 모든 지문에 섞지 않습니다. 세 라벨이 1순위인 지문에만, 세 라벨 질량을 보존하며 적용합니다. 다른 15라벨의 확률은 바꾸지 않습니다.
- 위험: 세 라벨의 문체 차이는 작습니다(analysis_intra_org AUC 0.62~0.67, docs/08 설명 가능한 분류기 0.52~0.60). 이득이 작을 수 있습니다. 세 라벨 질량을 보존하므로 Sinkhorn과 겹치는 효과는 작을 것입니다(추정). 그래도 주 지표는 게이트 뒤 + Sinkhorn입니다.

## 3. 3-way 게이트 (실행 전 고정)

### 3.1 라벨과 입력

- 세 라벨 `TRIO = [claude-fable-5, glm-5.3, glm-5.3-flash]` (LABELS 번호 9, 15, 16).

| 군 | 입력 | 개수 |
|---|---|:-:|
| TRI_S (판정군) | 분기 log 확률 9개 + 문체 통계량 27개 | 36 |
| TRI_L (대조군) | 분기 log 확률 9개 | 9 |
| 참고 STY | 문체 통계량 27개만 | 27 |

- 분기 log 확률: n-gram, LoRA, DeBERTa 각각의 온도 뒤 log softmax(18라벨)에서 TRIO 세 열. h1lib `Blend(...).L["ng"/"lora"/"deb"][:, TRIO]`, 순서 ng → lora → deb. 회사 게이트의 `gate_features`와 같은 방식입니다(원값, 표준화하지 않음).
- 문체 통계량: `analysis_intra_org/features.py`의 `feats(text)` 27개를 `FEATURES` 순서로, `log1p(clip(x, 0, None))` 후 float32. 노트북 `stylo_raw`와 같습니다(v12-H3 R3에서 확인, 이번에도 R3로 다시 봅니다). text는 `data/train.csv`(없으면 `data/name-that-llm/train.csv`)를 `analysis_v10/oof_v10.npz`의 `ids` 순서로 맞춘 것입니다. 함수는 `analysis_v12/H3_gbdt_meta/h3_eval.py`의 `load_features_module`, `stylo_from_features`, `notebook_stylo_raw`를 옮겨 씁니다(h3_eval.py는 import하면 인자 해석이 맨 위에서 돌므로 import하지 않습니다).
- **문체 표준화는 fold 안에서** 합니다. 바깥 fold k마다 그 fold의 LR 학습 행(아래 3.2)으로 평균·표준편차를 구해(`StandardScaler`) 학습 행과 fold k 행에 겁니다. test(채택 시 노트북)에서는 OOF 전체의 학습 행으로 구합니다.

### 3.2 학습

- `LogisticRegression(C=1.0, max_iter=3000)` (lbfgs, 다항, 기본값 나머지). C 1.0은 회사 게이트와 같은 값이고 실행 전 고정입니다.
- fold k의 학습 행 = fold k 밖 행 중 **정답이 TRIO인 행**(약 359행). 타깃은 TRIO 안 번호 0/1/2. fold k 모든 행에 `predict_log_proba` → `spec[b]` (N × 3). fold는 `analysis_v4/oof_v4.npz`의 `fold`(prompt 그룹 5-fold), h1lib `load_base()["folds"]`.
- 결정적입니다(부표본·난수 없음).

### 3.3 적용 (순서 고정)

**회사 게이트 → 3-way 게이트 → (G2 γ(n_c), test 경로) → Sinkhorn → argmax.**

```
G   = bh.gate(bh.blend(W_BASE))                         # v11 게이트 뒤 (N × 18)
sub = G[:, TRIO];  mass = logsumexp(sub, 1)
new = log_softmax((1 − α)(sub − mass) + α · spec, 1) + mass
G3  = G.copy();  G3[:, TRIO] = where(G.argmax(1) ∈ TRIO, new, sub)
```

- 노트북 `apply_gate(lp, cols, spec_lp, alpha)`와 같은 식입니다. 적용 대상은 **회사 게이트 뒤** 1순위가 TRIO인 행뿐입니다. 세 라벨의 질량(logsumexp)과 다른 15라벨 열은 그대로입니다.
- **α = 0.5 고정** (판정에 씀, TRI_S와 TRI_L 모두). 회사 게이트의 claude 값과 같고, docs/08 값(0.25~1)의 가운데입니다. 실행 전에 정한 값입니다.
- 참고(판정에 안 씀): α ∈ {0.25, 0.5, 0.75, 1}의 표, nested α(바깥 fold k를 뺀 4개 fold의 SK BA가 가장 높은 α를 fold k에 적용. spec은 위 OOF spec을 씀), C ∈ {0.1, 0.3, 1.0} 표(α 0.5).

## 4. 군 (실행 전 고정)

| 군 | 점수 | 역할 |
|---|---|---|
| **BASE** | v11: G | 기준 |
| **TRI_S** | G3(입력 36개, C 1.0, α 0.5) | **판정군** |
| TRI_L | G3(입력 9개, C 1.0, α 0.5) | 대조군 (문체의 몫) |
| 참고 STY | G3(입력 27개, C 1.0, α 0.5) | 문체 단독 |
| 참고 표 | α 표, nested α, C 표 (TRI_S·TRI_L) | 판정에 안 씀 |

- DeBERTa 세 가지로 계산합니다: **판정 = H4**(`out/v11/H4/ntl_deb_v11h4_oof.npz`). 가드 = C0(`out/v11/H4/c0/ntl_deb_v11c0_oof.npz`), v10(`analysis_v10/oof_v10.npz`의 `deb_logits`). 가드에서는 그 DeBERTa로 블렌드·회사 게이트·3-way LR을 모두 다시 계산합니다(BASE·TRI_S만).

## 5. 지표

- **SK (주) = 게이트 뒤 + Sinkhorn OOF BA**: G 또는 G3 → `sinkhorn_balance`(ρ 0.35, n_iter 10, damping 0.5, OOF 2,699행 전체, h1lib) → argmax. V11 값 0.6446.
- M2 = 게이트 뒤 OOF BA(G 또는 G3의 argmax). V11 값 0.6420.
- Δ: 같은 행에서 짝지은 BA 차이. 95% 구간과 P(Δ > 0)는 프롬프트 150개 단위 paired bootstrap 1,000회(rng seed 0, h4_eval.py와 같은 BOOT 생성 순서, h3_eval.py 178~182행을 옮겨 씀). fold 부호: fold별 BA 차이가 0보다 큰 fold 수(0은 양수로 세지 않음).
- **G2 test 경로**: `analysis_v12/H3_gbdt_meta/sim_h3.py`를 복사해 군만 BASE · TRI_S · TRI_L로 바꿉니다. 군의 점수 = G(BASE) 또는 G3 → `center_by_cluster_gamma(·, cl, GAMMA_FNS["G2"])` → 지문 200개 이상이면 Sinkhorn → argmax. G는 sim_h3.py처럼 H1 `common._lsm`으로 만든 `Blend(..., lsm_fn=_lsm)`에서 계산하고, 3-way LR도 그 Blend의 L로 다시 학습합니다. 시나리오 17개, 난수 규칙, Δ̄(P 6개 m18, m12, m9, m6, m3, mvar 평균 Δ의 같은 가중 평균)와 그 bootstrap은 sim_h3.py 그대로입니다.
- **목표 쌍 3개**: claude-fable-5 · glm-5.3, claude-fable-5 · glm-5.3-flash, glm-5.3 · glm-5.3-flash. `pair_v10_v11.py`의 `pair_stats`(옮겨 씀)로 **게이트 뒤 점수(G3, Sinkhorn 전)**의 상호 오답(A→B + B→A), 두 recall, 쌍 AUC를 잽니다(hypotheses_v12.md 표와 같은 정의). SK 점수로도 같은 표를 냅니다(참고).
- 다른 15라벨 recall: TRIO가 아닌 15라벨의 SK recall 평균 변화(TRI_S − BASE).

## 6. 재현 점검 (하나라도 어긋나면 멈추고 S2에 알림. R6만 기록)

| # | 점검 | 기대값 | 허용 |
|:-:|---|---|---|
| R1 | H4 BASE: M1 블렌드 / M2 / SK | 0.6342 / 0.6420 / 0.6446 | ±0.0005 |
| R1b | v10 DeBERTa BASE: M1 / M2 / SK | 0.6320 / 0.6383 / 0.6390 | ±0.0005 |
| R2 | docs/08 5.3절 재현: v10 DeBERTa, `_lsm`(logsumexp) Blend, TRI_L의 M2를 α 0.25 / 0.5 / 0.75 / 1로 | 0.6390 / 0.6379 / 0.6398 / 0.6383 (`analysis_hard_pairs/logs/v10_followup.log` 50~53행) | ±0.0005 |
| R3 | 문체: `features.feats` 27열(log1p 뒤) vs `name_that_llm_v11.ipynb` 셀 16 `stylo_raw`(h3_eval.py `notebook_stylo_raw` 방식) 2,699행 | 같음 | 최대 절대 차이 ≤ 1e-6 |
| R4 | test 경로: BASE의 (시나리오, seed)별 BA = `out/v12/H3/sim_runs.csv` BASE 줄 | 같음 | ≤ 1e-9 |
| R5 | 누수: 바깥 fold마다 표준화·LR 학습 행과 예측 행의 prompt_id 교집합 | 0개 | 0 |
| R6 | BASE 8쌍 줄 = `analysis_v12/pair_table/logs/pair_v10_v11.log` "v11 게이트 뒤" (8쌍 합 418, 전체 오답 966) | 같음 | 정확히 (기록만) |
| R7 | 질량 보존: TRI_S의 G3와 G에서 TRIO logsumexp 차이, 적용 밖 행의 차이, 다른 15열 차이 | 0 | ≤ 1e-9 |

- selftest(실행 전, CPU): α = 0으로 TRI_S·TRI_L을 만들면 G3 = G라 모든 Δ(OOF, test 경로)가 정확히 0이어야 합니다.

## 7. 판정 기준 (실행 전 고정. 결과를 본 뒤 바꾸지 않음)

DeBERTa = H4. Δ는 같은 DeBERTa의 BASE 대비입니다.

| # | 조건 | 기준 | 판정 |
|:-:|---|---|---|
| **C1 (주)** | Δ_SK(TRI_S − BASE), P(Δ > 0), Δ > 0인 fold 수 | Δ ≥ +0.0030, P ≥ 0.90, ≥ 4/5 | 채택 조건 |
| C2 | Δ_SK(TRI_S − TRI_L) (문체의 몫) | > 0 | 채택 조건 |
| C3 | G2 test 경로 P 6개 Δ̄(TRI_S − BASE) | ≥ 0 | 채택 조건 |
| C4 | G2 test 경로 P 7개(+ imb) 시나리오 평균 Δ(TRI_S − BASE)의 최솟값 | ≥ −0.0030 | 채택 조건 |
| C5 | 목표 쌍 3개 중 게이트 뒤(G3) 상호 오답이 BASE보다 줄어든 쌍 수 | ≥ 2/3 | 채택 조건 |
| C6 | TRIO 밖 15라벨 SK recall 평균 변화(TRI_S − BASE) | ≥ −0.0030 | 채택 조건 |
| G1 | 가드: C0 DeBERTa에서 Δ_SK(TRI_S − BASE) | ≥ 0 | 채택 조건 |
| G2 | 가드: v10 DeBERTa에서 Δ_SK(TRI_S − BASE) | ≥ −0.0020 | 채택 조건 |

- G1·G2를 둔 이유: test는 DeBERTa full 모델(다른 Stage 2 실현)을 씁니다. 3-way LR이 H4 OOF 실현의 우연에 맞춘 것이면 다른 실현에서 이득이 사라집니다. v12-H3과 같은 가드입니다.

결론 규칙:
- **채택**: C1~C6, G1, G2 모두 참. → 8장 후보를 만듭니다.
- **기각**: Δ_SK(TRI_S − BASE) ≤ 0, **또는** Δ_SK(TRI_S − TRI_L) ≤ 0(문체가 몫을 못 냄), **또는** C3의 Δ̄ < −0.0020.
- **보류**: 그 밖. 숫자와 함께 S1에 올립니다.

## 8. 함께 보고할 것 (판정에 안 씀)

- 요약 표(H4): BASE / TRI_S / TRI_L / STY의 M2, SK. 차이 줄 TRI_S − BASE, TRI_L − BASE, TRI_S − TRI_L(SK·M2 각각 점 추정, 95% 구간, P, fold별 Δ).
- 가드 표: C0, v10에서 BASE / TRI_S의 M2, SK와 Δ.
- 적용 행 수(G 1순위가 TRIO인 행), 그중 정답이 TRIO인 행. TRI_S가 바꾼 지문 수, 고침(BASE 오답 → 정답), 망침(BASE 정답 → 오답). M2·SK 각각.
- TRIO 안 정확도(정답이 TRIO인 행에서 TRIO 세 열 argmax가 맞는 비율): 블렌드, G, spec(TRI_S / TRI_L / STY), G3(TRI_S / TRI_L).
- 목표 쌍 3개 표(BASE → TRI_L → TRI_S): 상호 오답, A→B / B→A, 두 recall, 쌍 AUC. 게이트 뒤와 SK 두 가지. 8쌍 전체 표와 8쌍 합, 전체 오답 수(게이트 뒤).
- fable-5, glm-5.3, glm-5.3-flash recall(M2·SK), TRIO 밖 15라벨 라벨별 SK recall 변화.
- α 표, nested α(고른 α, M2·SK), C 표.
- G2 test 경로: 시나리오별 평균 Δ(TRI_S − BASE, TRI_L − BASE), Δ̄의 bootstrap 구간. m18의 목표 쌍 상호 오답.
- TRI_S LR 계수: 문체 27개의 계수 크기(|w| 세 클래스 평균) 상위 5개(fold 평균, 참고).

## 9. 채택되면: v12 후보 (커널 준비까지만)

1. 노트북 `name_that_llm_v12_H7.ipynb` = `name_that_llm_v11.ipynb`의 회사 게이트 셀(셀 26) 바로 뒤에 **3-way 게이트 셀 하나**를 넣고, 셀 0 머리말 한 줄을 바꿉니다. 생성 도구 `analysis_v12/H7_trio_stylo/make_v12_H7.py`(v11 `make_v11.py` 방식, 끝에 v11과 코드 셀 줄 단위 diff 출력).
   - 문체: n-gram 셀의 `S_train`, `S_test`(= `stylo_raw`)를 씁니다. `use_stylo`가 거짓이라 None이면 그 셀의 `stylo_raw`를 train·test text에 직접 적용합니다.
   - OOF: `gate_oof_lps`(ng, LoRA, DeBERTa 온도 뒤 log 확률)의 TRIO 열 + 표준화한 문체로, `cv_folds`에서 3.2절대로 spec_oof → `apply_gate(eval_lp, TRIO, spec_oof, 0.5)`.
   - test: 정답이 TRIO인 train 행 전체로 표준화·LR 학습, `gate_test_lps`의 TRIO 열 + test 문체에 적용 → `apply_gate(test_lp, TRIO, spec_test, 0.5)`.
   - OOF BA(게이트 뒤, 3-way 뒤)와 바뀐 지문 수를 출력합니다. 뒤 셀(G2, Sinkhorn)은 v11 그대로입니다.
2. 커널 폴더 `analysis_v12/H7_trio_stylo/kernel/`: `kernel-metadata.json`(id `blkbeansoymilk/name-that-llm-v12-h7`, `"is_private": true`, 데이터·모델 소스·docker·가속기는 `analysis_v11/v11_final/kernel/kernel-metadata.json`과 같게), `name-that-llm-v12-h7.ipynb`(노트북 사본, 바이트까지 같음).
3. 로컬 점검: 노트북 3-way 셀의 함수를 뽑아 로컬 OOF로 돌려 h7_eval의 H4 TRI_S M2와 같은지 확인합니다(±0.0005).
4. **커널 push·실행·대회 제출은 하지 않습니다.** S2가 후보를 S1에 `worker_done`으로 올리고, S1이 정합니다.

## 10. 파일과 비용

| 항목 | 위치 |
|---|---|
| 설계(S2) | `analysis_v12/H7_trio_stylo/design.md`, S3 스펙 `spec_S3.md` |
| 코드(S3) | `analysis_v12/H7_trio_stylo/h7_eval.py`(5장 OOF, R1~R3·R5~R7), `sim_h7.py`(test 경로, R4), `run_h7.sh` |
| 로그 | `analysis_v12/H7_trio_stylo/logs/h7_eval.log`, `logs/sim_h7.log`, `logs/run_h7.log`(expq 판정용) |
| 결과 요약 | `analysis_v12/H7_trio_stylo/result.md` (S3가 숫자를 로그에서 그대로 옮김, 판정은 S2) |
| 산출물(git 제외) | `out/v12/H7/trio_oof.npz`(ids, DeBERTa별 spec·G3), `out/v12/H7/sim_runs.csv` |

- 비용: CPU 수 분(LR 수십 번 + test 경로 시뮬레이션 약 2분, 추정), RSS 1GB 이하(추정). expq `cpu` 한 작업(est_mem_gb 1.5, est_cores 2, OMP_NUM_THREADS=2, timeout_h 1).
