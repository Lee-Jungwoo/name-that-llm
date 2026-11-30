# 실험 12-H3 설계: 분기 로짓 + 문체 통계량 위 GBDT 메타 분류기를 v11 블렌드에 섞기

작성: S2 "실험 설계 v12-H3" (dispatch ctx_84c8993a88ea), 2026-11-30. 상위: S1 "가설 제안" (v12, ctx_c46b8714a863). 출처: 리포트 §3.4(2차 스태킹 메타 분류기).

## 1. 가설과 바꾸는 요소

- 가설: v11 세 분기(n-gram v8, LoRA v9, DeBERTa H4)의 온도 뒤 log 확률 54개와 문체 통계량 27개를 입력으로 **GBDT 메타 분류기**를 학습하고, 그 출력을 v11 블렌드에 섞으면 게이트 뒤 OOF BA가 오릅니다.
- 바꾸는 요소는 **메타 출력 log 확률을 블렌드에 섞는 것 하나**입니다. 분기 로짓, 분기별 온도, 블렌드 가중치(lora 0.6 / deb 0.2 / ng 0.2), 회사 게이트(α gpt 0.75, gemini 0.25, claude 0.5, glm 1.0, C 1.0, 특화 LR 입력은 세 분기 log 확률 그대로), test 후처리 G2 γ(n_c), Sinkhorn(rho 0.35)은 v11 그대로 둡니다.
- 재학습(분기)이 없습니다. CPU만 씁니다. GPU는 쓰지 않습니다.

## 2. 근거와 v10 LR 스태킹과 다른 점

| 근거 | 내용 |
|---|---|
| docs/08 5.3절 | v10 세 분기 로짓 54개 LR 스태킹은 실패: C 0.03에서 0.6209, 고정 블렌드 0.6320 |
| docs/08 5.3절 | 세 분기 중 하나라도 1순위가 맞는 지문 77.7%, 최종 정확도 63.9%. 어느 분기를 믿을지 고르는 몫이 남아 있음 |
| docs/08 3.1·5.7절 | 분기마다 길이 의존이 다름 → "짧은 지문에서는 DeBERTa를 덜 믿는다" 같은 상호작용 후보 |

v10 LR 스태킹과 다른 점 세 가지:
1. 모델이 GBDT라 비선형이고 상호작용을 씁니다.
2. 문체 통계량(지문 길이 포함) 27개가 입력에 들어갑니다.
3. 블렌드를 **대체하지 않고 섞습니다**(w = 0.2). 메타 단독이 블렌드보다 약해도 섞으면 다를 수 있습니다.

위험:
- 2,699행, 18클래스(클래스당 약 150행)라 GBDT가 쉽게 과적합합니다. 그래서 fold 밖 학습, 보수적인 고정 하이퍼파라미터, 반복 수만 fold 안 nested로 고릅니다(3.2).
- test에서는 메타를 OOF 2,699행 전체로 학습하고 **full 모델들의 test 로짓**에 적용합니다. full 모델 로짓은 OOF 로짓과 분포가 조금 다를 수 있습니다(추정). 회사 게이트 LR도 같은 사정이라 새 위험은 아니지만, GBDT는 분할 경계가 날카로워 더 민감할 수 있습니다(추정). OOF로는 잴 수 없으므로 DeBERTa 실현을 바꾼 가드(G1, G2)로 일부만 봅니다.
- v12-H1에서 OOF 이득(+0.0030)이 G2 test 경로 뒤에 사라졌습니다(Δ̄ −0.0008). 그래서 test 경로 Δ를 채택 조건에 넣습니다.

## 3. 메타 분류기 (실행 전 고정)

### 3.1 입력 (81개)

| 블록 | 개수 | 정의 |
|---|:-:|---|
| 분기 log 확률 | 54 | n-gram, LoRA, DeBERTa 각 18개. 각 분기 OOF 로짓에 분기별 온도(그리드 0.05~3, OOF NLL 최소)를 건 log softmax. `analysis_v12/H1_blend_w/h1lib.py`의 `Blend(...).L["ng"/"lora"/"deb"]`와 같은 값(h4_eval.py 식 `lsm`) |
| 문체 통계량 | 27 | `analysis_intra_org/features.py`의 `feats(text)` 27개를 `FEATURES` 순서로, 노트북 `stylo_raw`와 같게 `log1p(clip(x, 0, None))` 후 float32. text는 `data/train.csv`(없으면 `data/name-that-llm/train.csv`)를 `analysis_v10/oof_v10.npz`의 `ids` 순서로 맞춘 것(2,699행 모두 있음) |

- 두 블록 모두 지문별 값이고, 분기 로짓은 fold 밖 OOF라 누수 없이 씁니다. fold는 `analysis_v4/oof_v4.npz`의 `fold`(prompt 그룹 5-fold)입니다.
- 분기 log 확률은 DeBERTa마다 다릅니다(H4 판정, C0·v10 가드). n-gram·LoRA는 `analysis_v10/oof_v10.npz`의 `ng_logits`·`lora_logits`로 모두 같습니다.

### 3.2 모델과 하이퍼파라미터

- scikit-learn `HistGradientBoostingClassifier` (공유 `.venv`의 1.9.1. lightgbm은 쓰지 않으므로 따로 venv를 만들지 않습니다. 공유 `.venv`는 바꾸지 않습니다).
- 고정값: `learning_rate=0.05, max_iter=400, max_leaf_nodes=15, max_depth=4, min_samples_leaf=20, l2_regularization=1.0, max_bins=255, early_stopping=False, class_weight=None, random_state=0`. 클래스가 거의 균형(149~150행)이라 class_weight를 쓰지 않습니다. 부표본이 없어 시드 잡음이 없습니다(R4로 확인).
- **반복 수만 nested로 고릅니다.** 바깥 fold k마다:
  1. 안쪽: 나머지 4개 fold를 하나씩 빼며 4번 학습(max_iter 400), `staged_predict_proba`로 25, 50, …, 400(16개)의 안쪽 OOF 평균 log loss를 계산합니다(확률은 1e-15로 자릅니다).
  2. log loss가 가장 작은 반복 수 n_k를 고릅니다(같으면 작은 쪽).
  3. 나머지 4개 fold 전체로 max_iter 400 학습 → fold k 지문에 `staged_predict_proba`의 n_k번째 확률을 씁니다.
- 메타 OOF log 확률: 위 확률의 log(1e-15로 자름)에 **메타 온도** T_meta를 겁니다. T_meta는 다른 분기와 같은 방식(같은 그리드, 메타 OOF 2,699행 NLL 최소)으로 고릅니다. 결과 `M = lsm(log p_meta, T_meta)`.
- 비용: 한 번 학습 약 20초(2스레드, 임의 데이터로 잼). DeBERTa 하나에 25번 → 약 9분. 3.3의 군 전체 약 40분(추정).

### 3.3 섞기

- `MIX = (1 − w) · BLEND + w · M`, **w = 0.2 고정**. BLEND는 v11 블렌드(0.6·LoRA + 0.2·DeBERTa + 0.2·n-gram). 가중치 합은 1로 유지됩니다.
- 그다음 회사 게이트를 v11 그대로 겁니다(`Blend.gate(MIX)`). 특화 LR 입력은 세 분기 log 확률 그대로이고 메타를 넣지 않습니다. 회사 판정(argmax)만 MIX 기준이 됩니다.

## 4. 군 (실행 전 고정)

| 군 | 점수 | 역할 |
|---|---|---|
| **BASE** | v11: BLEND → 게이트 | 기준 |
| **META** | MIX(w 0.2, 81개 입력, nested 반복 수) → 게이트 | **판정군** |
| 참고 M-only | 메타 단독 M의 argmax (게이트 없음), M → 게이트 | 메타 단독 BA |
| 참고 META-nost | 문체 통계량을 뺀 54개 입력 메타로 같은 MIX | 문체 통계량의 몫 |
| 참고 META-fix200 | 반복 수를 200으로 고정한 메타(안쪽 CV 없음)로 같은 MIX | 반복 수 선택 민감도 |
| 참고 w 표 | w ∈ {0.1, 0.2, 0.3, 0.5}의 게이트 뒤 BA, fold 밖에서 블렌드(게이트 전) BA로 w를 고르는 nested | 판정에 쓰지 않음 |

- DeBERTa 세 가지로 계산합니다: **판정 = H4**(`out/v11/H4/ntl_deb_v11h4_oof.npz`). 가드 = C0(`out/v11/H4/c0/ntl_deb_v11c0_oof.npz`), v10(`analysis_v10/oof_v10.npz`의 `deb_logits`). 가드에서는 메타를 그 DeBERTa 로짓으로 다시 학습합니다(BASE·META만, 참고 군은 H4만).

## 5. 평가 틀

### 5.1 OOF (h4_eval.py 방식)

- 블렌드·게이트·Sinkhorn·bootstrap 계산은 `analysis_v12/H1_blend_w/h1lib.py`(h4_eval.py 함수를 옮긴 것)를 **import해서** 씁니다. 고치지 않습니다. bootstrap은 h4_eval.py와 같은 BOOT 생성 순서(프롬프트 150개 단위 paired bootstrap 1,000회, rng seed 0)를 h1_eval.py에서 옮겨 씁니다.
- 지표: 게이트 뒤 OOF BA(argmax), fold별 BA, 게이트 + Sinkhorn(참고).
- Δ = BA(META) − BA(BASE), 같은 DeBERTa 안에서 짝지음. 점 추정, 95% 구간, P(Δ>0), fold별 Δ와 양수 fold 수.
- 지문 단위 표(H4): 
  - BASE 게이트 뒤 오답 ∧ M-only 정답 수, BASE 정답 ∧ M-only 오답 수.
  - META가 BASE에서 바꾼 지문 수, 그중 고침(BASE 오답 → META 정답)과 망침(BASE 정답 → META 오답).
  - 세 분기 중 하나라도 1순위가 맞는 지문 비율(docs/08의 77.7% 재현, 참고)과 그 지문 중 BASE·META 정답 비율.
- 메타 정보(참고): fold별 고른 반복 수 n_k, T_meta, 메타 OOF NLL, HistGBDT 특성 중요도는 계산하지 않습니다(비용). 대신 54개만 쓴 META-nost와의 차이로 문체 몫을 봅니다.

### 5.2 test 경로 (H6 m 시뮬레이션, G2 포함)

- `analysis_v12/H1_blend_w/sim_h1.py`의 시나리오·난수 규칙·R5·R6·Δ̄ bootstrap을 옮겨 쓰고, 군만 BASE와 META로 바꿉니다. H1 `common.py`, `h1lib.py`는 import만, H6 `gamma_cell.py`는 읽어서 exec만 합니다.
- G는 sim_h1.py처럼 H1 `common._lsm`(logsumexp)으로 만든 `Blend(..., lsm_fn=_lsm)`에서 계산합니다(R6 주의 참고). META의 M은 5.1에서 학습해 `out/v12/H3/meta_oof.npz`에 저장한 H4 메타 log 확률을 그대로 불러 씁니다(두 스크립트가 같은 메타 출력을 씀). 즉 `G_META = bh.gate(0.8 · bh.blend(W_BASE) + 0.2 · M_H4)`.
- 점수: G → `center_by_cluster_gamma(G, cl, GAMMA_FNS["G2"])` → 지문 200개 이상이면 Sinkhorn → argmax.
- Δ = BA(META) − BA(BASE), 같은 시나리오·seed에서 짝지음. 그룹: P(판정) m18, m12, m9, m6, m3, mvar + 보조 P imb. H·S(참고).
- 참고: Δ̄(P 6개 평균 Δ의 같은 가중 평균)의 프롬프트 단위 paired bootstrap 2.5·97.5 백분위수.

### 5.3 재현 점검 (하나라도 어긋나면 멈추고 S2에 알림)

| # | 점검 | 기대값 | 허용 |
|:-:|---|---|---|
| R1 | v10 DeBERTa, BASE: M1 블렌드 / 게이트 뒤 / 게이트 + Sinkhorn | 0.6320 / 0.6383 / 0.6390 | ±0.0005 |
| R2 | H4, BASE: M1 블렌드 / **게이트 뒤** / 게이트 + Sinkhorn | 0.6342 / **0.6420** / 0.6446 | ±0.0005 |
| R3 | 문체 통계량: `features.feats`로 만든 27개 열(log1p 뒤) vs `name_that_llm_v11.ipynb` 셀 16의 `stylo_raw`(ast로 `stylo_feats`·`stylo_raw`와 그 정규식·`STYLO_FUNC` 정의만 뽑아 exec), 2,699행 | 같음 | 최대 절대 차이 ≤ 1e-6 |
| R4 | 메타 결정성: H4 fold 0 바깥 학습을 두 번 했을 때 fold 0 확률 | 같음 | 최대 절대 차이 0 |
| R5 | test 경로: v10 G + G2 / BASE의 (scen, seed)별 BA가 `out/v11/H6/sim_runs.csv`와 같음 | 302개 | ≤ 1e-9 |
| R6 | h1lib 게이트로 만든 v10 G가 H1 `load_oof()`의 G와 같음 | 0 | ≤ 1e-9 |
| R7 | 누수 점검: 각 바깥 fold에서 메타 학습 행과 예측 행의 prompt_id 교집합 | 0개 | 0 |

(v11 커널 로짓 `out/v11/final_kernel_out/oof_v10.npz`는 12-H1 R7에서 로컬 OOF와 차이 0이었으므로 다시 보지 않습니다.)

## 6. 판정 기준 (실행 전 고정. 결과를 본 뒤 바꾸지 않음)

DeBERTa = H4. "게이트 뒤 Δ"는 BASE(v11) 게이트 뒤 대비입니다.

| # | 조건 | 기준 | 판정 |
|:-:|---|---|---|
| **C1 (주)** | META 게이트 뒤 Δ, P(Δ>0), fold별 Δ > 0인 fold 수 | Δ ≥ +0.0030, P ≥ 0.90, ≥ 4/5 | 채택 조건 |
| C2 | test 경로 P 6개 Δ̄ (m18, m12, m9, m6, m3, mvar 평균 Δ의 같은 가중 평균) | ≥ 0 | 채택 조건 |
| C3 | test 경로 P 7개(+ imb) 시나리오 평균 Δ의 최솟값 | ≥ −0.0030 | 채택 조건 |
| G1 | 가드: C0 DeBERTa(메타 다시 학습)에서 META − BASE 게이트 뒤 Δ | ≥ 0 | 채택 조건 |
| G2 | 가드: v10 DeBERTa(메타 다시 학습)에서 META − BASE 게이트 뒤 Δ | ≥ −0.0020 | 채택 조건 |

- w = 0.2와 하이퍼파라미터는 OOF를 보기 전에 정한 값이라, C1은 nested 없이 고정 META로 판정합니다. 참고 군(w 표, nested w, nost, fix200)은 판정에 쓰지 않습니다.
- G1·G2를 둔 이유: test는 DeBERTa full 모델(다른 Stage 2 실현)을 씁니다. 메타가 H4 OOF 실현의 우연에만 맞춘 것이면 다른 실현에서 이득이 사라집니다. 메타는 DeBERTa마다 다시 학습하므로, 진짜 이득이면 C0에서도 음수가 아니어야 합니다. v10은 DeBERTa가 약해 블렌드 구성이 달라 −0.0020까지 허용합니다.

결론 규칙:
- **채택**: C1, C2, C3, G1, G2 모두 참. → v12 후보 노트북과 비공개 커널 폴더를 만듭니다(7장). 제출 여부는 S1이 정합니다.
- **기각**: C1의 Δ ≤ 0, 또는 C2의 Δ̄ < −0.0020.
- **보류**: 그 밖. 커널은 만들지 않고 숫자와 함께 S1에 올립니다.

## 7. 채택 시: v12 후보 (커널 준비까지만)

- 노트북 `name_that_llm_v12_H3.ipynb` = `name_that_llm_v11.ipynb`에 **메타 분류기 셀 하나**를 블렌드 셀(셀 24) 뒤, 게이트 앞에 넣고 셀 0 머리말 한 줄을 바꿉니다. 생성 도구 `analysis_v12/H3_gbdt_meta/make_v12_H3.py`(v11 `make_v11.py` 방식, 끝에 v11과 코드 셀 줄 단위 diff 출력).
  - 문체 통계량: n-gram 셀의 `stylo_raw`를 train·test text에 적용(이미 계산돼 있으면 그 값을 씀).
  - 메타 OOF: 노트북의 세 분기 OOF log 확률(온도 뒤) + 문체 27개로, 같은 fold에서 3.2 절차(nested 반복 수)로 메타 OOF를 만들고 T_meta를 고릅니다. OOF BA를 출력합니다.
  - 메타 test: OOF 2,699행 전체로 학습(max_iter = 다섯 바깥 fold n_k의 중앙값, 25 단위), test 세 분기 log 확률 + test 문체로 예측 → T_meta를 건 log 확률.
  - `MIX = 0.8 · blend + 0.2 · meta`를 OOF·test 모두에 적용한 뒤 게이트·G2·Sinkhorn은 v11 그대로.
  - CPU 시간: 메타 학습 26번 약 9분(Kaggle CPU 2코어 기준 추정). Kaggle scikit-learn 버전이 다르면 HistGBDT 결과가 조금 달라질 수 있어, 커널이 메타 OOF BA와 게이트 뒤 OOF BA를 출력하게 합니다.
- 커널 폴더 `analysis_v12/H3_gbdt_meta/kernel/`: `kernel-metadata.json`(id `blkbeansoymilk/name-that-llm-v12-h3`, `"is_private": true`, 데이터·모델 소스·docker·T4는 `analysis_v11/v11_final/kernel/kernel-metadata.json`과 같게), `name-that-llm-v12-h3.ipynb`(노트북 사본, 바이트까지 같음).
- 로컬 점검: 노트북의 메타 셀 함수를 뽑아 로컬 OOF로 돌려 h3_eval의 H4 META 게이트 뒤 BA와 같은지 확인합니다(±0.0005).
- **push·실행·제출은 하지 않습니다.** S1이 정합니다.

## 8. 산출물과 비용

| 항목 | 위치 |
|---|---|
| 코드 | `analysis_v12/H3_gbdt_meta/h3_eval.py`(5.1, R1~R4·R7), `sim_h3.py`(5.2, R5·R6), `run_h3.sh` |
| 로그 | `analysis_v12/H3_gbdt_meta/logs/h3_eval.log`, `logs/sim_h3.log`, `logs/run_h3.log`(expq 판정용) |
| 결과 요약 | `analysis_v12/H3_gbdt_meta/result.md` (S3가 숫자를 로그에서 그대로 옮김, 판정은 S2) |
| 메타 출력 | `out/v12/H3/meta_oof.npz`(ids, DeBERTa별 메타 log 확률·T_meta·n_k, 참고 군 출력) |
| 반복별 값 | `out/v12/H3/sim_runs.csv` |

- 비용: CPU 약 45분(추정), RSS 1GB 이하(추정). expq `cpu` 한 작업(est_mem_gb 1.5, est_cores 2, OMP_NUM_THREADS=2, timeout_h 2).

## 9. 추가 보고 (2026-11-30 사용자 지시, S1 전달. 판정 기준은 바꾸지 않음)

- 판정 보고에 docs/08의 어려운 쌍 8개 변화를 함께 적습니다. **참고용이며 6장 판정에 쓰지 않습니다.**
- 지표(쌍마다, H4, OOF 2,699행): 게이트 뒤 상호 오답(A→B + B→A), 두 recall, 쌍 AUC(log p(A) − log p(B)로 줄 세운 AUC, 게이트 뒤 점수). BASE(v11) → META로 나란히 적고, 8개 쌍 상호 오답 합과 전체 오답 수도 적습니다.
- 쌍 목록과 지표 함수는 `analysis_v12/pair_table/pair_v10_v11.py`(feadfb8)의 `PAIRS`, `pair_stats`를 옮겨 씁니다(그 파일은 import하면 맨 위에서 실행되므로 import하지 않음). 재현 점검: BASE 줄이 `analysis_v12/pair_table/logs/pair_v10_v11.log`의 "v11 게이트 뒤" 값과 같아야 합니다(어긋나면 기록만 하고 멈추지 않음).
- 목표 쌍(S1): **전체**와 **claude-fable-5 · glm-5.3-flash, claude-fable-5 · glm-5.3**(다른 방향: v10 → v11에서 55 → 57, 57 → 58로 그대로이거나 나빠짐).
