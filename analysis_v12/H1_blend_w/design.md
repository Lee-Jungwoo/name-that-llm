# 실험 12-H1 설계: v11 분기에 맞춰 블렌드 가중치 다시 정하기 (lora 0.4 / deb 0.3 / ng 0.3)

작성: S2 "실험 설계 v12-H1" (dispatch ctx_09f58c19e727), 2026-11-30. 상위: S1 "가설 제안" (v12, ctx_c46b8714a863). 출처: 자체 아이디어 1번.

## 1. 가설과 바꾸는 요소

- 가설: v11은 DeBERTa를 H4로 바꿨지만 블렌드 가중치는 v7 값(lora 0.6 / deb 0.2 / ng 0.2)을 그대로 씁니다. **가중치를 lora 0.4 / deb 0.3 / ng 0.3으로 바꾸면** v11의 게이트 뒤 OOF BA와 LB가 오릅니다.
- 바꾸는 요소는 **블렌드 가중치(CFG `blend3`) 하나**입니다. 분기 로짓(n-gram v8, LoRA v9, DeBERTa H4), 분기별 온도(OOF NLL 최소), 게이트 α(gpt 0.75, gemini 0.25, claude 0.5, glm 1.0)와 C 1.0, test 후처리 G2 γ(n_c), Sinkhorn(rho 0.35)은 v11 그대로 둡니다.
- 재학습이 없습니다. CPU만 씁니다. GPU는 쓰지 않습니다.

## 2. 근거 (`analysis_v11/H4_deb_stage1_ep2/logs/h4_eval.log`)

| 줄 | 내용 |
|:-:|---|
| 26 | H4 블렌드: 고정 0.6/0.2/0.2는 0.6342, OOF 최고 0.6390(lora 0.4 / deb 0.3 / ng 0.3) |
| 27 | H4 고정 0.6/0.2/0.2 게이트 뒤 0.6420 (= v11 로컬 기준) |
| 29 | H4 nested: 다섯 fold 모두 0.4/0.3/0.3 선택. 블렌드 0.6390 → 게이트 0.6450 → 게이트 + Sinkhorn 0.6453 |
| 17 | v10 DeBERTa(BASE) nested: 다섯 fold 모두 0.6/0.2/0.2 |
| 41 | C0(v10 Stage 1 + Stage 2 재실행) nested: 0.6/0.2/0.2가 네 fold, 0.5/0.3/0.2가 한 fold |
| 62 | H4 nested 게이트 뒤 − v10 BASE: +0.0067 [−0.0029, +0.0159], P 0.923 |

위험:
- v8에서 OOF 최고(0.4/0.3/0.3)는 고정값보다 nested가 낮았습니다(0.5920 vs 0.5982, 실험 8). 이번에는 다섯 fold가 같은 값을 골랐다는 점이 다릅니다.
- 같은 OOF를 다시 보는 것이라 낙관적일 수 있습니다. 그래서 nested(fold 밖 선택)를 주 판정으로 두고, 고정값에는 더 엄격한 P를 둡니다.
- test 점수는 DeBERTa **full 모델**(Stage 2를 train 전체로 한 번 더 학습)에서 나옵니다. OOF fold 모델과 다른 Stage 2 실현입니다. Stage 2 재학습만으로 게이트 뒤가 ±0.004 흔들렸습니다(C0). C0에서는 가중치가 옮겨 가지 않았으므로, 이득이 H4 OOF 실현에만 있는 것일 수 있습니다(추정). 그래서 다른 DeBERTa에서 크게 나빠지지 않는지를 가드로 봅니다.

## 3. 군 (실행 전에 고정)

| 군 | 가중치 | 역할 |
|---|---|---|
| **BASE** | 고정 lora 0.6 / deb 0.2 / ng 0.2 (v11) | 기준 |
| **A1 고정** | 고정 lora 0.4 / deb 0.3 / ng 0.3 | 판정군 (보조, 엄격한 P). 채택 시 v12 후보의 값 |
| **A2 nested** | fold k를 뺀 4개 fold의 **블렌드(게이트 전) BA**가 가장 높은 조합(0.1 간격, 합 1, 66개)을 fold k에 적용 | **주 판정군** |

- nested 선택 규칙은 h4_eval.py와 글자 그대로 같습니다(게이트 전 블렌드 BA로 고르고, 고른 블렌드 log 확률을 이어 붙인 뒤 게이트). 결과를 본 뒤 선택 규칙(예: 게이트 뒤 BA로 고르기)을 바꾸지 않습니다. 게이트 뒤 BA로 고르는 nested는 참고 줄로만 출력합니다.
- DeBERTa OOF는 세 가지로 계산합니다. **판정 = H4**(v11 실제 분기). 가드 = C0(`out/v11/H4/c0/ntl_deb_v11c0_oof.npz`), v10(`analysis_v10/oof_v10.npz`의 `deb_logits`). n-gram·LoRA는 `analysis_v10/oof_v10.npz`의 `ng_logits`·`lora_logits`로 모든 경우에 같습니다.

## 4. 평가 틀

### 4.1 OOF (h4_eval.py 방식)

- 계산은 `analysis_v11/H4_deb_stage1_ep2/h4_eval.py`와 같습니다: 분기별 온도(그리드 0.05~3, OOF NLL 최소), `lsm` 가중합, 회사 게이트(`gate()`, fold 밖 LR, C 1.0, α 고정), Sinkhorn(rho 0.35, 10회, damping 0.5). fold는 `analysis_v4/oof_v4.npz`.
- h4_eval.py는 import하면 맨 위에서 실행되므로 필요한 함수를 **옮겨 씁니다**(파일은 고치지 않음). 가중치만 인자로 받게 합니다.
- 지표: 게이트 뒤 OOF BA(argmax 기준), fold별 BA, 게이트 + Sinkhorn(참고).
- 차이: Δ = BA(군) − BA(BASE), 같은 DeBERTa 안에서 짝지음. 프롬프트 150개 단위 paired bootstrap **1,000회, rng seed 0**(h4_eval.py와 같은 `BOOT` 생성 순서). 점 추정, 95% 구간, P(Δ>0). fold별 Δ와 그 부호.
- 이웃 표(가드 N): H4에서 lora ∈ {0.3, 0.4, 0.5} × deb ∈ {0.2, 0.3, 0.4}(ng = 나머지) 9칸의 게이트 뒤 BA와 그 평균.
- 참고: H4에서 66개 조합 모두의 게이트 뒤 BA 표(상위 10개 출력), 게이트 뒤 BA로 고르는 nested.

### 4.2 test 경로 (H6 m 시뮬레이션, G2 포함)

- `analysis_v11/H6_gamma_nc/sim_h6.py`의 시나리오 코드·난수 규칙(`default_rng([crc32(이름), seed])`, R = 20, m18·merge_m18_f0.3은 R = 1)을 옮겨 씁니다. 묶음은 시나리오마다 남긴 지문 text로 `fast_clusters`(거리 0.9)를 다시 만듭니다. H1 `common.py`와 H6 `gamma_cell.py`는 import·exec만 합니다.
- 군의 점수: 게이트 뒤 OOF 점수 G(군의 가중치, DeBERTa H4) → `center_by_cluster_gamma(G, cl, GAMMA_FNS["G2"])` → 지문 200개 이상이면 Sinkhorn → argmax. 군은 BASE(v11 = 0.6/0.2/0.2 + G2)와 A1(0.4/0.3/0.3 + G2). A2는 다섯 fold의 선택이 A1과 모두 같으면 A1과 같은 점수이므로 따로 돌리지 않습니다(다르면 A2도 돌림).
- Δ = BA(A1) − BA(BASE), 같은 시나리오·seed에서 짝지음.
- 그룹: P(판정) m18, m12, m9, m6, m3, mvar + 보조 P imb. H(참고) m2, merge_m18_f0.3, merge_m9_f0.1, dup_f0.25. S(참고) 나머지.
- 참고: Δ̄(P 6개 평균의 같은 가중 평균)의 프롬프트 단위 paired bootstrap(1,000회, seed 0, H6 설계 4장 (5)와 같은 w_p 계산) 2.5·97.5 백분위수.

### 4.3 재현 점검 (하나라도 어긋나면 멈추고 S2에 알림)

| # | 점검 | 기대값 | 허용 |
|:-:|---|---|---|
| R1 | v10 DeBERTa, 0.6/0.2/0.2: M0 / M1 / 게이트 뒤 / 게이트 + Sinkhorn | 0.5765 / 0.6320 / 0.6383 / 0.6390 | ±0.0005 |
| R2 | H4, 0.6/0.2/0.2 (v11 BASE): M0 / M1 / **게이트 뒤** / 게이트 + Sinkhorn | 0.5972 / 0.6342 / **0.6420** / 0.6446 | ±0.0005 |
| R3 | H4 nested: 고른 가중치 / 블렌드 / 게이트 / 게이트 + Sinkhorn | 다섯 fold 0.4/0.3/0.3 / 0.6390 / 0.6450 / 0.6453 | 가중치는 같아야 함, BA ±0.0005 |
| R4 | C0 nested 고른 가중치, 게이트 뒤(0.6/0.2/0.2) | 0.6/0.2/0.2 ×4 + 0.5/0.3/0.2 (fold 1) / 0.6342 | 같아야 함 / ±0.0005 |
| R5 | test 경로: v10 G(H1 `load_oof()`) + G2 / BASE(H1 `base_lp`)의 (scen, seed)별 BA가 `out/v11/H6/sim_runs.csv`의 G2·BASE 열과 같음 | 302개 | 최대 절대 차이 ≤ 1e-9 |
| R6 | 옮겨 쓴 게이트 함수로 만든 v10 G가 H1 `load_oof()`의 G와 같음 | 최대 절대 차이 0 | ≤ 1e-9 |
| R7 | 커널 로짓 점검: `out/v11/final_kernel_out/oof_v10.npz`(v11 커널이 저장한 세 분기 OOF 로짓)로 0.6/0.2/0.2 게이트 뒤를 다시 계산 | 0.6420 근처(커널 자체 값 0.6427은 Kaggle scikit-learn 차이) | 기록만, 멈추지 않음 |

R7은 키 이름을 먼저 확인합니다. 커널 로짓이 로컬 OOF와 다르면(최대 차이를 기록) A1의 Δ도 커널 로짓으로 한 번 더 계산해 참고로 적습니다.

## 5. 판정 기준 (실행 전 고정. 결과를 본 뒤 바꾸지 않음)

DeBERTa = H4. "게이트 뒤 Δ"는 BASE(0.6/0.2/0.2) 게이트 뒤 대비입니다.

| # | 조건 | 기준 | 판정 |
|:-:|---|---|---|
| C1 | A2 nested가 0.4/0.3/0.3을 고른 fold 수 | ≥ 4/5 | 채택 조건 |
| **C2 (주)** | A2 nested 게이트 뒤 Δ, P(Δ>0), fold별 Δ > 0인 fold 수 | Δ ≥ +0.0020, P ≥ 0.90, ≥ 4/5 | 채택 조건 |
| C3 | A1 고정 게이트 뒤 Δ, P(Δ>0), fold별 Δ > 0인 fold 수 | Δ ≥ +0.0020, **P ≥ 0.95**(같은 OOF에서 고른 값이라 C2보다 엄격), ≥ 4/5 | 채택 조건 |
| C4 | test 경로 P 평균 Δ̄ (m18, m12, m9, m6, m3, mvar 평균 Δ의 같은 가중 평균) | ≥ 0 | 채택 조건 |
| C5 | test 경로 P 7개(+ imb) 시나리오 평균 Δ의 최솟값 | ≥ −0.0030 | 채택 조건 |
| G1 | 가드: C0 DeBERTa에서 A1 고정 − 0.6/0.2/0.2 게이트 뒤 Δ | ≥ −0.0040 | 채택 조건 |
| G2 | 가드: v10 DeBERTa에서 A1 고정 − 0.6/0.2/0.2 게이트 뒤 Δ | ≥ −0.0040 | 채택 조건 |
| N | 가드: H4 이웃 9칸 게이트 뒤 BA 평균 | ≥ BASE 게이트 뒤(R2 값) | 채택 조건 |

- **잡음 견고성(G1, G2)은 판정에 씁니다.** test는 DeBERTa full 모델(다른 Stage 2 실현)을 쓰므로, 가중치를 옮겼을 때 덜 센 DeBERTa에서 Stage 2 재실행 잡음(0.004)보다 크게 잃으면 안 됩니다. 양수일 필요는 없습니다(가설은 "DeBERTa가 세질 때" 옮겨 간다는 것).
- 허용 범위 −0.0040은 C0 − BASE의 게이트 뒤 차이 |−0.0041|(h4_eval.log 66행)에서 정했습니다.

결론 규칙:
- **채택**: C1~C5, G1, G2, N 모두 참. → v12 후보 노트북과 비공개 커널 폴더를 만듭니다(6장). 제출 여부는 S1이 정합니다.
- **기각**: C2의 Δ ≤ 0, 또는 C4의 Δ̄ < −0.0020(test 경로에서 해로움).
- **보류**: 그 밖(예: Δ는 양수지만 P나 fold 부호가 모자람, 가드 하나가 거짓). 커널은 만들지 않고 숫자와 함께 S1에 올립니다. LB 탐색 제출이 의미 있는지는 S1이 정합니다.

## 6. 채택 시: v12 후보 (커널 준비까지만)

- 노트북 `name_that_llm_v12_H1.ipynb` = `name_that_llm_v11.ipynb`에서 **셀 8 CFG `blend3=dict(ng=0.3, lora=0.4, deb=0.3)`** 한 줄(주석 포함)과 셀 0 머리말 한 줄만 바꿈. 생성 도구 `analysis_v12/H1_blend_w/make_v12_H1.py`(v11 `make_v11.py` 방식, 끝에 v11과 코드 셀 줄 단위 diff 출력).
- 커널 폴더 `analysis_v12/H1_blend_w/kernel/`: `kernel-metadata.json`(id `blkbeansoymilk/name-that-llm-v12-h1`, `"is_private": true`, 데이터·모델 소스·docker·T4는 `analysis_v11/v11_final/kernel/kernel-metadata.json`과 같게), `name-that-llm-v12-h1.ipynb`(노트북 사본, 바이트까지 같음). 추론만, Kaggle T4 약 35분(v11 커널 실행 32.0분에서 추정).
- **push·실행·제출은 하지 않습니다.** S1이 정합니다.

## 7. 산출물과 비용

| 항목 | 위치 |
|---|---|
| 코드 | `analysis_v12/H1_blend_w/h1_eval.py`(4.1, 4.3 R1~R4·R7), `sim_h1.py`(4.2, R5·R6), `run_h1.sh` |
| 로그 | `analysis_v12/H1_blend_w/logs/h1_eval.log`, `logs/sim_h1.log` |
| 결과 요약 | `analysis_v12/H1_blend_w/result.md` (S3가 숫자를 로그에서 그대로 옮김, 판정은 S2) |
| 반복별 값 | `out/v12/H1/sim_runs.csv`, `out/v12/H1/grid_gate.csv`(66개 조합 게이트 뒤 BA) |

- 비용: CPU. h4_eval.py는 2.5분(1코어, RSS 0.2GB), sim_h6.py는 2.9분(RSS 0.76GB). 66개 조합 게이트 표까지 넣어 합계 15분 이하, 1GB 이하로 예상합니다(추정). expq `cpu` 한 작업(est_mem_gb 1.5, est_cores 1).
