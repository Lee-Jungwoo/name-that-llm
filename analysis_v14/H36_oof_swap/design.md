# 실험 14-H36 설계: 이미 있는 5 fold OOF로 블렌드 세 자리 중 한 자리 **교체** 탐색 (nested, G2 경로 기준)

작성: S2 "실험 설계 v14-H36" (dispatch ctx_d0e0c332c57b), 2026-12-03. 상위: S1 "가설 제안" (v14, ctx_e33261833b1a). 출처: 자체 (기존 산출물 재사용).
**실행 전에 쓴 문서입니다. 2장 후보 규칙, 3장 nested 절차, 5장 판정 기준은 결과를 본 뒤 바꾸지 않습니다.**

## 1. 가설과 바꾸는 요소

- 가설: v11~v14는 새 분기를 거의 **더하기**로만 봤습니다(6번 넘게 실패). 서버에는 이미 v11과 같은 fold로 만든 5 fold OOF가 많습니다. 블렌드 세 자리(n-gram 0.2 / LoRA 0.6 / DeBERTa 0.2) 중 **한 자리를 다른 OOF로 바꾸는** 조합 가운데, **G2 test 경로**에서 v11을 이기는 것이 있는지 GPU 없이 nested로 봅니다.
- 바꾸는 요소: 한 자리에 들어가는 OOF 하나(또는 그대로). 아래는 v11 규칙 그대로입니다.
  - 블렌드 가중치는 **자리**에 붙습니다: lora 0.6 / deb 0.2 / ng 0.2. 교체해도 그 자리의 가중치를 그대로 씁니다.
  - 회사 게이트 α·C 그대로, 회사별 특화 LR은 세 자리의 log 확률로 fold 밖 학습(자리가 바뀌면 다시 학습, v11 커널과 같음).
  - Sinkhorn ρ 0.35, 10회, damping 0.5. test 후처리 G2 γ(n_c) = 0.5 + 0.5·(n_c − 2)/16.
  - **온도만 nested**: 분기 온도(그리드 0.05~3, OOF NLL 최소)를 평가 fold 밖에서만 고릅니다(3장).
- **교체는 한 자리씩만**입니다. 두 자리 동시 교체는 후보 수가 곱으로 늘어 빼기로 실험 전에 정했습니다.
- v13-H1·v14-H25와 다릅니다. 분기를 더하지 않고, 한 후보를 미리 정하지 않고, 후보 집합 안에서 **고르는 절차**를 nested로 잽니다.

### 1.1 근거와 위험 (기존 로그)

| 항목 | 값 | 출처 |
|---|---|---|
| 고르기 과적합 크기 | 쌍 넓히기 nested SK −0.0030 vs 전체 OOF로 고르면 +0.0063 (약 0.009) | v14-H19 |
| SK 이득이 G2 경로에서 사라짐 | 같은 표본 8B 몫 SK +0.0074 → G2 Δ̄ −0.0002, D4P G2 몫 −0.0001, H22 SK +0.0052 → G2 −0.0003 | v14-H25·H31·H22 |
| 교체 한 개씩 본 값 | 8B 교체 SK −0.0022 / G2 Δ̄ −0.0076, Gemma 교체 SK −0.0030, H12 교체 SK +0.0022 / G2 +0.0030 | v14-H25·H6·H12 |
| LoRA Stage 2 시드 잡음 (SK) | S43 −0.0015, S44 −0.0044 | v12-H4 |
| DeBERTa Stage 2 재실행 잡음 (게이트 뒤) | ±0.004 | v11 |

- 위험 1: 후보가 많아 **고르기 자체가 잡음을 고릅니다**. 그래서 고르기는 바깥 fold 밖(안쪽 4 fold)에서만 하고, 보고·판정은 바깥 fold에서 이어 붙인 nested 값만 씁니다.
- 위험 2: 시드·재실행 사본(S43, S44, C0 등)은 v11 분기와 거의 같아, 고르면 잡음만 얻습니다(추정). 그래도 배포할 수 있는 대안이라 후보에 넣고 nested가 잡음을 정직하게 보이게 합니다.
- 기대 크기(추정, 판정과 무관): nested SK Δ −0.004 ~ +0.003, G2 Δ̄ −0.003 ~ +0.002. 지금까지 교체 한 개씩은 대부분 음수였습니다.

## 2. 후보 (실행 전 고정)

### 2.1 받는 규칙 (모두 참이어야 후보)

| # | 규칙 | 점검 방법 |
|:-:|---|---|
| A1 | 18열 로짓(또는 log 확률), 2,699행 | shape |
| A2 | `y` = `analysis_v10/oof_v10.npz` y, `ids` = 같은 파일 ids (키가 있으면) | 정확히 같음 |
| A3 | **fold 규칙이 v11과 같음**: `fold` = `analysis_v4/oof_v4.npz` `fold`. `fold` 키가 없으면 만든 코드·로그에서 같은 fold(`oof_v4.npz` fold 또는 노트북 `StratifiedGroupKFold(5, shuffle=True, random_state=CFG seed)`)를 썼다는 근거 줄을 찾음 | 같지 않거나 근거가 없으면 **뺌** |
| A4 | 정직한 fold 밖 예측: 평가 fold의 라벨을 쓰지 않음. 다른 파이프라인의 예측(가짜 라벨, 메타 스태킹)에 기대지 않음 | 가설 문서·코드 |
| A5 | **18라벨 단독 분류기** 분기(n-gram·LoRA·DeBERTa 계통, 문자 LM, MIL, kNN). 문체·토큰 통계 같은 보조 피처 LR(w 0.1 덧붙이기용)은 뺌 | 가설 문서 |
| A6 | 기준 분기의 사본이 아님 (그 자리 v11 로짓과 최대 절대 차이 > 1e-6) | 수치 |

- 단독 BA 같은 **라벨을 쓰는 거르기는 하지 않습니다**(바깥 fold 라벨이 후보 집합에 새는 것을 막음). 후보 집합은 출처 규칙만으로 정합니다.
- 각 후보는 아래 표에 적은 **자리 하나**에만 넣습니다(계통이 같은 자리. 교차 자리 넣기 없음).

### 2.2 후보 목록 (S3가 A1~A6과 test 경로를 점검해 표를 채움)

S2가 서버 파일로 먼저 본 값: A1·A2와, `fold` 키가 있는 파일의 A3은 아래 "S2 확인" 열입니다. 나머지는 S3가 점검합니다.

**LoRA 자리 (w 0.6, 기준 = v9 4B `analysis_v10/oof_v10.npz` `lora_logits`)**

| 이름 | 파일 (`oof` 키, 아니면 적은 키) | 출처 | S2 확인 | full 가중치 (S2가 본 것) |
|---|---|---|---|---|
| L_8B | `out/v12/H6/stage2/ntl_lora_v12h6_8b_oof.npz` | v12-H6 Qwen3-8B 표본 풀 | y·fold·ids 같음 | `out/v12/H6/stage2/ntl_lora_v12h6_8b_full.pt` |
| L_V4 | `analysis_v4/oof_v4.npz` `lora_oof` | v4 4B 표본 풀 | 같은 파일 fold | `data/weights_v4/ntl_lora_full.pt`, v13-H1 커널이 추론함 |
| L_S43 | `out/v12/H4/s43/ntl_lora_v12h4_s43_oof.npz` | v12-H4 Stage 2 seed 43 | 같음 | `..._s43_full.pt` |
| L_S44 | `out/v12/H4/s44/ntl_lora_v12h4_s44_oof.npz` | v12-H4 seed 44 | 같음 | `..._s44_full.pt` |
| L_H12 | `out/v14/H12/H12/ntl_lora_v14h12_oof.npz` | v14-H12 정제 풀 Stage 1b | 같음 | `..._v14h12_full.pt` |
| L_GEM | `out/v14/H6/ntl_lora_v14h6_oof.npz` | v14-H6 Gemma-4-E4B | 같음 | 서버에 없음, WSL 확인 필요 |
| L_GEMs | `out/v14/H6/h6s/ntl_lora_v14h6s_oof.npz` | v14-H6 Gemma seed 142 | 같음 | 서버에 없음, WSL 확인 필요 |

**DeBERTa 자리 (w 0.2, 기준 = H4 `out/v11/H4/ntl_deb_v11h4_oof.npz`)**

| 이름 | 파일 | 출처 | S2 확인 | full 가중치 |
|---|---|---|---|---|
| D_V10 | `analysis_v10/ntl_deb_v10_oof.npz` | v10 DeBERTa | 같음 | `out/v10/ntl_deb_v10_full.pt` |
| D_V7 | `out/v7/dataset/ntl_deb_oof.npz` | v7 DeBERTa | ids 같음, **fold 키 없음 → A3 근거 필요** | `out/v7/dataset/ntl_deb_full.pt` |
| D_H11 | `out/v11/H11/ntl_deb_v11h11_oof.npz` | v11-H11 Stage 2 보강 | 같음 | `..._v11h11_full.pt` |
| D_H11c0 | `out/v11/H11/c0/ntl_deb_v11h11c0_oof.npz` | v11-H11 대조 재실행 | 같음 | 없음 |
| D_H4c0 | `out/v11/H4/c0/ntl_deb_v11c0_oof.npz` | v11-H4 대조 재실행 | 같음 | 없음 |
| D_H5 | `out/v12/H5/ntl_deb_v12h5_oof.npz` | v12-H5 짝 순위 손실 | 같음 | `..._v12h5_full.pt` |
| D_H5c0 | `out/v12/H5/ntl_deb_v12h5c0_oof.npz` | v12-H5 대조 | 같음 | 없음 |
| D_H9 | `out/v12/H9/ntl_deb_v12h9_oof.npz` | v12-H9 정제 풀 Stage 1b | 같음 | `..._v12h9_full.pt` |
| D_H9r | `out/v12/H9/h9r/ntl_deb_v12h9r_oof.npz` | v12-H9 재실행 | 같음 | 없음 |
| D_KNN | `out/v14/H8/knn/ntl_knn_v14h8_oof.npz` | v14-H8 kNN (H4 임베딩) | 같음 | H4 가중치 + 풀 임베딩 색인 필요 |
| D_S1H | `out/v14/H8/knn/ntl_s1h_v14h8_oof.npz` | v14-H8 Stage 1b 머리 | 같음 | H4 Stage 1 가중치(v11 데이터셋 `ntl_deb_v11h4_stage1.pt`) |

**n-gram 자리 (w 0.2, 기준 = v8 `analysis_v10/oof_v10.npz` `ng_logits`)**

| 이름 | 파일 (`oof_ng` 키) | 출처 | S2 확인 | test 경로 |
|---|---|---|---|---|
| N_H3A1 / N_H3B0 / N_H3B1 | `out/v11_H3/{A1,B0,B1}/ngram_oof_n5000_bal.npz` | v11-H3 풀 11/25 판 | fold 키 없음 → A3 | 커널 안 CPU 학습 |
| N_H9B0 / N_H9B1 | `out/v11_H9/{B0,B1}/ngram_oof_n5000_bal.npz` | v11-H9 gemini 짝 추가 | 같음 → A3 | 추가 데이터 업로드 + CPU 학습 |
| N_K0 / N_K1 / N_KH0 | `out/v14/H3/{K0,K1,KH0}/ngram_oof_n5000_bal.npz` | v14-H3 kimi high | 같음 → A3 | 같음 |
| N_Y0 / N_Y1 / N_YQ0 | `out/v14/H11/{Y0,Y1,YQ0}/ngram_oof_n5000_bal.npz` | v14-H11 ystsuji | 같음 → A3 | 같음 |
| N_SRC | `out/pool/ngram_oof_n5000src_bal.npz` | 출처 확인 필요(11-29) | 같음 → A3 | CPU 학습 |
| N_CENT | `out/v11/H2/oof_cent.npz` (n-gram 18열 키) | v11-H2 Centered Twins | 키·A3 확인 | CPU 학습 |
| N_CLM | `out/v14/H15/ntl_charlm_v14h15_oof.npz` `oof` | v14-H15 문자 LM | 같음 | CPU 학습 시간 확인 |
| N_MIL | `out/v14/H5/ntl_mil_v14h5_oof.npz` `oof` | v14-H5 문단 MIL | 같음 | CPU 학습 시간 확인 |

**처음부터 뺀 것 (A1·A4·A5)**: v12-H2(5열 GPT 머리), v12-H3 메타(스태킹), v11-H8 D1~D3·P1(v10 예측으로 만든 가짜 라벨, D3은 정답 라벨), v12-H7·H8·H10·H11·H12, v14-H1·H18(보조 피처 LR), v14-H9·H10(쌍 전문가 9열 등), v14-H2·H4(fold 0만), out/pool·out/v5·out/corpus의 v8 이전 n-gram 탐색판(v8 레시피 이전 실험, 같은 자리 기준보다 오래됨), smoke·selftest 파일.

### 2.3 test 경로 조건 (집합 M과 R)

- **집합 M (판정)**: 2.1 규칙을 통과하고, **제출 커널 9시간 안에 test 추론이 가능한** 후보만. 가능 = (a) full 가중치(또는 fold 가중치 5개)가 서버·WSL·Kaggle 데이터셋 어딘가에 있고 v11 커널 구조로 추론할 수 있음, 또는 (b) 커널 안 CPU 학습이고 입력 데이터가 공개·업로드 가능.
- **집합 R (참고)**: 2.1을 통과한 모든 후보(M ∪ 가중치 없는 재실행 사본 등). 같은 절차로 재지만 판정에 쓰지 않습니다.
- S3가 후보마다 **추론 시간 추정 표**를 채웁니다(로그 실측 근거를 적음). 추정 근거:
  - v11 커널 전체 32.0분(T4), 4B 부분 약 13분(H25 설계 6장), 8B 6,699행 약 25분 → 커널 약 50분(H25 설계 6장).
  - DeBERTa 계통 = v11 커널의 DeBERTa 시간과 같음(같은 구조). kNN은 + 풀 임베딩 색인(미리 계산해 업로드, 추론은 test 4,000행 임베딩 + 검색).
  - n-gram 계통 = 그 npz의 `fit_min`·`fold_min` 실측(또는 가설 로그)으로 커널 CPU 시간(5 fold + 전체 학습).
  - 문자 LM·MIL = 각 가설 로그의 학습·예측 실측.
- 커널 합계 추정 > 8시간이면 M에서 뺍니다(여유 1시간).

## 3. nested 교체 선택 절차 (실행 전 고정)

구성 집합 C = {BASE} ∪ {(자리 s, 후보 c)}. BASE = v11 그대로. 후보 c는 자기 자리 s에서 그 자리 로짓만 바꿉니다.

### 3.1 바깥 fold k마다 (k = 0..4, fold = `oof_v4.npz` fold)

구성 a마다 점수 G^(k)_a (2,699 × 18)를 만듭니다.
1. **온도**: 세 자리 모두 fold ≠ k 행의 OOF NLL로 `best_t`(h1lib, 같은 그리드).
2. **회사별 특화 LR**: fold k 행은 fold ≠ k 행으로 학습, 안쪽 fold j ≠ k 행은 fold ∉ {j, k} 행으로 학습(엄격한 nested. 안쪽 점수에 fold k 라벨이 들어가지 않음).
3. 블렌드(자리 가중치 고정) → 게이트 = G^(k)_a.

**안쪽 점수 (고르기, fold ≠ k 행만 씀)**:
- **G2 안쪽 Δ̄** (주): P 6개 시나리오(m18, m12, m9, m6, m3, mvar)를 fold ≠ k 행에서만 만듭니다(sim_h25.py 시나리오 코드 그대로, 행 집합만 안쪽으로 줄임, 같은 난수 규칙·R 20, m18은 R 1). 각 표본에서 G^(k)_a[src] → 군집 중심화 G2 γ(n_c) → 200행 이상이면 Sinkhorn → argmax. 시나리오별 평균 BA의 구성 a − BASE 차이를 P 6개로 평균 = Δ̄_in(a, k).
- SK 안쪽 Δ (참고 고르기용): fold ≠ k 행만으로 Sinkhorn(G^(k)_a[안쪽]) argmax BA − BASE.

**고르기 규칙 (주)**: a*_k = argmax_a Δ̄_in(a, k). 가장 큰 값이 ≤ 0이면 BASE. 동률(차이 < 1e-9)이면 BASE, 그다음 표의 순서(LoRA → DeBERTa → n-gram, 표 위쪽 먼저).

### 3.2 이어 붙이기 (바깥 평가)

- NEST 점수 S_NEST: fold k 행 = G^(k)_{a*_k}[fold k 행]. 마찬가지로 BASE_N 점수: fold k 행 = G^(k)_BASE[fold k 행] (nested 온도 BASE).
- **SK**: Sinkhorn(S_NEST) 전체 2,699행 argmax BA (H25 7절 nested 온도와 같은 방식). BASE_N도 같게.
- **G2 test 경로**: sim_h25.py의 시나리오 17개를 전체 행에서 그대로 돌리고, 점수만 S_NEST·S_BASE_N(·V11)으로 넣습니다.
- 주 비교 = **NEST − BASE_N**. 함께 적는 비교 = NEST − V11(전체 OOF 온도 v11, R1 값).

### 3.3 함께 재는 참고 (판정 안 함)

| 이름 | 무엇 | 쓰임 |
|---|---|---|
| NEST_SK | 고르기를 SK 안쪽 Δ로 한 nested | "SK로 고르면 G2 경로에서 사라지나"(H25 교훈) 확인 |
| NEST_R | 집합 R에서 같은 절차 | 가중치 없는 후보까지 넣으면 달라지나 |
| 자리별 NEST | 한 자리 후보만 두고 같은 절차(자리 3개) | 어느 자리에 몫이 있나 |
| 고정 교체 표 | 구성마다 nested 온도 SK Δ, G2 Δ̄, P7 최솟값 (전체 행) | 후보별 크기. **결과 뒤 고른 값이라 참고만** |
| 전체 OOF 고르기 | 5 fold 전체 행으로 Δ̄(G2)를 재서 고른 구성 a_full과 그 Δ | 배포 후보 이름. 값은 낙관적이라 참고만 |
| 선택 안정성 | 바깥 fold 5개의 a*_k 목록, a_full과 같은 fold 수 | 5장 C5 |

## 4. 지표

- **SK (주 1)** = 게이트 + Sinkhorn OOF BA. Δ = 같은 행 paired BA 차이. 95% 구간·P(Δ > 0) = 프롬프트 150개 단위 paired bootstrap 1,000회(rng seed 0, h4_eval.py `BOOT`와 같은 표본). fold 부호(Δ > 0인 fold 수).
- **G2 test 경로 (주 2)**: Δ̄ = P 6개 시나리오 평균 Δ의 평균, P7 최솟값 = P 7개(+ imb) 시나리오 평균 Δ 중 최솟값, Δ̄ bootstrap 구간과 P(Δ̄ > 0) (sim_h25.py와 같은 방식).
- **고침/망침**: SK 최종 예측 BASE_N → NEST, 바뀐 지문·고침·망침·순.
- **4쌍 오답** (SK 경로와 G2 m18): gemini-3.7·3.8, glm-5.3·flash, fable-5·glm-5.3, fable-5·glm-5.3-flash 상호 오답, recall, 쌍 AUC. v12 pair_table 8쌍 합, 전체 오답.
- 고른 구성 목록 a*_k와 안쪽 Δ̄_in 상위 5개(fold마다).

### 4.1 재현 점검 (본 평가 전. 하나라도 어긋나면 멈추고 S2에 알림)

| # | 점검 | 기대 | 허용 |
|:-:|---|---|---|
| R1 | V11(전체 OOF 온도) M0 / M1 / M2 / SK | 0.6072 / 0.6342 / 0.6420 / 0.6446 | ±0.0005 |
| R2 | 고정 교체 L_8B / L_V4 / L_S43 / L_S44의 전체 OOF 온도 SK Δ − V11 | −0.0022 / −0.0096 / −0.0015 / −0.0044 | ±0.0002 |
| R3 | test 경로 V11의 (시나리오, seed)별 BA = `out/v12/H3/sim_runs.csv` ba_BASE | 같음 | ≤ 1e-9 |
| R4 | 후보 단독 BA(M0)가 그 가설 기록과 같음: L_8B 0.5834, L_V4 0.5631, L_GEM·L_H12·D_*·N_* 은 각 result.md 값 | 같음 | ±0.0005 (기록 없는 후보는 값만 적음) |
| R5 | BASE_N(nested 온도 BASE) SK − V11 SK | 기록 (H25: LoRA 온도만 nested일 때 +0.0000) | \|차이\| ≤ 0.0020, 넘으면 멈춤 |
| R6 | selftest 1: 모든 후보 = 그 자리 v11 로짓 사본 → a*_k 모두 BASE, 모든 Δ 정확히 0 | 0 | 정확히 |
| R7 | selftest 2 (양성 대조): LoRA 자리에 "v11 LoRA 로짓 + 3·onehot(y)"(정답 누수 후보) 하나만 추가 → 5 fold 모두 이 후보를 고르고 NEST SK Δ > +0.05 | 참 | — |
| R8 | 엄격 nested 점검: 바깥 fold k의 안쪽 점수 계산에서 fold k 행의 라벨을 0으로 바꿔도 a*_k와 Δ̄_in이 그대로 | 같음 | 정확히 |

## 5. 판정 기준 (실행 전 고정. 결과를 본 뒤 바꾸지 않음)

주 비교 NEST − BASE_N, 집합 M, 고르기 = G2 안쪽 Δ̄.

| # | 조건 | 기준 |
|:-:|---|---|
| **C1 (주)** | nested SK Δ, P(Δ > 0), Δ > 0인 fold 수 | Δ ≥ **+0.004**, P ≥ **0.90**, fold ≥ **4/5** |
| **C2** | G2 test 경로 Δ̄ (P 6개) | **> 0** |
| **C3** | G2 test 경로 P7 최솟값 | **≥ −0.0030** |
| C4 | 전체 OOF로 고른 a_full이 집합 M이고 BASE가 아님 | 참 |
| C5 (S2 추가) | 선택 안정성: a_full이 바깥 fold ≥ 3/5에서 a*_k | 참 |

- **기각 (P0 거짓)**: nested SK Δ ≤ 0 **또는** G2 경로 Δ̄ ≤ 0.
- **채택 (LB 후보)**: C1 ~ C5 모두 참. → a_full을 제출 후보로 `worker_done`에 올림(커널 준비 계획만, 6장). S1이 정한 LB 확인 문턱(H29 LB 뒤 Δ̄ ≥ +0.008 검토 중)은 S1이 적용합니다.
- **보류**: 그 밖(C1 ~ C3이 참인데 C4·C5가 거짓인 경우 포함).
- 판정은 점 추정과 위 숫자만 씁니다. 집합 R·NEST_SK·고정 교체 표·전체 OOF 고르기 값은 함께 적지만 판정에 쓰지 않습니다.

## 6. 채택되면: 제출 후보 (준비 계획만)

- 노트북 = `name_that_llm_v11.ipynb`에서 a_full의 자리 셀만 바꿈(LoRA·DeBERTa = 가중치 데이터셋과 파일 이름, n-gram = 풀 입력·설정). 블렌드·게이트·G2는 v11 그대로. 온도는 v11처럼 커널 안 전체 OOF로 고름.
- 커널 OOF 재계산 SK가 로컬 고정 교체 SK와 ±0.001 안인지 점검(v13-H1 R1과 같은 점검).
- 데이터셋 업로드·커널 push·제출은 하지 않습니다. S1이 정합니다.

## 7. 파일과 실행

| 항목 | 위치 |
|---|---|
| 설계·S3 스펙 (S2) | `analysis_v14/H36_oof_swap/design.md`, `spec_S3.md` |
| 후보 점검 (S3) | `analysis_v14/H36_oof_swap/h36_cands.py` → `logs/h36_cands.log`, `out/v14/H36/cands.json` |
| 평가 (S3) | `h36_eval.py`(h25_eval.py에서 필요한 부분 복사), `sim_h36.py`(sim_h25.py 시나리오 코드 복사), `run_h36.sh` |
| 결과 요약 | `analysis_v14/H36_oof_swap/result.md` (S3, 숫자는 로그 그대로, 판정은 S2) |
| 산출물 (git 제외) | `out/v14/H36/` |
| 판정 | `EXPERIMENTS.md` "실험 14-H36" (S2) |

- 실행: expq `cpu`, 순서 후보 점검 → selftest(R6·R7·R8) → 본 평가. 예상(추정): 구성 약 35개 × 바깥 fold 5 × 게이트 학습 5번 + 시나리오 군집(안쪽 행 5벌 + 전체 1벌). CPU 2시간 안, `est_mem_gb` 3, `est_cores` 2. 2시간을 넘을 것 같으면 S3가 R를 줄이지 말고 먼저 S2에 알립니다.
- 다른 실험의 out/·코드는 읽기·import·복사만 합니다.
