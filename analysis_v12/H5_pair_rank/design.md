# 실험 12-H5 설계: 같은 프롬프트 짝 순위 손실로 DeBERTa Stage 2 다시 학습

작성: S2 "실험 설계 v12-H5" (dispatch ctx_a08df19e2493), 2026-11-30. 상위: S1 "가설 제안" (v12, ctx_c46b8714a863). 출처: 자체 (`analysis_intra_org/experiment_plan.md`의 쌍 손실 B + 규제 R1·R2·R3).
**실행 전에 쓴 문서입니다. 6장의 판정 기준은 결과를 본 뒤 바꾸지 않습니다.**

## 1. 가설과 바꾸는 요소

- 가설: v11 DeBERTa(H4) Stage 2의 손실에 **같은 프롬프트 짝 순위 손실**과 기준 모델 KL 규제를 더해 다시 학습하면, 헷갈리는 쌍의 점수 차가 벌어집니다. 그래서 v11 게이트 뒤 + Sinkhorn OOF BA가 오릅니다.
- 바꾸는 요소는 **Stage 2 손실에 짝 순위 항(+ KL 규제)을 더하는 것 하나**입니다.
- 그대로 두는 것: Stage 1(H4 Stage 1b 가중치), 데이터(train만), Stage 2 설정(2 epoch, lr 1e-5, 헤드 × 20, warmup 10% + cosine, 실효 배치 16, label smoothing 0.05, 무작위 배치 순서 seed 42), n-gram(v8), LoRA(v9), 블렌드 0.6/0.2/0.2, 분기별 온도, 회사 게이트, G2 γ(n_c), Sinkhorn.
- 계획서의 쌍 손실 A(지문 하나 단위 마진)는 넣지 않습니다.

## 2. 근거와 위험

### 근거

| 근거 | 값 | 출처 |
|---|---|---|
| 같은 프롬프트 짝 정확도 > 쌍 AUC | v10 게이트 뒤 gemini-3.7·3.8 0.740 vs 0.690, gemini-3.6·3.7 0.960 vs 0.902 | hypotheses.md H1 근거 |
| 짝으로 비교하면 쉬워짐 | sol·terra AUC 0.826 → 0.887 | analysis_intra_org/report.md |
| 경계 근처 오답 | 오답의 56~66%가 점수 차 1 안쪽 | 같은 문서 |
| v11에서 어려운 쌍이 안 움직임 | 쌍 AUC 변화 −0.000 ~ +0.009 (데이터 보강 v11-H9·H11, 백본 H4 모두) | hypotheses_v12.md "쌍별 v10 → v11 변화" |
| 식에서 bias·주제 성분이 빠짐 | 헤드가 선형이라 s = (w_i − w_j)·(h(x_i) − h(x_j)) | experiment_plan.md 쌍 손실 B |

**사전 계산 (이 설계에서 직접, CPU, H4 DeBERTa 단독 OOF 로짓).** s = (z_i − z_j)(x_i) − (z_i − z_j)(x_j), 같은 프롬프트 짝마다 하나.

| 쌍 | 짝 수 | fold별 학습 짝 | 짝 정확도(s > 0) | s < 1 비율 | s 중앙값 | DeBERTa 단독 쌍 AUC |
|---|:-:|:-:|:-:|:-:|:-:|:-:|
| gemini-3.7-flash · gemini-3.8-flash | 150 | 120 | 0.673 | 0.727 | 0.35 | 0.627 |
| glm-5.3 · glm-5.3-flash | 150 | 120 | 0.573 | 0.973 | 0.09 | 0.595 |
| claude-fable-5 · glm-5.3-flash | 149 | 119~120 | 0.792 | 0.503 | 1.00 | 0.709 |
| claude-fable-5 · glm-5.3 | 149 | 119~120 | 0.664 | 0.644 | 0.61 | 0.635 |
| gpt-5.6-luna · gpt-5.6-sol | 150 | 120 | 0.887 | 0.220 | 2.50 | 0.850 |
| gemini-3.6-flash · gemini-3.7-flash | 150 | 120 | 0.913 | 0.213 | 3.03 | 0.861 |
| gpt-5.6-sol · gpt-5.6-terra | 150 | 120 | 0.853 | 0.280 | 1.84 | 0.833 |
| gpt-5.5 · kimi-k3 | 150 | 120 | 0.913 | 0.140 | 4.26 | 0.911 |

- 짝은 모두 1,198개이고 fold마다 학습 짝은 약 958개입니다. train은 (프롬프트, 라벨)마다 지문이 하나뿐입니다(중복 0).
- H4 DeBERTa 로짓의 1·2순위 차 중앙값은 1.22입니다. 그래서 마진 m = 1.0이 로짓 크기에 맞습니다. 분기 온도도 1입니다(`h4_eval.log` 온도 줄).
- OOF에서 s < 1인 짝이 어려운 쌍에서 50~97%입니다. 이 쌍들에는 손실이 큰 신호를 줍니다.

### 위험 (미리 적어 둠)

- 계획서는 glm·fable·gemini-3.7·3.8 같은 "어려움" 쌍은 문체 차이가 거의 없어 손실로 나아질 여지가 작다고 적었습니다. 이득이 GPT 쌍 같은 "중간" 쌍에서만 날 수 있습니다(추정).
- **학습 지문에서는 이미 맞을 수 있습니다.** Stage 2는 학습 지문을 2 epoch 보므로, 학습 짝의 s가 CE만으로 마진을 넘으면 짝 손실이 거의 0이 됩니다. 학습 중 짝 손실과 학습 짝 정확도를 기록해 봅니다(7장).
- 이득이 학습 짝에만 맞춘 몫이면 OOF 짝 정확도가 오르지 않습니다. OOF 짝 정확도를 기전 점검으로 봅니다(7장, 판정 안 함).
- 오답이 쌍 안에서 한쪽에서 다른 쪽으로 옮겨 가기만 할 수 있습니다. 방향별 오답(A→B / B→A)을 함께 봅니다.
- test에는 같은 프롬프트 짝이 적습니다(v11 LB로 추정). 하지만 이 손실은 **학습 때만** 짝을 쓰고 추론은 지문 하나씩 합니다. test 묶음 크기와 무관합니다.
- Stage 2 재학습 잡음: 재학습만으로 게이트 뒤 ±0.004입니다(v11-H4 C0 − BASE −0.0041). 같은 VM의 CE 재실행 C0로 잽니다(3.4절).
- 기대 크기(추정, 판정과 무관): 게이트 뒤 + Sinkhorn Δ −0.003 ~ +0.005.

## 3. 학습 설정

### 3.1 비교 대상

| 이름 | Stage 1 | Stage 2 손실 | 쓰는 곳 |
|---|---|---|---|
| **V11** | H4 Stage 1b | CE (v11 실행분) | 기준. OOF = `out/v11/H4/ntl_deb_v11h4_oof.npz`. 재학습 없음 |
| **C0** | H4 Stage 1b | CE (**같은 VM에서 다시**) | 잡음 대조, p_ref의 출처 |
| **H5** | H4 Stage 1b | CE + λ·L_pair + β·KL(p_ref ‖ p) | **판정** |

- C0는 V11과 코드·설정·배치 순서(seed 42)가 같습니다. 다른 것은 GPU 비결정성과 VM뿐입니다. 그래서 C0 − V11이 순수한 재실행 잡음입니다.

### 3.2 손실 (실행 전 고정)

$$
L = \text{CE}_{ls=0.05} + \lambda_t \cdot L_{\text{pair}} + \beta \cdot \text{KL}(p_{\text{ref}} \,\|\, p)
$$

| 항목 | 값 |
|---|---|
| 짝 집합 | docs/08의 **8쌍** (`analysis_v12/pair_table/pair_v10_v11.py`의 `PAIRS`). fold k 학습 프롬프트에서 두 라벨의 지문이 다 있는 (프롬프트, 쌍)마다 짝 하나 (약 958개) |
| L_pair | 짝 (x_a: 라벨 i의 답, x_b: 같은 프롬프트 라벨 j의 답)마다 s = (z_a[i] − z_a[j]) − (z_b[i] − z_b[j]), L = softplus(m − s), 짝 평균. i·j를 바꿔도 s가 같으므로 짝마다 한 번만 셉니다 |
| m | **1.0** (로짓 단위, 온도 없음) |
| λ | **0.5**. 처음 20% 스텝(54스텝) 동안 0에서 0.5로 선형으로 올림: λ_t = 0.5 · min(1, step / (0.2 · n_steps)) (규제 R2) |
| β | **0.1**. KL = `F.kl_div(log_softmax(z), log_softmax(z_ref), log_target=True, reduction="batchmean")`, 온도 1 |
| p_ref | **같은 fold C0 모델**(학습 끝)의 로짓을 fold k 학습 지문 약 2,160개에 eval 모드로 계산 (`deb_predict`). 전체 학습은 C0 전체 모델의 train 2,699개 로짓. H4 fold 가중치는 저장되지 않았으므로(`deb_save_folds=False`) 같은 설정의 재실행 C0를 씁니다 |
| 짝 데이터 | train의 같은 프롬프트 짝만. 풀 지문은 쓰지 않음 (규제 R3) |
| 그대로 | weight decay 0.01, label smoothing 0.05, gradient clip 1.0, fp16 autocast + GradScaler. 손실 계산은 float32 (헤드 출력이 float) |

- λ 0.5, m 1.0, β 0.1은 S1 예시값입니다. 결과를 보고 바꾸지 않습니다. 다른 값은 돌리지 않습니다.

### 3.3 배치 구성 (실행 전 고정)

- **무작위 흐름**: C0와 똑같습니다. `make_batches(lengths, 8, True, seed=42 + epoch)`, 마이크로 배치 8개 지문, 손실 CE + β·KL.
- **짝 흐름**: 마이크로 배치 하나 = 짝 4개(지문 8개, 배열 [a1, b1, a2, b2, …]). 손실 λ_t·L_pair + β·KL. **짝 배치에는 CE를 걸지 않습니다.** 짝 배치의 지문은 8쌍에 든 11개 라벨뿐이라, CE를 걸면 그 라벨들을 더 학습하게 됩니다. 그건 손실이 아니라 표본 가중치를 바꾸는 두 번째 요소이므로 뺍니다. KL이 짝 배치의 예측을 p_ref에 묶어 둡니다.
  - 짝 순서: epoch마다 짝 목록을 `np.random.default_rng(1000 + epoch)`로 섞고 앞에서부터 4개씩 씁니다. 모자라면 같은 rng로 한 번 더 섞어 이어 붙입니다.
- **한 갱신 = 무작위 마이크로 배치 2개 + 짝 마이크로 배치 2개.** 손실은 각각 /2로 나눠 backward합니다(지금의 `loss / accum`과 같은 방식). 그래서
  - 갱신 횟수(fold당 270, 전체 338), 학습률 일정, warmup은 C0와 같습니다.
  - CE gradient는 C0와 같은 배치에서 같은 크기로 들어가고, 짝 항과 KL은 그 위에 더해집니다. 배치의 절반이 무작위, 절반이 짝 배치입니다.
  - 갱신 270번(2 epoch 합계) 각각에 짝 마이크로 배치 2개 × 짝 4개가 들어가므로, 짝은 epoch마다 1,080개(학습 짝 약 958개의 약 1.13배), 2 epoch 합계 2,160개(약 2.3배)를 씁니다. (실행 전 S3 지적으로 문구만 고침, 규칙은 같음)
- 순전파·역전파가 약 2배라 H5 한 번은 C0의 약 2배 시간입니다.

### 3.4 실행 순서 (한 VM, 한 노트북 실행)

fold k = 0 … 4마다:
1. Stage 1b(fp16 저장분)를 불러 **C0 fold k** 학습 → fold k OOF 로짓 저장.
2. 같은 C0 모델로 fold k 학습 지문 로짓 = p_ref 계산·저장.
3. Stage 1b를 다시 불러 **H5 fold k** 학습 → fold k OOF 로짓 저장.

그다음 전체: C0 전체 → p_ref(train 2,699) → H5 전체 → test 로짓(C0, H5 둘 다). 전체 모델 가중치는 **H5만** 저장합니다(`ntl_deb_v12h5_full.pt`).

- 이어 하기: fold마다 C0 OOF, p_ref, H5 OOF를 부분 파일에 저장합니다. 다시 실행하면 끝난 단계를 건너뜁니다.
- 판정에는 fold 5개만 씁니다. VM이 전체 단계 전에 끝나면 전체 단계는 채택될 때만 다시 합니다.

### 3.5 파일 이름

| 용도 | 이름 (모두 `out/v12/H5/`) |
|---|---|
| 시작 가중치 (읽기만) | `out/v11/H4/ntl_deb_v11h4_stage1.pt` (md5 `7e8c71a25a23d3d0ec04957bab563d6c`) |
| H5 OOF / 부분 | `ntl_deb_v12h5_oof.npz` (키 `oof` [2,699 × 18], `ids`, `y`, `fold`) / `ntl_deb_v12h5_oof_partial.npz` |
| C0 OOF | `ntl_deb_v12h5c0_oof.npz` (같은 키) |
| p_ref | `ntl_deb_v12h5_pref.npz` (fold별 학습 행 번호와 로짓, 전체 로짓) |
| H5 전체 모델 / test 로짓 | `ntl_deb_v12h5_full.pt` / `ntl_deb_v12h5_test.npy`, C0 test 로짓 `ntl_deb_v12h5c0_test.npy` |
| 곡선 | `deb_curve_v12h5.csv` (단계 이름에 c0/h5, 학습 손실에 CE·짝·KL 따로, 학습 짝 정확도) |

- 노트북 설정에 새 키를 둡니다(예): `deb_file_tag="v12h5"`, `deb_stage1_init`/Stage 1 파일 = H4 Stage 1b, `deb_stage1b=False`, `deb_pair_rank=True`, `deb_pair_lambda=0.5`, `deb_pair_margin=1.0`, `deb_pair_kl_beta=0.1`, `deb_pair_lambda_warmup=0.2`, `deb_pair_per_micro=4`, `deb_pair_seed=1000`. 저장 가중치 cfg에 이 키들이 남게 합니다.
- `out/v11/`, `out/v10/`은 **읽기만** 합니다.

### 3.6 실행 환경과 비용

- GPU: T4 한 대(Colab 또는 Kaggle, S1이 정함). VRAM은 H4 Stage 2와 같은 수준입니다(8.1GB, 마이크로 배치 크기가 같음).
- 예상 GPU 시간 (H4 실측 Stage 2 fold당 6.1분, 전체 6.2분 기준):

| 단계 | 시간 (추정) |
|---|---|
| C0 fold 5개 + 전체 | 약 38분 |
| p_ref 6번 (지문 약 2,200개씩 순전파) | 약 5분 |
| H5 fold 5개 + 전체 (C0의 약 2배) | 약 75분 |
| VM 준비, 가중치 올리기, 토크나이즈 | 약 20분 |
| **합계** | **약 2.3시간** (판정에 필요한 fold 5개까지는 약 1.9시간) |

- `NTL_STOP_AT` = VM 시작 + 7.3시간.
- Colab이면 S4(`ctx_ea59e09f0ee3`)에 요청하고 `out/orchestration/requests.md`에 적습니다. 도구는 v12-H2(`analysis_v12/H2_gpt_head/colab/`)를 복사합니다. Kaggle이면 Stage 1b 가중치를 비공개 데이터셋(예 `ntl-deb-v11h4-stage1`)으로 올리고 비공개 커널을 expq `kaggle_kernel`(timeout_h 8)로 냅니다.
- CPU 평가는 expq `cpu`(약 2GB, 2코어, 약 40분: 평가 수 분 + test 경로 시뮬레이션).

## 4. 판정 지표

- **SK = 게이트 뒤 + Sinkhorn OOF BA.** v11 블렌드(DeBERTa만 바꿈) → 회사 게이트 → Sinkhorn(ρ 0.35, OOF 2,699행 전체) → argmax. test 묶음이 작을 때 test에 가장 가까운 경로입니다. V11 값은 0.6446입니다(`h4_eval.log` 28행).
- 다른 지표는 h4_eval.py 정의를 따릅니다: M0 DeBERTa 단독, M1 블렌드, M2 게이트 뒤, M3 게이트 뒤 + 점수 중심화 0.5.
- 차이 Δ: 같은 행에서 짝지은 BA 차이. 구간과 P(Δ > 0)는 프롬프트 150개 단위 paired bootstrap 1,000회(rng seed 0, h4_eval.py `BOOT`와 같은 표본). fold 부호: fold별 BA 차이가 0보다 큰 fold 수(0은 양수로 세지 않음).
- **G2 test 경로**: v12-H3 `sim_h3.py` 방식. 군의 점수 G = 게이트 뒤 OOF 점수(DeBERTa만 V11/C0/H5) → `center_by_cluster_gamma(G, cl, GAMMA_FNS["G2"])` → 지문 200개 이상이면 Sinkhorn → argmax. 시나리오 17개, 난수 규칙, Δ̄(P 6개 m18, m12, m9, m6, m3, mvar 평균 Δ의 같은 가중 평균)는 sim_h3.py 그대로입니다.
- **8쌍 지표**: `pair_v10_v11.py`의 `pair_stats`(게이트 뒤 상호 오답 A→B + B→A, 두 recall, 쌍 AUC = A·B 정답 행에서 log p(A) − log p(B)로 줄 세운 AUC). **주 목표 쌍 4개** = gemini-3.7-flash · gemini-3.8-flash, glm-5.3 · glm-5.3-flash, claude-fable-5 · glm-5.3-flash, claude-fable-5 · glm-5.3.

## 5. 평가 방법과 재현 점검

- `analysis_v12/H5_pair_rank/h5_eval.py`: `analysis_v12/H1_blend_w/h1lib.py`를 **import**해 블렌드·게이트·Sinkhorn을 계산하고, bootstrap은 h4_eval.py와 같은 BOOT를 만듭니다. `pair_stats`는 옮겨 씁니다(pair_v10_v11.py는 import하면 실행되므로 import하지 않음).
- `analysis_v12/H5_pair_rank/sim_h5.py`: `analysis_v12/H3_gbdt_meta/sim_h3.py`를 복사해 군만 V11·C0·H5로 바꿉니다.
- 다른 가설의 파일은 import·복사만 하고 고치지 않습니다.

| # | 점검 | 기대값 | 허용 |
|:-:|---|---|---|
| R1 | V11: M0 / M1 / M2 / SK | 0.5972 / 0.6342 / 0.6420 / 0.6446 | ±0.0005 |
| R2 | V11 8쌍 줄 = `analysis_v12/pair_table/logs/pair_v10_v11.log` "v11 게이트 뒤" (상호 오답 합 418, 전체 오답 966) | 같음 | 정확히 (어긋나면 기록만, 멈추지 않음) |
| R3 | test 경로: V11의 (시나리오, seed)별 BA = `out/v12/H3/sim_runs.csv` BASE 줄 | 같음 | ≤ 1e-9 |
| R4 | 짝 손실 단위 점검(CPU): z_a, z_b 두 행에 같은 벡터를 더해도 s가 같음, i·j를 바꿔도 s가 같음, 손으로 만든 예의 값 | 같음 | 1e-6 |
| R5 | 학습 실행 점검: C0 fold별 DeBERTa BA가 V11 fold별(0.6019 / 0.5889 / 0.6056 / 0.5899 / 0.6000)과 ±0.02 안. 무작위 흐름 배치 수 270(fold), 338(전체). 짝 수가 fold마다 약 958 | 같음 | 어긋나면 S2에 알림 |
| R6 | 누수: fold k의 짝·p_ref 행이 모두 fold k 밖(학습) 행인지 | 0개 | 0 |

- selftest(실행 전, CPU): H5 = C0 = V11 OOF로 h5_eval·sim_h5 경로를 돌립니다. Δ가 정확히 0이어야 합니다.

## 6. 판정 기준 (실행 전 고정. 결과를 본 뒤 바꾸지 않음)

| # | 조건 | 기준 | 판정 |
|:-:|---|---|---|
| **C1 (주)** | Δ_SK(H5 − V11), P(Δ > 0), Δ > 0인 fold 수 | Δ ≥ +0.0030, P ≥ 0.90, ≥ 4/5 | 채택 조건 |
| C2 | Δ_SK(H5 − C0) | > 0 | 채택 조건 |
| C3 | G2 test 경로 P 6개 Δ̄(H5 − V11) | ≥ 0 | 채택 조건 |
| C4 | G2 test 경로 P 7개(+ imb) 시나리오 평균 Δ(H5 − V11)의 최솟값 | ≥ −0.0030 | 채택 조건 |
| C5 | 주 목표 쌍 4개 중 게이트 뒤 상호 오답이 V11보다 줄어든 쌍 수 | ≥ 3/4 | 채택 조건 |

결론 규칙:
- **채택**: C1~C5 모두 참. → 7장 후보를 만듭니다.
- **기각**: Δ_SK(H5 − V11) ≤ 0, **또는** Δ_SK(H5 − C0) ≤ 0, **또는** C3의 Δ̄ < −0.0020.
- **보류**: 그 밖. 숫자와 함께 S1에 올립니다(S1이 다음을 정함).
- fold 5개 학습이 끝나지 못하면(코드·환경 실패가 고쳐지지 않음) 판정하지 않고 `failed`로 보고합니다. C0가 끝나지 못하면 C2를 볼 수 없으므로 채택하지 않습니다(최대 보류).

## 7. 함께 보고할 것 (판정에 안 씀)

- 요약 표: V11 / C0 / H5의 M0, M1, M2, SK, M3. 차이 줄: H5 − V11, H5 − C0, C0 − V11 (각각 점 추정, 95% 구간, P, fold별 Δ).
- G2 test 경로: 시나리오별 평균 Δ(H5 − V11, H5 − C0), Δ̄의 bootstrap 구간.
- 8쌍 표 (V11 → C0 → H5): 게이트 뒤 상호 오답, A→B / B→A, 두 recall, 쌍 AUC. 8쌍 합과 전체 오답 수. 같은 표를 test 경로(m18, `pair_v10_v11.py` "v11 test 경로"와 같은 정의)로도.
- **기전 점검** (DeBERTa 단독 OOF, 8쌍마다): 같은 프롬프트 짝 정확도(s > 0), s 중앙값, OOF 평균 softplus(1 − s), DeBERTa 단독 쌍 AUC. V11 / C0 / H5. 짝 손실이 OOF까지 일반화하면 H5에서 짝 정확도가 올라야 합니다.
- 나머지 7개 라벨(8쌍에 들지 않는 라벨: gpt-6-astra, gemini-3.1-pro-preview, claude-opus-4-6, opus-4-8, opus-5, sonnet-5, qwen3.8-max) 게이트 뒤 recall 평균 변화. 라벨별 recall.
- 학습 곡선: fold마다 C0·H5의 검증 손실·BA 10점, 학습 CE·짝 손실·KL 이동 평균, 학습 짝 정확도(짝 배치의 s > 0 비율), H5 0스텝의 KL(p_ref ‖ Stage 1b), 시간, fp16 overflow 수.
- OOF NLL(온도 조정 뒤)과 고른 DeBERTa 온도 (V11 / C0 / H5).

## 8. 채택되면: v12 후보 (커널 준비까지만)

1. 노트북 `name_that_llm_v12_H5_kernel.ipynb` = `name_that_llm_v11.ipynb`에서 **DeBERTa 가중치·OOF 파일만** v12-H5 것으로 바꿉니다(`ntl_deb_v12h5_full.pt`, `ntl_deb_v12h5_oof.npz`, `ntl_deb_base/`). 생성 도구 `analysis_v12/H5_pair_rank/make_v12_H5_kernel.py`(v11 `make_v11.py` 방식, 끝에 v11과 코드 셀 줄 단위 diff 출력). 다른 셀은 바꾸지 않습니다.
2. 비공개 데이터셋 폴더 `out/v12/H5/kaggle_ds/`(`dataset-metadata.json` id 예 `blkbeansoymilk/ntl-deberta-v12h5`)와 커널 폴더 `analysis_v12/H5_pair_rank/kernel/`(`kernel-metadata.json` id `blkbeansoymilk/name-that-llm-v12-h5`, `"is_private": true`, 나머지는 `analysis_v11/v11_final/kernel/kernel-metadata.json`과 같게, 노트북 사본)를 만듭니다.
3. 로컬 점검: 커널 노트북이 읽을 OOF로 h5_eval의 H5 M2·SK와 같은 값이 나오는지 확인합니다(±0.0005).
4. **데이터셋 업로드, 커널 push·실행, 대회 제출은 하지 않습니다.** S2가 후보를 S1에 `worker_done`으로 올리고, S1이 정합니다.

## 9. 파일

- 설계(S2): `analysis_v12/H5_pair_rank/design.md`, S3 스펙 `spec_S3.md`.
- 코드·로그(S3): `analysis_v12/H5_pair_rank/` (`make_v12_H5.py`, `colab/` 또는 `kernel_train/`, `smoke_cpu.py`, `h5_eval.py`, `sim_h5.py`, `logs/`, `result.md`). 학습 노트북 `name_that_llm_v12_H5.ipynb`(H4 노트북에서 만듦). 채택 뒤 후보 노트북 `name_that_llm_v12_H5_kernel.ipynb`.
- 산출물(git 제외): `out/v12/H5/`.

## 10. GPU 결정 (S1, 2026-11-30, 실행 전)

- S1이 **Colab T4 1대, 약 2.3시간**을 승인했습니다. v12-H2가 끝난 다음 순서로 S4에 요청합니다. Kaggle로는 옮기지 않습니다.
- S1 추가 지시: fold가 끝날 때마다 OOF와 가중치를 저장해, VM이 끊기면 끝난 fold부터 이어 합니다. 단계별 부분 파일(C0 OOF, p_ref, H5 OOF)은 서버로 받고, H5 fold 가중치(`ntl_deb_v12h5_fold{k}.pt`, fp16)는 VM 출력 폴더에 둡니다(판정에 안 씀).
- 판정 기준(6장)은 바꾸지 않습니다.
