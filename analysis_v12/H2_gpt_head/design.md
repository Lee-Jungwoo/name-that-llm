# 실험 12-H2 설계: GPT 전용 DeBERTa 5-way 헤드 + 조건부 라우팅

작성: S2 "실험 설계 v12-H2" (dispatch ctx_372a425983cb, 상위 S1 ctx_c46b8714a863), 2026-11-30. 출처: 리포트 §4.2 "Claude Gate"(zbigniewkirchner).
**실행 전에 쓴 문서입니다. 6장의 판정 기준은 결과를 본 뒤 바꾸지 않습니다.**

## 1. 가설

v11의 회사 게이트(v6~)는 분기 로짓 위의 LR입니다. 백본을 회사 전용으로 학습한 적은 없습니다.
**GPT 5모델만 가르는 DeBERTa 5-way 헤드**를 따로 학습합니다. 그리고 게이트 뒤 1순위가 GPT인 행에서만 GPT 5열의 회사 안 분포를 이 헤드와 섞습니다. 그러면 v11 게이트 뒤 OOF BA가 오른다는 가설입니다.

바꾸는 요소는 **GPT 전용 백본 헤드를 조건부로 섞는 것 하나**입니다. n-gram(v8), LoRA(v9), DeBERTa(H4), 블렌드 0.6/0.2/0.2, 분기별 온도, 회사 게이트(`gate_alpha`), 중심화 G2 γ(n_c), Sinkhorn은 v11 그대로 둡니다.

리포트는 Claude에 적용했습니다. 우리는 GPT에 적용합니다. 이유는 2장에 있습니다.

## 2. 근거와 위험

### 근거

| 근거 | 값 | 출처 |
|---|---|---|
| v11 블렌드 회사 안 정확도 | gpt 0.683(5모델), gemini 0.700(4), claude 0.770(5), glm 0.603(2) | `analysis_v11/H4_deb_stage1_ep2/logs/h4_eval.log` 18~21행 |
| v11 게이트 뒤 GPT recall | gpt-5.5 0.673, luna 0.600, sol 0.567, terra 0.620, astra 0.860 | 같은 로그 91~95행 |
| 헷갈리는 쌍 | luna·sol 상호 오답 49, sol·terra 38 | docs/08 |
| 풀→train 이전 | luna·sol 풀 held-out AUC 0.739 / train 0.782, sol·terra 0.716 / 0.765. 출처만으로는 0.608, 0.540 | docs/08 5.4절 |
| Claude를 고르지 않은 이유 | Claude 회사 안 정확도가 가장 높음. 가장 약한 fable-5(0.376)의 오류는 주로 회사 밖(GLM)으로 감 | docs/08 2.3절 |

**사전 계산 (이 설계에서 직접, v11 BASE 게이트 뒤, CPU):**

| 양 | 값 |
|---|---|
| 게이트 뒤 OOF BA (v11 BASE, 재현) | 0.6420 |
| 게이트 뒤 1순위가 GPT인 행 (라우팅 대상) | 759 |
| 그중 정답도 GPT인 행 / 정답인 행 | 697 / 498 |
| 라우팅 행 중 "정답 GPT, 회사 안에서 틀림" (헤드가 고칠 수 있는 최대) | 199 |
| 정답 GPT인데 1순위가 GPT 밖 (이 설계로 못 고침) | 53 |
| 게이트 뒤 회사 안 정확도 (정답 GPT 750행, GPT 5열만 비교) | 0.705 |
| 상한: 라우팅 행의 회사 안 오답 199개를 모두 고치면 | 0.7157 (Δ +0.0737) |
| 참고: GPT 질량 ≥ 0.5인 행 / 1순위 GPT인데 질량 < 0.5 | 708 / 57 |

### 위험 (미리 적어 둠)

- **같은 정보의 재사용.** 게이트가 이미 GPT에서 가장 큰 이득을 냈습니다(α 0.75). 게이트 LR의 입력에는 H4 DeBERTa의 GPT 5열이 이미 들어 있습니다. 전용 헤드도 같은 백본에서 출발하므로 같은 판단을 되풀이할 수 있습니다(추정). 7장에서 "게이트 오답, 헤드 정답" 수와 1순위 불일치를 봅니다.
- **train GPT 행이 적습니다.** Stage G2는 fold마다 GPT 행 약 600개만 봅니다. 풀 Stage G1이 이것을 메우는 몫입니다.
- **Stage 2 재학습 잡음.** v11에서 DeBERTa Stage 2 재학습만으로 게이트 뒤 ±0.004가 흔들렸습니다. 이번에는 BASE를 다시 학습하지 않습니다. 헤드 쪽 잡음은 Stage G2 시드 대조(3.4절)로 잽니다.
- **다른 회사 영향.** 회사 질량을 그대로 두므로 다른 회사의 확률은 바뀌지 않습니다. 그래도 GPT 안 최댓값이 낮아지면 다른 회사 열이 1순위가 될 수 있습니다(반대로 다른 회사로 가 있던 행은 건드리지 않음). 그 몫을 따로 셉니다.
- 기대 크기(추정, 판정과 무관): 게이트 뒤 Δ −0.002 ~ +0.006.

## 3. 학습 설정

### 3.1 비교 대상

| 이름 | 무엇 | 쓰는 곳 |
|---|---|---|
| **BASE (v11)** | v11 블렌드 + 회사 게이트 (DeBERTa = `out/v11/H4/ntl_deb_v11h4_oof.npz`). 재학습 없음 | 기준 |
| **H2** | BASE + GPT 헤드(G1 → G2 seed 42) 라우팅 β 0.5 | **판정** |
| **S43** | BASE + GPT 헤드(같은 G1 → G2 **seed 43**, fold 5개만) 라우팅 β 0.5 | 헤드 잡음 대조 (판정 조건 하나) |
| **C1** | BASE + GPT 헤드(G1 없이 H4 Stage 1b → G2 seed 42, fold 5개만) 라우팅 β 0.5 | 참고 (풀 Stage G1의 몫). 판정 안 함 |

### 3.2 Stage G1: 풀의 GPT 행으로 5-way 헤드 학습

| 항목 | 값 |
|---|---|
| 시작 가중치 | `out/v11/H4/ntl_deb_v11h4_stage1.pt` (H4 Stage 1b, md5 `7e8c71a25a23d3d0ec04957bab563d6c`, 868,197,093바이트, fp16 저장). **읽기만** |
| 헤드 | 새 5-way 선형 헤드. 초깃값은 Stage 1b 18-way 헤드의 GPT 5행(weight·bias)을 잘라 씀. 그래서 0스텝 출력 = Stage 1b 18-way 로짓의 GPT 5열 |
| 0스텝 점검 (필수) | train GPT 750행에서 (a) Stage 1b 18-way 모델 로짓의 GPT 5열, (b) 헤드를 바꾼 5-way 모델 로짓이 같아야 함(최대 절대 차이 ≤ 0.05, fp16 몫). 다르면 멈춤 |
| 데이터 | Open Pool 고정판(11/18, md5 `10d1c13b5a9f9a8c3c2cf64a1d4508b8`, 231,036행)에서 `model` ∈ GPT 5라벨, `prompt_group` 끝 id가 train prompt_id와 같은 행을 뺌(v10 `deb_drop_train_prompt_ids` 규칙). 이 설계에서 센 값: **75,447행** (luna 18,874 / terra 15,697 / sol 14,720 / gpt-5.5 14,315 / astra 11,841, 뺀 GPT 행 42: luna 20, terra 22) |
| 라벨 | 0~4 (`gpt-5.5, gpt-5.6-luna, gpt-5.6-sol, gpt-5.6-terra, gpt-6-astra` 순서. LABELS의 GPT 열 순서와 같음) |
| 손실 | cross-entropy, label smoothing 0.05, **라벨 균형 가중치** w = N / 5 / n_label (평균 1. 예상 최소 0.799, 최대 1.274) |
| epoch / 스텝 | 1 / 약 4,716 (실효 배치 16 = 8 × 2) |
| 학습률 | 본체 1e-5, 헤드 × 20 = 2e-4 (H4 Stage 1b와 같음) |
| 일정 | warmup 5% + cosine으로 0까지 |
| 옵티마이저 | 새 AdamW (weight decay 0.01), 새 GradScaler |
| 배치 순서 | `make_batches(..., seed = 42)` |
| 정밀도·기타 | fp16 autocast + GradScaler, gradient checkpointing, max_len 512, mean 풀링 (H4와 같음) |
| 검증 곡선 | train GPT 750행, 5-way 손실·BA 15점. 기록만 하고 선택에 쓰지 않음 |
| 끝 | 4,716스텝을 끝까지 하고 마지막 가중치를 씀. 중간에 멈추거나 고르지 않음 |
| 저장 | `ntl_deb_v12h2_g1.pt` (fp16), 체크포인트 `ntl_deb_v12h2_g1_ckpt.pt` (30분마다, 이어 하기) |

### 3.3 Stage G2: train의 GPT 행으로 fold 5개 + 전체

| 항목 | 값 |
|---|---|
| 시작 | fp16으로 저장한 `ntl_deb_v12h2_g1.pt`를 다시 불러 시작 (v10·H4와 같은 반올림) |
| fold | `analysis_v4/oof_v4.npz`의 `fold` (= Kaggle 커널 분할). 실행 사본이 같은지 출력 |
| fold k 학습 행 | fold k 밖의 train 행 중 정답이 GPT 5라벨인 행 (약 600) |
| fold k 예측 행 | **fold k의 모든 행(약 540, 모든 라벨)**. 라우팅 대상에 GPT가 아닌 행도 있기 때문. OOF 5-way 로짓 [2,699 × 5] |
| 설정 | v10 Stage 2와 같음: 2 epoch, 본체 lr 1e-5, 헤드 × 20, warmup 10% + cosine, 실효 배치 16, label smoothing 0.05, 가중치 없음(train은 라벨당 150행으로 균형), 배치 seed 42, 시간 예산 0.5시간 |
| fold 검증 곡선 | fold k의 GPT 행(약 150), 5-way 손실·BA 10점. 기록만 |
| 전체 | train GPT 750행 전부로 같은 설정. `ntl_deb_v12h2_full.pt` 저장, test 5-way 로짓 `ntl_deb_v12h2_test.npy` 저장 |
| 산출물 | `ntl_deb_v12h2_oof.npz` (키 `oof` [2,699 × 5] float32, `ids`, `y`, `fold`, `cols` = GPT 라벨 이름 5개), 부분 파일 `ntl_deb_v12h2_oof_partial.npz`, 곡선 `deb_curve_v12h2.csv` |

### 3.4 대조와 우선순위

| 순서 | 실행 | 내용 | 예상 GPU 시간 (추정) |
|:-:|---|---|---|
| 1 | **H2** | G1 (75,447행 1 epoch) → G2 fold 5개 + 전체 (seed 42) | G1 약 1.6시간(H4 Stage 1b 14,435스텝 286분 비례 ≈ 94분 + 토크나이즈) + G2 약 15분 |
| 2 | **S43** | 같은 `ntl_deb_v12h2_g1.pt` → G2 fold 5개만, `make_batches` seed 43. 파일 접두어 `ntl_deb_v12h2s43_` | 약 12분 |
| 3 | **C1** (참고) | H4 Stage 1b(헤드 잘라 붙임) → G2 fold 5개만, seed 42. 접두어 `ntl_deb_v12h2c1_` | 약 12분 |

- 합계 약 2.3시간 + VM 준비 약 15분. `NTL_STOP_AT` = VM 시작 + 7.3시간.
- 1이 끝나야 2·3을 돌립니다. VM이 먼저 끝나면 S43을 위해 새 GPU 세션을 한 번 더 잡습니다(S43은 판정 조건이라 필수). C1은 같은 VM에 시간이 남을 때만 돌리고, 없으면 "C1 없음"으로 적습니다.
- 파일은 `out/v12/H2/` (S43 `out/v12/H2/s43/`, C1 `out/v12/H2/c1/`)에 받습니다. `out/v11/H4/`는 **읽기만** 합니다.

## 4. 라우팅 (실험 전에 고정)

입력: 게이트 뒤 log 확률 g (v11 `h4_eval.py`의 `gate(lps, blend(FIXED))`와 같은 값, 2,699 × 18), 헤드 OOF 로짓 h (2,699 × 5). G = GPT 열 5개.

1. **라우팅 행** R = { i : argmax_j g[i, j] ∈ G } (리포트처럼 1순위 기준. 사전 계산 759행).
2. 헤드 분포 q_h = softmax(h / T_h). T_h는 정답이 GPT인 750행의 5-way OOF NLL이 가장 작은 값을 `best_t`의 격자 (0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1, 1.5, 2, 3)에서 고릅니다(다른 분기 온도와 같은 방식).
3. 게이트 뒤 회사 안 분포 q_g = softmax(g[i, G]), 회사 질량 m_i = Σ_{j∈G} exp(g[i, j]).
4. **q_new = (1 − β) · q_g + β · q_h (확률 공간 선형 혼합), β = 0.5 고정.**
5. i ∈ R이면 p_new[i, G] = m_i · q_new, 다른 13열은 그대로. R 밖의 행은 바꾸지 않습니다. 예측 = argmax.
6. 이 단계는 노트북에서 회사 게이트(5-1장) 바로 뒤, 중심화(6장)·Sinkhorn(7장) 앞에 들어갑니다. 중심화·Sinkhorn은 log p_new 위에서 v11 그대로 합니다.

- β 0.5를 고른 이유: 리포트는 "대체/블렌딩"이라고만 합니다. 헤드와 게이트 중 어느 쪽을 믿을지 사전 정보가 없으므로 반반으로 둡니다. 결과를 보고 β를 고르지 않습니다.
- 참고 줄(판정 안 함): β ∈ {0.25, 0.75, 1.0}, nested β(fold 하나를 빼고 나머지 4 fold BA가 가장 높은 β를 {0.25, 0.5, 0.75, 1.0}에서 고름), 로그 공간 혼합 ((1−β)·log q_g + β·log q_h를 log_softmax), 질량 기준 라우팅(m_i ≥ 0.5인 행), 모든 행 라우팅.

## 5. 평가 방법

`analysis_v11/H4_deb_stage1_ep2/h4_eval.py`를 `analysis_v12/H2_gpt_head/h2_eval.py`로 복사해 고칩니다(원본은 고치지 않음). 블렌드·게이트·bootstrap은 그대로 씁니다.

- BASE = v11 (DeBERTa = H4 OOF). **재현 점검**: BASE의 M0 0.5972, M1 0.6342, M2 0.6420, 게이트 + Sinkhorn 0.6446 (± 0.0005, `h4_eval.log`의 H4 줄).
- **판정 지표 M2R = 라우팅 뒤 OOF BA.** Δ = M2R(H2) − M2(BASE).
- 구간과 P(Δ > 0): 프롬프트 150개 단위 paired bootstrap 1,000회(rng seed 0, `h4_eval.py`의 `BOOT`와 같은 표본).
- fold 부호: fold마다(약 540행) BA(M2R) − BA(M2). Δ = 0인 fold는 양수로 세지 않습니다.
- 다른 회사 recall 변화 = GPT가 아닌 13라벨 각각의 (라우팅 뒤 recall − 게이트 뒤 recall)의 평균.
- 참고(판정 안 함): 라우팅 뒤 + Sinkhorn(ρ 0.35), M3(라우팅 뒤 + 점수 중심화 0.5, H4와 같은 정의), 4장의 참고 줄, C1.
- 참고(가능하면, 판정 안 함): H6 시뮬레이션(`analysis_v11/H6_gamma_nc/sim_h6.py`의 G2 경로, m18·m6 시나리오)에 게이트 뒤 점수 대신 라우팅 뒤 점수를 넣은 값. H6 파일은 import·복사만 합니다. 어려우면 생략합니다.
- **selftest (실행 전에 CPU로)**: 헤드 = H4 DeBERTa OOF의 GPT 5열(가짜 헤드)로 코드 경로를 돌립니다. BASE 재현이 맞고, β = 0이면 Δ가 정확히 0이어야 합니다.

## 6. 판정 기준 (실험 전에 정함)

| 판정 | 조건 (모두 v11 BASE M2 = 0.6420 대비) |
|---|---|
| **채택** | Δ(H2) ≥ +0.003 **그리고** P(Δ > 0) ≥ 0.90 **그리고** fold 4/5 이상 양수 **그리고** 다른 회사 recall 평균 변화 ≥ −0.002 **그리고** Δ(S43) ≥ +0.0015 |
| **기각** | Δ(H2) ≤ 0, **또는** P(Δ > 0) < 0.70 |
| **보류** | 위 둘 다 아님 (예: 0 < Δ < 0.003, 0.70 ≤ P < 0.90, fold 3/5 이하, 다른 회사 하락이 0.002 넘음, S43이 +0.0015 미만) |

- S43이 끝나지 못하면 채택하지 않습니다(최대 보류).
- 보류면 S1이 다음을 정합니다(예: LB 탐색 제출). S2는 제안만 합니다.
- 학습이 끝나지 못하면(코드·환경 실패가 고쳐지지 않음) 판정하지 않고 `failed`로 보고합니다.

## 7. 함께 보고할 것 (판정에 안 씀)

- 헤드 단독: 정답 GPT 750행의 5-way OOF 정확도·BA(seed 42, S43, C1), 게이트 뒤 회사 안 정확도 0.705와 비교. 라벨별 5-way recall.
- 라우팅 행(759) 중: 게이트와 헤드의 GPT 안 1순위가 다른 행 수, "게이트 오답·헤드 정답", "게이트 정답·헤드 오답", 라우팅 뒤 고침/망침 수, 1순위가 GPT 밖으로 나간 행 수.
- GPT 5라벨 recall (게이트 뒤 → 라우팅 뒤), 다른 13라벨 recall 변화(라벨별).
- S43과 H2의 차이 |Δ(H2) − Δ(S43)|, 두 헤드의 OOF 1순위 불일치(정답 GPT 행).
- 학습 곡선: G1 0스텝 점검 값, 15점의 검증 손실·BA, 시간, fp16 overflow 수. G2 fold별 곡선과 fold별 5-way BA.

## 8. 채택되면 (2단계, S2가 S3에 따로 알림)

1. `name_that_llm_v12_H2_kernel.ipynb`: v11 노트북(`name_that_llm_v11.ipynb`)에 GPT 헤드 추론 셀과 라우팅 셀(게이트 뒤, 중심화 앞)을 넣습니다. 비공개 Kaggle 데이터셋(예 `ntl-deberta-v12h2`: `ntl_deb_v12h2_full.pt`, `ntl_deb_v12h2_oof.npz`).
2. 비공개 Kaggle 커널(추론만, `"is_private": true`)을 expq `kaggle_kernel`(timeout_h 8)로 돌려, 커널 로그의 라우팅 뒤 OOF BA가 로컬 평가와 같은지(± 0.0010, v11 커널과 로컬 차이 0.0007 몫) 확인합니다.
3. **대회 제출은 하지 않습니다.** S2가 후보(커널 이름·버전, OOF)를 S1에 `worker_done`으로 올리고 S1이 정합니다.

## 9. 파일

- 설계(S2): `analysis_v12/H2_gpt_head/design.md`, S3 스펙 `spec_S3.md`.
- 코드·로그(S3): `analysis_v12/H2_gpt_head/` (`make_v12_H2.py`, `colab/`(H4·H11 도구 복사), `h2_eval.py`, `logs/`). 학습 노트북 `name_that_llm_v12_H2.ipynb`(H4 노트북에서 만듦), 채택 뒤 후보 노트북 `name_that_llm_v12_H2_kernel.ipynb`(v11 노트북에서 만듦).
- 산출물(git 제외): `out/v12/H2/`.
