# 실험 11-H11 설계: 대회 분포에 가까운 공개 데이터를 DeBERTa Stage 2에 더하기

작성: S2 "실험 설계 H11" (dispatch ctx_417b99c08b4d, 상위 S1 ctx_844812c0a723), 2026-11-30. 출처: 자체(S5 데이터 증강, `docs/09_aug_pairs.md`).
**실행 전에 쓴 문서입니다. 6장의 판정 기준은 결과를 본 뒤 바꾸지 않습니다.**

## 1. 가설

v10 DeBERTa Stage 2는 train fold(약 2,159행)만으로 대회 분포에 맞춥니다.
S5 충실도 점검을 통과한 공개 행(train 문체에 가까운 행)을 **Stage 2 학습 데이터에 더하면**, Stage 2가 볼 수 있는 대회형 지문이 늘어 DeBERTa OOF와 v10 블렌드 + 게이트 뒤 OOF BA가 오릅니다.

바꾸는 요소는 하나입니다. **DeBERTa Stage 2(fold 5개 + 전체)의 학습 데이터에 공개 행 2,400개를 더합니다.**
Stage 1 가중치는 v10 `out/v10/ntl_deb_v10_stage1.pt`(md5 `5bd3cb4c0fcaeeb13d4a0e556e40e2a9`)를 그대로 씁니다.
Stage 2 하이퍼파라미터(2 epoch, 본체 lr 1e-5, 헤드 × 20, warmup 10% + cosine, 실효 배치 16, label smoothing 0.05, 시간 예산 0.5시간), n-gram·LoRA 분기, 블렌드 가중치, 게이트, 중심화, Sinkhorn은 v10 그대로입니다.

### 근거

| 근거 | 값 | 출처 |
|---|---|---|
| H9: 같은 gemini 데이터를 n-gram 풀에 | 쌍 AUC(게이트 뒤) +0.0096 (P 0.964), 게이트 뒤 BA −0.0028. n-gram 몫 0.2, 풀 표본 9.6만 행 중 8천 행 | `analysis_v11/H9_aug_gemini/result.md` |
| Stage 2에서의 비중 | train fold 2,159행 대비 공개 행 2,400행. 풀 표본에 넣을 때보다 훨씬 큼 | 이 설계 |
| markbarney kimi-k3 (reasoning high) | drift AUC 0.6694 (풀 0.8150), SVC 충실도 1.05 (풀 0.43) | docs/09 4.3·4.4절 |
| markbarney qwen3.8-max | drift AUC 0.6917 (풀 0.7118), SVC 충실도 0.82 (풀 0.67) | 같음 |
| c0nn1e gemini-3.7·3.8 (em dash 제외) | SVC 충실도 3.7 0.76, 3.8 0.50 (풀 0.83, 0.51). 같은 프롬프트 짝이고 문장 길이·단어 길이 짝 효과 방향이 train과 같음 | docs/09 4.4·4.5절 |
| v10 DeBERTa Stage 1 데이터 증가 | 단독 +0.071, 블렌드 +0.016. Stage 2 데이터는 늘려 본 적 없음 | EXPERIMENTS 실험 10 |
| v10 게이트 뒤 recall (4개 대상 라벨) | gemini-3.7 0.500, gemini-3.8 0.593, kimi-k3 0.473, qwen3.8-max 0.787 | `analysis_v10/logs/eval_v10.log` |

### 위험 (미리 적어 둠)

- **라벨 쏠림.** 더한 행이 4개 라벨에만 있습니다. 라벨별 무게 합을 v10과 같게 두는 가중치(4장)로 막습니다.
- **train 행 몫 감소.** 그 대가로 4개 라벨의 train 행 가중치가 2/3로 줄어듭니다. train 지문은 대회 분포 그대로인 유일한 행이라, 이 라벨들에서 train 고유 신호(예: gemini-3.7이 더 긴 경향, c0nn1e 짝은 길이비 1.000)가 약해질 수 있습니다.
- **누수.** 공개 데이터의 프롬프트가 train과 겹치면 OOF가 부풀려집니다. S5·H9의 누수 필터를 그대로 씁니다(3장).
- **블렌드에서 사라짐.** H2·H7·H8에서 분기 단독 이득이 블렌드·게이트 뒤에 사라졌습니다. 블렌드 1순위 불일치와 "블렌드 오답, 새 DeBERTa 정답" 지문 수를 함께 봅니다(7장).
- **스텝 수 증가.** 행이 2.1배라 Stage 2 갱신 횟수도 2.1배입니다(학습률·epoch는 그대로). "행을 더하는 것"에 포함된 효과로 보고 따로 떼지 않습니다.
- 기대 크기(추정, 판정과 무관): DeBERTa 단독 +0.000 ~ +0.015, 게이트 뒤 −0.002 ~ +0.004.

## 2. 비교 대상

| 이름 | Stage 1 | Stage 2 데이터 | OOF | 비고 |
|---|---|---|---|---|
| **BASE (v10)** | v10 | train fold | `analysis_v10/oof_v10.npz`의 `deb_logits` (읽기만) | 커널 저장분 |
| **H11** | v10 (그대로) | train fold + 공개 행 2,400 | 새로 `out/v11/H11/ntl_deb_v11h11_oof.npz` | 이번 실험 |
| **C0a** | v10 (그대로) | train fold | 기존 `out/v11/H4/c0/ntl_deb_v11c0_oof.npz` (읽기만) | H4가 만든 대조군. v10 Stage 1 → v10 설정 Stage 2 재실행(2026-11-29 Colab T4) |
| **C0b** | v10 (그대로) | train fold | 새로 `out/v11/H11/c0/ntl_deb_v11h11c0_oof.npz` | H11 노트북에서 공개 행만 끈 실행. 같은 VM에서 H11 뒤에 |

- C0a와 C0b는 "Stage 2를 다시 돌리기만 한 잡음"을 잽니다. C0a는 이미 있어 GPU가 들지 않습니다. C0b는 H11과 같은 코드·같은 VM이라 코드 경로 차이까지 함께 가립니다.
- n-gram(v8)·LoRA(v9) 로짓은 모든 비교에서 `analysis_v10/oof_v10.npz`의 `ng_logits`, `lora_logits`로 고정합니다.

## 3. 더할 행 (필터와 행 수, 실험 전에 고정)

### 3.1 필터

| 단계 | c0nn1e (`generations.csv`) | markbarney (`passages.csv`) |
|---|---|---|
| 라벨 | `model` ∈ {gemini-3.7-flash, gemini-3.8-flash} | `model` ∈ {kimi-k3, qwen3.8-max}. **glm-5.3-flash(temp 0.3)와 glm-5.3, gemini-3.7-flash는 쓰지 않음** |
| 형식 | `format_ok == True` | (열 없음) |
| em dash | `has_em_dash == False` (값이 `text.str.contains("—")`와 같은지 확인) | **걸지 않음** (kimi-k3 train em dash DF 0.520, markbarney 0.510. 문체 그대로) |
| 단어 수 | `text.str.split().str.len()` ∈ [36, 275] | 같음 |
| 누수: 프롬프트 | sim_train_prompt < 0.1840 | 같음 |
| 누수: 지문 | cos_train < 0.30 | 같음 |
| 중복 | 정규화 텍스트(`common.norm`)가 train, 11/18 풀(필터 뒤), 더할 행 안 다른 행과 같으면 뺌 | 같음 |
| 짝 | 같은 `prompt_id`의 3.7과 3.8이 **둘 다** 위를 통과한 프롬프트만 | 같은 `prompt_id`의 kimi-k3와 qwen3.8-max가 **둘 다** 통과한 프롬프트만 |
| 추출 | 통과 프롬프트에서 600개를 `np.random.default_rng(0)`으로 뽑고 두 행을 모두 씀 | 통과 프롬프트에서 600개를 `np.random.default_rng(1)`으로 뽑고 두 행을 모두 씀 |

- sim_train_prompt, cos_train의 정의와 공간은 H9와 같습니다(`analysis_v11/H9_aug_gemini/h9_pool.py`의 `cmd_filter`, 그 안의 `h3_pool.leak_space`: 내용어 TF-IDF, 어휘 train + 11/18 판 필터 뒤 풀, train 프롬프트 150개 중심). τ1은 상수 0.1840으로 고정하고, 다시 잰 τ1이 0.184 ± 0.0005인지 확인합니다.
- 짝으로 뽑는 이유: 같은 프롬프트의 두 라벨을 함께 넣으면 더한 행 안에서 주제가 라벨을 알려 주지 않습니다. 3.7·3.8은 가장 헷갈리는 쌍이라 짝 대비가 곧 학습 신호입니다.
- markbarney gemini-3.7(785행 통과)은 3.8 짝이 없어 쓰지 않습니다. glm-5.3은 SVC 충실도 0.78로 풀(0.86)보다 낮고, 짝 상대인 glm-5.3-flash를 뺄 수밖에 없어 한쪽만 늘리게 되므로 쓰지 않습니다.
- 행마다 `source`, `id`, `prompt_id`, `model`, `n_words`, `sim`, `cos`를 남깁니다. 산출물 `out/v11/H11/ntl_h11_aug_stage2.csv` (열 `id, model, text, source, prompt_id`).

### 3.2 라벨별 행 수 (고정)

| 라벨 | 출처 | 행 수 | 통과 짝 수 (사전 점검) |
|---|---|---:|---|
| gemini-3.7-flash | c0nn1e (Vertex) | **600** | 3,371 (H9 `aug_rows.parquet` 기준, cos 필터 전. c0nn1e는 cos ≥ 0.30이 0행이라 같을 것) |
| gemini-3.8-flash | c0nn1e (같은 프롬프트) | **600** | 위와 같은 짝 |
| kimi-k3 | markbarney (reasoning high) | **600** | 단어 수까지 987 (누수 필터 전, markbarney 전체 τ1 초과 8.78%라 약 900으로 추정) |
| qwen3.8-max | markbarney (같은 프롬프트) | **600** | 위와 같은 짝 |
| 나머지 14개 라벨 | - | 0 | - |
| **합계** | | **2,400** | |

- 통과 짝이 600개보다 적으면 학습 전에 멈추고 S3이 S2에게 묻습니다.
- 600은 GPU 시간(9장)과 행 수 사이의 절충입니다. 라벨 무게 몫은 행 수와 관계없이 4장의 φ로 정해지므로, 행 수는 다양성만 늘립니다.

## 4. Stage 2 손실 가중치 (실험 전에 고정)

fold마다(그리고 전체 학습에서) 학습 행 = 그 fold의 train 행 + 3.2절의 공개 행 2,400개 전부입니다. 검증 행(그 fold의 train 지문)에는 공개 행을 넣지 않습니다. 공개 행은 train 프롬프트와 겹치지 않으므로(3.1절 누수 필터) 모든 fold에 같은 행을 넣습니다.

원칙: **라벨마다 무게 합을 v10(가중치 없음)과 같게 두고, 대상 라벨 안에서 무게의 φ = 1/3을 공개 행이 맡습니다.** 고정할 수는 φ 하나입니다.

| 행 | 가중치 (정규화 전) |
|---|---|
| 대상이 아닌 14개 라벨의 train 행 | 1 |
| 대상 4개 라벨의 train 행 | 1 − φ = 2/3 |
| 대상 라벨 c의 공개 행 | φ · n_t,c / n_a,c = (1/3) · n_t,c / 600 (n_t,c = 그 fold의 라벨 c train 행 수, 보통 120) |

- 그래서 라벨 c의 무게 합 = n_t,c로 v10과 같고, 예측 사전 비율이 라벨 간에 바뀌지 않습니다.
- 정규화: 모든 학습 행의 가중치 평균이 1이 되도록 한 상수를 곱합니다(노트북 `deb_train_stage`가 "가중치 평균이 1"을 가정하고 배치 평균을 씀. 그래디언트 크기와 clipping 1.0이 v10과 비슷해짐). 상대 비율은 위 표 그대로입니다.
- 예상(fold, n_t = 120일 때): 정규화 전 1 : 0.667 : 0.0667, 정규화 상수 약 4,559 / 2,159 ≈ 2.11 → 약 2.11 / 1.41 / 0.141. 공개 행은 행 수의 53%, 무게의 약 7.4%(= 1/3 × 4/18)입니다.
- φ = 1/3을 고른 이유: H2·H7·H8·H9에서 분기 단독 이득이 블렌드에서 사라졌고, train 행은 대회 분포 그대로인 유일한 행이라 대상 라벨에서도 무게의 2/3을 train에 남깁니다(보수적 선택).
- 공개 행이 0개이면(C0b) 모든 가중치가 1이고, 노트북은 v10과 같이 **가중치 없는 경로**(`weights=None`)를 씁니다.

## 5. 실험 설정

### 5.1 노트북과 실행 사본

- `analysis_v11/H11_aug_stage2/make_v11_H11.py`로 `name_that_llm_v11_H4.ipynb`(커밋 38007b0, md5 `aeb225d1d56138d4ad50e2893922c05a`, 읽기만) → `name_that_llm_v11_H11.ipynb`를 만듭니다. H4 노트북에는 v10 Stage 1 가중치를 그대로 Stage 1 결과로 쓰는 경로(`deb_stage1b=False`)와 파일 접두어 설정(`deb_file_tag`)이 이미 있습니다. 시작 md5가 다르면 멈추고 S2에게 묻습니다.
- 바꾸는 것:
  - CFG: `deb_file_tag="v11h11"`, `deb_stage1b=False`, `deb_stage1_init="ntl_deb_v10_stage1.pt"`(그대로), 새 키 `deb_stage2_aug_file="ntl_h11_aug_stage2.csv"`(입력 폴더 `find_optional` 또는 WORK_DIR), `deb_stage2_aug_share=1/3`(φ), `deb_stage2_aug=True`.
  - `deb_cv`: fold 학습과 전체 학습에서 학습 텍스트·라벨에 공개 행을 붙이고 4장의 가중치를 `weights=`로 넘김. 검증(`val=`)은 fold 지문만. fold마다 한 줄 출력: 행 수(train / 공개), 라벨별 무게 합 최솟값·최댓값, 가중치 최소·최대·평균.
  - 저장 가중치 cfg에 `deb_stage2_aug*` 키가 남습니다(save_deb가 `deb_*`를 모두 저장).
  - 머리말·4-2장 설명에 H11 변경을 짧게 적습니다(존댓말). n-gram, LoRA, 블렌드, 게이트 셀은 건드리지 않습니다.
- C0b: 같은 노트북에 설정 덮어쓰기 `{"deb_stage2_aug": false, "deb_file_tag": "v11h11c0", "deb_skip_full": true}`.
- 실행 사본: H4의 `colab/make_deb_run.py`를 `analysis_v11/H11_aug_stage2/colab/`에 복사해 씁니다.

### 5.2 학습 (v10과 같은 값)

| 항목 | 값 |
|---|---|
| Stage 1 | 학습 안 함. v10 Stage 1 가중치를 불러 Stage 1 결과로 씀 (H4 C0와 같은 경로) |
| Stage 2 | fold 5개 + 전체. 2 epoch, 본체 lr 1e-5, 헤드 2e-4, warmup 10% + cosine, 실효 배치 16 (8 × 2), label smoothing 0.05, 배치 seed 42(+epoch), fp16 autocast + GradScaler, max_len 512, mean 풀링, 시간 예산 0.5시간 |
| fold | `analysis_v4/oof_v4.npz`의 `fold` (= Kaggle 커널 분할). 실행 사본이 같은지 출력 |
| 예상 스텝 | fold: 행 약 4,559 → 570스텝 (warmup 57). 전체: 5,099 → 638스텝 |
| 점검 | fold 0 시작 검증(0스텝)이 v10 Stage 1 모델의 fold 0 값과 같음: H4 C0 로그 `val 0/270: loss 1.2071, BA 0.5296` (± 0.003). 다르면 시작 가중치를 잘못 불러온 것이므로 멈춤 |

### 5.3 파일 이름

| 용도 | H11 | C0b |
|---|---|---|
| fold OOF 부분 / 최종 | `ntl_deb_v11h11_oof_partial.npz` / `ntl_deb_v11h11_oof.npz` | `ntl_deb_v11h11c0_oof_partial.npz` / `ntl_deb_v11h11c0_oof.npz` |
| 전체 학습 모델 | `ntl_deb_v11h11_full.pt` | 만들지 않음 |
| 곡선 | `deb_curve_v11h11.csv` | `deb_curve_v11h11c0.csv` |
| 서버 저장 위치 | `out/v11/H11/` | `out/v11/H11/c0/` |

- `out/v10/`, `out/v11/H4/`의 파일은 **읽기만** 합니다.

## 6. 판정 기준 (실험 전에 정함)

### 6.1 평가 방법

`analysis_v11/H4_deb_stage1_ep2/h4_eval.py`를 `analysis_v11/H11_aug_stage2/h11_eval.py`로 복사해 고칩니다(계산은 `analysis_v10/eval_v10.py`와 같음).

- **M0** DeBERTa 단독 OOF BA, **M1** 3분기 블렌드(고정 lora 0.6 / deb 0.2 / ng 0.2, 분기별 OOF NLL 온도), **M2 게이트 뒤 OOF BA (판정 지표)**, 참고: 게이트 + Sinkhorn, nested, M3(M2 + v10 점수 중심화 0.5, H4와 같은 정의).
- Δ = H11 − BASE. 구간과 P(Δ > 0)는 **프롬프트 150개 단위 paired bootstrap 1,000회**(rng seed 0, `h4_eval.py`와 같은 표본).
- fold별 Δ: M2 예측(게이트는 이미 fold 밖 LR)의 BA를 fold마다(약 540지문) 따로 잽니다.
- 재현 점검: BASE로 M0 0.5765, M1 0.6320, M2 0.6383, 게이트 + Sinkhorn 0.6390 (± 0.0005, `analysis_v10/logs/eval_v10.log`). C0a는 H4 평가 로그(`analysis_v11/H4_deb_stage1_ep2/logs/h4_eval.log`)가 있으면 그 값과 같아야 합니다.
- 잡음 N = max(|M2(C0a) − M2(BASE)|, |M2(C0b) − M2(BASE)|) (C0b가 없으면 C0a만).

### 6.2 판정

| 판정 | 조건 |
|---|---|
| **채택** | 아래 (1)~(6) 모두 참 |
| **기각** | Δ_M2 ≤ 0, **또는** P(Δ_M2 > 0) < 0.70, **또는** 있는 모든 C0에 대해 M2(H11) ≤ M2(C0) |
| **보류** | 채택도 기각도 아님 |

| 번호 | 채택 조건 |
|---|---|
| (1) | Δ_M2 (H11 − BASE) ≥ +0.003 |
| (2) | P(Δ_M2 > 0) ≥ 0.90 |
| (3) | fold별 Δ_M2가 5개 중 4개 이상 양수 |
| (4) | Δ_M2 > N (Stage 2 재실행 잡음) |
| (5) | 있는 모든 C0에 대해 M2(H11) > M2(C0) |
| (6) | 공개 행이 없는 14개 라벨의 게이트 뒤 recall 평균 Δ ≥ −0.005 |

- 문턱 +0.003은 H4보다 높습니다. 커널에 DeBERTa 가중치를 새로 올려야 하고, H9의 n-gram 구간 폭이 약 ±0.003이었기 때문입니다.
- 학습이 끝나지 못하면(코드·환경 실패가 고쳐지지 않음) 판정하지 않고 `failed`로 보고합니다. C0b가 VM 문제로 없으면 C0a만으로 판정하고 "C0b 없음"으로 적습니다.
- 부분 주장 "대상 라벨이 나아진다": 대상 4개 라벨의 게이트 뒤 recall 평균 Δ > 0이고 gemini-3.7·3.8 게이트 뒤 쌍 AUC Δ > 0이면 "지지", 둘 다 ≤ 0이면 "지지 안 됨", 그 사이는 "불분명". 판정에 쓰지 않습니다.

## 7. 함께 보고할 것 (판정에 안 씀)

1. 더할 행: 출처·라벨별 단계마다 남은 행 수(3.1절 표 순서), 통과 짝 수, sim·cos 분포(최대, 99%), 뽑은 행의 단어 수 평균과 em dash DF.
2. 가중치: fold별 행 수(train / 공개), 정규화 상수, 세 종류 가중치 값, 라벨별 무게 합 최소·최대.
3. 대상 4개 라벨: DeBERTa 단독·게이트 뒤 recall, 예측 수(정답 각 150). DeBERTa 단독 예측 수가 BASE보다 +30 이상 늘면 "과대 예측 경고".
4. gemini-3.7·3.8 쌍 AUC(DeBERTa 단독, 게이트 뒤)와 상호 오답 수(v10 게이트 뒤 82), gpt-5.5 · kimi-k3 쌍 AUC.
5. **블렌드 쪽 진단**: LoRA와 DeBERTa 1순위가 다른 지문 비율(BASE 35.6%, H11), 둘 중 하나라도 맞힘 비율, BASE M2 1순위와 H11 M2 1순위가 다른 지문 수와 그중 고침/망침, **"BASE 게이트 뒤 오답이고 H11 DeBERTa 단독 정답"인 지문 수**(BASE DeBERTa 단독 정답인 경우와 나란히).
6. 라벨별 recall 표(18개, DeBERTa 단독 / 게이트 뒤, BASE · H11 · C0a · C0b).
7. Stage 2 fold별 검증 곡선(10점)과 fold별 DeBERTa BA (v10 0.5833 / 0.5611 / 0.6000 / 0.5697 / 0.5685, C0a 로그 값도), GPU 시간, fp16 overflow 수.
8. C0a, C0b의 M0·M2와 BASE 대비 차이, H11 − C0a, H11 − C0b (구간, P).

## 8. 채택되면 (2단계, S2가 S3에 따로 알림)

1. `name_that_llm_v11_H11.ipynb`가 그대로 제출용 노트북입니다. 저장 OOF(`ntl_deb_v11h11_oof.npz`)와 전체 학습 모델(`ntl_deb_v11h11_full.pt`)이 입력에 있으면 DeBERTa를 다시 학습하지 않고 추론만 합니다(`deb_from_saved`). v10 노트북과 다른 것은 DeBERTa 가중치뿐입니다. LoRA는 v9 가중치, n-gram은 v8 그대로입니다.
2. 비공개 Kaggle 데이터셋(예 `ntl-deberta-v11h11`: `ntl_deb_v11h11_oof.npz`, `ntl_deb_v11h11_full.pt`, `ntl_deb_base/`)과 커널 폴더 `analysis_v11/H11_aug_stage2/kernel/`(`"is_private": true`)를 **준비만** 합니다. 데이터셋 업로드는 해도 되지만 **커널 실행·push·대회 제출은 하지 않습니다.** 제출과 커널 실행 여부는 S1이 정합니다.
3. H6 G2(γ(n_c)) 같은 다른 채택안과 합치는 판은 S1이 정하면 따로 만듭니다.

## 9. 비용과 실행 위치

- GPU: Colab T4. fold당 약 14분(v10·H4 C0 실측 270스텝 6.0분 → 570스텝 약 12.7분 + 검증·예측), fold 5개 + 전체 약 1.6시간, C0b 약 33분, 준비 약 10분. **합계 약 2.2시간**(추정). VM 수명 8시간 안. `NTL_STOP_AT` = VM 시작 + 7.3시간.
- 순서: H11(fold 5개 → 전체) → 남은 VM 수명 ≥ 1시간이면 C0b. H11이 우선입니다.
- Colab은 **S4(`ctx_ea59e09f0ee3`)에 '종류: colab'으로 요청하고 `out/orchestration/requests.md`에 한 줄** 적습니다. H4 Colab 작업은 2026-11-30 04:11에 끝났습니다(`out/orchestration/queue.md`). 모르는 Colab 세션(`pgv4-*`)이 자리를 쓰면 기다립니다. 3시간 넘게 자리가 안 나면 Kaggle 커널(비공개, `make_deb_run.py ... - kaggle`)로 넘길지 S2에게 묻습니다(v10 Stage 1 가중치와 공개 행 CSV를 비공개 데이터셋으로 올려야 함).
- CPU: 필터(`h11_filter.py`, 누수 공간 TF-IDF, H9 실측 1.3분)와 평가(`h11_eval.py`, 수 분)는 expq `kind: cpu`.

| 무엇 | 위치 |
|---|---|
| 설계·S3 스펙 (S2) | `analysis_v11/H11_aug_stage2/design.md`, `spec_S3.md` |
| 코드·로그·결과 요약 (S3) | `analysis_v11/H11_aug_stage2/` (`h11_filter.py`, `make_v11_H11.py`, `colab/`, `h11_eval.py`, `logs/`, `result.md`), 노트북 `name_that_llm_v11_H11.ipynb` |
| 공개 행·가중치·OOF | `out/v11/H11/` (git 제외) |
| 판정 | `EXPERIMENTS.md` "실험 11-H11" (S2) |
