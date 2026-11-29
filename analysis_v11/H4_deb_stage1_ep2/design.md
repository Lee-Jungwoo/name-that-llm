# 실험 11-H4 설계: DeBERTa Stage 1을 한 epoch 더 (v10 Stage 1 가중치에서 이어서)

작성: S2 "실험 설계 H4" (dispatch ctx_9c7d2fbdd88d, 상위 S1 ctx_844812c0a723). 2026-11-29. **실행 전에 쓴 문서입니다. 4장의 판정 기준은 결과를 본 뒤 바꾸지 않습니다.**

## 1. 가설

v10 DeBERTa Stage 1은 Open Pool 230,950행을 1 epoch만 학습했습니다(14,435스텝, cosine이라 끝에서 학습률 0). v10 Stage 1 가중치(`out/v10/ntl_deb_v10_stage1.pt`)에서 시작해 같은 행을 1 epoch 더 학습하고(낮은 최대 학습률로 warmup + cosine을 다시 시작), Stage 2(fold 5개 + 전체)를 v10과 같은 설정으로 다시 하면

- DeBERTa 단독 OOF BA가 오르고(v10 0.5765),
- DeBERTa OOF만 바꾼 v10 블렌드 + 게이트 뒤 OOF BA도 오릅니다(v10 0.6383, `eval_v10.py` 기준).

### 근거 (숫자는 출처에서 그대로)

| 근거 | 값 | 출처 |
|---|---|---|
| Stage 1 데이터를 늘린 효과 | v9 LoRA 단독 +0.044, v10 DeBERTa 단독 +0.071 | EXPERIMENTS 실험 9·10 |
| v10 Stage 1 검증 손실 (train 2,699개, Stage 1이 보지 않음) | 8,658스텝 1.250 → 11,544스텝 1.226 → 14,435스텝 1.168 | `out/v10/deb_curve.csv` |
| 같은 지점 검증 BA | 0.530 → 0.529 → 0.557 | 같은 파일 |
| Stage 1만 모델의 train BA | 0.5572 | `analysis_hard_pairs/logs/deb_stage1_train_logits.log` |

- 곡선은 끝까지 내려갔지만 12,025스텝(1.168, BA 0.557)부터는 평평합니다. 끝부분은 학습률이 0에 가까워 평평해진 몫이 있습니다(추정). 학습률을 다시 올리면 더 내려갈 여지가 있다는 것이 가설의 핵심입니다.

### 위험 (미리 적어 둠)

- **블렌드 이득이 단독 이득보다 훨씬 작을 수 있습니다.** v10에서 단독 +0.071이 블렌드 +0.016이 됐고, LoRA와 DeBERTa의 1순위가 갈리는 지문이 43.0% → 35.6%로 줄었습니다(실험 10 약한 점 3). 같은 풀을 한 번 더 보면 두 분기가 더 비슷해질 수 있습니다(추정).
- **과적합.** 같은 행을 두 번째로 보는 것이라 풀 쪽 손실은 내려가도 train 지문(풀 밖 분포)의 손실은 오르지 않거나 오를 수 있습니다. Stage 1b 검증 곡선(train 2,699개)으로 봅니다(판정에는 안 씀).
- **Stage 2 재실행 잡음.** Stage 2를 다시 돌리는 것만으로 OOF가 흔들립니다(v10은 한 번만 학습). 이것을 재는 대조군 C0를 둡니다(3.4절).
- 기대 크기(추정, 판정과 무관): DeBERTa 단독 +0.005 ~ +0.02, 게이트 뒤 +0.000 ~ +0.005.

## 2. 비교 대상

| 이름 | DeBERTa Stage 1 | Stage 2 | 비고 |
|---|---|---|---|
| **BASE (v10)** | v10 Stage 1 (1 epoch) | v10 | OOF = `analysis_v10/oof_v10.npz`의 `deb_logits` (커널 저장분, Colab OOF와 소수 넷째 자리까지 같음) |
| **H4** | v10 Stage 1 → **Stage 1b 1 epoch 더** | v10과 같은 설정 | 이번 실험 |
| **C0 (대조, 3.4절)** | v10 Stage 1 그대로 | v10과 같은 설정으로 **다시** | Stage 2 재실행 잡음 측정 |

n-gram(v8), LoRA(v9) 로짓은 모든 비교에서 `analysis_v10/oof_v10.npz`의 `ng_logits`, `lora_logits`로 고정합니다. 블렌드 가중치 `blend3`(LoRA 0.6 / DeBERTa 0.2 / n-gram 0.2), 분기별 온도(OOF NLL 최소), 회사 게이트(`gate_alpha` GPT 0.75 / Gemini 0.25 / Claude 0.5 / GLM 1.0, C = 1)는 v10 그대로입니다.

## 3. 실험 설정

### 3.1 Stage 1b (이어서 1 epoch)

| 항목 | 값 | v10 Stage 1 |
|---|---|---|
| 시작 가중치 | `out/v10/ntl_deb_v10_stage1.pt` (md5 `5bd3cb4c0fcaeeb13d4a0e556e40e2a9`, fp16 저장, `load_deb`로 fp32에 올림). 헤드 포함 | 사전학습 DeBERTa-v3-large |
| 데이터 | `deb_stage1_pool()` 그대로: Open Pool 고정판(11/18, md5 `10d1c13b5a9f9a8c3c2cf64a1d4508b8`, 231,036행)에서 train prompt_id와 겹치는 86행을 뺀 **230,950행** | 같음 |
| 손실 | cross-entropy, label smoothing 0.05, **라벨 균형 가중치**(최소 0.545, 최대 3.623, 평균 1) | 같음 |
| epoch / 스텝 | 1 / **14,435** (실효 배치 16 = 8 × 2) | 같음 |
| 최대 학습률 | **본체 1e-5** (v10의 절반), 헤드 × 20 = 2e-4 | 본체 2e-5, 헤드 4e-4 |
| 일정 | **warmup 5% (721스텝)** + cosine으로 0까지 | warmup 10% + cosine |
| 옵티마이저 | **새 AdamW** (weight decay 0.01, 모멘트 0에서 시작). v10 최종 옵티마이저 상태는 저장돼 있지 않으므로 새로 시작하고, 그래서 warmup을 둠 | |
| GradScaler | 새로 시작 (fp16 autocast, T4) | 같음 |
| 배치 순서 | `make_batches(..., seed = CFG["seed"] + 1)` = **43**. v10이 2 epoch로 학습했다면 두 번째 epoch에 썼을 순서. v10 epoch 0의 순서(seed 42)를 되풀이하지 않음 | seed 42 |
| 정밀도·기타 | fp16 autocast + GradScaler, gradient checkpointing 켬, max_len 512, `deb_pool_mode="full"`, `deb_pooling="mean"` | 같음 |
| 검증 곡선 | train 2,699개 전체로 30번 (`deb_val_points[0]`). 기록만 하고 선택에 쓰지 않음 | 같음 |
| 체크포인트 | 30분마다, 이어 하기 지원 (v10 코드 그대로) | 같음 |

- **Stage 1b의 0스텝 검증은 v10 Stage 1 마지막 값과 같아야 합니다**: 검증 손실 1.168 ± 0.003, 검증 BA 0.557 ± 0.003(fp16 반올림 몫). 다르면 시작 가중치를 잘못 불러온 것이므로 멈추고 원인을 찾습니다(필수 점검).
- 학습 중간에 곡선을 보고 멈추거나 끝 지점을 고르지 않습니다. 14,435스텝을 끝까지 하고 마지막 가중치를 씁니다.

### 3.2 Stage 2 (v10과 같음)

- fold 5개 + 전체 학습. 2 epoch, 본체 lr 1e-5, 헤드 × 20, warmup 10% + cosine, 실효 배치 16, label smoothing 0.05, 가중치 없음.
- fold는 `analysis_v4/oof_v4.npz`의 `fold` (= Kaggle 커널 분할). 실행 사본이 이것을 읽고 분할이 같은지 출력합니다(`make_deb_run.py`).
- Stage 2는 fp16으로 저장한 Stage 1b 가중치(`ntl_deb_v11h4_stage1.pt`)를 다시 불러 시작합니다(v10과 같은 반올림).
- fold 검증 곡선 10점씩 (`deb_val_points[1]`).

### 3.3 파일 이름 (v10과 섞이지 않게)

| 용도 | v10 | H4 | C0 |
|---|---|---|---|
| Stage 1(b) 가중치 | `ntl_deb_v10_stage1.pt` (시작점으로 읽기만) | `ntl_deb_v11h4_stage1.pt` | (v10 것을 그대로 씀) |
| Stage 1(b) 체크포인트 | | `ntl_deb_v11h4_stage1_ckpt.pt` | |
| fold OOF 부분 / 최종 | | `ntl_deb_v11h4_oof_partial.npz` / `ntl_deb_v11h4_oof.npz` | `ntl_deb_v11c0_oof_partial.npz` / `ntl_deb_v11c0_oof.npz` |
| 전체 학습 모델 | | `ntl_deb_v11h4_full.pt` | 만들지 않음 (fold만) |
| 곡선 | | `deb_curve_v11h4.csv` | `deb_curve_v11c0.csv` |
| 서버 저장 위치 | `out/v10/` (읽기만) | `out/v11/H4/` | `out/v11/H4/c0/` |

- `out/v10/`의 파일은 **읽기만** 합니다. 지우거나 덮어쓰지 않습니다.
- 노트북 설정에 새 키를 둡니다(예): `deb_stage1_init="ntl_deb_v10_stage1.pt"`, `deb_stage1_lr=1e-5`, `deb_stage1_warmup=0.05`(Stage 1 전용. Stage 2의 `deb_warmup=0.1`은 그대로), `deb_stage1_seed_offset=1`, 파일 접두어 `ntl_deb_v11h4_`. 저장 가중치의 cfg에 `deb_stage1_init`, `deb_stage1_epochs_total=2`를 남겨 v10 가중치와 구별합니다.

### 3.4 대조군 C0 (Stage 2 재실행 잡음)

- v10 Stage 1 가중치에서 Stage 2 fold 5개만 v10 설정 그대로 다시 학습합니다(전체 학습 모델은 만들지 않음, 약 33분).
- **H4 본 실행이 끝난 뒤** 같은 VM에서 시간이 남으면(남은 VM 수명 ≥ 1시간) 돌립니다. H4가 우선이고, C0 때문에 H4를 늦추지 않습니다.
- C0가 없으면(VM이 먼저 끝남 등) 4.2절의 C0 규칙은 쓰지 않고 "C0 없음"으로 적습니다. C0만을 위해 GPU 세션을 새로 잡지는 않습니다.

### 3.5 실행 환경과 비용

- Colab T4, v10 도구의 H4용 사본(`analysis_v11/H4_deb_stage1_ep2/colab/`: `make_deb_run.py`, `vm_launch.py`, `vm_setup.py`, `vm_daemon.py`, `fetcher.sh`, `bootstrap.sh`, `up.sh`). 바꾸는 것은 파일 이름, 서버 저장 위치(`out/v11/H4/`), 세션 이름(예: `ntl-v11h4`), 시작 가중치 업로드(`out/v10/ntl_deb_v10_stage1.pt`를 VM에 v10 이름 그대로 올리는 읽기 전용 입력)뿐입니다. 학습은 `name_that_llm_v11_H4.ipynb`(v10 노트북에서 `make_v11_H4.py`로 만듦)의 실행 사본으로 합니다. C0는 같은 노트북에 설정 덮어쓰기(Stage 1b 끔, 접두어 `ntl_deb_v11c0_`, 전체 학습 모델 건너뜀)를 준 두 번째 실행 사본입니다.
- 예상 GPU 시간: Stage 1b 약 4.7시간(v10 실측 283분, 토크나이즈 포함) + Stage 2 약 45분 + C0 약 33분 = 약 6.3시간. VM 수명 8시간 안에 들어갑니다. `NTL_STOP_AT` = VM 시작 + 7.3시간으로 두어, 넘으면 체크포인트를 저장하고 멈춘 뒤 새 VM에서 이어 합니다.
- **Colab 작업은 S4(`ctx_ea59e09f0ee3`)에 '종류: colab'으로 요청하고 `out/orchestration/requests.md`에 한 줄 적습니다.** 모르는 Colab 세션(`pgv4-*`)이 자리를 쓰면 기다립니다. 3시간 넘게 자리가 안 나면 Kaggle 커널(비공개, T4, 12시간 제한, `make_deb_run.py ... - kaggle`)로 넘기고 expq에 냅니다(그때 v10 Stage 1 가중치를 비공개 데이터셋으로 올려야 하므로 S2에 먼저 알림).
- CPU 평가(`h4_eval.py`)는 expq(`kind: cpu`, 가벼움: 약 2GB, 1코어, 수 분).

## 4. 판정 기준 (실험 전에 정함)

### 4.1 평가 방법

`analysis_v10/eval_v10.py`와 같은 계산을 하는 `analysis_v11/H4_deb_stage1_ep2/h4_eval.py`로 합니다.

- **M0 DeBERTa 단독 OOF BA** (로짓 argmax).
- **M1 3분기 블렌드 OOF BA** (고정 `blend3`, 분기별 온도).
- **M2 게이트 뒤 OOF BA** (M1 + 회사 게이트, fold 밖 LR). **← 판정 지표**
- 참고: 게이트 + Sinkhorn(ρ 0.35), nested 가중치, M3 = M2 + v10 test 점수 중심화(강도 0.5, 군집 거리 0.9, H2 design의 M3와 같은 정의). 판정에 안 씀.
- 차이 Δ = H4 − BASE. 구간과 P(Δ > 0)는 **프롬프트 150개 단위 paired bootstrap 1,000회**(rng seed 0, `eval_v10.py`의 `BOOT`와 같은 표본).
- 재현 점검: BASE를 넣으면 M0 0.5765, M1 0.6320, M2 0.6383, 게이트 + Sinkhorn 0.6390(`analysis_v10/logs/eval_v10.log`와 같음, ±0.0005).

### 4.2 판정

| 판정 | 조건 (모두 BASE 대비, M2 = 게이트 뒤 OOF BA) |
|---|---|
| **채택** | Δ_M2 > 0 **그리고** P(Δ_M2 > 0) ≥ 0.90 **그리고** Δ_M0 > 0 **그리고** (C0가 있으면) Δ_M2 > \|C0 − BASE의 M2 차이\| |
| **기각** | Δ_M2 ≤ 0, **또는** P(Δ_M2 > 0) < 0.70 |
| **보류** | 위 둘 다 아님 (예: Δ_M2 > 0이고 0.70 ≤ P < 0.90, 또는 M2는 통과했지만 Δ_M0 ≤ 0, 또는 Δ_M2가 C0 잡음 이하) |

- 보류면 S1이 다음을 정합니다(예: LB 탐색 제출 여부). S2는 추가 학습을 제안만 합니다.
- 학습이 끝나지 못하면(코드·환경 실패가 고쳐지지 않음) 판정하지 않고 `failed`로 보고합니다.

### 4.3 함께 보고할 것 (판정에 안 씀)

- Stage 1b 학습 곡선: 0스텝(재현 점검) / 30점의 검증 손실·BA, 끝 값과 v10 끝 값(1.168 / 0.557)의 차이. 학습 손실, fp16 overflow 수, 건너뛴 손실 수, 시간.
- Stage 2 fold별 검증 곡선과 fold별 BA (v10: 0.5833 / 0.5611 / 0.6000 / 0.5697 / 0.5685).
- LoRA(v9)와 1순위가 다른 지문 비율(v10 35.6%), 둘 중 하나라도 맞힘(v10 71.3%), 라벨별 recall(단독, 게이트 뒤), 게이트 뒤 예측이 바뀐 지문의 고침/망침.
- C0: M0, M2와 BASE 대비 차이(Stage 2 재실행 잡음의 크기).
- 참고(있으면): H2 Twins n-gram 점수로 바꿨을 때의 M3(H2 S3 산출물 `out/v11/H2/oof_cent.npz`와 H2 코드로 계산, 계산이 어려우면 생략).

## 5. 채택되면 (2단계, S2가 S3에 따로 알림)

1. `name_that_llm_v11_H4.ipynb`: v10 노트북에서 DeBERTa 가중치만 바꿈(비공개 Kaggle 데이터셋 예 `ntl-deberta-v11h4`: `ntl_deb_v11h4_oof.npz`, `ntl_deb_v11h4_full.pt`, `ntl_deb_base/`). LoRA는 v9 가중치, n-gram은 v8. H2 Twins n-gram을 넣는 판은 S1이 정하면 따로 만듭니다.
2. 비공개 Kaggle 커널(추론만, `"is_private": true`)을 expq `kaggle_kernel`로 돌려 커널 로그의 DeBERTa OOF와 게이트 뒤 OOF가 로컬 평가와 같은지(±0.0005) 확인합니다.
3. **대회 제출은 하지 않습니다.** S2가 후보(커널 이름·버전, OOF)를 S1에 `worker_done`으로 올리고, S1이 제출을 정합니다.

## 6. 파일

- 설계(S2): `analysis_v11/H4_deb_stage1_ep2/design.md`, S3 스펙 `spec_S3.md`.
- 코드·로그(S3): `analysis_v11/H4_deb_stage1_ep2/` (`make_v11_H4.py`, `colab/`, `h4_eval.py`, `logs/`). 노트북 `name_that_llm_v11_H4.ipynb`.
- 산출물(git 제외): `out/v11/H4/`.

## 7. LB 탐색 제출 (S1 결정, 2026-11-30, 제출 전에 씀)

H4 판정은 **보류 그대로**입니다(4.2절). S1이 LB 탐색 제출을 한 번 하기로 정했습니다.

- 커널: H4 DeBERTa 가중치(`out/v11/H4/ntl_deb_v11h4_full.pt`, md5 `59f93430…`)만 바꾼 v10 커널. 추론만. LoRA v9, n-gram v8, `blend3`, `gate_alpha`, 점수 중심화 γ 0.5, Sinkhorn은 v10 그대로(H6 G2 넣지 않음). 요소 하나만 바꾸기 위함.
- 실행: 비공개 데이터셋 + 비공개 커널, expq `kaggle_kernel`(timeout_h 8), 확인 뒤 expq `kaggle_submit`(`s1_decision: true`, 메시지 "v11 H4 DeBERTa Stage 1b (S1 결정)").
- 커널 점검: 커널 로그의 DeBERTa OOF BA 0.5972, 게이트 뒤 OOF BA 0.6420이 로컬 평가(`logs/h4_eval.log`)와 같아야 함(±0.0005).

LB 해석 기준 (S1이 제출 전에 정함, v10 Public LB 0.608 기준):

| Public LB | 해석 |
|---|---|
| ≥ 0.612 | 이득 확인. H4 DeBERTa를 v11 후보로 |
| 0.604 ~ 0.611 | 차이 없음 |
| ≤ 0.603 | 해로움 |
