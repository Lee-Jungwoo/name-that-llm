# 실험 12-H4 설계: LoRA Stage 2 재학습 잡음 측정과 시드 3개 평균

작성: S2 "실험 설계 v12-H4" (dispatch ctx_4982ff164a88, 상위 S1 ctx_c46b8714a863), 2026-11-30. 출처: 자체 아이디어 2번.
**실행 전에 쓴 문서입니다. 5장의 판정 기준은 결과를 본 뒤 바꾸지 않습니다.**

## 1. 가설과 바꾸는 요소

- 가설: v11 블렌드에서 몫이 가장 큰 분기(0.6)는 LoRA입니다. 그런데 LoRA는 Stage 2를 한 번만 학습한 모델입니다. **Stage 2를 시드만 바꿔 두 번 더 학습합니다(seed 43, 44). 그리고 세 시드(v9 원본 = 42, 43, 44)의 log 확률 평균을 LoRA 분기로 씁니다.** 그러면 예측 잡음이 줄어 v11의 게이트 뒤 OOF BA가 오릅니다.
- 바꾸는 요소는 **LoRA 분기를 Stage 2 시드 3개의 평균으로 바꾸는 것 하나**입니다. 아래는 v11 그대로 둡니다.
  - Stage 1: v9 가중치 `ntl_lora_v9_stage1.pt`.
  - Stage 2 설정: 2 epoch, lr 5e-5, 헤드 lr × 5, warmup 5% + cosine, echo 입력, max_len 384, 마이크로 배치 4 × 누적 2(실효 8), label smoothing 0.05. v9 Colab 실행과 같습니다.
  - 다른 분기: n-gram v8, DeBERTa H4.
  - 블렌드 0.6/0.2/0.2, 분기별 온도(OOF NLL 최소), 회사 게이트, test 후처리 G2 γ(n_c), Sinkhorn.
- 이 실험은 이득이 없더라도 **LoRA Stage 2 재학습 잡음의 크기**를 처음으로 잽니다. 앞으로 LoRA를 바꾸는 가설(Qwen3-8B 등)을 판정할 때 이 값을 씁니다.

## 2. 근거와 위험

### 근거

| 근거 | 값 | 출처 |
|---|---|---|
| DeBERTa Stage 2만 다시 학습 | 게이트 뒤 C0a 0.6342, C0b 0.6357 (v10 0.6383) | v11-H4, H11 |
| DeBERTa 두 시드 평균 (v10 + C0) | 게이트 뒤 −0.0004. 1순위 불일치 5.3% | v11-H12 |
| 블렌드 몫 | LoRA 0.6, DeBERTa 0.2 | v11 CFG `blend3` |
| LoRA Stage 2 잡음 | **잰 적 없음** | — |
| LoRA OOF 재계산 차이 | Colab 학습 때 OOF(`out/v9/ntl_lora_v9_oof.npz`)와 Kaggle 커널 재계산 OOF(`analysis_v10/oof_v10.npz` `lora_logits`)의 로짓 최대 절대 차이 0.0117. fold 0 BA 0.5852 / 0.5870 | 이 설계에서 직접 계산, v9 로그, v11 커널 로그 |

- DeBERTa는 몫이 0.2라 시드 평균이 블렌드에 거의 닿지 않았습니다. LoRA는 몫이 0.6이라 같은 크기의 잡음이 최종 예측에 약 3배로 들어갑니다(추정).
- OOF는 fold 모델 5개에서 나옵니다. test 점수는 **full 모델**(train 전체로 Stage 2를 한 번 더 학습한 모델)에서 나옵니다. 둘은 서로 다른 Stage 2 실현입니다. 그래서 "운 좋은 시드를 고르는 것"은 test로 옮겨 가지 않습니다. 옮겨 가는 것은 **평균으로 잡음이 줄어드는 몫**뿐입니다(추정). 이 몫을 가드 C3으로 봅니다.

### 위험

- 시드 두 개가 v9 원본보다 약하면 평균이 v9 단독보다 낮을 수 있습니다. 그래도 평균은 "시드 하나를 무작위로 뽑은 것"보다는 기대값이 높아야 합니다. 이것이 C3입니다.
- test에서 LoRA 추론이 full 모델 3개로 늘어납니다. 숨은 test 약 4,000행 기준 full 모델 하나당 약 5분입니다. 그래서 커널이 **약 +11분** 늘어납니다(추정). 근거: v11 커널은 LoRA fold 모델 5개로 2,699행을 3.6분에 추론했습니다(초당 약 12.6행).
- 기대 크기(추정, 판정과 무관): 게이트 뒤 Δ −0.003 ~ +0.005.

## 3. 학습 (GPU)

### 3.1 시드가 정하는 것

- 노트북의 `CFG["seed"]`(42)는 fold 분할(`StratifiedGroupKFold(random_state=seed)`), `np.random.seed`, 풀 표본 추출에도 쓰입니다. **그래서 `CFG["seed"]`는 바꾸지 않습니다.**
- 새 CFG 키 `lora_stage2_seed`(기본 42 = v9 동작)를 둡니다. Stage 2(`name`이 `stage2`로 시작하는 `train_stage`)에서만 다음 두 가지를 이 값으로 정합니다.
  1. 배치 순서: `make_batches(..., seed = lora_stage2_seed + epoch)`. v9는 `CFG["seed"] + epoch` = 42 + epoch이었습니다.
  2. dropout 난수: Stage 2 호출마다 시작할 때 `torch.manual_seed(lora_stage2_seed)`와 `torch.cuda.manual_seed_all(lora_stage2_seed)`. v9는 torch 난수를 고정하지 않았습니다(노트북에 `manual_seed` 없음).
- Stage 1(이번에는 돌지 않음)의 배치 순서는 그대로 `CFG["seed"]`를 씁니다.
- GPU 연산의 비결정성(cuBLAS 등)도 잡음에 들어갑니다. DeBERTa C0도 같은 조건이었습니다.

### 3.2 노트북과 실행 사본

- 학습 노트북 **`name_that_llm_v12_H4.ipynb`**(저장소 루트)는 `name_that_llm_v9.ipynb`에서 만듭니다. v9와 v11의 LoRA 정의 셀과 실행 셀은 글자까지 같습니다(이 설계에서 확인). v9 노트북의 Colab 준비 셀은 `analysis_v9/colab/make_lora_run.py`가 기대하는 모양이라 그대로 쓸 수 있습니다.
- 바꾸는 것:
  1. CFG에 `lora_stage2_seed=42` 한 줄.
  2. `train_stage`의 배치 seed와 torch 난수(3.1절).
  3. 파일 이름. `lora_file_tag`(기본 `"v9"`)를 두고, fold·full·OOF 파일만 `ntl_lora_{tag}_fold{k}.pt`, `ntl_lora_{tag}_full.pt`, `ntl_lora_{tag}_oof.npz`로 바꿉니다. 실행 때 tag는 `v12h4_s43`, `v12h4_s44`입니다. **`STAGE1_FILE`은 `ntl_lora_v9_stage1.pt` 그대로** 읽습니다. 저장 가중치의 `cfg`에 `lora_stage2_seed`와 `lora_file_tag`가 남게 합니다.
  4. 머리말과 4장에 v12-H4 변경을 짧게 적습니다(존댓말).
- 생성 도구 `analysis_v12/H4_lora_seed_avg/make_v12_H4.py`는 끝에 v9 노트북과의 코드 셀 줄 단위 diff를 출력합니다. 위 1~3 말고는 차이가 없어야 합니다.
- 실행 사본은 `analysis_v9/colab/`을 `analysis_v12/H4_lora_seed_avg/colab/`으로 복사해 만듭니다(원본은 고치지 않음). NTL_CFG 덮어쓰기는 `{"batch_size": 4, "grad_accum": 2, "ngram_train_weights": [12.0], "use_deberta": false, "lora_stage2_seed": <seed>, "lora_file_tag": "v12h4_s<seed>"}`입니다. fold는 `analysis_v4/oof_v4.npz`의 `fold`(= Kaggle 커널 분할)입니다.

### 3.3 입력

| 입력 | 위치 | 확인 |
|---|---|---|
| Stage 1 가중치 | `out/v9/ntl_lora_v9_stage1.pt` (Kaggle 데이터셋 `blkbeansoymilk/ntl-lora-weights-v9-fullpool`에도 있음). **읽기만** | md5 `8dc7e64718c355674cf5af37126e1fa7`, 25,081,889바이트 |
| 베이스 모델 | Qwen3-4B-Base (Colab은 v9처럼 HF에서 받음. Kaggle은 `qwen-lm/qwen-3/Transformers/4b-base/1`) | 로그의 "LoRA 층 72개, 학습 파라미터 6,256,658개" |
| Open Pool | **필요 없음** (Stage 1을 하지 않음). Colab 준비 셀이 풀을 요구하면 고정판(md5 `10d1c13b5a9f9a8c3c2cf64a1d4508b8`)을 올리거나, 풀 확인을 건너뛰게 실행 사본에서만 고칩니다 | — |

- 주의: 실행 폴더(`NTL_WORK`)에 v9 fold 파일(`ntl_lora_v9_fold*.pt`)이 있으면 안 됩니다. tag를 바꿨으므로 이름이 겹치지 않지만, 실행 폴더는 비운 새 폴더로 둡니다. `out/v9/`에는 **아무것도 쓰지 않습니다.**

### 3.4 실행 순서와 시간

| 순서 | 실행 | 내용 | 예상 GPU 시간 (추정) |
|:-:|---|---|---|
| 1 | **s43** | Stage 1 불러오기 → Stage 2 fold 5개(fold마다 540스텝) → full(676스텝) | fold 5개 약 85분(v9 Colab 로그 378.7 → 463.6분) + full 약 20분(v9 Kaggle 19.4분) ≈ 1.8시간 |
| 2 | **s44** | 같은 절차, seed 44 | ≈ 1.8시간 |

- 합계 약 3.6시간 + VM 준비(Qwen 받기, 업로드) 약 0.3시간 ≈ **약 3.9시간**. `NTL_STOP_AT` = VM 시작 + 7.3시간.
- 이어 하기: 노트북은 실행 폴더에 이미 저장된 fold·full 파일을 다시 학습하지 않습니다(v9 기능). VM이 끊기면 받은 파일을 다시 올리고 이어 갑니다.
- s44를 마치지 못하면 판정하지 않습니다(5장).

### 3.5 산출물 (`out/v12/H4/`)

| 파일 | 내용 |
|---|---|
| `s43/ntl_lora_v12h4_s43_oof.npz`, `s44/...` | 키 `oof` [2,699 × 18] float32, `test`, `y`, `fold`, `ids`, `test_ids` (v9 OOF 파일과 같은 키) |
| `s43/ntl_lora_v12h4_s43_fold{0..4}.pt`, `_full.pt` (s44 같음) | 학습 파라미터만(약 25MB씩) |
| `s43/run.log`, 실행된 노트북 | Colab 로그 |

### 3.6 학습 점검 (어긋나면 S3가 멈추고 S2에 알림)

| # | 점검 | 기대 |
|:-:|---|---|
| T1 | 로그의 "StratifiedGroupKFold가 Kaggle 커널 분할과 같은가" | True |
| T2 | "저장된 Stage 1 가중치를 사용합니다" 줄, 그리고 "stage1 fold 0 BA" | 있음 / 0.5611 ± 0.003 (v9 Colab 로그 값) |
| T3 | fold마다 540스텝, full 676스텝, 비정상 손실로 건너뜀 | 540 / 676 / 0회 |
| T4 | 시드가 실제로 바뀌었는지: Stage 2 첫 epoch 배치 순서의 해시를 seed 42와 43(44)으로 각각 출력 | 서로 다름 |
| T5 | `CFG["seed"]` | 42 (fold 분할 그대로) |
| T6 | OOF 파일의 `fold`, `y`, `ids` | `analysis_v10/oof_v10.npz`·`analysis_v4/oof_v4.npz`와 같음 |

## 4. 평가 (CPU)

### 4.1 군

LoRA 점수 s만 바꿉니다. 나머지 분기 로짓은 `analysis_v10/oof_v10.npz`의 `ng_logits`, DeBERTa는 `out/v11/H4/ntl_deb_v11h4_oof.npz`입니다.

| 군 | LoRA 점수 s | 역할 |
|---|---|---|
| **BASE** (v11) | v9 원본 = `analysis_v10/oof_v10.npz`의 `lora_logits` (커널 재계산본, v11 커널과 같음) | 기준 |
| **AVG3** | (lsm(v9) + lsm(s43) + lsm(s44)) / 3. lsm = 온도 1의 log_softmax | **판정군** |
| S43, S44 | 그 시드의 OOF 로짓 하나 | 잡음 보고 |
| 참고 AVG2 | (lsm(s43) + lsm(s44)) / 2 | 참고 (판정 안 함) |
| 참고 V9C | `out/v9/ntl_lora_v9_oof.npz`의 `oof` (v9 Colab 학습 때 OOF) | 재계산 잡음 바닥 (판정 안 함) |

- 평균한 s는 다른 분기처럼 그대로 블렌드에 넣습니다. 그러면 분기별 온도(그리드 0.05~3, OOF NLL 최소)가 s 위에서 다시 골라집니다. log 확률의 평균은 행마다 상수만 다른 로짓이므로 온도 계산에 그대로 쓸 수 있습니다.
- test에서도 같습니다: LoRA test 점수 = 세 full 모델 test 로짓의 lsm 평균.

### 4.2 OOF 지표

- 코드는 `analysis_v12/H1_blend_w/h1lib.py`의 `Blend`(h4_eval.py 함수를 옮긴 것)를 **import**합니다. `Blend(ng, lora=s, deb=H4, y, folds)`에 W_BASE(0.6/0.2/0.2)를 줍니다. 파일은 고치지 않습니다.
- 지표: 게이트 뒤 OOF BA(argmax). fold별 BA. 참고로 M1(블렌드), 게이트 + Sinkhorn, LoRA 단독 OOF BA.
- Δ = BA(군) − BA(BASE). 프롬프트 150개 단위 paired bootstrap **1,000회, rng seed 0**(h4_eval.py의 BOOT와 같은 생성 순서). 점 추정, 95% 구간, P(Δ>0). fold별 Δ와 부호(Δ = 0인 fold는 양수로 세지 않음).
- **잡음 보고**: v9·s43·s44 단독의 (a) LoRA 단독 OOF BA, (b) 게이트 뒤 OOF BA. 각각의 범위(최대 − 최소)와 표준편차(ddof = 1). 시드 쌍마다 LoRA 단독 1순위 불일치 비율. fold별 게이트 뒤 BA의 시드 간 표준편차 평균.
- **평균 이득** = BA(AVG3) − (세 단독 게이트 뒤 BA의 평균). C3에 씁니다.
- 참고(판정 안 함): AVG3을 블렌드 0.4/0.3/0.3(v12-H1 A1)에 넣은 게이트 뒤 BA와 그 A1 BASE 대비 Δ. v12-H1이 보류라 S1이 함께 볼 수 있게 남깁니다.

### 4.2b 어려운 쌍 8개 (보고용, 판정 안 함. 사용자 지시 2026-11-30)

- `docs/08_hard_pairs.md`의 쌍 8개마다 BASE(v11)와 AVG3(그리고 S43·S44 단독)의 게이트 뒤 상호 오답 수, 두 모델 recall, 쌍 AUC를 적습니다. 목표 쌍은 "전체(잡음)"입니다.
- 지표 함수는 `analysis_v12/pair_table/pair_v10_v11.py`(feadfb8)의 `pair_stats`를 import하거나 복사합니다(원본은 고치지 않음). 기준표는 `analysis_v12/pair_table/logs/pair_v10_v11.log`입니다.

### 4.3 test 경로 (H6 m 시뮬레이션, G2 포함)

- `analysis_v12/H1_blend_w/sim_h1.py`의 방식을 그대로 씁니다(import 또는 복사. H1·H6 파일은 고치지 않음). 시나리오, 난수 규칙 `default_rng([crc32(이름), seed])`, R = 20(m18·merge_m18_f0.3은 R = 1), 묶음 `fast_clusters`(거리 0.9), G2 γ(n_c), 지문 200개 이상이면 Sinkhorn.
- G는 H1처럼 `common._lsm`으로 만듭니다(H1 result.md R6 주의). 군은 BASE와 AVG3이고, 블렌드는 0.6/0.2/0.2입니다.
- Δ = BA(AVG3) − BA(BASE), 같은 시나리오·seed에서 짝지음.
- 그룹: P(판정) m18, m12, m9, m6, m3, mvar + 보조 P imb. Δ̄ = P 6개 평균 Δ의 같은 가중 평균. 참고로 Δ̄의 프롬프트 단위 paired bootstrap(1,000회, seed 0) 2.5·97.5 백분위수.

### 4.4 재현 점검 (하나라도 어긋나면 멈추고 S2에 알림)

| # | 점검 | 기대값 | 허용 |
|:-:|---|---|---|
| R1 | BASE: LoRA 단독 / M1 / **게이트 뒤** / 게이트 + Sinkhorn | 0.6072 / 0.6342 / **0.6420** / 0.6446 | ±0.0005 |
| R2 | AVG3에서 s43 = s44 = v9로 바꾼 가짜 평균 | BASE와 게이트 뒤 BA가 정확히 같음 | 0 |
| R3 | test 경로: H1 `sim_h1.py`의 H4 BASE (scen, seed)별 BA (`out/v12/H1/sim_runs.csv`) | 302개 같음 | 최대 절대 차이 ≤ 1e-9 |
| R4 | 학습 점검 T1~T6 | 3.6절 | — |

- R2·R3은 학습 결과 없이 돌 수 있으므로, GPU 요청 전에 **selftest**로 먼저 돌립니다.

## 5. 판정 기준 (실행 전 고정. 결과를 본 뒤 바꾸지 않음)

모든 Δ는 v11 BASE 게이트 뒤 OOF BA(로컬 0.6420) 대비입니다.

| # | 조건 | 기준 |
|:-:|---|---|
| **C1 (주)** | AVG3 게이트 뒤 Δ, P(Δ>0), fold별 Δ > 0인 fold 수 | Δ ≥ +0.0030, P ≥ 0.90, ≥ 4/5 |
| C2 | test 경로 Δ̄ (P 6개) / P 7개(+ imb) 시나리오 평균 Δ의 최솟값 | Δ̄ ≥ 0 / ≥ −0.0030 |
| C3 | 평균 이득 = BA(AVG3) − (v9·s43·s44 단독 게이트 뒤 BA의 평균) | ≥ +0.0015 |

결론 규칙:
- **채택**: C1, C2, C3 모두 참. → v12 후보 노트북과 비공개 커널 폴더를 준비합니다(6장).
- **기각**: AVG3 게이트 뒤 Δ ≤ 0, 또는 P(Δ>0) < 0.70, 또는 C2의 Δ̄ < −0.0020.
- **보류**: 그 밖. 커널은 만들지 않고 숫자와 함께 S1에 올립니다.
- s44(또는 s43) 학습을 마치지 못하면 판정하지 않습니다. 코드·환경 실패가 고쳐지지 않으면 `failed`로 보고합니다.
- 잡음 보고(4.2절)는 판정과 별도로 항상 S1에 올립니다.

C3을 둔 이유: test는 full 모델을 씁니다. 그래서 새 시드의 fold 모델이 v9보다 "운이 좋아서" 생긴 Δ는 test로 옮겨 가지 않습니다(2장). 평균 자체가 단독 시드 평균보다 나아야 합니다. 기준 +0.0015는 C1 기준의 절반입니다.

## 6. 채택되면: v12 후보 (준비까지만)

1. 비공개 Kaggle 데이터셋 폴더 `out/v12/H4/dataset/` (id 예 `blkbeansoymilk/ntl-lora-weights-v12h4`): `ntl_lora_v12h4_s43_full.pt`, `ntl_lora_v12h4_s44_full.pt`, `ntl_lora_v12h4_s43_oof.npz`, `ntl_lora_v12h4_s44_oof.npz`.
2. 노트북 `name_that_llm_v12_H4_kernel.ipynb` = `name_that_llm_v11.ipynb`에서 LoRA 실행 셀 뒤에 다음을 넣습니다.
   - v9 부분(fold 가중치로 OOF 재계산, `ntl_lora_v9_full.pt`로 test)은 그대로 둡니다.
   - 새 셀: 두 시드의 OOF는 npz에서 읽습니다. test는 두 full 모델로 추론합니다(fold 모델 추론 없음). `lora_oof` = 세 OOF의 lsm 평균, `lora_test` = 세 test 로짓의 lsm 평균. ids·fold가 맞는지 assert합니다. 파일이 없으면 멈춥니다(v11로 조용히 돌아가지 않게).
   - 셀 0 머리말 한 줄. 생성 도구 `make_v12_H4_kernel.py`는 끝에 v11과의 코드 셀 diff를 출력합니다.
3. 커널 폴더 `analysis_v12/H4_lora_seed_avg/kernel/`: `kernel-metadata.json`(id `blkbeansoymilk/name-that-llm-v12-h4`, `"is_private": true`, 나머지는 `analysis_v11/v11_final/kernel/kernel-metadata.json`과 같고 `dataset_sources`에 새 데이터셋을 더함), 노트북 사본(바이트까지 같음).
4. 로컬 점검: 새 셀만 CPU로 떼어 내 돌립니다(full 추론은 가짜 로짓). `lora_oof`의 게이트 뒤 BA가 4장의 AVG3 값과 같은지 봅니다(커널 재계산 몫 ± 0.0010).
5. **데이터셋 업로드, 커널 push·실행, 제출은 하지 않습니다.** S1이 정합니다. 예상 커널 시간은 v11 32.0분 + 약 11분 ≈ 43분입니다(추정).

## 7. 파일과 비용

| 항목 | 위치 |
|---|---|
| 설계·S3 스펙 (S2) | `analysis_v12/H4_lora_seed_avg/design.md`, `spec_S3.md` |
| 학습 노트북 | `name_that_llm_v12_H4.ipynb` (생성 `make_v12_H4.py`) |
| Colab 도구 | `analysis_v12/H4_lora_seed_avg/colab/` (`analysis_v9/colab/` 복사) |
| 평가 | `analysis_v12/H4_lora_seed_avg/h4_eval.py`, `sim_h4.py`, `run_h4.sh`, 로그 `logs/` |
| 결과 요약 | `analysis_v12/H4_lora_seed_avg/result.md` (S3가 로그에서 옮김. 판정은 S2) |
| 산출물 (git 제외) | `out/v12/H4/` |

- GPU: Colab T4 약 3.9시간, VM 하나(3.4절). 대안은 Kaggle GPU 커널 하나로 두 시드를 차례로 돌리는 것입니다(약 4시간, 대기 별도, expq `timeout_h` 9). Kaggle 입력은 대회 데이터, `ntl-lora-weights-v9-fullpool`(Stage 1 가중치), Qwen3-4B-Base이고, 실행 사본은 `make_lora_run.py`의 `kaggle` 모드로 만듭니다.
- **S1 결정 (2026-11-30): Kaggle GPU 커널로 진행합니다.** 두 시드를 한 비공개 커널에서 차례로 돌리고, 시드마다 끝나면 가중치·OOF를 출력에 저장합니다. expq `timeout_h` 9. Kaggle에서 3시간 넘게 QUEUED이면 다시 push하지 않고 S1에 묻습니다(Colab으로 옮길지 S1이 정함). 판정 기준(5장)은 그대로입니다.
- CPU: 평가는 H1과 비슷합니다(3.6분, RSS 0.43GB). expq `cpu` 한 작업(est_mem_gb 1.5, est_cores 1).
